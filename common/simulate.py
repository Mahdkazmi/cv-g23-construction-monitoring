"""Simulated construction states with known ground truth (used by step 7 and the threshold tuning).

The LivingBIM classroom is finished, so we create the situations we want to detect ourselves:
  stageK          : earlier construction stages - elements of later trades are removed from the reconstruction
                    (truth: removed -> missing, the rest -> built)
  random_missing  : SIM_FRACTION of the observable elements removed from the reconstruction (truth: missing)
  random_deviated : SIM_FRACTION of the observable elements moved by SIM_SHIFT_M along their normal in the BIM
                    (truth: deviated)
Only "eligible" elements are scored: those the laser scan itself shows as built and visible.
"""
import numpy as np

from common import status_core as sc


def eligible_elements(scan_xyz, bim, lab, vis, n_el, th):
    ref = sc.element_status(scan_xyz, bim, lab, vis, n_el, th)
    return np.array([r["status"] == "built" for r in ref]), ref


def scenarios(elements, eligible, stages, fraction, seed):
    """List of (name, removed_set, moved_set, truth_dict)."""
    types = [e["ifc_type"] for e in elements]
    elig = np.flatnonzero(eligible)
    out = []
    for name, built_types in stages:
        removed = {int(e) for e in elig if built_types is not None and types[e] not in built_types}
        truth = {int(e): ("missing" if e in removed else "built") for e in elig}
        out.append((name, removed, set(), truth))
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * len(elig)))) if len(elig) else 0
    miss = {int(e) for e in rng.choice(elig, k, replace=False)} if k else set()
    out.append(("random_missing", miss, set(), {int(e): ("missing" if e in miss else "built") for e in elig}))
    mov = {int(e) for e in rng.choice(elig, k, replace=False)} if k else set()
    out.append(("random_deviated", set(), mov, {int(e): ("deviated" if e in mov else "built") for e in elig}))
    return out


def apply_scenario(pred_xyz, pred_lab, bim, lab, normals, removed, moved, shift, seed):
    keep = ~np.isin(pred_lab, list(removed)) if removed else np.ones(len(pred_xyz), bool)
    bim_mod = bim
    if moved:
        bim_mod = bim.copy()
        rng = np.random.default_rng(seed + 1)
        for e in sorted(moved):
            sel = lab == e
            bim_mod[sel] += normals[e] * shift * (1 if rng.random() < 0.5 else -1)
    return pred_xyz[keep], bim_mod


def scenario_distances(pred_xyz, bim, lab, vis, elements, stages, fraction, shift, seed, eligible, r_max):
    """Nearest-neighbour distances of every scenario (the expensive part), computed once.

    Returns [(name, dist, truth, removed, moved)]; statuses for any thresholds with r_cov <= r_max follow cheaply.
    """
    n_el = len(elements)
    pred_lab = sc.assign_points_to_elements(pred_xyz, bim, lab)
    normals = sc.element_normals(bim, lab, n_el)
    out = []
    for name, removed, moved, truth in scenarios(elements, eligible, stages, fraction, seed):
        p, bm = apply_scenario(pred_xyz, pred_lab, bim, lab, normals, removed, moved, shift, seed)
        out.append((name, sc.bim_distances(p, bm, vis, r_max), truth, removed, moved))
    return out


def statuses(dists, lab, vis, n_el, th):
    return {name: dict(records=sc.element_status(None, None, lab, vis, n_el, th, dist=d), truth=truth,
                       removed=sorted(removed), moved=sorted(moved))
            for name, d, truth, removed, moved in dists}


def run_all(pred_xyz, bim, lab, vis, elements, th, stages, fraction, shift, seed, eligible=None):
    """Return {scenario: {"records": [...], "truth": {...}, "removed": [...], "moved": [...]}}."""
    if eligible is None:
        raise ValueError("eligible mask required")
    d = scenario_distances(pred_xyz, bim, lab, vis, elements, stages, fraction, shift, seed, eligible, th["r_cov"])
    return statuses(d, lab, vis, len(elements), th)


def metrics(res, subset="test"):
    """Scores over eligible elements. subset: 'tune' = even element ids, 'test' = odd ids, 'all'."""
    keep = (lambda e: e % 2 == 0) if subset == "tune" else (lambda e: e % 2 == 1) if subset == "test" else (lambda e: True)
    classes = ["built", "deviated", "missing"]
    out, pairs_all = {}, []
    for name, r in res.items():
        pairs = [(r["truth"][str(e)] if str(e) in r["truth"] else r["truth"].get(e), rec["status"])
                 for e, rec in enumerate(r["records"])]
        pairs = [(t, p) for e, (t, p) in enumerate(pairs) if t is not None and keep(e)]
        pairs_all += pairs
        n = len(pairs)
        acc = sum(t == p for t, p in pairs) / n if n else None
        tb = sum(t != "missing" for t, _ in pairs)
        pb = sum(p in ("built", "deviated") for _, p in pairs)
        out[name] = dict(n=n, accuracy=acc, true_progress=100 * tb / n if n else None,
                         pred_progress=100 * pb / n if n else None)
    per = {}
    for c in classes:
        tp = sum(t == c and p == c for t, p in pairs_all)
        fp = sum(t != c and p == c for t, p in pairs_all)
        fn = sum(t == c and p != c for t, p in pairs_all)
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else 0.0
        per[c] = dict(precision=pr, recall=rc, f1=f1, support=tp + fn)
    n = len(pairs_all)
    overall = dict(n=n, accuracy=sum(t == p for t, p in pairs_all) / n if n else None,
                   macro_f1=float(np.mean([per[c]["f1"] for c in classes if per[c]["support"]])) if n else None,
                   per_class=per)
    stage_err = [abs(v["pred_progress"] - v["true_progress"]) for k, v in out.items()
                 if k.startswith("stage") and v["n"]]
    overall["progress_abs_error_pct_points"] = float(np.mean(stage_err)) if stage_err else None
    return dict(overall=overall, scenarios=out, subset=subset)
