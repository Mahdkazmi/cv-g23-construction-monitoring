"""Simulated construction progress: does the pipeline find elements that are "not built yet"?

LivingBIM shows a finished room, so we simulate earlier states. In each scenario a random subset of the observable
BIM elements is marked "not built": every cloud point whose TRUE position (via --T_gt) is within --r_remove of such an
element (and closer to it than to any other element) is deleted, and so is every point within --r_clear (default: the
classifier's tau) of its surface, whatever element it belongs to: a missing element leaves its space empty.
(Without the clearance, a strip of neighbouring points stays at the border of a thin hidden element; classified in
exactly the true frame those points are never assigned to it, but a few mm of registration error flips them and the
element looks "built". That made oracle results optimistic.) The remaining cloud is then classified with
baseline/element_status.py in the ESTIMATED BIM frame (--T_est, e.g. the RAP result), so registration errors count.

Ground truth per scenario: hidden elements = missing, all other observable elements = present (built or deviated).
Scenario 0 hides nothing (measures false alarms on the finished room).

Metrics (<out>/progress_metrics.json + progress_table.md)
  per scenario: TP / FP / FN for "missing", precision, recall, F1;
                present_ok = share of present elements labelled built or deviated; uncertain / not_observed counts
  mean over scenarios 1..n, and scenario 0 false-missing count

Limitation (state in the report): removing points does not show what would be visible behind a missing element.

Usage (laser scan = upper bound):
  python eval/progress_eval.py --cloud data/derived/scan_sub100.npz --T_gt data_prep/gt/T_bim_from_scan_L3_C102.txt \
      --cameras data/derived/views_std/poses_c2w.npy --K data/derived/views_std/intrinsics.npy \
      --bim data/derived/bim_points.npz --out outputs/progress_scan
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline"))
from element_status import DEFAULTS, bim_normals, element_status, is_transparent, load_cloud, visible_from_cameras  # noqa: E402


def load_T(p):
    return np.loadtxt(p) if p.endswith(".txt") else np.load(p)


def apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def cams_to_bim(T, C):
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    out = np.array([T @ c for c in C])
    out[:, :3, :3] /= s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--T_gt", required=True, help="true cloud->BIM transform (4x4, may include scale)")
    ap.add_argument("--T_est", default=None, help="estimated cloud->BIM transform used by the pipeline (default T_gt)")
    ap.add_argument("--cameras", required=True, help="poses_c2w.npy in the cloud's frame")
    ap.add_argument("--cameras_gt_bim", default=None,
                    help="GT camera poses already in the BIM frame (defines which elements are observable); "
                         "default: T_gt applied to --cameras")
    ap.add_argument("--K", required=True)
    ap.add_argument("--bim", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "element_status.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_scenarios", type=int, default=10)
    ap.add_argument("--hide_frac", type=float, default=0.3)
    ap.add_argument("--r_remove", type=float, default=0.30)
    ap.add_argument("--r_clear", type=float, default=None, help="clearance around hidden elements (default: tau)")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--exclude_classes", nargs="*", default=["IfcSlab"], help="never hidden (floor kept)")
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    if os.path.exists(a.config):
        cfg.update(json.load(open(a.config)))
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    bim = dict(np.load(a.bim))
    B, E = bim["xyz"], bim["elem"]
    ej = json.load(open(a.bim[:-4] + ".json"))
    cls = {el["index"]: el["ifc_class"] for el in ej["elements"]}
    K = np.load(a.K)
    T_gt = load_T(a.T_gt)
    T_est = load_T(a.T_est) if a.T_est else T_gt
    X = load_cloud(a.cloud)

    # which elements are observable (truth: GT cameras) and eligible to be hidden
    C_gt = np.load(a.cameras_gt_bim) if a.cameras_gt_bim else cams_to_bim(T_gt, np.load(a.cameras))
    vis_gt = visible_from_cameras(bim, C_gt, K, cfg["image_wh"])
    n_vis = np.bincount(E[vis_gt], minlength=E.max() + 1)
    byidx = {el["index"]: el for el in ej["elements"]}
    transparent = [int(e) for e in np.unique(E) if n_vis[e] >= cfg["min_visible"] and is_transparent(byidx[e], cfg)]
    observable = [int(e) for e in np.unique(E) if n_vis[e] >= cfg["min_visible"] and e not in transparent]
    eligible = [e for e in observable if cls.get(e) not in a.exclude_classes]

    # pipeline side: estimated cameras -> visibility + normals (computed once)
    C_est = cams_to_bim(T_est, np.load(a.cameras))
    vis_est = visible_from_cameras(bim, C_est, K, cfg["image_wh"])
    normals = bim_normals(B, E, C_est[:, :3, 3].mean(0), cfg["normal_knn"])

    # removal assignment uses the TRUE positions
    X_true = apply(T_gt, X)
    r_clear = cfg["tau"] if a.r_clear is None else a.r_clear
    d, nn = cKDTree(B).query(X_true, distance_upper_bound=a.r_remove, workers=-1)
    owner = np.full(len(X), -1)
    owner[np.isfinite(d)] = E[nn[np.isfinite(d)]]
    X_est = apply(T_est, X)

    n_hide = max(1, int(round(a.hide_frac * len(eligible))))
    scenarios = [[]] + [sorted(rng.choice(eligible, n_hide, replace=False).tolist()) for _ in range(a.n_scenarios)]
    rows = []
    for si, hidden in enumerate(scenarios):
        keep = ~np.isin(owner, hidden)
        if hidden and r_clear > 0:
            dc, _ = cKDTree(B[np.isin(E, hidden)]).query(X_true[keep], distance_upper_bound=r_clear, workers=-1)
            keep[np.flatnonzero(keep)[np.isfinite(dc)]] = False
        res = element_status(X_est[keep], bim, vis_est, cfg, normals=normals, elements_json=ej)
        st = {r["index"]: r["status"] for r in res}
        hid, present = set(hidden), [e for e in observable if e not in hidden]
        tp = sum(st[e] == "missing" for e in hid)
        fn = len(hid) - tp
        fp = sum(st[e] == "missing" for e in present)
        prec = tp / (tp + fp) if tp + fp else (1.0 if not hid else 0.0)
        rec = tp / len(hid) if hid else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(dict(scenario=si, hidden=hidden, n_hidden=len(hid), tp=tp, fp=fp, fn=fn,
                         precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                         present_ok=round(float(np.mean([st[e] in ("built", "deviated") for e in present])), 4),
                         n_uncertain=sum(st[e] == "uncertain" for e in observable),
                         n_not_observed_but_observable=sum(st[e] == "not_observed" for e in observable),
                         points_kept=int(keep.sum()), status={int(k): v for k, v in st.items() if k in observable}))
        print(f"scenario {si:2d}: hidden {len(hid):2d} | TP {tp} FP {fp} FN {fn} | P {prec:.2f} R {rec:.2f} F1 {f1:.2f} "
              f"| present ok {rows[-1]['present_ok']:.2f}")

    sim = rows[1:]
    summary = dict(n_observable=len(observable), n_transparent_excluded=len(transparent), n_eligible=len(eligible), n_hidden_per_scenario=n_hide,
                   mean_precision=float(np.mean([r["precision"] for r in sim])),
                   mean_recall=float(np.mean([r["recall"] for r in sim])),
                   mean_f1=float(np.mean([r["f1"] for r in sim])),
                   mean_present_ok=float(np.mean([r["present_ok"] for r in sim])),
                   scenario0_false_missing=rows[0]["fp"], scenario0_present_ok=rows[0]["present_ok"])
    json.dump(dict(config=cfg, args=vars(a), observable=observable, eligible=eligible, summary=summary,
                   scenarios=rows), open(os.path.join(a.out, "progress_metrics.json"), "w"), indent=1)
    md = ["| scenario | hidden | TP | FP | FN | precision | recall | F1 | present ok |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['scenario']} | {r['n_hidden']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.2f} | "
           f"{r['recall']:.2f} | {r['f1']:.2f} | {r['present_ok']:.2f} |" for r in rows]
    md.append(f"| **mean 1..{len(sim)}** | {n_hide} | | | | {summary['mean_precision']:.2f} | {summary['mean_recall']:.2f} | "
              f"{summary['mean_f1']:.2f} | {summary['mean_present_ok']:.2f} |")
    open(os.path.join(a.out, "progress_table.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
