"""STEP 9c - Collect every run into the final tables and plots (baseline vs improved, stress splits, ablation).

Reads OUT_ROOT/runs/<method>/<split>/ (written by pipeline.run_method) and computes, per run:
  end-to-end cloud quality : the reconstruction AFTER OUR REGISTRATION vs the laser scan (no oracle alignment):
                             accuracy median, F-score at 5 / 10 cm  -> what the BIM comparison actually sees
  registration             : scale used, rotation error and centre shift vs the oracle (true cameras)
  element status           : accuracy, macro-F1, recall of missing / deviated, progress error (test elements)
  reconstruction (9a)      : AMB3R scale error (sim3 scale) and camera errors, for the failure analysis

Writes OUT_ROOT/results/:
  all_runs.csv                  one row per (method, split)
  table_main.md                 baseline vs improved on every split (the headline table)
  table_ablation.md             improved and its ablations on SPLITS_ABLATION
  table_failure_analysis.md     baseline only: how each condition hurts it
  plot_macro_f1.png, plot_fscore.png
Usage: python step9_evaluation/s9c_collect_results.py --out_root <OUT_ROOT> --scan scan_sub100.npz
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

ORDER = ["baseline", "improved", "abl_no_enhance", "abl_no_fusion", "abl_no_filter", "abl_no_bimscale", "oracle"]


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def cloud_vs_scan(reg_dir, scan_tree, scan_lo, scan_hi, n=300_000):
    p = os.path.join(reg_dir, "aligned.npz")
    if not os.path.exists(p):
        return {}
    a = np.load(p)
    x = a["xyz"][a["keep"]].astype(np.float64)
    x = x[(x >= scan_lo - 0.3).all(1) & (x <= scan_hi + 0.3).all(1)]
    if len(x) == 0:
        return dict(e2e_acc_median_m=None, e2e_F5=0.0, e2e_F10=0.0)
    x = x[np.random.default_rng(0).choice(len(x), min(n, len(x)), replace=False)]
    d_acc, _ = scan_tree.query(x, workers=-1)
    d_comp, _ = cKDTree(x).query(scan_tree.data[::max(1, len(scan_tree.data) // n)], workers=-1)
    out = dict(e2e_acc_median_m=float(np.median(d_acc)))
    for t in (0.05, 0.10):
        pr, rc = float((d_acc < t).mean()), float((d_comp < t).mean())
        out[f"e2e_F{int(t * 100)}"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return out


def row_for(run, method, split, scan_tree, lo, hi):
    r = dict(method=method, split=split)
    reg = jload(os.path.join(run, "reg", "reg_report.json")) or {}
    st = jload(os.path.join(run, "sim", "status_metrics.json")) or {}
    summ = jload(os.path.join(run, "status", "summary.json")) or {}
    r["status"] = "ok" if st else ("registered" if reg else "failed")
    r["reg_method_used"] = reg.get("reg_method_used", reg.get("method"))
    r["scale_total"] = reg.get("total_scale")
    vo = reg.get("vs_oracle", {})
    r["reg_rot_err_deg"] = vo.get("rot_err_deg")
    r["reg_centre_shift_m"] = vo.get("centre_shift_m")
    r["reg_scale_ratio"] = vo.get("scale_ratio")
    r.update(cloud_vs_scan(os.path.join(run, "reg"), scan_tree, lo, hi))
    ov = st.get("overall", {})
    r["status_accuracy"] = ov.get("accuracy")
    r["status_macro_f1"] = ov.get("macro_f1")
    pc = ov.get("per_class", {})
    r["missing_recall"] = (pc.get("missing") or {}).get("recall")
    r["deviated_recall"] = (pc.get("deviated") or {}).get("recall")
    r["progress_err_pp"] = ov.get("progress_abs_error_pct_points")
    r["built_now"] = (summ.get("counts") or {}).get("built")
    return r


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=config.OUT_ROOT)
    ap.add_argument("--scan", required=True)
    a = ap.parse_args()
    runs = os.path.join(a.out_root, "runs")
    res_dir = os.path.join(a.out_root, "results")
    os.makedirs(res_dir, exist_ok=True)
    scan = np.load(a.scan)["xyz"].astype(np.float64)
    tree, lo, hi = cKDTree(scan), scan.min(0), scan.max(0)
    rows = []
    methods = [m for m in ORDER if os.path.isdir(os.path.join(runs, m))]
    for m in methods:
        for s in sorted(os.listdir(os.path.join(runs, m)), key=lambda x: (x != "std", x)):
            rows.append(row_for(os.path.join(runs, m, s), m, s, tree, lo, hi))
    if not rows:
        raise SystemExit(f"no runs under {runs}")
    # AMB3R reconstruction quality (step 9a) per split, for the failure analysis
    for r in rows:
        if r["method"] == "baseline":
            m = jload(os.path.join(a.out_root, "recon", "amb3r_raw", r["split"], "eval", "metrics.json")) or {}
            r["amb3r_sim3_scale"] = (m.get("sim3") or {}).get("scale")
            r["amb3r_rot_med_deg"] = ((m.get("sim3") or {}).get("rot_err_deg") or {}).get("median")
            r["amb3r_F10_sim3"] = (m.get("cloud_all") or {}).get("fscore_10cm")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(res_dir, "all_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    key = ["split", "status_macro_f1", "status_accuracy", "missing_recall", "deviated_recall", "progress_err_pp",
           "e2e_F5", "e2e_F10", "e2e_acc_median_m", "scale_total", "reg_rot_err_deg", "reg_centre_shift_m",
           "reg_method_used"]
    by = {(r["method"], r["split"]): r for r in rows}
    splits = [s for s in config.SPLITS_ALL if any(k[1] == s for k in by)]
    main_rows = []
    for s in splits:
        for m in ("baseline", "improved"):
            if (m, s) in by:
                main_rows.append(dict(by[(m, s)], split=f"{s} / {m}"))
    open(os.path.join(res_dir, "table_main.md"), "w").write(
        "## Baseline vs improved (test elements; e2e = after our registration, vs laser scan)\n\n" + md_table(main_rows, key))
    abl = [dict(by[(m, s)], split=f"{s} / {m}") for s in config.SPLITS_ABLATION for m in ORDER[1:6] + ["baseline"]
           if (m, s) in by]
    open(os.path.join(res_dir, "table_ablation.md"), "w").write(
        "## Ablation: improved minus one component\n\n" + md_table(abl, key))
    fa_cols = ["split", "amb3r_sim3_scale", "amb3r_rot_med_deg", "amb3r_F10_sim3", "scale_total", "reg_rot_err_deg",
               "reg_centre_shift_m", "e2e_F10", "status_macro_f1"]
    fa = [by[("baseline", s)] for s in splits if ("baseline", s) in by]
    open(os.path.join(res_dir, "table_failure_analysis.md"), "w").write(
        "## Failure analysis of the baseline (AMB3R + RAP)\n\n" + md_table(fa, fa_cols))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, fname in (("status_macro_f1", "plot_macro_f1.png"), ("e2e_F10", "plot_fscore.png")):
        fig, ax = plt.subplots(figsize=(max(6, len(splits) * 0.9), 4))
        xs = np.arange(len(splits))
        for k, (m, c) in enumerate((("baseline", "#9aa0a6"), ("improved", "#1a73e8"))):
            v = [by.get((m, s), {}).get(metric) or 0 for s in splits]
            ax.bar(xs + (k - 0.5) * 0.38, v, 0.38, label=m, color=c)
        ax.set_xticks(xs)
        ax.set_xticklabels(splits, rotation=35, ha="right")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title(f"{metric}: baseline vs improved")
        fig.savefig(os.path.join(res_dir, fname), dpi=130, bbox_inches="tight")
        plt.close(fig)
    for f in ("table_main.md", "table_ablation.md", "table_failure_analysis.md"):
        print(open(os.path.join(res_dir, f)).read())


if __name__ == "__main__":
    main()
