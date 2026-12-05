"""STEP 9d - Choose the element-status thresholds on the TUNING elements only.

Grid search over (r_cov, cov_min, dev_thr) on the simulated scenarios of one run (default: baseline, std split),
scoring macro-F1 on the even element ids. The test scores reported everywhere else use the odd ids, so the
thresholds are never chosen on the elements they are tested on. Writes OUT_ROOT/tuned_status_thresholds.json,
which steps 5 and 7 pick up automatically (then call pipeline.clear_status_results() and re-run, CPU only).

Usage: python step9_evaluation/s9d_tune_thresholds.py --aligned <run>/reg --bim <step2 dir> --elements <json>
           --views <views dir> --scan scan_sub100.npz --vis_cache <run>/status/visibility.npy --out <OUT_ROOT>
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common import simulate  # noqa: E402
from common.io_utils import save_json  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step7_simulate_progress"))
from s7_simulate_progress import load_inputs  # noqa: E402

GRID = dict(r_cov=[0.08, 0.10, 0.15], cov_min=[0.2, 0.3, 0.4, 0.5], dev_thr=[0.03, 0.04, 0.05, 0.06, 0.08])


def main():
    ap = argparse.ArgumentParser()
    for k in ("aligned", "bim", "elements", "views", "scan", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--vis_cache", default=None)
    a = ap.parse_args()
    th0, bim, lab, elements, scan, vis, pred = load_inputs(a)
    eligible, _ = simulate.eligible_elements(scan, bim, lab, vis, len(elements), th0)
    dists = simulate.scenario_distances(pred, bim, lab, vis, elements, config.STAGES, config.SIM_FRACTION,
                                        config.SIM_SHIFT_M, config.SIM_SEED, eligible, max(GRID["r_cov"]))
    rows = []
    for r_cov, cov_min, dev_thr in itertools.product(*GRID.values()):
        th = dict(th0, r_cov=r_cov, cov_min=cov_min, dev_thr=dev_thr)
        res = simulate.statuses(dists, lab, vis, len(elements), th)
        m = simulate.metrics(res, "tune")["overall"]
        rows.append(dict(r_cov=r_cov, cov_min=cov_min, dev_thr=dev_thr, macro_f1=m["macro_f1"], accuracy=m["accuracy"]))
        print(rows[-1])
    best = max(rows, key=lambda r: (r["macro_f1"] or 0, r["accuracy"] or 0))
    th = {k: best[k] for k in GRID}
    save_json(os.path.join(a.out, "tuned_status_thresholds.json"),
              dict(thresholds=th, tuned_on=os.path.abspath(a.aligned), subset="even element ids", best=best,
                   grid=rows))
    print("BEST (tuning elements):", best)


if __name__ == "__main__":
    main()
