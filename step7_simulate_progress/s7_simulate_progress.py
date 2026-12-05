"""STEP 7 - Simulated construction progress with known ground truth, and how well the pipeline detects it.

Runs the scenarios of common/simulate.py (4 cumulative construction stages, random missing elements, random moved
elements) on one registered reconstruction (step 4), applies the step-5 rules to each, and scores them.
Scores are reported on the TEST elements (odd element ids); the even ids are kept for threshold tuning
(step 9, s9d_tune_thresholds.py), so tuning never sees the test elements.

Output (in --out):
  scenarios.json        per scenario: predicted status of every element + truth + removed/moved elements
  status_metrics.json   accuracy, per-class precision/recall/F1, macro-F1, progress error (test elements)
  stages_progress.json  true vs predicted progress % per stage (for the demo's timeline slider)

Usage: python step7_simulate_progress/s7_simulate_progress.py --aligned <step4 dir> --bim <step2 dir>
           --elements <step1 json> --views <split views dir> --scan scan_sub100.npz --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common import simulate, status_core as sc  # noqa: E402
from common.geometry import voxel_down  # noqa: E402
from common.io_utils import load_json, save_json  # noqa: E402


def load_inputs(a):
    th = sc.thresholds(config.STATUS, config.OUT_ROOT)
    b = np.load(os.path.join(a.bim, "bim_scan_frame.npz"))
    bim, lab = b["xyz"].astype(np.float64), b["label"]
    elements = load_json(a.elements)["elements"]
    scan = np.load(a.scan)["xyz"].astype(np.float64)
    vis_cache = os.path.join(a.aligned, "..", "status", "visibility.npy") if a.vis_cache is None else a.vis_cache
    if os.path.exists(vis_cache) and len(np.load(vis_cache)) == len(bim):
        vis = np.load(vis_cache)
    else:
        poses = np.load(os.path.join(a.views, "poses_c2w.npy"))
        Ks = np.load(os.path.join(a.views, "intrinsics.npy"))
        vis = sc.visibility(bim, poses, Ks, load_json(os.path.join(a.views, "views.json"))["size_wh"], scan,
                            tol=th["occlusion_tol"])
    al = np.load(os.path.join(a.aligned, "aligned.npz"))
    pred = voxel_down(al["xyz"][al["keep"]].astype(np.float64), 0.01)[0]
    return th, bim, lab, elements, scan, vis, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--bim", required=True)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vis_cache", default=None)
    a = ap.parse_args()
    th, bim, lab, elements, scan, vis, pred = load_inputs(a)
    eligible, _ = simulate.eligible_elements(scan, bim, lab, vis, len(elements), th)
    res = simulate.run_all(pred, bim, lab, vis, elements, th, config.STAGES, config.SIM_FRACTION, config.SIM_SHIFT_M,
                           config.SIM_SEED, eligible=eligible)
    os.makedirs(a.out, exist_ok=True)
    save_json(os.path.join(a.out, "scenarios.json"),
              {k: dict(v, truth={str(e): t for e, t in v["truth"].items()}) for k, v in res.items()})
    m = simulate.metrics(res, "test")
    m["n_eligible_elements"] = int(eligible.sum())
    m["thresholds"] = th
    save_json(os.path.join(a.out, "status_metrics.json"), m)
    stages = {k: v for k, v in m["scenarios"].items() if k.startswith("stage")}
    save_json(os.path.join(a.out, "stages_progress.json"), stages)
    print(json.dumps(m["overall"], indent=1, default=float))


if __name__ == "__main__":
    main()
