"""Stand-in test for cloud -> BIM registration (runs on CPU, no GPU / AMB3R output needed).

Builds fake "reconstructions" from the laser scan: random 3D rotation + translation (like AMB3R's first-camera frame),
scale k (default 1.131 = AMB3R's measured 13 % over-scale), Gaussian noise, a fraction of random outliers (window
views / floaters) and optional random cropping. GT view cameras are transformed the same way. Then runs
improved/register_bim.py and eval/reg_eval.py on each case.

Usage: python eval/standin_reg_test.py --scan data/derived/scan_sub100.npz --views data/derived/views_std \
          --bim data/derived/bim_points.npz --T_bim_from_scan data_prep/gt/T_bim_from_scan_L3_C102.txt --out outputs/standin
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
from rap_register import write_ply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--bim", required=True)
    ap.add_argument("--T_bim_from_scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--scale", type=float, nargs="+", default=[1.131])
    ap.add_argument("--noise", type=float, default=0.02, help="metres (before scaling)")
    ap.add_argument("--outliers", type=float, default=0.05)
    ap.add_argument("--crop", type=float, default=0.0, help="drop this fraction of the room (one random side)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args for register_bim.py")
    a = ap.parse_args()
    X0 = np.load(a.scan)["xyz"]
    C0 = np.load(os.path.join(a.views, "poses_c2w.npy"))
    rows = []
    for i in range(a.n):
        rng = np.random.default_rng(100 + i)
        k = a.scale[i % len(a.scale)]
        R = Rotation.random(random_state=100 + i).as_matrix()
        t = rng.uniform(-3, 3, 3)
        X = X0 + rng.normal(0, a.noise, X0.shape)
        if a.crop:
            d = rng.normal(size=2)
            d = np.r_[d / np.linalg.norm(d), 0]
            proj = X @ d
            X = X[proj < np.quantile(proj, 1 - a.crop)]
        n_out = int(a.outliers * len(X))
        lo, hi = X.min(0), X.max(0)
        X = np.vstack([X, rng.uniform(lo - (hi - lo) * 0.5, hi + (hi - lo) * 0.5, (n_out, 3))])
        Xr = k * X @ R.T + t
        C = C0.copy()
        C[:, :3, :3] = R @ C0[:, :3, :3]
        C[:, :3, 3] = k * C0[:, :3, 3] @ R.T + t
        d = os.path.join(a.out, f"case{i}")
        os.makedirs(os.path.join(d, "recon"), exist_ok=True)
        write_ply(os.path.join(d, "recon", "points.ply"), Xr)
        np.save(os.path.join(d, "recon", "poses_c2w.npy"), C)
        py = sys.executable
        r1 = subprocess.run([py, os.path.join(HERE, "..", "improved", "register_bim.py"), "--recon", f"{d}/recon",
                             "--bim", a.bim, "--out", f"{d}/reg"] + a.extra, capture_output=True, text=True)
        print(r1.stdout[-1500:], r1.stderr[-1500:])
        r2 = subprocess.run([py, os.path.join(HERE, "reg_eval.py"), "--T", f"{d}/reg/T_bim_from_recon.npy",
                             "--pred", f"{d}/recon", "--gt", a.views, "--T_bim_from_scan", a.T_bim_from_scan,
                             "--bim", a.bim, "--out", f"{d}/eval"], capture_output=True, text=True)
        if r2.returncode:
            print(r2.stderr[-1500:])
            rows.append(dict(case=i, ok=False))
            continue
        m = json.load(open(f"{d}/eval/reg_metrics.json"))
        rows.append(dict(case=i, true_scale=round(1 / k, 4), est_scale=round(m["scale_in_T_est"], 4),
                         RRE=round(m["RRE_deg"], 2), RTE=round(m["RTE_m"], 3), success=m["success"],
                         cam_rmse=round(m["cameras"]["registered"]["centre_err_m"]["rmse"], 3)))
        print(rows[-1])
    json.dump(rows, open(os.path.join(a.out, "standin_results.json"), "w"), indent=1)
    ok = [r for r in rows if r.get("success")]
    print(f"success {len(ok)}/{len(rows)}")


if __name__ == "__main__":
    main()
