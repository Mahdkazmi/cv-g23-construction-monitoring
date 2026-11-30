"""Baseline vs improved registration (+ ablations) on ONE split, scored end to end.

For a reconstruction folder (AMB3R output: points.ply, poses_c2w.npy) of a split with ground-truth views:
  for every method:  register (cloud -> BIM)  ->  eval/reg_eval.py  ->  eval/progress_eval.py
Methods
  rap                baseline: baseline/rap_register.py (RAP, ECCV'26), AMB3R's own metric scale
  improved           improved/register_bim.py (full)
  abl_no_height_scale | abl_icp_rigid | abl_no_room_faces | abl_no_multistart | abl_top1 | abl_no_icp
                     improved with one part switched off (see improved/register_bim.py)
  oracle_sim3        upper bound: best similarity fit of the cameras to GT (not a real method)
  oracle_rigid       best RIGID fit (scale left as reconstructed): the best any rigid method such as RAP could do
Ground truth for the progress simulation = oracle_sim3 of this split (written by reg_eval).

Output: <out>/<method>/{reg/, eval/reg_metrics.json, progress/progress_metrics.json}, <out>/compare.json (one row
per method). Finished methods are skipped (re-running resumes).

Usage: python eval/run_compare.py --pred out/std/pred --views views_std --bim bim_points.npz \
          --T_bim_from_scan data_prep/gt/T_bim_from_scan_L3_C102.txt --out out/std/compare \
          --methods rap improved oracle_sim3 --rap_root /tmp/g23/RAP
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
ABLATIONS = {"improved": [], "abl_no_height_scale": ["--no_height_scale"], "abl_icp_rigid": ["--icp_rigid"],
             "abl_no_room_faces": ["--no_room_faces"], "abl_no_multistart": ["--local_shift", "0", "--coarse_shift", "0"],
             "abl_top1": ["--top_k", "1"], "abl_no_icp": ["--no_icp"]}


def run(cmd, log):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--bim", required=True)
    ap.add_argument("--bim_visible", default=None)
    ap.add_argument("--T_bim_from_scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", default=["rap", "improved", "oracle_sim3"])
    ap.add_argument("--rap_root", default=None)
    ap.add_argument("--rap_seed", type=int, default=42)
    ap.add_argument("--n_scenarios", type=int, default=10)
    a = ap.parse_args()
    py = sys.executable
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "log.txt")
    rows = {}
    cpath = os.path.join(a.out, "compare.json")
    if os.path.exists(cpath):
        rows = {r["method"]: r for r in json.load(open(cpath))}
    gt_dir = None                                   # first reg_eval output: oracle transforms + GT cameras
    for m in a.methods:
        d = os.path.join(a.out, m)
        ev, pg = os.path.join(d, "eval"), os.path.join(d, "progress")
        if m in rows and os.path.exists(os.path.join(pg, "progress_metrics.json")):
            gt_dir = gt_dir or ev
            print(f"{m:22s} already done")
            continue
        t0 = time.time()
        os.makedirs(d, exist_ok=True)
        T = os.path.join(d, "reg", "T_bim_from_recon.npy")
        ok = True
        if m == "rap":
            if not a.rap_root:
                print("rap skipped (no --rap_root)")
                continue
            ok = run([py, os.path.join(ROOT, "baseline", "rap_register.py"), "--rap_root", a.rap_root, "--recon", a.pred,
                      "--bim", a.bim, "--out", os.path.join(d, "reg"), "--seed", str(a.rap_seed)], log)
        elif m in ABLATIONS:
            ok = run([py, os.path.join(ROOT, "improved", "register_bim.py"), "--recon", a.pred, "--bim", a.bim,
                      "--out", os.path.join(d, "reg")] + ABLATIONS[m], log)
        elif m in ("oracle_sim3", "oracle_rigid"):
            if gt_dir is None:                      # need reg_eval's oracle: evaluate an identity first
                import numpy as np
                os.makedirs(os.path.join(d, "reg"), exist_ok=True)
                np.save(T, np.eye(4))
                ok = run([py, os.path.join(HERE, "reg_eval.py"), "--T", T, "--pred", a.pred, "--gt", a.views,
                          "--T_bim_from_scan", a.T_bim_from_scan, "--bim", a.bim, "--out", os.path.join(d, "gt")], log)
                gt_dir = os.path.join(d, "gt")
            T = os.path.join(gt_dir, f"T_{m}.npy")
        else:
            raise SystemExit(f"unknown method {m}")
        reg_args = ["--bim_visible", a.bim_visible] if a.bim_visible else []
        ok = ok and os.path.exists(T) and run([py, os.path.join(HERE, "reg_eval.py"), "--T", T, "--pred", a.pred,
                                               "--gt", a.views, "--T_bim_from_scan", a.T_bim_from_scan, "--bim", a.bim,
                                               "--out", ev] + reg_args, log)
        if ok:
            gt_dir = gt_dir or ev
            ok = run([py, os.path.join(HERE, "progress_eval.py"), "--cloud", os.path.join(a.pred, "points.ply"),
                      "--T_gt", os.path.join(gt_dir, "T_oracle_sim3.npy"), "--T_est", T,
                      "--cameras", os.path.join(a.pred, "poses_c2w.npy"),
                      "--cameras_gt_bim", os.path.join(gt_dir, "gt_cameras_bim.npy"),
                      "--K", os.path.join(a.views, "intrinsics.npy"), "--bim", a.bim, "--out", pg,
                      "--n_scenarios", str(a.n_scenarios)], log)
        row = dict(method=m, ok=bool(ok), seconds=round(time.time() - t0, 1))
        if ok:
            r = json.load(open(os.path.join(ev, "reg_metrics.json")))
            p = json.load(open(os.path.join(pg, "progress_metrics.json")))["summary"]
            row.update(RRE_deg=round(r["RRE_deg"], 2), RTE_m=round(r["RTE_m"], 3), success=r["success"],
                       scale=round(r["scale_in_T_est"], 4), gt_scale=round(r["oracle_sim3_scale"], 4),
                       cam_centre_rmse_m=round(r["cameras"]["registered"]["centre_err_m"]["rmse"], 3),
                       progress_f1=round(p["mean_f1"], 3), progress_precision=round(p["mean_precision"], 3),
                       progress_recall=round(p["mean_recall"], 3), present_ok=round(p["mean_present_ok"], 3),
                       false_missing_finished=p["scenario0_false_missing"], n_observable=p["n_observable"])
            reg_meta = os.path.join(d, "reg", "meta.json")
            if os.path.exists(reg_meta):
                mm = json.load(open(reg_meta))
                row["register_seconds"] = mm.get("seconds", mm.get("rap_seconds"))
        rows[m] = row
        print({k: v for k, v in row.items()})
        json.dump(list(rows.values()), open(cpath, "w"), indent=1)
    json.dump(list(rows.values()), open(cpath, "w"), indent=1)


if __name__ == "__main__":
    main()
