"""STEP 5 - Compare the registered reconstruction with the BIM: status of every element.

For each BIM element: which of its surface points the cameras can see (visibility, from the camera poses and the
laser scan as occluder), how much of that visible surface has reconstructed points nearby (coverage) and how far
they are (deviation). Rules in common/status_core.py:  built / deviated / missing / not_visible.

  --source aligned : use the registered reconstruction from step 4 (the real pipeline)
  --source scan    : use the laser scan itself (reference run: shows what a perfect reconstruction would give and
                     defines which elements are "really built and observable" for step 7)

Output (in --out):
  element_status.csv / .json   one row per element: type, name, status, coverage, deviation (cm), visible points
  summary.json                 counts, progress % of visible elements, median deviation
  bim_status.ply               BIM points coloured green (built) / yellow (deviated) / red (missing) / grey
  deviation_heatmap.ply        reconstructed points coloured by distance to the BIM (blue 0 cm -> red >= 15 cm)
  visibility.npy               cached visibility mask (depends only on the cameras of this split)

Usage: python step5_element_status/s5_element_status.py --aligned <step4 dir> --bim <step2 dir>
           --elements <step1 json> --views <split views dir> --scan scan_sub100.npz --out <dir>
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
from common import status_core as sc  # noqa: E402
from common.geometry import voxel_down  # noqa: E402
from common.io_utils import load_json, save_json, save_ply  # noqa: E402


def load_visibility(bim_xyz, views_dir, scan_xyz, cache, tol):
    poses = np.load(os.path.join(views_dir, "poses_c2w.npy"))
    if cache and os.path.exists(cache):
        v = np.load(cache)
        if len(v) == len(bim_xyz):
            return v
    Ks = np.load(os.path.join(views_dir, "intrinsics.npy"))
    size = load_json(os.path.join(views_dir, "views.json"))["size_wh"]
    v = sc.visibility(bim_xyz, poses, Ks, size, scan_xyz, tol=tol)
    if cache:
        np.save(cache, v)
    return v


def write_outputs(out, records, elements, bim, lab, pred_xyz):
    os.makedirs(out, exist_ok=True)
    rows = []
    for r in records:
        e = elements[r["element"]]
        rows.append(dict(element=r["element"], ifc_type=e["ifc_type"], name=e["name"], guid=e["guid"],
                         status=r["status"], coverage=None if r["coverage"] is None else round(r["coverage"], 3),
                         deviation_cm=None if r["deviation_m"] is None else round(100 * r["deviation_m"], 1),
                         visible_points=r["n_visible"], bim_points=r["n_bim"]))
    with open(os.path.join(out, "element_status.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json(os.path.join(out, "element_status.json"), rows)
    summ = sc.summary(records)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["ifc_type"], {s: 0 for s in sc.STATUSES})[r["status"]] += 1
    summ["by_type"] = by_type
    save_json(os.path.join(out, "summary.json"), summ)
    status_of = np.array([r["status"] for r in records])
    col = np.array([sc.COLORS[s] for s in status_of[lab]])
    save_ply(os.path.join(out, "bim_status.ply"), bim, col)
    if len(pred_xyz):
        sub = pred_xyz[::max(1, len(pred_xyz) // 300000)]
        d, _ = cKDTree(bim).query(sub, workers=-1)
        x = np.clip(d / 0.15, 0, 1)
        heat = np.stack([x, 0.2 + 0.0 * x, 1 - x], 1)
        save_ply(os.path.join(out, "deviation_heatmap.ply"), sub, heat)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", default=None, help="step-4 folder (aligned.npz); not needed with --source scan")
    ap.add_argument("--bim", required=True)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--views", required=True, help="views folder of this split (poses_c2w, intrinsics, views.json)")
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["aligned", "scan"], default="aligned")
    a = ap.parse_args()
    th = sc.thresholds(config.STATUS, config.OUT_ROOT)
    b = np.load(os.path.join(a.bim, "bim_scan_frame.npz"))
    bim, lab = b["xyz"].astype(np.float64), b["label"]
    elements = load_json(a.elements)["elements"]
    scan = np.load(a.scan)["xyz"].astype(np.float64)
    os.makedirs(a.out, exist_ok=True)
    vis = load_visibility(bim, a.views, scan, os.path.join(a.out, "visibility.npy"), th["occlusion_tol"])
    if a.source == "scan":
        pred = scan
    else:
        al = np.load(os.path.join(a.aligned, "aligned.npz"))
        pred = al["xyz"][al["keep"]].astype(np.float64)
    pred = voxel_down(pred, 0.01)[0]                       # 1 cm grid: same result at 5-15 cm thresholds, much faster
    records = sc.element_status(pred, bim, lab, vis, len(elements), th)
    summ = write_outputs(a.out, records, elements, bim, lab, pred)
    summ["thresholds"] = th
    save_json(os.path.join(a.out, "summary.json"), summ)
    print(json.dumps({k: summ[k] for k in ("counts", "progress_percent_of_visible", "median_deviation_m")
                      if k in summ}, indent=1))


if __name__ == "__main__":
    main()
