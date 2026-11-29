"""Evaluate a reconstruction (AMB3R or DA3 output folder) against LivingBIM ground truth.

Inputs
  --pred   folder with poses_c2w.npy (N,4,4) and points.ply (+ raw.npz with conf), in the model's own frame
  --gt     folder with poses_c2w.npy (N,4,4) in the scan frame (data_prep/pano_to_views.py output)
  --scan   scan subsample npz (xyz, rgb) in the scan frame

Alignment (prediction frame -> scan frame)
  Our views come from only 3 panorama centres, so camera centres alone cannot fix a rotation.
  We therefore estimate the rotation from all camera orientations (chordal L2 mean of R_gt R_pred^T),
  then scale + translation from the camera centres in closed form.
    sim3 : free scale  (how good is the geometry up to scale?)
    se3  : scale fixed to 1 (does the model really predict metres?)

Metrics (written to <out>/metrics.json)
  pose:   rotation error per view after alignment (deg, mean/median/max)
          centre error after sim3 and se3 (m, RMSE/median)
          scale_sim3 (1.0 = perfect metric scale)
          same-centre spread: views cut from one panorama share one physical centre; the spread of the
          predicted centres (after sim3) shows whether the model handles pure-rotation views
  cloud:  after sim3 alignment, cropped to the scan bounding box + margin:
          accuracy  = distance pred -> scan (median, mean, % < 5 cm / 10 cm)
          completeness = distance scan -> pred (median, % < 5 cm / 10 cm)
          F-score at 5 cm and 10 cm
          repeated on the confidence-filtered cloud (top 50 % conf) for reference
          cloud_all_se3: the same metrics with scale fixed to 1 (metric), i.e. what a rigid registration sees

Usage: python eval/recon_eval.py --pred outputs/amb3r_std --gt data/derived/views_std \
           --scan data/derived/scan_sub100.npz --out outputs/amb3r_std/eval
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree


def project_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def align(P_pred, P_gt, fix_scale=False):
    """Return (s, R, t) with  x_gt ~= s * R @ x_pred + t."""
    R = project_so3(sum(g[:3, :3] @ p[:3, :3].T for p, g in zip(P_pred, P_gt)))
    cp, cg = P_pred[:, :3, 3], P_gt[:, :3, 3]
    mp, mg = cp.mean(0), cg.mean(0)
    rp = (cp - mp) @ R.T
    s = 1.0 if fix_scale else float((rp * (cg - mg)).sum() / max((rp ** 2).sum(), 1e-12))
    t = mg - s * R @ mp
    return s, R, t


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def stats(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), median=float(np.median(x)), max=float(x.max()),
                rmse=float(np.sqrt((x ** 2).mean())))


def cloud_metrics(pred, scan, thr=(0.05, 0.10)):
    d_acc, _ = cKDTree(scan).query(pred, workers=-1)
    d_comp, _ = cKDTree(pred).query(scan, workers=-1)
    m = dict(n_pred=int(len(pred)), accuracy_median_m=float(np.median(d_acc)), accuracy_mean_m=float(d_acc.mean()),
             completeness_median_m=float(np.median(d_comp)))
    for t in thr:
        p, r = float((d_acc < t).mean()), float((d_comp < t).mean())
        k = f"{int(t * 100)}cm"
        m[f"precision_{k}"], m[f"recall_{k}"] = p, r
        m[f"fscore_{k}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return m


def load_ply(path):
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(path).points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.3, help="metres added around the scan bbox when cropping")
    ap.add_argument("--max_pred_points", type=int, default=2_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    P_pred = np.load(os.path.join(a.pred, "poses_c2w.npy")).astype(np.float64)
    P_gt = np.load(os.path.join(a.gt, "poses_c2w.npy")).astype(np.float64)
    if len(P_pred) != len(P_gt):
        raise SystemExit(f"pose count mismatch: pred {len(P_pred)} vs gt {len(P_gt)}")
    views = json.load(open(os.path.join(a.gt, "views.json")))["views"]
    setups = np.array([v["setup"] for v in views])

    res = {"n_views": int(len(P_gt))}
    for mode in ("sim3", "se3"):
        s, R, t = align(P_pred, P_gt, fix_scale=(mode == "se3"))
        c_al = (s * P_pred[:, :3, 3] @ R.T) + t
        R_al = np.einsum("ij,njk->nik", R, P_pred[:, :3, :3])
        rerr = [rot_err_deg(R_al[i], P_gt[i, :3, :3]) for i in range(len(P_gt))]
        cerr = np.linalg.norm(c_al - P_gt[:, :3, 3], axis=1)
        spread = {str(u): float(np.linalg.norm(c_al[setups == u] - c_al[setups == u].mean(0), axis=1).mean())
                  for u in np.unique(setups)}
        res[mode] = dict(scale=s, rot_err_deg=stats(rerr), centre_err_m=stats(cerr),
                         same_centre_spread_m=spread, per_view_rot_err_deg=[round(x, 3) for x in rerr],
                         per_view_centre_err_m=[round(float(x), 4) for x in cerr])
        if mode == "sim3":
            sim3 = (s, R, t)
        else:
            se3 = (s, R, t)
    gt_baseline = np.linalg.norm(np.diff([P_gt[setups == u][0, :3, 3] for u in np.unique(setups)], axis=0), axis=1)
    res["gt_distance_between_setups_m"] = gt_baseline.round(3).tolist()

    # point cloud, aligned with sim3, cropped to the scan bbox
    scan = np.load(a.scan)["xyz"].astype(np.float64)
    lo, hi = scan.min(0) - a.margin, scan.max(0) + a.margin
    pts = load_ply(os.path.join(a.pred, "points.ply"))
    conf = None
    raw = os.path.join(a.pred, "raw.npz")
    if os.path.exists(raw):
        conf = np.load(raw)["conf"].reshape(-1)
        if len(conf) != len(pts):
            conf = None
    pts_model = pts
    s, R, t = sim3
    pts = s * pts @ R.T + t
    finite = np.isfinite(pts).all(1)
    inside = finite & (pts >= lo).all(1) & (pts <= hi).all(1)
    res["cloud_fraction_inside_room_bbox"] = float(inside.mean())
    rng = np.random.default_rng(0)

    def sub(mask):
        idx = np.flatnonzero(mask)
        if len(idx) > a.max_pred_points:
            idx = rng.choice(idx, a.max_pred_points, replace=False)
        return pts[idx]

    res["cloud_all"] = cloud_metrics(sub(inside), scan)
    if conf is not None:
        thr = np.median(conf[inside])
        res["cloud_conf_top50"] = cloud_metrics(sub(inside & (conf >= thr)), scan)

    # metric version: scale fixed to 1, i.e. what a rigid registration (RAP) would get from this cloud
    _, R1, t1 = se3
    pts_m = pts_model @ R1.T + t1
    inside_m = np.isfinite(pts_m).all(1) & (pts_m >= lo).all(1) & (pts_m <= hi).all(1)
    idx = np.flatnonzero(inside_m)
    if len(idx) > a.max_pred_points:
        idx = rng.choice(idx, a.max_pred_points, replace=False)
    res["cloud_all_se3"] = cloud_metrics(pts_m[idx], scan) if len(idx) else None
    res["cloud_fraction_inside_room_bbox_se3"] = float(inside_m.mean())

    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    # aligned cloud for viewing in CloudCompare / Open3D (subsampled)
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sub(inside)[:500_000]))
    o3d.io.write_point_cloud(os.path.join(a.out, "points_aligned_to_scan.ply"), pc)

    short = {k: res[k] for k in ("n_views", "gt_distance_between_setups_m", "cloud_fraction_inside_room_bbox")}
    for mode in ("sim3", "se3"):
        r = res[mode]
        short[mode] = dict(scale=round(r["scale"], 4), rot_err_median_deg=round(r["rot_err_deg"]["median"], 2),
                           rot_err_max_deg=round(r["rot_err_deg"]["max"], 2),
                           centre_err_rmse_m=round(r["centre_err_m"]["rmse"], 3),
                           same_centre_spread_m={k: round(v, 3) for k, v in r["same_centre_spread_m"].items()})
    for k in ("cloud_all", "cloud_conf_top50", "cloud_all_se3"):
        if k in res:
            short[k] = {m: (round(v, 3) if isinstance(v, float) else v) for m, v in res[k].items()}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
