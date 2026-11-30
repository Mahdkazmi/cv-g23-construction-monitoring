"""Evaluate a reconstruction -> BIM registration (e.g. RAP output) against LivingBIM ground truth.

Ground truth chain
  GT cameras in the BIM frame:  G_i = T_bim_from_scan @ gt_c2w_i   (views from data_prep/pano_to_views.py,
                                                                     T from data_prep/align_bim_to_scan.py)
  Estimated cameras:            E_i = T_est @ pred_c2w_i            (T_est = registration result, recon -> BIM)

Because the reconstruction itself has pose/scale errors, we also compute oracles from the same cameras:
  oracle_rigid : best rigid (se3) fit of the predicted cameras to G -- the best ANY rigid registration can do
  oracle_sim3  : best similarity fit (free scale)                     -- what registration + scale fix could do
The registration error is T_est compared with oracle_rigid:
  RRE = rotation angle between them (deg)
  RTE = distance between where T_est and oracle_rigid put the reconstruction's camera centroid (m)
  success = RRE < 5 deg and RTE < 0.5 m (room-scale, loose on purpose; numbers are reported anyway)

Metrics (<out>/reg_metrics.json)
  camera errors in the BIM frame (rotation deg, centre m) for T_est, oracle_rigid, oracle_sim3
  RRE / RTE / success
  cloud -> BIM: registered recon points (cropped to the BIM bbox + margin) to the nearest BIM surface sample:
    median distance, % within 5 / 10 cm; against all BIM points and against the scan-visible BIM points

Usage: python eval/reg_eval.py --T outputs/rap_std/T_bim_from_recon.npy --pred outputs/amb3r_std/pred \
          --gt data/derived/views_std --T_bim_from_scan data_prep/gt/T_bim_from_scan_L3_C102.txt \
          --bim data/derived/bim_points.npz --bim_visible data/derived/bim_visible_from_scanners.npy --out outputs/rap_std/eval
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recon_eval import align, rot_err_deg, stats  # noqa: E402


def load_T(path):
    return np.loadtxt(path) if path.endswith(".txt") else np.load(path)


def sim3_parts(T):
    """Split a 4x4 [sR | t] into (s, R, t)."""
    M = T[:3, :3]
    s = float(np.cbrt(np.linalg.det(M)))
    return s, M / s, T[:3, 3]


def camera_errors(s, R, t, P_pred, G):
    rot = [rot_err_deg(R @ p[:3, :3], g[:3, :3]) for p, g in zip(P_pred, G)]
    c = (s * P_pred[:, :3, 3] @ R.T + t)
    cen = np.linalg.norm(c - G[:, :3, 3], axis=1)
    return dict(rot_err_deg=stats(rot), centre_err_m=stats(cen),
                per_view_rot_err_deg=[round(x, 3) for x in rot], per_view_centre_err_m=[round(float(x), 4) for x in cen])


def cloud_to_bim(X, trees, bbox, margin):
    lo, hi = bbox[0] - margin, bbox[1] + margin
    inside = np.all((X >= lo) & (X <= hi), axis=1)
    m = dict(fraction_inside_bim_bbox=float(inside.mean()))
    for name, tree in trees.items():
        d, _ = tree.query(X[inside], workers=-1) if inside.any() else (np.array([np.inf]), None)
        m[name] = dict(median_m=float(np.median(d)), within_5cm=float((d < 0.05).mean()),
                       within_10cm=float((d < 0.10).mean()))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", required=True, help="estimated recon->BIM transform (.npy or .txt, 4x4, may include scale)")
    ap.add_argument("--pred", required=True, help="reconstruction folder (poses_c2w.npy, points.ply)")
    ap.add_argument("--gt", required=True, help="views folder with GT poses_c2w.npy (scan frame)")
    ap.add_argument("--T_bim_from_scan", required=True)
    ap.add_argument("--bim", required=True, help="bim_points.npz")
    ap.add_argument("--bim_visible", default=None, help="bim_visible_from_scanners.npy (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--max_points", type=int, default=300_000)
    ap.add_argument("--rre_thr", type=float, default=5.0)
    ap.add_argument("--rte_thr", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    T_est = load_T(a.T)
    P_pred = np.load(os.path.join(a.pred, "poses_c2w.npy"))
    G = load_T(a.T_bim_from_scan) @ np.load(os.path.join(a.gt, "poses_c2w.npy"))
    assert len(P_pred) == len(G), f"{len(P_pred)} predicted vs {len(G)} GT cameras"

    s_e, R_e, t_e = sim3_parts(T_est)
    s_r, R_r, t_r = align(P_pred, G, fix_scale=True)
    s_s, R_s, t_s = align(P_pred, G, fix_scale=False)
    m_c = P_pred[:, :3, 3].mean(0)
    rre = rot_err_deg(R_e, R_r)
    rte = float(np.linalg.norm((s_e * R_e @ m_c + t_e) - (s_r * R_r @ m_c + t_r)))

    res = dict(n_views=int(len(G)), scale_in_T_est=s_e, oracle_sim3_scale=s_s,
               RRE_deg=rre, RTE_m=rte, success=bool(rre < a.rre_thr and rte < a.rte_thr),
               thresholds=dict(rre_deg=a.rre_thr, rte_m=a.rte_thr),
               cameras=dict(registered=camera_errors(s_e, R_e, t_e, P_pred, G),
                            oracle_rigid=camera_errors(s_r, R_r, t_r, P_pred, G),
                            oracle_sim3=camera_errors(s_s, R_s, t_s, P_pred, G)))

    # cloud -> BIM
    bim = np.load(a.bim)
    B = bim["xyz"]
    trees = {"bim_all": cKDTree(B)}
    if a.bim_visible:
        trees["bim_visible"] = cKDTree(B[np.load(a.bim_visible).astype(bool)])
    bbox = (B.min(0), B.max(0))
    import open3d as o3d
    X = np.asarray(o3d.io.read_point_cloud(os.path.join(a.pred, "points.ply")).points)
    if len(X) > a.max_points:
        X = X[np.random.default_rng(0).choice(len(X), a.max_points, replace=False)]
    res["cloud_to_bim"] = {}
    for name, (s, R, t) in dict(registered=(s_e, R_e, t_e), oracle_rigid=(s_r, R_r, t_r),
                                oracle_sim3=(s_s, R_s, t_s)).items():
        res["cloud_to_bim"][name] = cloud_to_bim(s * X @ R.T + t, trees, bbox, a.margin)

    json.dump(res, open(os.path.join(a.out, "reg_metrics.json"), "w"), indent=1)
    # ground-truth transforms for later steps (element status / simulated progress)
    for name, (s, R, t) in dict(T_oracle_rigid=(s_r, R_r, t_r), T_oracle_sim3=(s_s, R_s, t_s)).items():
        M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t
        np.save(os.path.join(a.out, name + ".npy"), M)
    np.save(os.path.join(a.out, "gt_cameras_bim.npy"), G)
    c = res["cameras"]
    print(f"RRE {rre:.2f} deg | RTE {rte:.3f} m | success {res['success']} | scale in T {s_e:.3f} "
          f"(oracle sim3 {s_s:.3f})")
    for k in ("registered", "oracle_rigid", "oracle_sim3"):
        cb = res["cloud_to_bim"][k]
        vis = cb.get("bim_visible", cb["bim_all"])
        print(f"  {k:13s} cam rot med {c[k]['rot_err_deg']['median']:6.2f} deg | centre RMSE "
              f"{c[k]['centre_err_m']['rmse']:6.3f} m | cloud->BIM(visible) median {vis['median_m']:.3f} m, "
              f"<10cm {vis['within_10cm']:.2f}")
    print("->", os.path.join(a.out, "reg_metrics.json"))


if __name__ == "__main__":
    main()
