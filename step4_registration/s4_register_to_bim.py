"""STEP 4 - Place the reconstruction on the BIM (registration).

Input : a reconstruction folder (step 3 or step 8) in the model's own frame, and the BIM points in the scan frame
        (step 2). Output: the reconstruction moved into the scan/BIM frame.

Pipeline (each part can be switched on/off; the baseline and the improved method use different settings):
  level        rotate so that +z is up, from the camera orientations (horizontal views were held level)
  bim_scale    [improved] BIM-guided scale: room height of the reconstruction vs floor-to-ceiling height of the BIM
  method       rap      : RAP (ECCV'26) flow-matching registration, BIM = reference cloud (the paper's method);
                          if RAP crashes, the classical yaw_search is used and the report says so
               yaw_search: classical 4-DoF search (z-up clouds): height histogram + yaw/FFT + ICP
               gt_poses : oracle - similarity fit of predicted cameras to the true cameras (upper bound, eval only)
  refine       rigid    : trimmed rigid ICP onto all BIM points (baseline)
               sim3     : [improved] trimmed similarity ICP onto the large structural elements only (walls, slab,
                          ceiling, columns), scale clamped to config.SCALE_CLAMP; small elements are never used, so a
                          really misplaced beam is not pulled onto the plan
               none
  crop         [improved] drop points more than bim_crop_margin outside the BIM box (view through the windows)

Output (in --out):
  aligned.npz           xyz (N,3) scan frame, rgb, conf, pix, keep (bool, after crop)
  T_scan_from_pred.npy  4x4 similarity, x_scan = T @ x_pred
  reg_report.json       settings, scale used, ICP fit, and - if --gt_views is given - error vs the oracle
  aligned_preview.ply   subsampled aligned cloud for viewing

Usage: python step4_registration/s4_register_to_bim.py --pred <recon dir> --bim <step2 dir> --elements <step1 json>
           --out <dir> --method rap --rap_root /content/g23/RAP [--bim_scale --refine sim3 --crop] [--gt_views <views>]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common.geometry import apply_T, decompose, icp, level_from_cameras, make_T, rot_err_deg, voxel_down  # noqa: E402,E501
from common.io_utils import load_json, load_recon, save_json, save_ply  # noqa: E402


def camera_sim3(P_pred, P_gt, fix_scale=False):
    """Oracle alignment from cameras (same as step9 s9a): rotation from all orientations, then s, t from centres."""
    from common.geometry import project_so3
    R = project_so3(sum(g[:3, :3] @ p[:3, :3].T for p, g in zip(P_pred, P_gt)))
    cp, cg = P_pred[:, :3, 3], P_gt[:, :3, 3]
    mp, mg = cp.mean(0), cg.mean(0)
    rp = (cp - mp) @ R.T
    s = 1.0 if fix_scale else float((rp * (cg - mg)).sum() / max((rp ** 2).sum(), 1e-12))
    return make_T(R, mg - s * R @ mp, s)


def horizontal_views(views_dir, n_poses):
    if not views_dir or not os.path.exists(os.path.join(views_dir, "views.json")):
        return None
    v = load_json(os.path.join(views_dir, "views.json"))["views"]
    if len(v) != n_poses:
        return None
    return [i for i, x in enumerate(v) if abs(x.get("pitch_deg", 0)) < 1e-6]


def room_height(z, lo=0.02, hi=0.98):
    return float(np.quantile(z, hi) - np.quantile(z, lo))


def run_rap(src, dst, work, rap_root, python, ckpt):
    """Run RAP's demo.py on {00_bim.ply (reference), 01_recon.ply}; return 4x4 mapping recon -> bim coords."""
    inp = os.path.join(work, "rap_input")
    outp = os.path.join(work, "rap_output")
    for d in (inp, outp):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    save_ply(os.path.join(inp, "00_bim.ply"), dst)
    save_ply(os.path.join(inp, "01_recon.ply"), src)
    cmd = [python, "demo.py", "-i", inp, "-o", outp, "--flow_model_checkpoint", ckpt, "-a"]
    t = time.time()
    r = subprocess.run(cmd, cwd=rap_root, capture_output=True, text=True)
    open(os.path.join(work, "rap_log.txt"), "w").write(r.stdout[-20000:] + "\n---stderr---\n" + r.stderr[-20000:])
    if r.returncode != 0:
        raise RuntimeError(f"RAP failed (see {work}/rap_log.txt): {r.stderr[-800:]}")

    def find(part):
        for gen in ("generation_selected", "generation00", ""):
            m = sorted(glob.glob(os.path.join(outp, "**", f"*{gen}_{part}_transform.txt"), recursive=True))
            if m:
                return m[0]
        m = sorted(glob.glob(os.path.join(outp, "**", f"*{part}_transform.txt"), recursive=True))
        return m[0] if m else None

    fb, fr = find("00_bim"), find("01_recon")
    if not (fb and fr):
        raise RuntimeError(f"RAP transform files not found under {outp} (see rap_log.txt)")
    T = np.linalg.inv(np.loadtxt(fb)) @ np.loadtxt(fr)
    return T, round(time.time() - t, 1)


def yaw_search(src, dst):
    """Classical 4-DoF global registration for z-up clouds (same search as step 2): height histogram for z,
    yaw + x/y by FFT correlation of a wall-height band. Used if RAP fails (recorded in the report)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step2_align_bim_to_scan"))
    import s2_align_bim_to_scan as s2
    dz = s2.z_offset(dst[:, 2], src[:, 2])
    floor = np.quantile(dst[:, 2], 0.02)
    bd = dst[(dst[:, 2] > floor + 1.0) & (dst[:, 2] < floor + 2.2)]
    zs = src[:, 2] + dz
    bs = src[(zs > floor + 1.0) & (zs < floor + 2.2)]
    if len(bs) < 100 or len(bd) < 100:
        raise RuntimeError("yaw search: too few points in the wall band")
    cb, md = bs[:, :2].mean(0), bd[:, :2].mean(0)
    allxy = np.vstack([bd[:, :2], bs[:, :2] - cb + md])
    lo = allxy.min(0) - 3
    shape = tuple(np.ceil((allxy.max(0) + 3 - lo) / s2.CELL).astype(int) + 1)
    gd = s2.grid(bd[:, :2], lo, shape)
    cands = []
    for yaw in range(0, 360, 2):
        R2 = s2.rotz(yaw)[:2, :2]
        di, dj, sc = s2.best_shift(gd, s2.grid((bs[:, :2] - cb) @ R2.T + md, lo, shape))
        cands.append((sc, yaw, di, dj))
    cands.sort(reverse=True)
    tree, best = cKDTree(dst), None
    for sc, yaw, di, dj in cands[:4]:                    # refine the best peaks, keep the best ICP fit
        R = s2.rotz(yaw)
        t = np.zeros(3)
        t[:2] = -R[:2, :2] @ cb + md + np.array([di, dj]) * s2.CELL
        t[2] = dz
        T, info = icp(src, dst, T0=make_T(R, t), max_dists=(0.5, 0.25), iters=10, dst_tree=tree)
        if best is None or info["inlier_fraction"] > best[1]["inlier_fraction"]:
            best = (T, info)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--bim", required=True, help="step-2 folder (bim_scan_frame.npz)")
    ap.add_argument("--elements", required=True, help="step-1 bim_elements.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["rap", "yaw_search", "gt_poses"], default="rap",
                    help="rap = the paper; yaw_search = classical 4-DoF search; gt_poses = oracle")
    ap.add_argument("--no_fallback", action="store_true", help="fail instead of using yaw_search if RAP fails")
    ap.add_argument("--no_verify", action="store_true",
                    help="use RAP's pose as it is (no check against the BIM, no classical alternative)")
    ap.add_argument("--refine", choices=["rigid", "sim3", "none"], default="rigid")
    ap.add_argument("--bim_scale", action="store_true", help="[improved] BIM-guided scale before registration")
    ap.add_argument("--crop", action="store_true", help="[improved] drop points outside the BIM box")
    ap.add_argument("--no_level", action="store_true")
    ap.add_argument("--views", default=None, help="views folder of this split (views.json: which views are level)")
    ap.add_argument("--gt_views", default=None, help="same folder; enables the error-vs-oracle report (eval only)")
    ap.add_argument("--rap_root", default=os.path.join(config.WORK, "RAP"))
    ap.add_argument("--rap_ckpt", default="./weights/rap_model_12.ckpt")
    ap.add_argument("--python", default=sys.executable, help="python that can run RAP")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)

    rec = load_recon(a.pred)
    b = np.load(os.path.join(a.bim, "bim_scan_frame.npz"))
    bim, lab = b["xyz"].astype(np.float64), b["label"]
    elements = load_json(a.elements)["elements"]
    types = np.array([e["ifc_type"] for e in elements])
    structural = np.isin(types[lab], config.STRUCTURAL_TYPES)
    bim_sub, bim_idx = voxel_down(bim, config.REG_VOXEL)
    src, _ = voxel_down(rec["xyz"], config.REG_VOXEL)
    rep = dict(pred=os.path.abspath(a.pred), method=a.method, refine=a.refine, bim_scale=a.bim_scale, crop=a.crop,
               n_pred_points=int(len(rec["xyz"])), n_reg_points=int(len(src)))

    T = np.eye(4)
    if a.method == "gt_poses":
        P_gt = np.load(os.path.join(a.gt_views or a.views, "poses_c2w.npy")).astype(np.float64)
        T = camera_sim3(rec["poses_c2w"], P_gt)
        rep["note"] = "oracle alignment from true camera poses (upper bound, not a real method)"
    else:
        if not a.no_level:
            R_l = level_from_cameras(rec["poses_c2w"], horizontal_views(a.views, len(rec["poses_c2w"])))
            T = make_T(R_l) @ T
        if a.bim_scale:
            cur = apply_T(T, src)
            bim_floor_ceiling = bim[np.isin(types[lab], ["IfcSlab", "IfcCovering"])]
            ref = bim_floor_ceiling if len(bim_floor_ceiling) > 100 else bim
            s0 = float(np.clip(room_height(ref[:, 2]) / max(room_height(cur[:, 2]), 1e-6), *config.SCALE_CLAMP))
            c = cur.mean(0)
            T = make_T(t=c) @ make_T(s=s0) @ make_T(t=-c) @ T
            rep["bim_prescale"] = s0
        cur = apply_T(T, src)
        # Candidate global placements. RAP runs fine on this data but can return a wrong pose (e.g. 48 deg off on
        # the LivingBIM room), so every candidate is CHECKED against the BIM and the best-fitting one is kept
        # (unless --no_verify: then RAP's answer is used as it is, to report "RAP alone").
        cands = {}
        if a.method == "rap":
            try:
                T_r, secs = run_rap(cur, bim_sub, a.out, a.rap_root, a.python, a.rap_ckpt)
                cands["rap"] = T_r
                rep["rap_seconds"] = secs
            except Exception as e:
                if a.no_fallback:
                    raise
                print(f"WARNING: RAP failed: {str(e)[:300]}")
                rep["rap_error"] = str(e)[:1000]
        if a.method == "yaw_search" or not (a.no_verify and "rap" in cands):
            try:
                cands["yaw_search"] = yaw_search(cur, bim_sub)
            except Exception as e:
                rep["yaw_search_error"] = str(e)[:300]
        if not cands:
            raise RuntimeError("no registration candidate succeeded")
        tree_b, scores = cKDTree(bim_sub), {}
        for name, Tc in cands.items():                   # same short rigid ICP for every candidate, then score
            Tc2, _ = icp(cur, bim_sub, T0=Tc, max_dists=(0.5, 0.25, 0.10), iters=10, dst_tree=tree_b)
            d, _ = tree_b.query(apply_T(Tc2, cur), workers=-1)
            scores[name] = (float((d < 0.10).mean()), Tc2)
        rep["candidates_within_10cm"] = {k: round(v[0], 4) for k, v in scores.items()}
        best = "rap" if (a.no_verify and "rap" in scores) else max(scores, key=lambda k: scores[k][0])
        rep["reg_method_used"] = best + ("" if best == "rap" or "rap" not in cands else " (RAP checked, fit worse)")
        T_g = scores[best][1]
        T = T_g @ T

    if a.refine != "none":
        cur = apply_T(T, src)
        if a.refine == "sim3":
            dst = bim[structural] if structural.sum() > 1000 else bim
            dT, info = icp(cur, voxel_down(dst, config.REG_VOXEL)[0], max_dists=config.ICP_MAX_DIST,
                           with_scale=True, scale_clamp=config.SCALE_CLAMP)
        else:
            dT, info = icp(cur, bim_sub, max_dists=config.ICP_MAX_DIST)
        T = dT @ T
        rep["icp"] = info

    s, R, t = decompose(T)
    rep["total_scale"] = s
    xyz = apply_T(T, rec["xyz"])
    keep = np.ones(len(xyz), bool)
    if a.crop:
        m = config.IMPROVED["bim_crop_margin"]
        keep = (xyz >= bim.min(0) - m).all(1) & (xyz <= bim.max(0) + m).all(1)
        rep["crop_kept_fraction"] = float(keep.mean())
    d, _ = cKDTree(bim_sub).query(xyz[keep][::max(1, keep.sum() // 200000)], workers=-1)
    rep["fit_median_dist_to_bim_m"] = float(np.median(d))
    rep["fit_within_5cm"] = float((d < 0.05).mean())

    if a.gt_views and a.method != "gt_poses":
        P_gt = np.load(os.path.join(a.gt_views, "poses_c2w.npy")).astype(np.float64)
        if len(P_gt) == len(rec["poses_c2w"]):
            T_or = camera_sim3(rec["poses_c2w"], P_gt)
            so, Ro, _ = decompose(T_or)
            c = rec["xyz"].mean(0)
            rep["vs_oracle"] = dict(rot_err_deg=rot_err_deg(R, Ro), scale_ratio=s / so,
                                    centre_shift_m=float(np.linalg.norm(apply_T(T, c[None]) - apply_T(T_or, c[None]))),
                                    oracle_scale=so)

    np.save(os.path.join(a.out, "T_scan_from_pred.npy"), T)
    np.savez_compressed(os.path.join(a.out, "aligned.npz"), xyz=xyz.astype(np.float32), rgb=rec["rgb"].astype(np.float16),
                        conf=rec["conf"].astype(np.float32), pix=rec["pix"], keep=keep)
    sub = np.flatnonzero(keep)[::max(1, keep.sum() // 300000)]
    save_ply(os.path.join(a.out, "aligned_preview.ply"), xyz[sub], rec["rgb"][sub])
    save_json(os.path.join(a.out, "reg_report.json"), rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "pred"}, indent=1, default=float))


if __name__ == "__main__":
    main()
