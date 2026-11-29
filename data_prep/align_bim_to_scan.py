"""Find the ground-truth rigid transform between the LivingBIM laser scan and the BIM (IFC) point cloud.

Both are levelled (z up) and in metres, so the unknowns are mostly a heading (yaw) and a translation.
  1. floors: lowest dense horizontal layer in each cloud -> z offset
  2. global search: for yaw in 0..360 (step --yaw_step): rotate scan about z, match bbox centres in xy,
     point-to-plane ICP (coarse, 0.3 m), score = fraction of scan points within 5 cm of the BIM
  3. refine the best with full 6-DoF ICP (0.10 m -> 0.03 m)
  4. wall-only refinement: floor/ceiling/furniture bias the heading (~2 deg here), so yaw + xy are re-fitted
     on vertical surfaces only (2D point-to-plane, yaw sweep +-5 deg, 0.05 deg final step)
The scan contains furniture and window views that are not in the BIM, so scores are robust inlier
fractions, never mean distances.

Outputs: <out_dir>/T_bim_from_scan.npy (4x4, x_bim = T @ x_scan), align_report.json, figures (top view,
vertical section) with the scan in colour on top of the BIM in grey.

Usage: python data_prep/align_bim_to_scan.py data/derived/scan_sub100.npz data/derived/bim_points.npz data/derived
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d


def to_pcd(xyz, voxel):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    p = p.voxel_down_sample(voxel)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
    return p


def floor_z(xyz, bin_m=0.02):
    """Height of the lowest strongly populated horizontal layer (floor surface)."""
    z = xyz[:, 2]
    h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + bin_m, bin_m))
    strong = np.flatnonzero(h > 0.25 * h.max())
    return float(e[strong[0]] + bin_m / 2)


def rot_z(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def inlier_fraction(src, tgt, T, thr=0.05):
    return o3d.pipelines.registration.evaluate_registration(src, tgt, thr, T).fitness


def vertical_points(xyz, voxel):
    """Down-sampled points whose normal is horizontal (walls, columns, doors)."""
    p = to_pcd(xyz, voxel)
    P, N = np.asarray(p.points), np.asarray(p.normals)
    m = np.abs(N[:, 2]) < 0.15
    return P[m], N[m]


def raycast_visible(bim, viewpoints, off, tol=0.02):
    """BIM point is visible from a viewpoint if the ray towards it hits nothing closer (exact, mesh-based)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((bim["mesh_verts"] - off).astype(np.float32)),
                        o3d.core.Tensor(bim["mesh_faces"].astype(np.uint32)))
    pts = (bim["xyz"] - off).astype(np.float32)
    vis = np.zeros(len(pts), bool)
    for vp in viewpoints:
        o = (np.asarray(vp) - off).astype(np.float32)
        d = pts - o
        dist = np.linalg.norm(d, axis=1)
        rays = np.concatenate([np.broadcast_to(o, d.shape), d / dist[:, None]], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis |= hit > dist - tol
    return vis


def wall_fit(SP, BP, BN, yaw_deg, centre, iters=15):
    """Rotate scan wall points by yaw about centre, solve xy translation (2D point-to-plane).
    Returns (fraction of wall points within 3 cm, yaw_deg, translation)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(BP[:, :2])
    a = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = (SP[:, :2] - centre) @ R.T + centre
    t = np.zeros(2)
    for it in range(iters):
        d, i = tree.query(p + t)
        m = d < (0.3 if it < 5 else 0.08)
        n = BN[i[m], :2]
        r = ((BP[i[m], :2] - (p[m] + t)) * n).sum(1)
        t = t + np.linalg.lstsq(n, r, rcond=None)[0]
    d, _ = tree.query(p + t)
    return float((d < 0.03).mean()), float(yaw_deg), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_npz")
    ap.add_argument("bim_npz")
    ap.add_argument("out_dir")
    ap.add_argument("--yaw_step", type=float, default=2.0)
    ap.add_argument("--pano_poses", default="data/derived/pano_poses.json",
                    help="scanner/panorama positions in the scan frame (fit_pano_orientation.py output)")
    a = ap.parse_args()
    reg = o3d.pipelines.registration
    scan_xyz = np.load(a.scan_npz)["xyz"].astype(np.float64)
    bim_xyz = np.load(a.bim_npz)["xyz"].astype(np.float64)

    # work in a BIM-centred frame to avoid large coordinates (IFC z ~ 180 m)
    off = bim_xyz.mean(0)
    bim_c = bim_xyz - off
    # scan floor: lowest dense layer (the scanner never sees the slab underside).
    # BIM floor: TOP of the IfcSlab, the lowest layer would be the slab's underside.
    zs = floor_z(scan_xyz)
    meta = json.load(open(os.path.splitext(a.bim_npz)[0] + ".json"))
    slab_tops = [el["bbox_max"][2] for el in meta["elements"] if el["ifc_class"] == "IfcSlab"]
    zb = (max(slab_tops) if slab_tops else floor_z(bim_xyz)) - off[2]
    src = to_pcd(scan_xyz, 0.05)
    tgt = to_pcd(bim_c, 0.05)
    cs = (np.asarray(src.get_min_bound()) + np.asarray(src.get_max_bound())) / 2
    ct = (np.asarray(tgt.get_min_bound()) + np.asarray(tgt.get_max_bound())) / 2

    trials = []
    for yaw in np.arange(0, 360, a.yaw_step):
        T0 = np.eye(4); T0[:3, 3] = -np.array([cs[0], cs[1], zs])        # scan centre/floor -> origin
        T1 = np.eye(4); T1[:3, 3] = np.array([ct[0], ct[1], zb])         # origin -> BIM centre/floor
        T = T1 @ rot_z(yaw) @ T0
        r = reg.registration_icp(src, tgt, 0.3, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=30))
        trials.append((inlier_fraction(src, tgt, r.transformation), float(yaw), r.transformation))
    trials.sort(key=lambda t: -t[0])
    best_fit, best_yaw, T = trials[0]
    # distinct runner-up (> 20 deg away) shows whether the heading is ambiguous
    runner = next((t for t in trials[1:] if min(abs(t[1] - best_yaw), 360 - abs(t[1] - best_yaw)) > 20), None)

    for thr in (0.10, 0.05, 0.03):
        T = reg.registration_icp(src, tgt, thr, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=60)).transformation
    T_full = np.eye(4); T_full[:3, 3] = off
    T_full = T_full @ T                                                 # back to IFC coordinates

    # 4. wall-only heading refinement. Floor, ceiling and furniture dominate the ICP above but say nothing
    #    about heading, which left a ~2 deg bias. Re-fit yaw + xy using vertical surfaces only.
    elem = np.load(a.bim_npz)["elem"]
    cls = np.array([e["ifc_class"] for e in meta["elements"]])[elem]
    zf = zb + off[2]
    band_b = np.isin(cls, ["IfcWallStandardCase", "IfcWall", "IfcColumn", "IfcDoor", "IfcPlate", "IfcMember"]) \
        & (bim_xyz[:, 2] > zf + 0.3) & (bim_xyz[:, 2] < zf + 2.8)

    def refine_walls(T_cur, bim_mask):
        s_in = scan_xyz @ T_cur[:3, :3].T + T_cur[:3, 3]
        band_s = (s_in[:, 2] > zf + 0.3) & (s_in[:, 2] < zf + 2.8)
        SP, _ = vertical_points(s_in[band_s], 0.04)
        BP, BN = vertical_points(bim_xyz[bim_mask], 0.04)
        centre = SP[:, :2].mean(0)
        sweep = [wall_fit(SP, BP, BN, d, centre) for d in np.arange(-5, 5.001, 0.5)]
        d0 = max(sweep, key=lambda r: r[0])[1]
        sweep += [wall_fit(SP, BP, BN, d, centre) for d in np.arange(d0 - 0.5, d0 + 0.501, 0.05)]
        before = wall_fit(SP, BP, BN, 0.0, centre)[0]
        best, d_best, t_best = max(sweep, key=lambda r: r[0])
        c, s = np.cos(np.deg2rad(d_best)), np.sin(np.deg2rad(d_best))
        T_ref = np.eye(4)
        T_ref[:2, :2] = [[c, -s], [s, c]]
        T_ref[:2, 3] = centre - T_ref[:2, :2] @ centre + t_best
        return T_ref @ T_cur, d_best, t_best, before, best

    T_full, d_best, _, wall_before, wall_best = refine_walls(T_full, band_b)

    # 5. visibility: a wall has two faces, both sampled, and the fit can lock onto the far face (seen on the
    #    12 cm east wall). Keep only BIM points visible from the scanner positions (hidden point removal),
    #    then refit walls on visible faces only. The mask is saved: cameras can only judge visible surfaces.
    visible = np.zeros(len(bim_xyz), bool)
    view_pts = []
    if a.pano_poses and os.path.exists(a.pano_poses):
        for v in json.load(open(a.pano_poses)).values():
            p = T_full[:3, :3] @ np.array(v["position"]) + T_full[:3, 3]
            view_pts.append(p.tolist())
        visible = raycast_visible(np.load(a.bim_npz), view_pts, off)
    if visible.any():
        T_full, d2, t2, wall_before2, wall_best2 = refine_walls(T_full, band_b & visible)
    else:
        d2, t2, wall_before2, wall_best2 = 0.0, np.zeros(2), wall_best, wall_best

    # report: distances scan -> BIM after alignment
    scan_in_bim = scan_xyz @ T_full[:3, :3].T + T_full[:3, 3]
    tree = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(bim_xyz))
    dist = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan_in_bim)).compute_point_cloud_distance(tree))
    yaw_final = float(np.degrees(np.arctan2(T_full[1, 0], T_full[0, 0])))
    tilt = float(np.degrees(np.arccos(np.clip(T_full[2, 2], -1, 1))))
    rep = dict(best_coarse_yaw_deg=best_yaw, best_coarse_inlier_5cm=round(best_fit, 4),
               runner_up_yaw_deg=runner[1] if runner else None,
               runner_up_inlier_5cm=round(runner[0], 4) if runner else None,
               wall_refine_yaw_deg=round(d_best, 3), wall_inliers_3cm_before=round(wall_before, 4),
               wall_inliers_3cm_after=round(wall_best, 4),
               visible_faces_refit=dict(yaw_deg=round(d2, 3), xy_shift_m=np.round(t2, 4).tolist(),
                                        wall_inliers_3cm_before=round(wall_before2, 4),
                                        wall_inliers_3cm_after=round(wall_best2, 4)),
               bim_visible_fraction=round(float(visible.mean()), 4),
               scanner_positions_bim=view_pts,
               final_yaw_deg=round(yaw_final, 3), final_tilt_deg=round(tilt, 4),
               translation_m=T_full[:3, 3].round(4).tolist(),
               scan_floor_z=zs, bim_floor_z=float(zb + off[2]),
               scan_to_bim_dist_median_m=round(float(np.median(dist)), 4),
               scan_within_2cm=round(float((dist < 0.02).mean()), 4),
               scan_within_5cm=round(float((dist < 0.05).mean()), 4),
               scan_within_10cm=round(float((dist < 0.10).mean()), 4),
               note="Scan includes furniture and window views absent from the BIM, so not all points are inliers.")
    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, "T_bim_from_scan.npy"), T_full)
    np.save(os.path.join(a.out_dir, "bim_visible_from_scanners.npy"), visible)
    json.dump(rep, open(os.path.join(a.out_dir, "align_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    b = bim_xyz[rng.choice(len(bim_xyz), min(150_000, len(bim_xyz)), replace=False)]
    s = scan_in_bim[rng.choice(len(scan_in_bim), min(100_000, len(scan_in_bim)), replace=False)]
    zf = rep["bim_floor_z"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    sel_b = (b[:, 2] > zf + 0.5) & (b[:, 2] < zf + 2.0)
    sel_s = (s[:, 2] > zf + 0.5) & (s[:, 2] < zf + 2.0)
    ax[0].scatter(b[sel_b, 0], b[sel_b, 1], s=0.3, c="0.6", label="BIM")
    ax[0].scatter(s[sel_s, 0], s[sel_s, 1], s=0.3, c="tab:red", label="scan (aligned)")
    ax[0].set_title("Top view, slice 0.5-2.0 m above floor"); ax[0].set_aspect("equal"); ax[0].legend(markerscale=20)
    ymid = np.median(b[:, 1])
    sb, ss = np.abs(b[:, 1] - ymid) < 0.1, np.abs(s[:, 1] - ymid) < 0.1
    ax[1].scatter(b[sb, 0], b[sb, 2], s=0.5, c="0.6", label="BIM")
    ax[1].scatter(s[ss, 0], s[ss, 2], s=0.5, c="tab:red", label="scan (aligned)")
    ax[1].set_title(f"Vertical section at y = {ymid:.2f} m (+-10 cm)"); ax[1].set_aspect("equal"); ax[1].legend(markerscale=20)
    for x in ax:
        x.set_xlabel("x (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "align_bim_scan.png"), dpi=130)
    print("figure:", os.path.join(a.out_dir, "align_bim_scan.png"))


if __name__ == "__main__":
    main()
