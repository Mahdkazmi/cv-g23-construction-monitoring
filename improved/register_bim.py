"""Improved registration: scale-aware reconstruction -> BIM alignment for indoor rooms (replaces RAP).

Why: notebook 03 showed RAP fails on AMB3R cloud -> BIM (0/6 runs, 85-135 deg off, also with the GT scale), and AMB3R's
metric scale is 13 % off, while a correct similarity (sim3) alignment gives perfect element status (F1 1.00). So we
estimate the full sim3 (scale + rotation + translation) with simple, explainable geometry:

  1. Up direction   prior = mean camera "up" (-y axis, OpenCV); refined with the normals of horizontal surfaces
                    (floor + ceiling) near that prior.
  2. Scale          floor and ceiling heights in the cloud (strongest horizontal-surface peak below / above the cameras)
                    vs the BIM room height (top of IfcSlab -> lowest IfcCovering). s = h_bim / h_recon.
  3. Yaw + x/y      2D floor-plan matching: wall points in a height band (above furniture, below the ceiling) are
                    rasterised; for every yaw (1 deg steps) an FFT cross-correlation against the blurred BIM wall image
                    gives the best x/y shift. z comes from matching the floors.
  4. Refinement     the top-K (yaw, x, y) hypotheses are each refined with trimmed sim3 ICP (shrinking inlier distance,
                    so window views of the outside and furniture are ignored); the hypothesis with the most points within
                    5 cm of the BIM wins (this also resolves the near-symmetry of a box-shaped room).
                    ICP only uses BIM surfaces seen from inside the room (ray casting from virtual viewpoints): with
                    both faces of every wall, ICP locked onto the BACK face of walls (a ~12 cm offset).
                    Each hypothesis starts ICP from a +-40 cm grid (cheap ICP, best start kept), because the 2D shift
                    can be off when part of the room is missing from the cloud.
  5. Multi-start    +-15 cm starts around the winner, short ICP each, keep the highest inlier score (escapes the
                    remaining one-wall-thickness local minima).

Output (same interface as baseline/rap_register.py): <out>/T_bim_from_recon.npy (4x4, x_bim = T @ x_recon, includes
scale), recon_in_bim.ply, meta.json.

Ablations (flags):  --no_height_scale (start at scale 1, let ICP find it) | --icp_rigid (scale from heights only)
                    | --no_icp (stop after step 3) | --top_k 1 (no hypothesis check) | --no_room_faces
                    | --local_shift 0 / --coarse_shift 0 (no multi-start)

Usage: python improved/register_bim.py --recon outputs/amb3r_std --bim data/derived/bim_points.npz --out outputs/reg_std
Assumptions / limits: indoor scene with visible floor and ceiling; cameras roughly upright (true for handheld /
panorama views). For an outdoor UAV flight there is no ceiling, so step 2 falls back to scale 1 (+ ICP scale).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline"))
from rap_register import read_ply_xyz_rgb, write_ply  # noqa: E402


# ---------------------------------------------------------------- small helpers
def rot_to_z(u):
    """Rotation R with R @ u = +z."""
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(u, z), float(u @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def sim3(s, R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    return T


def apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def umeyama(A, B, with_scale=True):
    """s, R, t minimising |s R A + t - B|^2."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a ** 2).sum(1).mean()) if with_scale else 1.0
    return s, R, mb - s * R @ ma


def normals(X, radius, knn=20):
    import open3d as o3d
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=knn))
    return np.asarray(p.normals)


def voxel(X, size):
    k = np.floor(X / size).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return X[np.sort(idx)]


# ---------------------------------------------------------------- step 1 + 2: up direction and scale
def estimate_up(X, N, cams):
    up = -cams[:, :3, 1].mean(0)                      # OpenCV: camera y points down
    up /= np.linalg.norm(up)
    for ang in (30, 15, 10):
        c = N @ up
        m = np.abs(c) > np.cos(np.deg2rad(ang))
        if m.sum() < 50:
            break
        v = (N[m] * np.sign(c[m])[:, None]).mean(0)
        up = v / np.linalg.norm(v)
    return up


def floor_ceiling(z, zc, bin_size):
    """Strongest horizontal-surface peak below (floor) and above (ceiling) the camera height zc."""
    def peak(sel):
        if sel.sum() < 50:
            return None
        h, e = np.histogram(z[sel], bins=max(5, int(np.ptp(z[sel]) / bin_size)))
        i = int(np.argmax(h))
        c = 0.5 * (e[i] + e[i + 1])
        near = sel & (np.abs(z - c) < 1.5 * bin_size)
        return float(np.median(z[near])), int(h[i])
    return peak(z < zc), peak(z > zc)


def room_facing(bim, ej, floor, ceil, grid=3, inset=0.5, height=1.5, tol=0.03):
    """BIM samples that can be seen from inside the room (ray casting from a grid of virtual viewpoints at eye height
    over the ceiling footprint). Removes the outer faces of walls/slabs: otherwise ICP can lock the cloud's wall
    surface onto the BACK face of a wall, a wall-thickness (~12 cm) offset. Uses only the BIM, no ground truth."""
    import open3d as o3d
    X = bim["xyz"]
    cls = np.array([el["ifc_class"] for el in ej["elements"]])[bim["elem"]]
    fp = X[cls == "IfcCovering"] if (cls == "IfcCovering").any() else X
    lo, hi = fp[:, :2].min(0) + inset, fp[:, :2].max(0) - inset
    off = X.mean(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((bim["mesh_verts"] - off).astype(np.float32)),
                        o3d.core.Tensor(bim["mesh_faces"].astype(np.uint32)))
    vis = np.zeros(len(X), bool)
    for gx in np.linspace(lo[0], hi[0], grid):
        for gy in np.linspace(lo[1], hi[1], grid):
            C = np.array([gx, gy, floor + height]) - off
            d = X - off - C
            dist = np.linalg.norm(d, axis=1)
            rays = np.concatenate([np.broadcast_to(C, d.shape), d / dist[:, None]], 1).astype(np.float32)
            hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            vis |= hit > dist - tol
    return vis


def bim_heights(bim, ej):
    cls = np.array([el["ifc_class"] for el in ej["elements"]])[bim["elem"]]
    z = bim["xyz"][:, 2]
    floor = float(z[cls == "IfcSlab"].max()) if (cls == "IfcSlab").any() else float(z.min())
    ceil = float(z[cls == "IfcCovering"].min()) if (cls == "IfcCovering").any() else float(z.max())
    return floor, ceil


# ---------------------------------------------------------------- step 3: 2D floor-plan matching
def raster(xy, lo, shape, cell):
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = np.all((ij >= 0) & (ij < shape), axis=1)
    img = np.zeros(shape)
    np.add.at(img, (ij[ok, 0], ij[ok, 1]), 1.0)
    return img


def yaw_search(rec_xy, bim_xy, cell=0.05, sigma=0.10, step=1.0, top_k=6, min_sep=10.0):
    """Return top_k (score, yaw_deg, shift_xy) hypotheses mapping rec_xy (centred) onto bim_xy."""
    lo = bim_xy.min(0) - 3.0
    hi = bim_xy.max(0) + 3.0
    shape = tuple(np.ceil((hi - lo) / cell).astype(int))
    B = (raster(bim_xy, lo, shape, cell) > 0).astype(float)
    B = ndimage.gaussian_filter(B, sigma / cell)
    B /= B.max() + 1e-12
    FB = np.fft.rfft2(B)
    rec_xy = rec_xy - rec_xy.mean(0)
    centre = (lo + hi) / 2
    res = []
    for yaw in np.arange(0, 360, step):
        R = rot_z(yaw)[:2, :2]
        r = raster(rec_xy @ R.T + centre, lo, shape, cell)
        r = (r > 0).astype(float)
        if r.sum() == 0:
            continue
        # correlation c[d] = sum_x B[x + d] r[x]  (circular; 3 m padding avoids wrap-around for room-size shifts)
        c = np.fft.irfft2(FB * np.conj(np.fft.rfft2(r)), s=shape) / r.sum()
        k = np.unravel_index(int(np.argmax(c)), shape)
        d = np.array([k[0] if k[0] < shape[0] // 2 else k[0] - shape[0],
                      k[1] if k[1] < shape[1] // 2 else k[1] - shape[1]]) * cell
        res.append((float(c[k]), float(yaw), centre + d))
    res.sort(key=lambda x: -x[0])
    picked = []
    for sc, yaw, t in res:                            # keep the best, distinct yaws
        if all(min(abs(yaw - p[1]), 360 - abs(yaw - p[1])) >= min_sep for p in picked):
            picked.append((sc, yaw, t))
        if len(picked) == top_k:
            break
    return picked


# ---------------------------------------------------------------- step 4: trimmed sim3 ICP
def icp(X, tree, B, T, with_scale=True, schedule=(0.5, 0.3, 0.2, 0.12, 0.08, 0.05), iters=5):
    for thr in schedule:
        for _ in range(iters):
            Y = apply(T, X)
            d, nn = tree.query(Y, distance_upper_bound=thr, workers=-1)
            m = np.isfinite(d)
            if m.sum() < 100:
                return T, 0.0
            s, R, t = umeyama(Y[m], B[nn[m]], with_scale)
            T = sim3(s, R, t) @ T
    d, _ = tree.query(apply(T, X), workers=-1)
    return T, float((d < 0.05).mean())


# ---------------------------------------------------------------- main API
def register(P, cams, bim, ej, height_scale=True, icp_scale=True, do_icp=True, room_faces=True, top_k=6,
             local_shift=0.15, coarse_shift=0.4, band=(1.0, 0.25),
             max_points=150_000, seed=0, log=print):
    rng = np.random.default_rng(seed)
    info = {}
    if len(P) > max_points:
        P = P[rng.choice(len(P), max_points, replace=False)]
    # robust extent: window views of the outside can put a few points far away
    diag = float(np.linalg.norm(np.percentile(P, 98, axis=0) - np.percentile(P, 2, axis=0)))

    # 1. up
    Pv = voxel(P, diag / 600)
    N = normals(Pv, radius=diag / 100)
    up = estimate_up(Pv, N, cams)
    R_up = rot_to_z(up)
    Z = Pv @ R_up.T
    Nz = N @ R_up.T
    zc = float(np.median(cams[:, :3, 3] @ R_up.T[:, 2]))
    horiz = np.abs(Nz[:, 2]) > np.cos(np.deg2rad(15))
    fl, ce = floor_ceiling(np.where(horiz, Z[:, 2], np.nan), zc, diag / 500) if horiz.any() else (None, None)
    f_bim, c_bim = bim_heights(bim, ej)
    info.update(up=up.tolist(), bim_floor=f_bim, bim_ceiling=c_bim, recon_floor=fl, recon_ceiling=ce)

    # 2. scale
    s0 = 1.0
    if height_scale and fl and ce and ce[0] - fl[0] > 1e-6:
        s0 = (c_bim - f_bim) / (ce[0] - fl[0])
    info["scale_height"] = s0 if height_scale and fl and ce else None
    floor_z = fl[0] if fl else float(np.percentile(Z[:, 2], 2))
    log(f"up {np.round(up, 3)} | recon floor {fl} ceiling {ce} | BIM floor {f_bim:.3f} ceiling {c_bim:.3f} | s0 {s0:.4f}")

    # 3. yaw + x/y on the wall band (metric, floor at BIM floor height)
    Zm = (Z - [0, 0, floor_z]) * s0 + [0, 0, f_bim]
    lo_z, hi_z = f_bim + band[0], c_bim - band[1]
    wall_r = Zm[(Zm[:, 2] > lo_z) & (Zm[:, 2] < hi_z) & ~horiz]
    B = bim["xyz"]
    if room_faces:
        B = B[room_facing(bim, ej, f_bim, c_bim)]
        info["bim_room_facing_fraction"] = round(len(B) / len(bim["xyz"]), 4)
    wall_b = B[(B[:, 2] > lo_z) & (B[:, 2] < hi_z)]
    hyps = yaw_search(wall_r[:, :2], wall_b[:, :2], top_k=top_k)
    c_r = wall_r[:, :2].mean(0)
    # T_init(yaw) = translate(shift) . Rz(yaw) . translate(-c_r) . [floor-shift . scale . R_up]
    T_pre = np.eye(4)
    T_pre[:3, :3] = s0 * R_up
    T_pre[:3, 3] = [0, 0, f_bim - s0 * floor_z]
    cands = []
    Bv = voxel(B, 0.02)
    tree = cKDTree(Bv)
    Ps = P[rng.choice(len(P), min(len(P), 40_000), replace=False)]
    Pc = Ps[:15_000]
    for sc2d, yaw, shift in hyps:
        T = np.eye(4)
        T[:3, :3] = rot_z(yaw)
        T[:3, 3] = np.r_[shift - rot_z(yaw)[:2, :2] @ c_r, 0]
        T = T @ T_pre
        if do_icp:
            # coarse multi-start per hypothesis: the 2D shift can be off by tens of cm when part of the room is
            # missing from the cloud; cheap ICP from a +-coarse_shift grid, keep the best start
            starts = [(0.0, 0.0)] + ([(dx, dy) for dx in (-coarse_shift, 0, coarse_shift)
                                      for dy in (-coarse_shift, 0, coarse_shift) if dx or dy] if coarse_shift > 0 else [])
            best_c = (-1.0, T)
            for dx, dy in starts:
                T0 = T.copy()
                T0[:2, 3] += [dx, dy]
                Tc, ic = icp(Pc, tree, Bv, T0, with_scale=icp_scale, schedule=(0.3, 0.15, 0.08, 0.05), iters=4)
                if ic > best_c[0]:
                    best_c = (ic, Tc)
            T, inl = icp(Ps, tree, Bv, best_c[1], with_scale=icp_scale, schedule=(0.12, 0.08, 0.05))
        else:
            d, _ = tree.query(apply(T, Ps), workers=-1)
            inl = float((d < 0.05).mean())
        cands.append(dict(score_2d=round(sc2d, 4), yaw_deg=yaw, inlier_5cm=round(inl, 4),
                          scale=float(np.cbrt(np.linalg.det(T[:3, :3]))), T=T))
        log(f"  hypothesis yaw {yaw:5.1f} | 2D score {sc2d:.3f} | inliers@5cm {inl:.3f} | scale {cands[-1]['scale']:.4f}")
    best = max(cands, key=lambda c: c["inlier_5cm"])
    # 5. multi-start around the winner: ICP can stop one wall-thickness / beam-spacing away from the optimum, while
    #    the inlier score at the true pose is clearly higher -> try +-shift starts and keep the best score
    if do_icp and local_shift > 0:
        for dx in (-local_shift, 0, local_shift):
            for dy in (-local_shift, 0, local_shift):
                if dx == dy == 0:
                    continue
                T0 = best["T"].copy()
                T0[:2, 3] += [dx, dy]
                T, inl = icp(Ps, tree, Bv, T0, with_scale=icp_scale, schedule=(0.1, 0.05))
                if inl > best["inlier_5cm"] + 1e-3:
                    best = dict(best, T=T, inlier_5cm=round(inl, 4), scale=float(np.cbrt(np.linalg.det(T[:3, :3]))),
                                local_start=[dx, dy])
        log(f"  after local multi-start: inliers@5cm {best['inlier_5cm']:.3f} (start {best.get('local_start', [0, 0])})")
    info["hypotheses"] = [{k: v for k, v in c.items() if k != "T"} for c in cands]
    info.update(final_scale=best["scale"], final_inlier_5cm=best["inlier_5cm"], chosen_yaw_deg=best["yaw_deg"])
    return best["T"], info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, help="folder with points.ply + poses_c2w.npy (reconstruction output)")
    ap.add_argument("--bim", required=True, help="bim_points.npz (bim_points.json next to it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_height_scale", action="store_true")
    ap.add_argument("--icp_rigid", action="store_true")
    ap.add_argument("--no_icp", action="store_true")
    ap.add_argument("--no_room_faces", action="store_true", help="match against ALL BIM faces (incl. backs of walls)")
    ap.add_argument("--local_shift", type=float, default=0.15, help="multi-start shift (m); 0 = off")
    ap.add_argument("--coarse_shift", type=float, default=0.4, help="per-hypothesis start grid (m); 0 = off")
    ap.add_argument("--top_k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P, rgb = read_ply_xyz_rgb(os.path.join(a.recon, "points.ply"))
    cams = np.load(os.path.join(a.recon, "poses_c2w.npy"))
    bim = dict(np.load(a.bim))
    ej = json.load(open(a.bim[:-4] + ".json"))
    t0 = time.time()
    T, info = register(P, cams, bim, ej, height_scale=not a.no_height_scale, icp_scale=not a.icp_rigid,
                       do_icp=not a.no_icp, room_faces=not a.no_room_faces, top_k=a.top_k,
                       local_shift=a.local_shift, coarse_shift=a.coarse_shift, seed=a.seed)
    secs = time.time() - t0
    np.save(os.path.join(a.out, "T_bim_from_recon.npy"), T)
    sub = np.random.default_rng(0).choice(len(P), min(len(P), 200_000), replace=False)
    write_ply(os.path.join(a.out, "recon_in_bim.ply"), apply(T, P[sub]), rgb[sub] if rgb is not None else None)
    json.dump(dict(method="improved/register_bim.py", args=vars(a), seconds=round(secs, 1), **info,
                   T_bim_from_recon=T.round(6).tolist()), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"done in {secs:.1f} s | scale {info['final_scale']:.4f} | yaw {info['chosen_yaw_deg']} | "
          f"inliers@5cm {info['final_inlier_5cm']:.3f} -> {a.out}/T_bim_from_recon.npy")


if __name__ == "__main__":
    main()
