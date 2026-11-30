"""Per-element construction status from a point cloud that is already in the BIM frame.

For every BIM element (IfcWall, IfcColumn, ...), using its surface samples from data_prep/ifc_to_points.py:

  1. Observable?  A BIM sample counts as observable if it lies inside at least one camera's image and the ray from that
                  camera centre to it is not blocked by other BIM geometry (exact mesh ray casting). Elements with fewer
                  than --min_visible observable samples get status "not_observed" (we cannot judge them).
  2. Displacement Cloud points are assigned to their nearest BIM sample (within --r_assign). Per element we solve
                  the 3D shift t that best moves its surface onto its points (point-to-plane least squares, with one
                  outlier-rejection pass). For a flat wall only the normal component is observable; we take the
                  minimum-norm solution. |t| is the element's deviation in metres, t its direction.
  3. Coverage     Fraction of the element's observable samples (shifted by t) that have a cloud point within --tau.
  4. Status       glass (name matches transparent_keywords)  -> transparent (not judged: see-through)
                  coverage <  --cov_missing                 -> missing
                  coverage >= --cov_built and |t| <= --dev  -> built
                  coverage >= --cov_built and |t| >  --dev  -> deviated
                  otherwise                                 -> uncertain

The thresholds are in configs/element_status.json (overridable on the command line).

Usage (cloud already in BIM frame, cameras in BIM frame):
  python baseline/element_status.py --cloud recon_in_bim.ply --bim data/derived/bim_points.npz \
      --cameras cams_bim.npy --K intrinsics.npy --out outputs/status
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

DEFAULTS = dict(tau=0.10, r_assign=0.30, min_visible=200, cov_missing=0.20, cov_built=0.50, dev=0.05,
                normal_knn=20, image_wh=[1024, 768], transparent_keywords=["glazed", "glass"])
STATUSES = ("built", "deviated", "missing", "uncertain", "not_observed", "transparent")


def is_transparent(el, cfg):
    """Glass cannot be confirmed from geometry (laser and cameras see through it): reported, not judged."""
    return any(k in (el.get("name") or "").lower() for k in cfg.get("transparent_keywords", []))


# ---------------------------------------------------------------- geometry helpers
def bim_normals(xyz, elem, viewpoint, knn=20):
    """PCA normals per element (no mixing across elements), oriented towards the viewpoint (room interior)."""
    import open3d as o3d
    N = np.zeros_like(xyz)
    for e in np.unique(elem):
        m = np.where(elem == e)[0]
        if len(m) < 3:
            N[m] = [0, 0, 1]
            continue
        p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[m]))
        p.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(min(knn, len(m))))
        N[m] = np.asarray(p.normals)
    flip = ((viewpoint - xyz) * N).sum(1) < 0
    N[flip] *= -1
    return N


def visible_from_cameras(bim, c2w, K, wh, tol=0.02, near=0.05):
    """Boolean mask over BIM samples: inside >= 1 camera image and unoccluded from that camera."""
    import open3d as o3d
    off = bim["xyz"].mean(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((bim["mesh_verts"] - off).astype(np.float32)),
                        o3d.core.Tensor(bim["mesh_faces"].astype(np.uint32)))
    X = bim["xyz"] - off
    vis = np.zeros(len(X), bool)
    K = np.broadcast_to(K, (len(c2w), 3, 3)) if np.ndim(K) == 2 else K
    for T, k in zip(c2w, K):
        C = T[:3, 3] - off
        Xc = (X - C) @ T[:3, :3]                     # world -> camera (columns of R are camera axes)
        z = Xc[:, 2]
        front = z > near
        u = k[0, 0] * Xc[:, 0] / np.where(front, z, 1) + k[0, 2]
        v = k[1, 1] * Xc[:, 1] / np.where(front, z, 1) + k[1, 2]
        cand = np.where(front & (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1]) & ~vis)[0]
        if not len(cand):
            continue
        d = X[cand] - C
        dist = np.linalg.norm(d, axis=1)
        rays = np.concatenate([np.broadcast_to(C, d.shape), d / dist[:, None]], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis[cand[hit > dist - tol]] = True
    return vis


def element_shift(p, b, n, iters=2):
    """Least-squares 3D shift t with  (p - (b + t)) . n ~ 0 ; minimum-norm, one 3-MAD outlier rejection."""
    keep = np.ones(len(p), bool)
    t = np.zeros(3)
    for _ in range(iters):
        r = ((p - b) * n).sum(1)
        A, y = n[keep], r[keep]
        # rcond 0.3: only solve along directions the surface normals really constrain (a flat wall fixes only its
        # normal direction; a tiny rcond let near-unconstrained directions blow up to 20 cm on the floor slab)
        t = np.linalg.lstsq(A, y, rcond=0.3)[0]
        res = r - n @ t
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        keep = np.abs(res) < 3 * 1.4826 * mad + 0.01
    return t, int(keep.sum())


# ---------------------------------------------------------------- main API
def element_status(cloud, bim, visible, cfg=None, normals=None, viewpoint=None, elements_json=None):
    """cloud (N,3) in BIM frame; bim = dict/npz with xyz, elem (+ mesh); visible (M,) bool. Returns list of dicts."""
    c = dict(DEFAULTS, **(cfg or {}))
    B, E = bim["xyz"], bim["elem"]
    if normals is None:
        normals = bim_normals(B, E, viewpoint if viewpoint is not None else B.mean(0), c["normal_knn"])
    d, nn = cKDTree(B).query(cloud, distance_upper_bound=c["r_assign"], workers=-1)
    ok = np.isfinite(d)
    pts, nn = cloud[ok], nn[ok]
    owner = E[nn]
    names = {el["index"]: el for el in (elements_json or {}).get("elements", [])}
    out = []
    for e in np.unique(E):
        m_vis = (E == e) & visible
        info = dict(index=int(e), n_visible=int(m_vis.sum()))
        if e in names:
            info.update(ifc_class=names[e]["ifc_class"], name=names[e]["name"], guid=names[e]["guid"])
        if info["n_visible"] < c["min_visible"]:
            out.append(dict(info, status="not_observed"))
            continue
        if e in names and is_transparent(names[e], c):
            out.append(dict(info, status="transparent"))
            continue
        a = owner == e
        t, n_used = (element_shift(pts[a], B[nn[a]], normals[nn[a]]) if a.sum() >= 10 else (np.zeros(3), 0))
        if np.linalg.norm(t) > c["r_assign"]:
            t = t / np.linalg.norm(t) * c["r_assign"]
        # coverage only from points that belong to this element (nearest BIM element), so that a neighbouring wall
        # or glass panel within tau cannot "cover" a thin element that is actually missing (mullions, boards)
        if a.sum():
            dv, _ = cKDTree(pts[a]).query(B[m_vis] + t, distance_upper_bound=c["tau"], workers=-1)
            cov = float(np.isfinite(dv).mean())
        else:
            cov = 0.0
        dev = float(np.linalg.norm(t))
        if cov < c["cov_missing"]:
            st = "missing"
        elif cov >= c["cov_built"]:
            st = "deviated" if dev > c["dev"] else "built"
        else:
            st = "uncertain"
        out.append(dict(info, status=st, coverage=round(cov, 4), deviation_m=round(dev, 4),
                        shift_m=[round(float(x), 4) for x in t], n_points=int(a.sum()), n_points_used=n_used))
    return out


def load_cloud(path):
    if path.endswith(".npz"):
        return np.load(path)["xyz"]
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(path).points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True, help=".ply or .npz (xyz) point cloud")
    ap.add_argument("--T", default=None, help="optional 4x4 (.npy/.txt) mapping the cloud AND cameras into the BIM frame")
    ap.add_argument("--bim", required=True, help="bim_points.npz")
    ap.add_argument("--cameras", required=True, help="poses_c2w.npy (N,4,4); in the BIM frame unless --T is given")
    ap.add_argument("--K", required=True, help="intrinsics.npy (N,3,3) or (3,3)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "element_status.json"))
    ap.add_argument("--out", required=True)
    for k, v in DEFAULTS.items():
        if not isinstance(v, list):
            ap.add_argument(f"--{k}", type=type(v), default=None)
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    if os.path.exists(a.config):
        cfg.update(json.load(open(a.config)))
    cfg.update({k: getattr(a, k) for k in DEFAULTS if not isinstance(DEFAULTS[k], list) and getattr(a, k) is not None})

    bim = dict(np.load(a.bim))
    X, C = load_cloud(a.cloud), np.load(a.cameras)
    if a.T:
        T = np.loadtxt(a.T) if a.T.endswith(".txt") else np.load(a.T)
        X = X @ T[:3, :3].T + T[:3, 3]
        s = np.cbrt(np.linalg.det(T[:3, :3]))
        C = np.array([T @ c for c in C]); C[:, :3, :3] /= s
    vis = visible_from_cameras(bim, C, np.load(a.K), cfg["image_wh"])
    ej = a.bim[:-4] + ".json"
    res = element_status(X, bim, vis, cfg, viewpoint=C[:, :3, 3].mean(0),
                         elements_json=json.load(open(ej)) if os.path.exists(ej) else None)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(config=cfg, visible_fraction=float(vis.mean()), elements=res),
              open(os.path.join(a.out, "element_status.json"), "w"), indent=1)
    counts = {s: sum(r["status"] == s for r in res) for s in STATUSES}
    print("status counts:", counts)
    for r in res:
        if "coverage" in r:
            print(f"  {r['index']:3d} {r.get('ifc_class', ''):24s} {r['status']:9s} cov {r['coverage']:.2f} "
                  f"dev {r['deviation_m'] * 100:5.1f} cm  vis {r['n_visible']}")


if __name__ == "__main__":
    main()
