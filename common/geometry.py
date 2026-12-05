"""Geometry helpers: rigid / similarity transforms, Umeyama, trimmed ICP (with optional scale), voxel grid."""
import numpy as np
from scipy.spatial import cKDTree


def make_T(R=None, t=None, s=1.0):
    """4x4 matrix for x -> s * R x + t."""
    T = np.eye(4)
    T[:3, :3] = s * (np.eye(3) if R is None else R)
    T[:3, 3] = 0 if t is None else t
    return T


def apply_T(T, xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz @ T[:3, :3].T + T[:3, 3]


def decompose(T):
    """Return (s, R, t) of a similarity transform."""
    A = T[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    return s, A / s, T[:3, 3].copy()


def project_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def umeyama(src, dst, with_scale=False, weights=None):
    """Least squares (s, R, t) with dst ~= s R src + t. Returns a 4x4 matrix."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, np.float64)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    S, D = src - ms, dst - md
    C = (D * w[:, None]).T @ S
    U, sig, Vt = np.linalg.svd(C)
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = float((sig * np.diag(E)).sum() / max((w * (S ** 2).sum(1)).sum(), 1e-12)) if with_scale else 1.0
    t = md - s * R @ ms
    return make_T(R, t, s)


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def voxel_down(xyz, voxel, *extra):
    """Keep the first point of every occupied voxel. Returns (xyz_sub, index) (+ extra arrays subset)."""
    if voxel <= 0 or len(xyz) == 0:
        idx = np.arange(len(xyz))
    else:
        key = np.floor(xyz / voxel).astype(np.int64)
        key -= key.min(0)
        span = key.max(0) + 1
        flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]      # one int64 per voxel (fast unique)
        _, idx = np.unique(flat, return_index=True)
        idx = np.sort(idx)
    return (xyz[idx], idx) + tuple(e[idx] for e in extra)


def icp(src, dst, T0=None, max_dists=(0.3, 0.15, 0.08, 0.05), iters=15, with_scale=False, trim=0.9,
        scale_clamp=(0.5, 2.0), dst_tree=None):
    """Trimmed point-to-point ICP of src onto dst, coarse to fine.

    For each distance in max_dists: pair every src point with its nearest dst point, keep pairs closer than the
    distance (and the best `trim` share of them), solve Umeyama (rigid, or similarity if with_scale).
    Returns (T, info) with info = inlier fraction / RMSE at the last distance.
    """
    T = np.eye(4) if T0 is None else T0.copy()
    tree = dst_tree or cKDTree(dst)
    info = {}
    for md in max_dists:
        for _ in range(iters):
            cur = apply_T(T, src)
            d, j = tree.query(cur, distance_upper_bound=md, workers=-1)
            ok = np.isfinite(d)
            if ok.sum() < 10:
                break
            if trim < 1.0:
                lim = np.quantile(d[ok], trim)
                ok &= d <= lim
            dT = umeyama(cur[ok], dst[j[ok]], with_scale=with_scale)
            T_new = dT @ T
            if with_scale:
                s, R, t = decompose(T_new)
                if not scale_clamp[0] <= s <= scale_clamp[1]:
                    s = float(np.clip(s, *scale_clamp))
                    T_new = make_T(R, t, s)
            change = np.abs(T_new - T).max()
            T = T_new
            if change < 1e-6:
                break
        d, _ = tree.query(apply_T(T, src), distance_upper_bound=md, workers=-1)
        ok = np.isfinite(d)
        info = dict(max_dist=md, inlier_fraction=float(ok.mean()),
                    rmse=float(np.sqrt((d[ok] ** 2).mean())) if ok.any() else None)
    return T, info


def level_from_cameras(poses_c2w, horizontal_idx=None):
    """Rotation that makes world +z point up, assuming the (horizontal) cameras were held level.

    OpenCV cameras have +y pointing down in the image, so 'up' = mean of -y axes in world coordinates.
    Returns R (3x3) such that R @ up = +z.
    """
    P = poses_c2w if horizontal_idx is None or len(horizontal_idx) == 0 else poses_c2w[horizontal_idx]
    up = -P[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(up, z), float(up @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def statistical_outliers(xyz, k=16, std_ratio=2.0):
    """Boolean mask of inliers (mean distance to k neighbours below mean + std_ratio * std)."""
    if len(xyz) <= k:
        return np.ones(len(xyz), bool)
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    m = d[:, 1:].mean(1)
    return m <= m.mean() + std_ratio * m.std()
