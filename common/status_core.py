"""Core of the BIM comparison: which BIM points the cameras can see, and the status of every element.

Status rules (thresholds in config.STATUS, optionally overridden by OUT_ROOT/tuned_status_thresholds.json):
  not_visible : fewer than min_visible_points of the element's BIM points are visible from any camera
  missing     : coverage < cov_min       (coverage = share of visible BIM points with a reconstructed point
                                          within r_cov)
  deviated    : median distance of the covered points > dev_thr
  built       : otherwise
"""
import json
import os

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

STATUSES = ["built", "deviated", "missing", "not_visible"]
COLORS = {"built": (0.10, 0.70, 0.25), "deviated": (0.95, 0.70, 0.05), "missing": (0.85, 0.10, 0.10),
          "not_visible": (0.65, 0.65, 0.65)}


def thresholds(cfg_status, out_root=None):
    th = dict(cfg_status)
    if out_root:
        p = os.path.join(out_root, "tuned_status_thresholds.json")
        if os.path.exists(p):
            th.update(json.load(open(p)).get("thresholds", {}))
    return th


def visibility(bim_xyz, poses_c2w, Ks, size_wh, occluder_xyz, tol=0.15, down=8, near=0.2):
    """Boolean (N,) - BIM point is inside some camera's view and not hidden behind the laser-scanned surface.

    The occluder (laser scan, includes furniture) is splatted into a coarse depth buffer (image / `down`) per view;
    a BIM point is hidden if the scan is more than `tol` closer to the camera at that pixel.
    """
    w, h = size_wh
    gw, gh = int(np.ceil(w / down)), int(np.ceil(h / down))
    vis = np.zeros(len(bim_xyz), bool)
    for c2w, K in zip(poses_c2w, Ks):
        w2c = np.linalg.inv(c2w)

        def proj(X):
            pc = X @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]
            ok = z > near
            uv = np.full((len(X), 2), -1.0)
            uv[ok] = (pc[ok, :2] / z[ok, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            return ok, (uv[:, 0] // down).astype(int), (uv[:, 1] // down).astype(int), z

        ok_o, uo, vo, zo = proj(occluder_xyz)
        zbuf = np.full((gh, gw), np.inf)
        np.minimum.at(zbuf, (vo[ok_o], uo[ok_o]), zo[ok_o])
        # the subsampled scan leaves holes in the depth buffer; fill them from the neighbours, otherwise elements
        # hidden behind a ceiling or wall would look visible through the holes
        zbuf = np.where(np.isinf(zbuf), minimum_filter(zbuf, size=5, mode="nearest"), zbuf)
        ok_b, ub, vb, zb = proj(bim_xyz)
        idx = np.flatnonzero(ok_b)
        front = zb[idx] <= zbuf[vb[idx], ub[idx]] + tol
        vis[idx[front]] = True
    return vis


def bim_distances(pred_xyz, bim_xyz, visible, r_max):
    """Distance from every visible BIM point to the nearest reconstructed point (inf if > r_max or not visible)."""
    dist = np.full(len(bim_xyz), np.inf)
    if len(pred_xyz) and visible.any():
        d, _ = cKDTree(pred_xyz).query(bim_xyz[visible], distance_upper_bound=r_max, workers=-1)
        dist[visible] = d
    return dist


def element_status(pred_xyz, bim_xyz, bim_label, visible, n_elements, th, dist=None):
    """Per-element dict list: n_bim, n_visible, coverage, deviation_m, status.

    `dist` (from bim_distances with r_max >= th["r_cov"]) can be passed to skip the nearest-neighbour search."""
    if dist is None:
        dist = bim_distances(pred_xyz, bim_xyz, visible, th["r_cov"])
    dist = np.where(dist <= th["r_cov"], dist, np.inf)
    out = []
    order = np.argsort(bim_label, kind="stable")
    bounds = np.searchsorted(bim_label[order], np.arange(n_elements + 1))
    for e in range(n_elements):
        sel = order[bounds[e]:bounds[e + 1]]
        vsel = sel[visible[sel]]
        n_vis = int(len(vsel))
        rec = dict(element=e, n_bim=int(len(sel)), n_visible=n_vis, coverage=None, deviation_m=None)
        if n_vis < th["min_visible_points"]:
            rec["status"] = "not_visible"
        else:
            dv = dist[vsel]
            cov = np.isfinite(dv)
            rec["coverage"] = float(cov.mean())
            if cov.any():
                rec["deviation_m"] = float(np.median(dv[cov]))
            if rec["coverage"] < th["cov_min"]:
                rec["status"] = "missing"
            elif rec["deviation_m"] > th["dev_thr"]:
                rec["status"] = "deviated"
            else:
                rec["status"] = "built"
        out.append(rec)
    return out


def summary(records, elements_meta=None):
    counts = {s: sum(r["status"] == s for r in records) for s in STATUSES}
    seen = counts["built"] + counts["deviated"] + counts["missing"]
    res = dict(counts=counts, n_elements=len(records),
               progress_percent_of_visible=round(100.0 * (counts["built"] + counts["deviated"]) / seen, 1) if seen else None)
    devs = [r["deviation_m"] for r in records if r["deviation_m"] is not None and r["status"] != "missing"]
    if devs:
        res["median_deviation_m"] = float(np.median(devs))
    return res


def assign_points_to_elements(pred_xyz, bim_xyz, bim_label, max_dist=0.15):
    """Element index of the nearest BIM point for every reconstructed point (-1 if farther than max_dist)."""
    d, j = cKDTree(bim_xyz).query(pred_xyz, distance_upper_bound=max_dist, workers=-1)
    lab = np.full(len(pred_xyz), -1, np.int64)
    ok = np.isfinite(d)
    lab[ok] = bim_label[j[ok]]
    return lab


def element_normals(bim_xyz, bim_label, n_elements):
    """Smallest-variance direction (PCA) of every element: the thickness direction of a wall or slab."""
    N = np.zeros((n_elements, 3))
    for e in range(n_elements):
        P = bim_xyz[bim_label == e]
        if len(P) < 3:
            N[e] = [1, 0, 0]
            continue
        w, v = np.linalg.eigh(np.cov((P - P.mean(0)).T))
        N[e] = v[:, 0]
    return N
