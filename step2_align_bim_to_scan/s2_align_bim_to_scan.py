"""STEP 2 - Ground-truth alignment of the BIM to the laser scan (done once).

LivingBIM gives the BIM in project coordinates and the scan + panoramas in the scanner's frame, with no transform
between them. Everything we evaluate lives in the scan frame (our 36 views have exact poses there), so we move the
BIM into the scan frame once. Both frames have +z up (levelled scanner, IFC is z-up), so the unknown is a rotation
about z (yaw) plus a 3D translation:
  1. z offset  : cross-correlate the height histograms (floor and ceiling make strong peaks)
  2. yaw + x,y : for every yaw (1 deg steps), rasterise a wall-height band of both clouds to a 5 cm top-view grid and
                 find the best shift with FFT cross-correlation
  3. refine    : the best few candidates (rooms are nearly symmetric, so yaw and yaw+180 can look alike) are refined
                 with trimmed ICP; the one with the most scan points within 5 cm wins
If you made the alignment by hand instead (CloudCompare: point pairs + ICP), pass it with --manual T.npy / T.txt.

Output (in --out):
  T_scan_from_bim.npy     4x4, x_scan = T @ x_bim
  bim_scan_frame.npz      the step-1 BIM points moved into the scan frame (xyz, label, normal)
  align_report.json       chosen yaw, runner-up, inlier fractions (check that the winner is clearly better)
  align_topview.png       top view: scan (grey) + aligned BIM (red) -> look at it!

Usage: python step2_align_bim_to_scan/s2_align_bim_to_scan.py --bim <step1 dir> --scan scan_sub100.npz --out <dir>
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.geometry import apply_T, icp, make_T  # noqa: E402
from common.io_utils import save_json  # noqa: E402

CELL = 0.05


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def z_offset(z_scan, z_bim, bin_=0.02):
    lo = min(z_scan.min(), z_bim.min()) - 1
    hi = max(z_scan.max(), z_bim.max()) + 1
    edges = np.arange(lo, hi + bin_, bin_)
    hs = np.histogram(z_scan, edges)[0].astype(float)
    hb = np.histogram(z_bim, edges)[0].astype(float)
    hs, hb = np.sqrt(hs), np.sqrt(hb)                     # soften: big flat floors should not dominate everything
    c = np.correlate(hs - hs.mean(), hb - hb.mean(), mode="full")
    shift = (np.argmax(c) - (len(hb) - 1)) * bin_
    return float(shift)


def grid(xy, lo, shape):
    ij = np.floor((xy - lo) / CELL).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    g = np.zeros(shape)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
    return np.minimum(g, 3.0)                              # occupancy, saturated


def best_shift(gs, gb):
    """Integer cell shift (di, dj) maximising sum(gs[x] * gb[x - shift]), via FFT."""
    F = np.fft.rfft2(gs) * np.conj(np.fft.rfft2(gb))
    c = np.fft.irfft2(F, s=gs.shape)
    k = np.unravel_index(np.argmax(c), c.shape)
    di = k[0] if k[0] <= gs.shape[0] // 2 else k[0] - gs.shape[0]
    dj = k[1] if k[1] <= gs.shape[1] // 2 else k[1] - gs.shape[1]
    return di, dj, float(c[k] / np.sqrt((gs ** 2).sum() * (gb ** 2).sum() + 1e-9))


def load_T(path):
    return np.load(path) if path.endswith(".npy") else np.loadtxt(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bim", required=True, help="step-1 output folder")
    ap.add_argument("--scan", required=True, help="scan_sub100.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manual", default=None, help="optional hand-made 4x4 (x_scan = T x_bim), .npy or .txt")
    ap.add_argument("--yaw_step", type=float, default=1.0)
    ap.add_argument("--candidates", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    b = np.load(os.path.join(a.bim, "bim_points.npz"))
    bim, lab, nrm = b["xyz"].astype(np.float64), b["label"], b["normal"].astype(np.float64)
    scan = np.load(a.scan)["xyz"].astype(np.float64)
    rng = np.random.default_rng(0)
    scan_s = scan[rng.choice(len(scan), min(len(scan), 150_000), replace=False)]
    bim_s = bim[rng.choice(len(bim), min(len(bim), 150_000), replace=False)]
    tree = cKDTree(scan)
    report = {}

    if a.manual:
        T = load_T(a.manual)
        report["method"] = f"manual ({os.path.basename(a.manual)})"
    else:
        # 1. height
        dz = z_offset(scan_s[:, 2], bim_s[:, 2])
        floor = np.quantile(scan_s[:, 2], 0.02)
        band_s = scan_s[(scan_s[:, 2] > floor + 1.0) & (scan_s[:, 2] < floor + 2.2)]
        zb = bim_s[:, 2] + dz
        band_b = bim_s[(zb > floor + 1.0) & (zb < floor + 2.2)]
        if len(band_b) < 100 or len(band_s) < 100:
            raise SystemExit("too few points in the wall band; check the z offset or pass --manual")
        cb = band_b[:, :2].mean(0)
        # 2. yaw + translation search on a common grid
        R_all = np.vstack([band_s[:, :2], band_b[:, :2] - cb + band_s[:, :2].mean(0)])
        lo = R_all.min(0) - 3.0
        shape = tuple(np.ceil((R_all.max(0) + 3.0 - lo) / CELL).astype(int) + 1)
        gs = grid(band_s[:, :2], lo, shape)
        cands = []
        for yaw in np.arange(0, 360, a.yaw_step):
            R2 = rotz(yaw)[:2, :2]
            xy = (band_b[:, :2] - cb) @ R2.T + band_s[:, :2].mean(0)
            di, dj, sc = best_shift(gs, grid(xy, lo, shape))
            cands.append((sc, yaw, di, dj))
        cands.sort(reverse=True)
        picked = []
        for sc, yaw, di, dj in cands:                     # distinct peaks (>= 20 deg apart)
            if all(min(abs(yaw - p[1]), 360 - abs(yaw - p[1])) >= 20 for p in picked):
                picked.append((sc, yaw, di, dj))
            if len(picked) >= a.candidates:
                break
        # 3. refine each candidate with ICP, keep the best
        results = []
        for sc, yaw, di, dj in picked:
            R = rotz(yaw)
            t = np.zeros(3)
            t[:2] = -R[:2, :2] @ cb + band_s[:, :2].mean(0) + np.array([di, dj]) * CELL
            t[2] = dz
            T0 = make_T(R, t)
            T, info = icp(bim_s, scan, T0=T0, max_dists=(0.5, 0.25, 0.10, 0.05), iters=20, dst_tree=tree)
            results.append(dict(yaw0=float(yaw), grid_score=sc, T=T, **info))
        results.sort(key=lambda r: -r["inlier_fraction"])
        T = results[0]["T"]
        report["method"] = "automatic (z histogram + yaw/FFT search + trimmed ICP)"
        report["candidates"] = [{k: v for k, v in r.items() if k != "T"} for r in results]
        if len(results) > 1 and results[1]["inlier_fraction"] > 0.9 * results[0]["inlier_fraction"]:
            report["WARNING"] = ("runner-up candidate is almost as good: check align_topview.png; if it is wrong, "
                                 "make a manual alignment in CloudCompare and pass --manual")

    al = apply_T(T, bim)
    d, _ = tree.query(al, workers=-1)
    report.update(T_scan_from_bim=T.round(6).tolist(),
                  bim_points_within_5cm_of_scan=float((d < 0.05).mean()),
                  bim_points_within_10cm_of_scan=float((d < 0.10).mean()),
                  median_bim_to_scan_m=float(np.median(d)),
                  yaw_deg=float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))))
    np.save(os.path.join(a.out, "T_scan_from_bim.npy"), T)
    np.savez_compressed(os.path.join(a.out, "bim_scan_frame.npz"), xyz=al.astype(np.float32), label=lab,
                        normal=(nrm @ T[:3, :3].T).astype(np.float32))
    save_json(os.path.join(a.out, "align_report.json"), report)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8))
    ss = scan[rng.choice(len(scan), min(len(scan), 60_000), replace=False)]
    bs = al[rng.choice(len(al), min(len(al), 30_000), replace=False)]
    ax.scatter(ss[:, 0], ss[:, 1], s=0.3, c="0.6", label="laser scan")
    ax.scatter(bs[:, 0], bs[:, 1], s=0.3, c="red", label="BIM (aligned)")
    ax.set_aspect("equal")
    ax.legend(markerscale=20)
    ax.set_title(f"BIM -> scan, {report['bim_points_within_5cm_of_scan'] * 100:.0f} % of BIM points within 5 cm")
    fig.savefig(os.path.join(a.out, "align_topview.png"), dpi=120, bbox_inches="tight")
    print({k: v for k, v in report.items() if k not in ("T_scan_from_bim",)})


if __name__ == "__main__":
    main()
