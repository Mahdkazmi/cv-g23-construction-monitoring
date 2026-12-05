"""Sanity-check rendered views against the laser scan using their ground-truth poses.

For every view: project the (subsampled) coloured scan with poses_c2w.npy + intrinsics.npy, keep the
nearest point per pixel (z-buffer), and correlate scan grey values with image grey values. A correct
pose gives a clearly positive correlation; a wrong one gives ~0. Also writes an overlay image
(scan points coloured by depth on top of the view) for a few views, and a contact sheet.

Usage: python step0_data_prep/s0d_check_views.py data/derived/views_std data/derived/scan_sub100.npz
"""
import argparse
import json
import os

import cv2
import numpy as np


def project(xyz, c2w, K, w, h):
    w2c = np.linalg.inv(c2w)
    pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    ok = pc[:, 2] > 0.1
    uv = (pc[ok] / pc[ok, 2:3]) @ K.T
    u, v = uv[:, 0].astype(int), uv[:, 1].astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx = np.flatnonzero(ok)[inside]
    return idx, u[inside], v[inside], pc[ok][inside, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("scan_npz")
    ap.add_argument("--overlays", type=int, default=4)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.views, "views.json")))
    poses = np.load(os.path.join(a.views, "poses_c2w.npy"))
    Ks = np.load(os.path.join(a.views, "intrinsics.npy"))
    scan = np.load(a.scan_npz)
    xyz, gray = scan["xyz"].astype(np.float64), scan["rgb"].astype(np.float64) @ [0.299, 0.587, 0.114]
    w, h = meta["size_wh"]
    out_dir = os.path.join(a.views, "_check")
    os.makedirs(out_dir, exist_ok=True)
    corrs, thumbs = [], []
    for i, v in enumerate(meta["views"]):
        img = cv2.imread(os.path.join(a.views, v["name"]))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
        idx, u, vv, z = project(xyz, poses[i], Ks[i], w, h)
        order = np.argsort(-z)                               # far first, near overwrite
        zbuf = np.full((h, w), -1, dtype=np.int64)
        zbuf[vv[order], u[order]] = order
        sel = zbuf[zbuf >= 0]
        c = np.corrcoef(gray[idx[sel]], g[vv[sel], u[sel]])[0, 1]
        corrs.append(c)
        if i < a.overlays or i % max(1, len(meta["views"]) // a.overlays) == 0:
            ov = img.copy()
            zc = np.clip((z - 0.5) / 6.0, 0, 1)
            col = cv2.applyColorMap((255 * zc).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
            keep = np.random.default_rng(0).random(len(u)) < 0.3
            ov[vv[keep], u[keep]] = col[keep]
            cv2.imwrite(os.path.join(out_dir, f"overlay_{v['name']}"), ov)
        thumbs.append(cv2.putText(cv2.resize(img, (256, 192)), f"{i} r={c:.2f}", (5, 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2))
        print(f"{v['name']}: {len(sel):6d} scan pts visible, colour corr {c:.3f}")
    cols = 6
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    cv2.imwrite(os.path.join(out_dir, "contact_sheet.jpg"), sheet)
    print(f"colour corr: mean {np.mean(corrs):.3f}, min {np.min(corrs):.3f} over {len(corrs)} views; "
          f"figures in {out_dir}")


if __name__ == "__main__":
    main()
