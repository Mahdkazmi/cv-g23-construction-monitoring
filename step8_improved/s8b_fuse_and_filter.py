"""STEP 8b [improved] - Fuse AMB3R with Depth Anything 3 where AMB3R is unsure, then filter.

Why: AMB3R's confidence is low exactly where it fails (plain white walls, blur, dark, occluders). DA3 is a different
model trained on far more images and fails in different places, so its depth is a useful second opinion there.

For every image (AMB3R and DA3 run on the same images, matched by file name):
  1. AMB3R camera-space depth z_a of every pixel (from its world points and its own poses).
  2. DA3 depth z_d resampled to AMB3R's pixel grid. AMB3R centre-crops its input (cover-resize to 518x392);
     DA3 resizes the whole image, so pixel centres are mapped through the original image coordinates.
  3. Scale DA3 to AMB3R per image: s = median(z_a / z_d) over AMB3R's confident pixels (DA3 is not metric).
  4. Pixels with AMB3R confidence below the fuse percentile take s * z_d (moved along AMB3R's own ray, so poses and
     the metric frame stay AMB3R's).
  5. Confidence filter (drop the least confident points) + statistical outlier removal.
Switches --no_fusion / --no_filter give the ablation variants.

Output: same layout as a step-3 folder (raw.npz with world_points + conf + colors + valid, points.ply,
poses_c2w.npy, meta.json), so steps 4/5/7/9 read it unchanged.

Usage: python step8_improved/s8b_fuse_and_filter.py --amb3r <step3 amb3r dir> --da3 <step3 da3 dir>
           --images <views dir> --out <dir> [--no_fusion] [--no_filter]
"""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common.geometry import statistical_outliers  # noqa: E402
from common.io_utils import save_json, save_ply  # noqa: E402


def amb3r_to_original(h, w, H0, W0):
    """Map AMB3R pixel centres (h x w after cover-resize + centre-crop) to original image coordinates."""
    s = max(w / W0, h / H0)
    ox, oy = (W0 * s - w) / 2, (H0 * s - h) / 2
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return (u + ox) / s, (v + oy) / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amb3r", required=True)
    ap.add_argument("--da3", default=None)
    ap.add_argument("--images", required=True, help="the image folder both models ran on (for the original size)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_fusion", action="store_true")
    ap.add_argument("--no_filter", action="store_true")
    a = ap.parse_args()
    P = config.IMPROVED
    r = np.load(os.path.join(a.amb3r, "raw.npz"))
    wp = r["world_points"].astype(np.float64)                       # (T,h,w,3) metric
    conf = r["conf"].astype(np.float64)
    colors = r["colors"]
    names = [str(x) for x in r["names"]] if "names" in r and len(r["names"]) else None
    c2w = np.load(os.path.join(a.amb3r, "poses_c2w.npy")).astype(np.float64)
    T, h, w, _ = wp.shape
    imgs = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    H0, W0 = cv2.imread(os.path.join(a.images, imgs[0])).shape[:2]
    names = names or imgs[:T]
    info = dict(n_images=T, fusion=not a.no_fusion and a.da3 is not None, filter=not a.no_filter, per_image=[])

    fused = wp.copy()
    if info["fusion"]:
        d = np.load(os.path.join(a.da3, "raw.npz"))
        d_names = [str(x) for x in d["names"]]
        depth, dconf = d["depth"].astype(np.float32), d["conf"].astype(np.float32)
        hd, wd = depth.shape[1:]
        xo, yo = amb3r_to_original(h, w, H0, W0)
        mapx, mapy = (xo * wd / W0 - 0.5).astype(np.float32), (yo * hd / H0 - 0.5).astype(np.float32)
        thr_fuse = np.percentile(conf, P["fuse_conf_percentile"])
        thr_good = np.percentile(conf, 60)
        for i in range(T):
            if names[i] not in d_names:
                info["per_image"].append(dict(name=names[i], skipped="not in DA3 output"))
                continue
            j = d_names.index(names[i])
            zd = cv2.remap(depth[j], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cd = cv2.remap(dconf[j], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w2c = np.linalg.inv(c2w[i])
            Xc = wp[i].reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
            za = Xc[:, 2]
            good = (conf[i].reshape(-1) >= thr_good) & (za > 0.05) & (zd.reshape(-1) > 1e-6)
            if good.sum() < 200:
                info["per_image"].append(dict(name=names[i], skipped="too few confident pixels"))
                continue
            s = float(np.median(za[good] / zd.reshape(-1)[good]))
            low = (conf[i].reshape(-1) < thr_fuse) & (za > 0.05) & (cd.reshape(-1) >= np.median(cd))
            ratio = np.ones(len(za))
            ratio[low] = s * zd.reshape(-1)[low] / za[low]
            Xc_new = Xc * ratio[:, None]
            fused[i] = (Xc_new @ c2w[i, :3, :3].T + c2w[i, :3, 3]).reshape(h, w, 3)
            info["per_image"].append(dict(name=names[i], da3_scale=round(s, 4), replaced_fraction=float(low.mean())))

    valid = np.isfinite(fused).all(-1)
    if not a.no_filter:
        valid &= conf >= np.percentile(conf, P["conf_keep_percentile"])
        idx = np.flatnonzero(valid.reshape(-1))
        inl = statistical_outliers(fused.reshape(-1, 3)[idx], P["sor_k"], P["sor_std"])
        v = valid.reshape(-1)
        v[idx[~inl]] = False
        valid = v.reshape(valid.shape)
    info["kept_fraction"] = float(valid.mean())

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "raw.npz"), world_points=fused.astype(np.float32), conf=conf.astype(np.float32),
                        colors=colors, names=np.array(names), valid=valid)
    shutil.copy2(os.path.join(a.amb3r, "poses_c2w.npy"), os.path.join(a.out, "poses_c2w.npy"))
    keep = valid.reshape(-1)
    save_ply(os.path.join(a.out, "points.ply"), fused.reshape(-1, 3)[keep], colors.reshape(-1, 3)[keep])
    meta = dict(json.load(open(os.path.join(a.amb3r, "meta.json"))) if os.path.exists(os.path.join(a.amb3r, "meta.json"))
                else {}, improved=info)
    save_json(os.path.join(a.out, "meta.json"), meta)
    rep = {k: v for k, v in info.items() if k != "per_image"}
    sc = [p["da3_scale"] for p in info["per_image"] if "da3_scale" in p]
    if sc:
        rep["mean_replaced_fraction"] = float(np.mean([p["replaced_fraction"] for p in info["per_image"] if "da3_scale" in p]))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
