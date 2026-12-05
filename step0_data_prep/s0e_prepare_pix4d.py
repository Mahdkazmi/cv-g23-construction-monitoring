"""STEP 0e - Pick and resize Pix4D drone images for the real-UAV demo.

The Pix4D example has 197 images of 5472x3648 px. AMB3R's memory grows with the number of images (36 views use
~11 GB on a T4), so we take N images spread evenly over the flight (sorted by file name = capture order) and resize
them to 1024 px on the long side. GPS stays in the original files only (we do not copy EXIF) - see README ethics.

Usage: python step0_data_prep/s0e_prepare_pix4d.py --src <folder with the extracted Pix4D zip> --out <dir> --n 24
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--long_side", type=int, default=1024)
    a = ap.parse_args()
    imgs = []
    for d, _, files in os.walk(a.src):
        imgs += [os.path.join(d, f) for f in files if f.lower().endswith((".jpg", ".jpeg"))]
    imgs = sorted(imgs, key=os.path.basename)
    if not imgs:
        raise SystemExit(f"no jpg images under {a.src}")
    pick = [imgs[i] for i in np.linspace(0, len(imgs) - 1, min(a.n, len(imgs))).round().astype(int)]
    os.makedirs(a.out, exist_ok=True)
    for i, p in enumerate(pick):
        im = cv2.imread(p, cv2.IMREAD_COLOR)                 # decoding drops EXIF (no GPS in our copies)
        s = a.long_side / max(im.shape[:2])
        im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, f"{i:03d}_{os.path.splitext(os.path.basename(p))[0]}.jpg"), im,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    json.dump(dict(source=a.src, n_total=len(imgs), picked=[os.path.basename(p) for p in pick],
                   long_side=a.long_side), open(os.path.join(a.out, "selection.json"), "w"), indent=1)
    print(f"picked {len(pick)} of {len(imgs)} images -> {a.out}")


if __name__ == "__main__":
    main()
