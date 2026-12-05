"""STEP 8a [improved] - Adaptive image enhancement before reconstruction.

Each image is checked with simple measurements and only the problem it actually has is fixed, so clean images
pass through unchanged (important: the fix must not hurt the standard split).
  dark   (mean luminance < 0.25)          -> gamma brightening + CLAHE on the L channel, then denoising
                                             (brightening amplifies sensor noise)
  noisy  (noise sigma estimate > 6/255)   -> non-local-means colour denoising, strength from the estimate
  blocky (8x8 block step > 1 grey level)  -> light bilateral smoothing
Blur is only measured and logged (blur_level), not "fixed": sharpening cannot undo 15-35 px motion blur, and a
no-reference blur test also fires on clean images of plain walls, so sharpening would hurt the standard split.
Blur, occlusions and missing views are handled by confidence filtering and DA3 fusion (8b) instead.

Output: a copy of the views folder (poses_c2w.npy, intrinsics.npy, views.json copied unchanged) with enhanced
images, plus enhance_log.json saying which operation ran on which image (for the report).

Usage: python step8_improved/s8a_enhance_images.py --images <views dir> --out <dir>
"""
import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.io_utils import save_json  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png")


def noise_sigma(gray):
    """Immerkaer's fast noise estimate (sigma in grey levels)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, k)
    h, w = gray.shape
    return float(np.sqrt(np.pi / 2) * np.abs(r[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def blockiness(gray):
    """JPEG 8x8 block artefacts: mean |step| across block borders minus mean |step| in the block middle,
    in grey levels, rows and columns (about 0 for clean images, several grey levels for heavy compression)."""
    g = gray.astype(np.float32)
    dx, dy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    return float((dx[:, 7::8].mean() - dx[:, 3::8].mean() + dy[7::8].mean() - dy[3::8].mean()) / 2)


def blur_level(gray):
    """No-reference blur (Crete et al., 2007): how little a further 9-px blur changes the image.
    0 = sharp ... 1 = very blurred; independent of how much texture the image has."""
    g = gray.astype(np.float32)
    out = []
    for axis, k in ((0, (1, 9)), (1, (9, 1))):
        rb = cv2.blur(g, k[::-1])
        d = np.abs(np.diff(g, axis=axis))
        drb = np.abs(np.diff(rb, axis=axis))
        s = d.sum()
        out.append(1 - np.maximum(0, d - drb).sum() / s if s > 0 else 1.0)
    return float(max(out))


def measure(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return dict(luminance=float(gray.mean() / 255), noise=noise_sigma(gray), blur=blur_level(gray),
                blockiness=blockiness(gray))


def enhance(img, m):
    ops = []
    out = img
    if m["luminance"] < 0.25:
        # out = in ** (1 / gamma), chosen so the mean luminance moves to ~0.45
        gamma = float(np.clip(np.log(max(m["luminance"], 1e-3)) / np.log(0.45), 1.0, 4.0))
        lut = ((np.arange(256) / 255.0) ** (1 / gamma) * 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        ops.append(f"brighten(gamma={gamma:.2f})+clahe")
        m = dict(m, noise=noise_sigma(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)))
    if m["noise"] > 6.0:
        h = float(np.clip(m["noise"] * 0.9, 5, 25))
        out = cv2.fastNlMeansDenoisingColored(out, None, h, h, 7, 21)
        ops.append(f"denoise(h={h:.0f})")
    elif m["blockiness"] > 1.0:
        out = cv2.bilateralFilter(out, 7, 30, 5)
        ops.append("deblock(bilateral)")
    return out, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = {}
    for f in sorted(os.listdir(a.images)):
        src = os.path.join(a.images, f)
        if os.path.isdir(src):
            continue
        if not f.lower().endswith(IMG_EXT):
            shutil.copy2(src, os.path.join(a.out, f))         # poses, intrinsics, views.json
            continue
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        m = measure(img)
        out, ops = enhance(img, m)
        if ops:
            cv2.imwrite(os.path.join(a.out, f), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copy2(src, os.path.join(a.out, f))         # untouched, byte-identical
        log[f] = dict(measures={k: round(v, 3) for k, v in m.items()}, ops=ops)
    save_json(os.path.join(a.out, "..", os.path.basename(a.out.rstrip("/")) + "_enhance_log.json"), log)
    n = sum(bool(v["ops"]) for v in log.values())
    print(f"enhanced {n} / {len(log)} images -> {a.out}")


if __name__ == "__main__":
    main()
