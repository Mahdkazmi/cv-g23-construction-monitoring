"""Find how each LivingBIM panorama is oriented in the scan frame, using colour agreement.

The .txt pose files give a position and a quaternion, but the image convention is undocumented.
The scanner is levelled (world +z is up), so an equirectangular panorama is described by:
    u = ((s * azimuth + yaw0) / 2pi  mod 1) * W ,   v = (0.5 - elevation / pi) * H
with unknown direction sign s (+1/-1) and column offset yaw0. We project the coloured scan into
the panorama for every (s, yaw0) and keep the pair whose sampled colours best match the scan colours
(Pearson correlation of grey values). We then report which quaternion reading agrees with the fit.

Usage: python step0_data_prep/s0b_fit_pano_orientation.py data/L3_C102/L3_C102_pano data/derived/scan_sub100.npz \
           data/derived/pano_poses.json
"""
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np


def read_pose(txt):
    s = open(txt).read()
    pos = [float(x) for x in re.search(r"position\s*=\s*\[([^\]]+)\]", s).group(1).split(",")]
    q = [float(x) for x in re.search(r"orientation\s*=\s*\[([^\]]+)\]", s).group(1).split(",")]
    return np.array(pos), np.array(q)


def quat_to_R(q, order):
    if order == "wxyz":
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def score(gray_img, az, el, ref, s, yaw0):
    H, W = gray_img.shape
    u = (((s * az + yaw0) / (2 * np.pi)) % 1.0) * W
    v = (0.5 - el / np.pi) * H
    samp = gray_img[np.clip(v.astype(int), 0, H - 1), np.clip(u.astype(int), 0, W - 1)]
    return np.corrcoef(samp, ref)[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pano_dir")
    ap.add_argument("scan_npz")
    ap.add_argument("out_json")
    a = ap.parse_args()
    scan = np.load(a.scan_npz)
    xyz = scan["xyz"].astype(np.float64)
    ref_gray = scan["rgb"].astype(np.float64) @ [0.299, 0.587, 0.114]
    out = {}
    for img_path in sorted(glob.glob(os.path.join(a.pano_dir, "*.jpg"))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        pos, q = read_pose(os.path.splitext(img_path)[0] + ".txt")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(img, (2048, 1024), interpolation=cv2.INTER_AREA).astype(np.float64)
        d = xyz - pos
        rng = np.linalg.norm(d, axis=1)
        keep = rng > 0.5
        d, ref = d[keep], ref_gray[keep]
        az = np.arctan2(d[:, 1], d[:, 0])
        el = np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1))
        best = (-2, None, None)
        for s in (+1, -1):
            for yaw0 in np.deg2rad(np.arange(0, 360, 1.0)):            # coarse
                c = score(small, az, el, ref, s, yaw0)
                if c > best[0]:
                    best = (c, s, yaw0)
        c, s, yaw0 = best
        for yaw in yaw0 + np.deg2rad(np.arange(-1, 1.001, 0.05)):        # fine, full resolution
            c2 = score(img.astype(np.float64), az, el, ref, s, yaw)
            if c2 > c:
                c, yaw0 = c2, yaw
        # runner-up with the other sign, to show the fit is unambiguous
        other = max(score(small, az, el, ref, -s, y) for y in np.deg2rad(np.arange(0, 360, 1.0)))
        # which quaternion reading predicts the fitted yaw? compare the image-centre direction
        quat_check = {}
        for order in ("wxyz", "xyzw"):
            R = quat_to_R(q, order)
            quat_check[order] = {"R": R.round(4).tolist(),
                                 "z_axis_of_R_in_world": R[:, 2].round(4).tolist(),
                                 "yaw_deg_of_R_x": float(np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 360),
                                 "yaw_deg_of_R_y": float(np.degrees(np.arctan2(R[1, 1], R[0, 1])) % 360)}
        out[name] = {"image": os.path.basename(img_path), "position": pos.tolist(), "quaternion_raw": q.tolist(),
                     "sign": int(s), "yaw0_deg": float(np.degrees(yaw0) % 360), "colour_corr": round(float(c), 4),
                     "colour_corr_other_sign": round(float(other), 4),
                     # azimuth (world, deg, from +x towards +y) that appears at the image centre column
                     "world_azimuth_at_centre_deg": float(np.degrees((np.pi - yaw0) / s) % 360),
                     "quaternion_readings": quat_check}
        print(f"{name}: sign {s:+d}, yaw0 {np.degrees(yaw0) % 360:7.2f} deg, corr {c:.3f} "
              f"(other sign best {other:.3f}); centre column looks at world azimuth "
              f"{out[name]['world_azimuth_at_centre_deg']:.1f} deg")
        for order, v in quat_check.items():
            print(f"    quat {order}: R x-axis yaw {v['yaw_deg_of_R_x']:.1f}, y-axis yaw {v['yaw_deg_of_R_y']:.1f}, "
                  f"R z-axis {v['z_axis_of_R_in_world']}")
    json.dump(out, open(a.out_json, "w"), indent=1)
    print("wrote", a.out_json)


if __name__ == "__main__":
    main()
