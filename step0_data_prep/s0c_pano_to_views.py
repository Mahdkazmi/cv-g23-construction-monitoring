"""Cut LivingBIM equirectangular panoramas into pinhole views with exact ground-truth poses.

Panorama convention (verified by step0_data_prep/s0b_fit_pano_orientation.py, colour fit agrees with the
pose file to < 0.1 deg): quaternion in the .txt is (w, x, y, z) and gives R_world_from_pano.
For a direction l in the panorama frame:  u = (atan2(-l_x, l_y) / 2pi  mod 1) * W,
                                          v = (0.5 - asin(-l_z / |l|) / pi) * H.

Each view is an OpenCV pinhole camera (x right, y down, z forward) at the panorama centre, so
its camera-to-world pose in the scan frame is known exactly (metres).

Outputs in --out:
  NNN_<setup>_yawXXX_pitchYY.jpg   views, named so natural sort = capture order
  poses_c2w.npy (N,4,4), intrinsics.npy (N,3,3), views.json (names, setup, yaw, pitch)

Usage: python step0_data_prep/s0c_pano_to_views.py data/L3_C102/L3_C102_pano data/derived/views_std \
           --yaws 8 --up_yaws 4 --up_pitch 35 --hfov 90 --size 1024 768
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
    pos = np.array([float(x) for x in re.search(r"position\s*=\s*\[([^\]]+)\]", s).group(1).split(",")])
    w, x, y, z = [float(v) for v in re.search(r"orientation\s*=\s*\[([^\]]+)\]", s).group(1).split(",")]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return pos, R


def view_c2w(yaw_deg, pitch_deg, pos):
    """OpenCV camera looking at world azimuth yaw (from +x towards +y) and elevation pitch; world +z up."""
    a, b = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    fwd = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    right = np.array([np.sin(a), -np.cos(a), 0.0])
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, down, fwd], axis=1)
    T[:3, 3] = pos
    return T


def render_view(pano, R_pano, c2w, K, w, h):
    H, W = pano.shape[:2]
    jj, ii = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([jj, ii, np.ones_like(jj)], -1) @ np.linalg.inv(K).T        # camera frame
    rays_w = rays @ c2w[:3, :3].T
    l = rays_w @ R_pano                                                         # = R_pano^T d
    u = (np.arctan2(-l[..., 0], l[..., 1]) / (2 * np.pi)) % 1.0 * W - 0.5
    v = (0.5 - np.arcsin(np.clip(-l[..., 2] / np.linalg.norm(l, axis=-1), -1, 1)) / np.pi) * H - 0.5
    return cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pano_dir")
    ap.add_argument("out")
    ap.add_argument("--yaws", type=int, default=8, help="horizontal views per panorama")
    ap.add_argument("--up_yaws", type=int, default=4, help="extra upward-tilted views per panorama (ceiling, beams)")
    ap.add_argument("--up_pitch", type=float, default=35.0)
    ap.add_argument("--hfov", type=float, default=90.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1024, 768], metavar=("W", "H"))
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w, h = a.size
    f = (w / 2) / np.tan(np.deg2rad(a.hfov) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    names, poses, Ks, meta = [], [], [], []
    idx = 0
    for img_path in sorted(glob.glob(os.path.join(a.pano_dir, "*.jpg"))):
        setup = re.search(r"Setup(\d+)", img_path).group(1)
        pos, R_pano = read_pose(os.path.splitext(img_path)[0] + ".txt")
        pano = cv2.imread(img_path, cv2.IMREAD_COLOR)
        dirs = [(360.0 * k / a.yaws, 0.0) for k in range(a.yaws)]
        dirs += [(360.0 * k / a.up_yaws + 45.0, a.up_pitch) for k in range(a.up_yaws)] if a.up_yaws else []
        for yaw, pitch in dirs:
            c2w = view_c2w(yaw, pitch, pos)
            img = render_view(pano, R_pano, c2w, K, w, h)
            name = f"{idx:03d}_S{setup}_yaw{int(round(yaw)):03d}_pitch{int(round(pitch)):02d}.jpg"
            cv2.imwrite(os.path.join(a.out, name), img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            names.append(name); poses.append(c2w); Ks.append(K)
            meta.append(dict(name=name, setup=setup, yaw_deg=yaw, pitch_deg=pitch))
            idx += 1
        print(f"Setup{setup}: {len(dirs)} views")
    np.save(os.path.join(a.out, "poses_c2w.npy"), np.stack(poses))
    np.save(os.path.join(a.out, "intrinsics.npy"), np.stack(Ks))
    json.dump(dict(hfov_deg=a.hfov, size_wh=[w, h], frame="LivingBIM L3_C102 scan frame, metres, OpenCV camera",
                   views=meta), open(os.path.join(a.out, "views.json"), "w"), indent=1)
    print(f"wrote {idx} views to {a.out}")


if __name__ == "__main__":
    main()
