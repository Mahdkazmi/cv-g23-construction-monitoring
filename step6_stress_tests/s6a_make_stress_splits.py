"""Build the stress-test split: hard versions of the 36 standard views, with the same ground truth.

Each condition is a copy of views_std/ with the images changed (or, for "views", a subset of them).
Camera poses and intrinsics are unchanged, so every split can be run with step3_reconstruction/s3a_run_amb3r.py and
scored with step9_evaluation/s9a_eval_reconstruction.py exactly like the standard split.

Conditions (mild / severe), chosen to mimic what goes wrong on real construction-site captures:
  blur      motion blur from a moving drone or hand-held camera: line kernel of 15 / 35 px, random direction
  dark      low light: exposure x0.20 / x0.06 in linear light, plus shot and read noise, as a real sensor would
  noise     Gaussian sensor noise, sigma 15 / 35 (of 255)
  lowres    low resolution: downsample x4 / x8, then upsample back (image size and intrinsics stay the same)
  jpeg      heavy compression (video links, cheap cameras): JPEG quality 15 / 5
  occlusion objects in front of the camera (scaffolding, people, machinery): random blocks over 20 % / 40 % of the image
  views     fewer photos: 12 views (4 horizontal per panorama, 90 deg apart) / 6 views (2 per panorama, 180 deg apart)

Everything is seeded (seed + view index), so running it again gives identical files.

Usage: python step6_stress_tests/s6a_make_stress_splits.py data/derived/views_std data/derived/stress
       python step6_stress_tests/s6a_make_stress_splits.py data/derived/views_std data/derived/stress --only blur_severe dark_mild
Output: <out>/<condition>_<level>/ (jpgs, poses_c2w.npy, intrinsics.npy, views.json),
        <out>/stress_manifest.json (all parameters), <out>/_preview.jpg (one example per split).
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

LEVELS = {
    "blur": {"mild": dict(length=15), "severe": dict(length=35)},
    "dark": {"mild": dict(exposure=0.20), "severe": dict(exposure=0.06)},
    "noise": {"mild": dict(sigma=15), "severe": dict(sigma=35)},
    "lowres": {"mild": dict(factor=4), "severe": dict(factor=8)},
    "jpeg": {"mild": dict(quality=15), "severe": dict(quality=5)},
    "occlusion": {"mild": dict(coverage=0.20), "severe": dict(coverage=0.40)},
    "views": {"mild": dict(per_setup_yaws=[0, 90, 180, 270]), "severe": dict(per_setup_yaws=[0, 180])},
}
SAVE_QUALITY = 95          # same as step0_data_prep/s0c_pano_to_views.py


def motion_blur(img, rng, length):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    angle = rng.uniform(0, 180)
    M = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT)


def low_light(img, rng, exposure, full_well=1000.0, read_sigma=0.004):
    """sRGB -> linear, scale exposure, Poisson shot noise + Gaussian read noise, back to sRGB."""
    lin = (img.astype(np.float32) / 255.0) ** 2.2 * exposure
    lin = rng.poisson(lin * full_well).astype(np.float32) / full_well
    lin += rng.normal(0, read_sigma, lin.shape).astype(np.float32)
    return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def gaussian_noise(img, rng, sigma):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def low_res(img, rng, factor):
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, rng, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def occlusion(img, rng, coverage):
    """Paste random flat-coloured blocks (bars and boxes) until `coverage` of the pixels is hidden."""
    h, w = img.shape[:2]
    out, mask = img.copy(), np.zeros((h, w), bool)
    while mask.mean() < coverage:
        if rng.random() < 0.5:                                    # scaffolding-like bar
            vertical = rng.random() < 0.5
            bw, bh = (rng.integers(w // 30, w // 10), h) if vertical else (w, rng.integers(h // 30, h // 10))
        else:                                                     # box (person, machine, material pile)
            bw, bh = rng.integers(w // 8, w // 3), rng.integers(h // 8, h // 3)
        x, y = rng.integers(0, max(1, w - bw + 1)), rng.integers(0, max(1, h - bh + 1))
        out[y:y + bh, x:x + bw] = rng.integers(0, 256, 3)
        mask[y:y + bh, x:x + bw] = True
    return out


APPLY = dict(blur=motion_blur, dark=low_light, noise=gaussian_noise, lowres=low_res, jpeg=jpeg, occlusion=occlusion)


def select_views(views, per_setup_yaws):
    """Indices of horizontal views (pitch 0) whose yaw is in per_setup_yaws, for every panorama."""
    return [i for i, v in enumerate(views) if v["pitch_deg"] == 0 and round(v["yaw_deg"]) % 360 in per_setup_yaws]


def build(src, dst, cond, level, params, seed):
    meta = json.load(open(os.path.join(src, "views.json")))
    poses = np.load(os.path.join(src, "poses_c2w.npy"))
    Ks = np.load(os.path.join(src, "intrinsics.npy"))
    views = meta["views"]
    if len(views) != len(poses):
        raise SystemExit(f"{src}: views.json has {len(views)} views but poses_c2w.npy has {len(poses)}")
    keep = select_views(views, params["per_setup_yaws"]) if cond == "views" else list(range(len(views)))
    if not keep:
        raise SystemExit(f"{cond}_{level}: no views selected")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for i in keep:
        name = views[i]["name"]
        if cond == "views":
            shutil.copy2(os.path.join(src, name), os.path.join(dst, name))
            continue
        img = cv2.imread(os.path.join(src, name), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"cannot read {os.path.join(src, name)}")
        rng = np.random.default_rng([seed, i])
        out = APPLY[cond](img, rng, **params)
        q = params["quality"] if cond == "jpeg" else SAVE_QUALITY   # keep the compression artefacts as they are
        cv2.imwrite(os.path.join(dst, name), out, [cv2.IMWRITE_JPEG_QUALITY, q])
    np.save(os.path.join(dst, "poses_c2w.npy"), poses[keep])
    np.save(os.path.join(dst, "intrinsics.npy"), Ks[keep])
    meta = dict(meta, views=[views[i] for i in keep],
                stress=dict(condition=cond, level=level, params=params, seed=seed, source=os.path.basename(src.rstrip("/"))))
    json.dump(meta, open(os.path.join(dst, "views.json"), "w"), indent=1)
    return [views[i]["name"] for i in keep]


def preview(out, splits, src, first_name):
    """One row of thumbnails: the standard view next to the same view in every split."""
    tiles = [("std", cv2.imread(os.path.join(src, first_name)))]
    for s in splits:
        p = os.path.join(out, s, first_name)
        if os.path.exists(p):
            tiles.append((s, cv2.imread(p)))
    th = []
    for label, im in tiles:
        im = cv2.resize(im, (256, 192), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (256, 22), (0, 0, 0), -1)
        cv2.putText(im, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        th.append(im)
    while len(th) % 4:
        th.append(np.zeros_like(th[0]))
    grid = np.vstack([np.hstack(th[r:r + 4]) for r in range(0, len(th), 4)])
    cv2.imwrite(os.path.join(out, "_preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views_std", help="standard split from step0_data_prep/s0c_pano_to_views.py")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--only", nargs="*", help="split names to build, e.g. blur_severe views_mild (default: all)")
    a = ap.parse_args()
    names = [f"{c}_{l}" for c in LEVELS for l in LEVELS[c]]
    todo = a.only or names
    bad = sorted(set(todo) - set(names))
    if bad:
        raise SystemExit(f"unknown split(s) {bad}; choose from {names}")
    os.makedirs(a.out, exist_ok=True)
    manifest_path = os.path.join(a.out, "stress_manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    manifest.update(source=os.path.abspath(a.views_std), seed=a.seed)
    manifest.setdefault("splits", {})
    for s in todo:
        cond, level = s.rsplit("_", 1)
        params = LEVELS[cond][level]
        kept = build(a.views_std, os.path.join(a.out, s), cond, level, params, a.seed)
        manifest["splits"][s] = dict(condition=cond, level=level, params=params, n_views=len(kept))
        print(f"{s:18s} {len(kept):3d} views  {params}")
    json.dump(manifest, open(manifest_path, "w"), indent=1)
    first = json.load(open(os.path.join(a.views_std, "views.json")))["views"][0]["name"]
    preview(a.out, sorted(manifest["splits"]), a.views_std, first)
    print(f"wrote {len(todo)} splits to {a.out} (manifest + _preview.jpg)")


if __name__ == "__main__":
    main()
