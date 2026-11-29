"""Baseline registration: RAP (ECCV'26) aligns a reconstruction (AMB3R output) to the BIM point cloud.

Steps
  1. Write two clouds into one folder for RAP's demo.py (it registers every .ply in a folder):
       0_bim.ply    BIM surface samples (data_prep/ifc_to_points.py), shifted by -centroid (IFC coordinates are
                    ~180 m from the origin; RAP sees a local frame, we add the shift back afterwards)
       1_recon.ply  reconstruction points, optionally multiplied by --scale (1.0 = trust the model's metric scale)
  2. Run RAP demo.py. It writes one *_transform.txt per input cloud (input frame -> common frame) and, like the
     demo itself, we express the reconstruction in the frame of the first cloud: T_0^-1 @ T_1.
  3. Save T_bim_from_recon.npy (4x4, x_bim = T @ x_recon). With --scale != 1 the upper 3x3 contains that scale.

RAP is rigid only, so a wrong metric scale in the reconstruction cannot be corrected here.
The reconstruction frame is not gravity-aligned (AMB3R uses the first camera frame), so by default we call RAP with
--no_is_aligned_to_global_z (fully rotation-invariant descriptors).

Usage (Kaggle, RAP venv):
  python baseline/rap_register.py --rap_root /tmp/g23/RAP --recon outputs/amb3r_std/pred \
      --bim bim_points.npz --out outputs/rap_std
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np


def write_ply(path, xyz, rgb=None):
    """Binary little-endian PLY (no open3d needed)."""
    xyz = np.asarray(xyz, dtype=np.float32)
    has_rgb = rgb is not None
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
              "property float x", "property float y", "property float z"]
    if has_rgb:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("r", "u1"), ("g", "u1"), ("b", "u1")] if has_rgb else [])
    arr = np.empty(len(xyz), dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz.T
    if has_rgb:
        rgb = np.asarray(rgb)
        rgb = (rgb * 255 if rgb.max() <= 1.0 else rgb).clip(0, 255).astype(np.uint8)
        arr["r"], arr["g"], arr["b"] = rgb.T
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(arr.tobytes())


def read_ply_xyz_rgb(path):
    import open3d as o3d
    p = o3d.io.read_point_cloud(path)
    rgb = np.asarray(p.colors) if p.has_colors() else None
    return np.asarray(p.points), rgb


def find_transform(root, part):
    """RAP names files <sample>_<generation>_<part>_transform.txt; prefer the selected generation."""
    hits = sorted(glob.glob(os.path.join(root, "**", f"*_{part}_transform.txt"), recursive=True))
    sel = [h for h in hits if "generation_selected" in os.path.basename(h)]
    g0 = [h for h in hits if "generation00" in os.path.basename(h)]
    pick = (sel or g0 or hits)
    return pick[0] if pick else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rap_root", required=True, help="RAP repo (weights in <rap_root>/weights)")
    ap.add_argument("--recon", required=True, help="folder with points.ply (reconstruction output)")
    ap.add_argument("--bim", required=True, help="bim_points.npz from data_prep/ifc_to_points.py")
    ap.add_argument("--bim_mask", default=None, help="optional boolean .npy to keep a subset of BIM points")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the reconstruction by this before RAP")
    ap.add_argument("--max_recon_points", type=int, default=500_000)
    ap.add_argument("--max_bim_points", type=int, default=500_000)
    ap.add_argument("--checkpoint", default="./weights/rap_model_12.ckpt")
    ap.add_argument("--global_z", action="store_true",
                    help="inputs are gravity-aligned (z up); default off for the first-camera frame of AMB3R")
    ap.add_argument("--n_generations", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args passed to RAP demo.py")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = os.path.abspath(a.out)
    inp = os.path.join(out, "rap_input")
    os.makedirs(inp, exist_ok=True)

    # 1. inputs
    B = np.load(a.bim)["xyz"]
    if a.bim_mask:
        B = B[np.load(a.bim_mask).astype(bool)]
    if len(B) > a.max_bim_points:
        B = B[rng.choice(len(B), a.max_bim_points, replace=False)]
    c_bim = B.mean(0)
    write_ply(os.path.join(inp, "0_bim.ply"), B - c_bim)

    P, rgb = read_ply_xyz_rgb(os.path.join(a.recon, "points.ply"))
    if len(P) > a.max_recon_points:
        keep = rng.choice(len(P), a.max_recon_points, replace=False)
        P, rgb = P[keep], (rgb[keep] if rgb is not None else None)
    write_ply(os.path.join(inp, "1_recon.ply"), P * a.scale, rgb)
    print(f"RAP input: BIM {len(B)} pts (centroid {c_bim.round(3).tolist()}), recon {len(P)} pts x scale {a.scale}")

    # 2. RAP
    cmd = [sys.executable, "demo.py", "-i", inp, "-o", os.path.join(out, "rap_out"), "-a",
           "--flow_model_checkpoint", a.checkpoint, "--n_generations", str(a.n_generations),
           "--global_seed", str(a.seed)]
    if not a.global_z:
        cmd.append("--no_is_aligned_to_global_z")
    cmd += a.extra
    print("running:", " ".join(cmd))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=a.rap_root, capture_output=True, text=True)
    secs = time.time() - t0
    open(os.path.join(out, "rap_log.txt"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode:
        print(r.stderr[-3000:])
        raise SystemExit(f"RAP failed (exit {r.returncode}); log in {out}/rap_log.txt")

    # 3. transform
    f0, f1 = find_transform(out, "0_bim"), find_transform(out, "1_recon")
    if not (f0 and f1):
        raise SystemExit(f"RAP transform files not found under {out} (see rap_log.txt)")
    T0, T1 = np.loadtxt(f0), np.loadtxt(f1)
    T_local = np.linalg.inv(T0) @ T1                       # recon(scaled) -> BIM local (centroid-shifted)
    T = np.eye(4)
    T[:3, 3] = c_bim
    T = T @ T_local @ np.diag([a.scale, a.scale, a.scale, 1.0])
    np.save(os.path.join(out, "T_bim_from_recon.npy"), T)

    reg = (P @ T[:3, :3].T + T[:3, 3])
    sub = rng.choice(len(reg), min(len(reg), 200_000), replace=False)
    write_ply(os.path.join(out, "recon_in_bim.ply"), reg[sub], rgb[sub] if rgb is not None else None)
    meta = dict(recon=a.recon, scale_applied=a.scale, global_z=a.global_z, n_generations=a.n_generations,
                checkpoint=a.checkpoint, bim_points=int(len(B)), recon_points=int(len(P)),
                bim_centroid=c_bim.tolist(), rap_seconds=round(secs, 1),
                transform_files=[os.path.relpath(f0, out), os.path.relpath(f1, out)],
                T_bim_from_recon=T.round(6).tolist())
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"RAP done in {secs:.1f} s -> {out}/T_bim_from_recon.npy")


if __name__ == "__main__":
    main()
