"""Baseline step 1: AMB3R (CVPR 2026) feed-forward metric reconstruction of an image folder.

Same inference path as AMB3R's official demo.py, but headless: it saves files instead of
opening an Open3D viewer, and picks fp16 on GPUs without bf16 support (T4, P100, GTX 16xx).

Outputs (in --out):
  points.ply      all predicted world points with colours, in metres (AMB3R metric scale applied), AMB3R world frame
  poses_c2w.npy   (T, 4, 4) camera-to-world poses, translations in metres
  raw.npz         world_points (T,H,W,3, metres), conf (T,H,W), colors (T,H,W,3), image names,
                  metric_scale k, world_points_unscaled / poses_c2w_unscaled (VGGT-normalised units)
  meta.json       settings, timings, peak GPU memory

Example:
  python step3_reconstruction/s3a_run_amb3r.py --amb3r_root /tmp/g23/amb3r \
      --images /tmp/g23/amb3r/assets/demo_brunch --out outputs/amb3r_demo
"""
import argparse
import functools
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on 16 GB GPUs

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--amb3r_root", required=True, help="path to the cloned HengyiWang/amb3r repo")
    p.add_argument("--images", required=True, help="folder of .jpg/.png images")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default=None, help="default: <amb3r_root>/checkpoints/amb3r.pt")
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--resolution", type=int, nargs=2, default=[518, 392], help="W H, as in demo.py")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--interp_chunk", type=int, default=8000,
                   help="points per chunk in the backend's voxel->point interpolation (AMB3R default 50000 "
                        "needs ~3 GB per chunk with 36 views; the result does not depend on it)")
    return p.parse_args()


def pick_dtype(name):
    if name == "auto":
        name = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return name, {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def save_ply(path, pts, colors):
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1).astype(np.float64))
    o3d.io.write_point_cloud(path, pcd)


def main():
    args = parse_args()
    root = os.path.abspath(args.amb3r_root)
    sys.path.insert(0, root)
    from amb3r.model import AMB3R
    from amb3r.datasets import Demo
    from torch.utils.data import DataLoader

    os.makedirs(args.out, exist_ok=True)
    dtype_name, dtype = pick_dtype(args.dtype)
    ckpt = args.ckpt or os.path.join(root, "checkpoints", "amb3r.pt")

    cwd = os.getcwd()
    os.chdir(root)  # AMB3R resolves some relative paths (./checkpoints) from its repo root
    try:
        model = AMB3R()
        model.load_weights(ckpt, data_type=dtype_name)
        model.cuda().eval()
        model.backend.forward = functools.partial(model.backend.forward, chunk_size=args.interp_chunk)
        data = Demo(ROOT=os.path.join(cwd, args.images),  # join() keeps absolute paths unchanged
                    resolution=tuple(args.resolution), num_seq=1, full_video=True, kf_every=1,
                    disable_crop=False, max_images=args.max_images)
        _, views = next(iter(DataLoader(data, batch_size=1, shuffle=False, num_workers=0)))
    finally:
        os.chdir(cwd)

    for k in views:
        if torch.is_tensor(views[k]):
            views[k] = views[k].cuda()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype_name != "fp32"):
        with torch.no_grad():
            res = model(views)[-1]
    torch.cuda.synchronize()
    secs = time.time() - t0

    # world_points / pose are in VGGT's normalised units. AMB3R's metric head predicts one scene scale:
    # depth_metric = depth * k  (frontend.py). Metric reconstruction = points * k, camera translations * k.
    pts_raw = res["world_points"][0].float().cpu().numpy()                 # (T,H,W,3)
    conf = res["world_points_conf"][0].float().cpu().numpy().squeeze(-1) if res["world_points_conf"].dim() == 5 \
        else res["world_points_conf"][0].float().cpu().numpy()            # (T,H,W)
    colors = res["images"][0].permute(0, 2, 3, 1).float().cpu().numpy()   # (T,H,W,3) in [0,1]
    c2w_raw = res["pose"][0].float().cpu().numpy().reshape(-1, 4, 4)
    if "depth_metric" in res:
        d, dm = res["depth"].float(), res["depth_metric"].float()
        k = float(torch.median(dm[d > 1e-6] / d[d > 1e-6]).item())
    else:
        k = 1.0
        print("WARNING: no depth_metric in AMB3R output; saving unscaled points")
    pts = pts_raw * k
    c2w = c2w_raw.copy()
    c2w[:, :3, 3] *= k

    if not np.isfinite(pts).all():
        print(f"WARNING: {np.size(pts) - np.isfinite(pts).sum()} non-finite coordinates "
              f"(possible {dtype_name} overflow)")

    save_ply(os.path.join(args.out, "points.ply"), pts.reshape(-1, 3), colors.reshape(-1, 3))
    np.save(os.path.join(args.out, "poses_c2w.npy"), c2w)
    names = [os.path.basename(str(v)) for v in views.get("label", [])] if isinstance(views.get("label"), list) else []
    np.savez_compressed(os.path.join(args.out, "raw.npz"), world_points=pts, conf=conf, colors=colors,
                        names=np.array(names), metric_scale=k, world_points_unscaled=pts_raw,
                        poses_c2w_unscaled=c2w_raw)
    meta = dict(n_images=int(pts.shape[0]), image_hw=list(pts.shape[1:3]), dtype=dtype_name,
                interp_chunk=args.interp_chunk, metric_scale_applied=round(k, 5),
                inference_seconds=round(secs, 2),
                peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                scene_extent_m=(pts.reshape(-1, 3).max(0) - pts.reshape(-1, 3).min(0)).round(2).tolist())
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
