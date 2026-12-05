"""Depth Anything 3 (ICLR 2026) multi-view inference on an image folder.

Used by the improved system (and as a comparison). Writes the same files as
step3_reconstruction/s3a_run_amb3r.py so the rest of the pipeline can consume either.

Outputs (in --out):
  points.ply      unprojected world points with colours (all pixels; filter with raw.npz conf)
  poses_c2w.npy   (N, 4, 4) camera-to-world poses
  raw.npz         depth (N,H,W), conf (N,H,W), intrinsics (N,3,3), extrinsics_w2c (N,4,4), colors
  meta.json       settings, timings, peak GPU memory

Example:
  python step3_reconstruction/s3b_run_da3.py --images /tmp/g23/amb3r/assets/demo_brunch --out outputs/da3_demo
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="depth-anything/DA3-LARGE-1.1",
                   help="HF id, e.g. depth-anything/DA3-SMALL, DA3-BASE, DA3-LARGE-1.1, DA3NESTED-GIANT-LARGE-1.1")
    p.add_argument("--process_res", type=int, default=504)
    return p.parse_args()


def to44(m):
    m = np.asarray(m, dtype=np.float64)
    if m.shape[-2:] == (4, 4):
        return m
    out = np.tile(np.eye(4), (m.shape[0], 1, 1))
    out[:, :3, :4] = m
    return out


def main():
    args = parse_args()
    # T4 (compute capability 7.5) has no native bfloat16: torch.cuda.is_bf16_supported() still says True
    # (emulation), so DA3 would autocast to bf16 and its 36-view global attention has no fast kernel ->
    # crash / out of memory. Make DA3 pick float16 instead on pre-Ampere GPUs.
    if torch.cuda.get_device_capability()[0] < 8:
        torch.cuda.is_bf16_supported = lambda *a, **k: False
    from depth_anything_3.api import DepthAnything3

    images = sorted(f for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG")
                    for f in glob.glob(os.path.join(args.images, f"*.{ext}")))
    if not images:
        raise SystemExit(f"no images in {args.images}")
    os.makedirs(args.out, exist_ok=True)

    model = DepthAnything3.from_pretrained(args.model).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pred = model.inference(images, process_res=args.process_res)
    torch.cuda.synchronize()
    secs = time.time() - t0

    depth = np.asarray(pred.depth, dtype=np.float32)            # (N,H,W)
    conf = np.asarray(pred.conf, dtype=np.float32)              # (N,H,W)
    K = np.asarray(pred.intrinsics, dtype=np.float64)           # (N,3,3)
    w2c = to44(pred.extrinsics)                                 # (N,4,4) world-to-camera
    c2w = np.linalg.inv(w2c)
    colors = np.asarray(pred.processed_images)
    colors = colors.astype(np.float32) / (255.0 if colors.max() > 1.5 else 1.0)

    n, h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).T          # (3, HW)
    world = []
    for i in range(n):
        cam = (np.linalg.inv(K[i]) @ pix) * depth[i].reshape(1, -1)        # (3, HW)
        world.append((c2w[i, :3, :3] @ cam + c2w[i, :3, 3:4]).T)
    world = np.concatenate(world).astype(np.float32)

    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(world.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors.reshape(-1, 3), 0, 1).astype(np.float64))
    o3d.io.write_point_cloud(os.path.join(args.out, "points.ply"), pcd)
    np.save(os.path.join(args.out, "poses_c2w.npy"), c2w)
    np.savez_compressed(os.path.join(args.out, "raw.npz"), depth=depth, conf=conf, intrinsics=K,
                        extrinsics_w2c=w2c, colors=colors,
                        names=np.array([os.path.basename(f) for f in images]))
    meta = dict(model=args.model, n_images=n, image_hw=[h, w], inference_seconds=round(secs, 2),
                peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                scene_extent=(world.max(0) - world.min(0)).round(2).tolist())
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
