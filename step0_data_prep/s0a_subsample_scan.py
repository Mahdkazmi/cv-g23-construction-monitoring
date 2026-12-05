"""Read the LivingBIM .pts scan (ASCII: x y z intensity r g b) and keep every k-th point.

Usage: python step0_data_prep/s0a_subsample_scan.py data/L3_C102/L3_C102.pts data/derived/scan_sub100.npz --every 100
Output npz: xyz (N,3) float32 metres, rgb (N,3) uint8, intensity (N,) float32.
"""
import argparse
import itertools

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pts")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=100)
    a = ap.parse_args()
    rows = []
    with open(a.pts) as f:
        n_total = int(f.readline().split()[0])
        for line in itertools.islice(f, 0, None, a.every):
            rows.append(line)
    arr = np.loadtxt(rows, dtype=np.float32)
    np.savez_compressed(a.out, xyz=arr[:, :3], intensity=arr[:, 3], rgb=arr[:, 4:7].astype(np.uint8))
    print(f"kept {len(arr)} of {n_total} points -> {a.out}")
    print("bbox min", arr[:, :3].min(0).round(2), "max", arr[:, :3].max(0).round(2))


if __name__ == "__main__":
    main()
