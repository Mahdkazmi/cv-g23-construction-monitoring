"""STEP 10 helper - Render point clouds to PNG images for the slides and the demo (no GPU, no display needed).

  --pix4d <OUT_ROOT>/pix4d     renders baseline/points.ply and improved/points.ply side by side
  --run <run folder>           renders the BIM coloured by status and the deviation heat map of one run
Usage: python step10_demo/render_views.py --pix4d /content/drive/MyDrive/G23_outputs/pix4d
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.io_utils import load_ply  # noqa: E402


def scatter(ax, xyz, rgb, title, n=80_000, view="top"):
    if len(xyz) > n:
        i = np.random.default_rng(0).choice(len(xyz), n, replace=False)
        xyz, rgb = xyz[i], (rgb[i] if rgb is not None else None)
    lo, hi = np.quantile(xyz, 0.01, 0), np.quantile(xyz, 0.99, 0)
    ok = (xyz >= lo).all(1) & (xyz <= hi).all(1)
    xyz, rgb = xyz[ok], (rgb[ok] if rgb is not None else None)
    a, b = (0, 1) if view == "top" else (0, 2)
    ax.scatter(xyz[:, a], xyz[:, b], s=0.2, c=rgb if rgb is not None else "k")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pix4d", default=None)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if a.pix4d:
        fig, axs = plt.subplots(1, 2, figsize=(14, 7))
        for ax, name in zip(axs, ("baseline", "improved")):
            p = os.path.join(a.pix4d, name, "points.ply")
            if os.path.exists(p):
                xyz, rgb = load_ply(p, with_colors=True)
                scatter(ax, xyz, rgb, f"Pix4D drone - {name} ({len(xyz):,} points)", view="side")
        fig.savefig(os.path.join(a.pix4d, "pix4d_baseline_vs_improved.png"), dpi=130, bbox_inches="tight")
        print("wrote", os.path.join(a.pix4d, "pix4d_baseline_vs_improved.png"))
    if a.run:
        fig, axs = plt.subplots(1, 2, figsize=(14, 7))
        for ax, (f, t) in zip(axs, (("status/bim_status.ply", "BIM status (green built, yellow deviated, "
                                                              "red missing, grey not visible)"),
                                    ("status/deviation_heatmap.ply", "reconstruction: distance to BIM (blue 0 -> red 15 cm)"))):
            p = os.path.join(a.run, f)
            if os.path.exists(p):
                xyz, rgb = load_ply(p, with_colors=True)
                scatter(ax, xyz, rgb, t)
        fig.savefig(os.path.join(a.run, "status_views.png"), dpi=130, bbox_inches="tight")
        print("wrote", os.path.join(a.run, "status_views.png"))


if __name__ == "__main__":
    main()
