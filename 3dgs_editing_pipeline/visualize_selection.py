"""
Visualize Gaussian selection to verify sphere/bbox before translating.

Usage:
    python visualize_selection.py \
        --ply_path ./output/model/point_cloud/iteration_7000/point_cloud.ply \
        --sphere 0.0 0.0 0.0 2.0

Saves three views (top, front, side) showing selected Gaussians in red.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plyfile import PlyData


def load_ply(ply_path):
    plydata = PlyData.read(ply_path)
    v = plydata["vertex"]
    x, y, z = np.array(v["x"]), np.array(v["y"]), np.array(v["z"])
    return x, y, z


def select_sphere(x, y, z, cx, cy, cz, radius):
    dist = np.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2)
    return dist <= radius


def select_bbox(x, y, z, bbox_min, bbox_max):
    return (
        (x >= bbox_min[0]) & (x <= bbox_max[0]) &
        (y >= bbox_min[1]) & (y <= bbox_max[1]) &
        (z >= bbox_min[2]) & (z <= bbox_max[2])
    )


def plot_views(x, y, z, mask, output_path, title="Selection"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{title}\nSelected: {mask.sum()} / {len(mask)} Gaussians", fontsize=14)

    # Subsample for speed (max 50k points)
    n = len(x)
    idx = np.random.choice(n, min(n, 50000), replace=False)
    xs, ys, zs, ms = x[idx], y[idx], z[idx], mask[idx]

    views = [
        ("Top (X-Z)",   xs,  zs,  "X", "Z"),
        ("Front (X-Y)", xs,  ys,  "X", "Y"),
        ("Side (Z-Y)",  zs,  ys,  "Z", "Y"),
    ]

    for ax, (title_v, a, b, xlabel, ylabel) in zip(axes, views):
        # Background points
        ax.scatter(a[~ms], b[~ms], s=0.1, c='lightgray', alpha=0.3, rasterized=True)
        # Selected points
        if ms.sum() > 0:
            ax.scatter(a[ms], b[ms], s=1.0, c='red', alpha=0.8, rasterized=True)
        ax.set_title(title_v)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"[Viz] Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply_path", required=True)
    parser.add_argument("--output", default="./selection_preview.png")
    parser.add_argument("--sphere", nargs=4, type=float,
                        metavar=("CX", "CY", "CZ", "RADIUS"),
                        help="Select by sphere: cx cy cz radius")
    parser.add_argument("--bbox", nargs=6, type=float,
                        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                        help="Select by bbox: xmin ymin zmin xmax ymax zmax")
    args = parser.parse_args()

    print(f"[Viz] Loading {args.ply_path} ...")
    x, y, z = load_ply(args.ply_path)
    print(f"[Viz] {len(x)} Gaussians loaded")
    print(f"[Viz] X: [{x.min():.2f}, {x.max():.2f}]")
    print(f"[Viz] Y: [{y.min():.2f}, {y.max():.2f}]")
    print(f"[Viz] Z: [{z.min():.2f}, {z.max():.2f}]")

    if args.sphere:
        cx, cy, cz, r = args.sphere
        mask = select_sphere(x, y, z, cx, cy, cz, r)
        title = f"Sphere center=({cx:.2f},{cy:.2f},{cz:.2f}) radius={r:.2f}"
    elif args.bbox:
        bbox_min = args.bbox[:3]
        bbox_max = args.bbox[3:]
        mask = select_bbox(x, y, z, bbox_min, bbox_max)
        title = f"BBox {bbox_min} -> {bbox_max}"
    else:
        parser.error("Specify --sphere or --bbox")

    print(f"[Viz] Selected: {mask.sum()} / {len(mask)} Gaussians ({100*mask.mean():.1f}%)")

    if mask.sum() == 0:
        print("[Viz] WARNING: Nothing selected! Adjust your coordinates.")
        return

    # Print bounds of selected region
    print(f"[Viz] Selected region:")
    print(f"  X: [{x[mask].min():.3f}, {x[mask].max():.3f}]")
    print(f"  Y: [{y[mask].min():.3f}, {y[mask].max():.3f}]")
    print(f"  Z: [{z[mask].min():.3f}, {z[mask].max():.3f}]")

    plot_views(x, y, z, mask, args.output, title)
    print(f"\n[Viz] Open {args.output} to verify the selection looks correct.")
    print("[Viz] Red = selected Gaussians (will be translated)")
    print("[Viz] Gray = background (stays in place)")


if __name__ == "__main__":
    main()