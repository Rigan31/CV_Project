"""
Render and compare: original vs translated scene side by side.

This script:
  1. Renders N views from the original point_cloud.ply
  2. Renders the same N views from translated.ply
  3. Saves side-by-side comparison images

Usage:
    python render_compare.py \
        --original_ply ./output/model/point_cloud/iteration_7000/point_cloud.ply \
        --translated_ply ./output/translated/translated.ply \
        --source_path ./data/counter \
        --output_dir ./output/comparison \
        --gs_dir ./gaussian-splatting \
        --num_views 10
"""

import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path
from PIL import Image
import numpy as np


def copy_model_with_ply(ply_path: str, base_model_path: str, tmp_dir: str, iteration: int = 30000):
    """
    Create a temporary model directory with the given PLY file,
    copying cfg_args from base_model_path so the renderer knows the settings.
    """
    ply_path       = os.path.abspath(ply_path)
    base_model_path = os.path.abspath(base_model_path)
    tmp_dir        = os.path.abspath(tmp_dir)

    ply_dest_dir = os.path.join(tmp_dir, "point_cloud", f"iteration_{iteration}")
    os.makedirs(ply_dest_dir, exist_ok=True)
    shutil.copy(ply_path, os.path.join(ply_dest_dir, "point_cloud.ply"))

    # Copy cfg_args so renderer knows sh_degree etc.
    cfg_src = os.path.join(base_model_path, "cfg_args")
    if os.path.exists(cfg_src):
        shutil.copy(cfg_src, tmp_dir)
    else:
        print(f"[Render] Warning: cfg_args not found at {cfg_src}")

    return tmp_dir


def render_model(model_path: str, source_path: str, gs_dir: str, output_tag: str):
    """
    Run gaussian-splatting render.py on a model directory.
    Returns the path where renders are saved.
    """
    model_path  = os.path.abspath(model_path)
    source_path = os.path.abspath(source_path)
    gs_dir      = os.path.abspath(gs_dir)

    render_script = os.path.join(gs_dir, "render.py")
    cmd = [
        sys.executable, render_script,
        "-m", model_path,
        "-s", source_path,
        "--skip_test",
    ]
    print(f"[Render] Rendering {output_tag}:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=gs_dir)

    # 3DGS saves renders to: model_path/train/ours_XXXXX/renders/
    render_dirs = sorted(Path(model_path).glob("train/ours_*/renders"))
    if not render_dirs:
        raise FileNotFoundError(f"No renders found under {model_path}/train/")
    return str(render_dirs[-1])


def make_comparison(orig_renders_dir: str, trans_renders_dir: str,
                    output_dir: str, num_views: int = 10):
    """
    Create side-by-side comparison images: original (left) | translated (right).
    """
    os.makedirs(output_dir, exist_ok=True)

    orig_images  = sorted(Path(orig_renders_dir).glob("*.png"))
    trans_images = sorted(Path(trans_renders_dir).glob("*.png"))

    if not orig_images:
        orig_images  = sorted(Path(orig_renders_dir).glob("*.jpg"))
        trans_images = sorted(Path(trans_renders_dir).glob("*.jpg"))

    # Evenly sample num_views from available images
    total = min(len(orig_images), len(trans_images))
    if total == 0:
        raise FileNotFoundError("No rendered images found.")

    indices = np.linspace(0, total - 1, min(num_views, total), dtype=int)
    saved = []

    for i, idx in enumerate(indices):
        orig_img  = Image.open(orig_images[idx]).convert("RGB")
        trans_img = Image.open(trans_images[idx]).convert("RGB")

        # Resize to same height if different
        h = min(orig_img.height, trans_img.height)
        w = int(orig_img.width * h / orig_img.height)
        orig_img  = orig_img.resize((w, h), Image.LANCZOS)
        trans_img = trans_img.resize((w, h), Image.LANCZOS)

        # Add labels
        from PIL import ImageDraw, ImageFont
        def add_label(img, text):
            img = img.copy()
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, img.width, 36], fill=(0, 0, 0))
            draw.text((10, 8), text, fill=(255, 255, 255))
            return img

        orig_labeled  = add_label(orig_img,  f"ORIGINAL  |  view {idx+1}")
        trans_labeled = add_label(trans_img, f"TRANSLATED  |  view {idx+1}")

        # Separator line
        sep = Image.new("RGB", (4, h + 36), (255, 80, 80))

        # Stitch side by side
        comparison = Image.new("RGB", (orig_labeled.width + 4 + trans_labeled.width, h + 36))
        comparison.paste(orig_labeled,  (0, 0))
        comparison.paste(sep,           (orig_labeled.width, 0))
        comparison.paste(trans_labeled, (orig_labeled.width + 4, 0))

        out_path = os.path.join(output_dir, f"compare_{i+1:03d}_view{idx+1:04d}.png")
        comparison.save(out_path)
        saved.append(out_path)
        print(f"[Compare] Saved: {out_path}")

    # Also make a grid of all comparisons
    make_grid(saved, os.path.join(output_dir, "comparison_grid.png"))
    return saved


def make_grid(image_paths: list, output_path: str, cols: int = 2):
    """Arrange comparison images into a grid."""
    if not image_paths:
        return
    images = [Image.open(p) for p in image_paths]
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (w * cols, h * rows), (40, 40, 40))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(img, (c * w, r * h))
    grid.save(output_path)
    print(f"[Grid] Saved grid: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Render and compare original vs translated scene")
    parser.add_argument("--original_ply", required=True,
                        help="Path to original point_cloud.ply")
    parser.add_argument("--translated_ply", required=True,
                        help="Path to translated.ply (from step3_translate.py)")
    parser.add_argument("--source_path", required=True,
                        help="Dataset path (for camera poses)")
    parser.add_argument("--output_dir", required=True,
                        help="Where to save comparison images")
    parser.add_argument("--gs_dir", default="./gaussian-splatting",
                        help="Path to gaussian-splatting repo")
    parser.add_argument("--num_views", type=int, default=10,
                        help="Number of views to compare (default: 10)")
    parser.add_argument("--base_model_path", default=None,
                        help="Model path to copy cfg_args from (defaults to parent of original_ply)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Infer base model path from original ply location if not given
    # e.g. output/model/point_cloud/iteration_7000/point_cloud.ply -> output/model
    if args.base_model_path is None:
        args.base_model_path = str(Path(args.original_ply).parents[2])
    print(f"[Compare] Base model path: {args.base_model_path}")

    # ── Render original ────────────────────────────────────
    print("\n=== Rendering ORIGINAL scene ===")
    orig_tmp = os.path.join(args.output_dir, "tmp_original")
    copy_model_with_ply(args.original_ply, args.base_model_path, orig_tmp)
    orig_renders = render_model(orig_tmp, args.source_path, args.gs_dir, "original")

    # ── Render translated ──────────────────────────────────
    print("\n=== Rendering TRANSLATED scene ===")
    trans_tmp = os.path.join(args.output_dir, "tmp_translated")
    copy_model_with_ply(args.translated_ply, args.base_model_path, trans_tmp)
    trans_renders = render_model(trans_tmp, args.source_path, args.gs_dir, "translated")

    # ── Make comparisons ───────────────────────────────────
    print("\n=== Creating comparison images ===")
    comparisons_dir = os.path.join(args.output_dir, "comparisons")
    saved = make_comparison(orig_renders, trans_renders, comparisons_dir, args.num_views)

    print(f"\n{'='*50}")
    print(f"DONE — {len(saved)} comparison images saved")
    print(f"  Individual views : {comparisons_dir}/")
    print(f"  Full grid        : {comparisons_dir}/comparison_grid.png")


if __name__ == "__main__":
    main()