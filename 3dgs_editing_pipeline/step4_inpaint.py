"""
Step 4: Render background-only scene, inpaint with LaMa, then fine-tune Gaussians.

Usage:
    python step4_inpaint.py \
        --bg_ply_path ./output/translated/background_only.ply \
        --source_path ./data/counter \
        --output_dir ./output/inpainted \
        --gs_dir /absolute/path/to/gaussian-splatting \
        --lama_dir /absolute/path/to/lama \
        --lama_checkpoint /absolute/path/to/lama/big-lama \
        --finetune_iterations 2000
"""

import argparse
import os
import sys
import shutil
import numpy as np
import subprocess
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    raise ImportError("pip install Pillow")


def find_cfg_args(bg_ply_path: str) -> str:
    """Walk up directory tree from bg_ply_path to find cfg_args file."""
    search = os.path.abspath(bg_ply_path)
    for _ in range(8):
        search = os.path.dirname(search)
        candidate = os.path.join(search, "cfg_args")
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"cfg_args not found near {bg_ply_path}.\n"
        f"Make sure your model was trained with gaussian-splatting train.py."
    )


def render_background(bg_ply_path: str, source_path: str, render_output: str, gs_dir: str):
    # Resolve ALL paths to absolute
    bg_ply_path   = os.path.abspath(bg_ply_path)
    source_path   = os.path.abspath(source_path)
    render_output = os.path.abspath(render_output)
    gs_dir        = os.path.abspath(gs_dir)

    tmp_model    = os.path.join(render_output, "tmp_bg_model")
    ply_dest_dir = os.path.join(tmp_model, "point_cloud", "iteration_30000")
    os.makedirs(ply_dest_dir, exist_ok=True)
    shutil.copy(bg_ply_path, os.path.join(ply_dest_dir, "point_cloud.ply"))

    # Find and copy cfg_args
    cfg_src = find_cfg_args(bg_ply_path)
    shutil.copy(cfg_src, os.path.join(tmp_model, "cfg_args"))
    print(f"[Render] Copied cfg_args from: {cfg_src}")

    render_script = os.path.join(gs_dir, "render.py")
    cmd = [
        sys.executable, render_script,
        "-m", tmp_model,
        "-s", source_path,
        "--skip_test",
    ]
    print(f"[Render] Rendering background scene:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=gs_dir)

    # Find rendered output dir — 3DGS saves to train/ours_XXXXX/renders/
    render_dirs = sorted(Path(tmp_model).glob("train/ours_*/renders"))
    if render_dirs:
        rendered_dir = str(render_dirs[-1])
    else:
        rendered_dir = os.path.join(tmp_model, "train", "ours_30000", "renders")
    print(f"[Render] Renders saved to: {rendered_dir}")
    return rendered_dir, tmp_model


def compute_hole_masks(original_renders_dir, bg_renders_dir: str,
                       masks_output_dir: str, threshold: float = 0.05):
    os.makedirs(masks_output_dir, exist_ok=True)

    bg_images = sorted(Path(bg_renders_dir).glob("*.png"))
    if not bg_images:
        bg_images = sorted(Path(bg_renders_dir).glob("*.jpg"))

    if not bg_images:
        raise FileNotFoundError(f"No rendered images found in {bg_renders_dir}")

    mask_paths = []

    if original_renders_dir and os.path.exists(original_renders_dir):
        orig_images = sorted(Path(original_renders_dir).glob("*.png"))
        if not orig_images:
            orig_images = sorted(Path(original_renders_dir).glob("*.jpg"))
        pairs = list(zip(orig_images, bg_images))
    else:
        pairs = [(None, bg) for bg in bg_images]

    for orig_path, bg_path in pairs:
        bg_img = np.array(Image.open(bg_path).convert("RGB")).astype(float) / 255.0

        if orig_path is not None:
            orig_img = np.array(Image.open(orig_path).convert("RGB")).astype(float) / 255.0
            diff = np.abs(orig_img - bg_img).mean(axis=2)
            mask = (diff > threshold).astype(np.uint8) * 255
        else:
            intensity = bg_img.mean(axis=2)
            mask = (intensity < 0.02).astype(np.uint8) * 255

        mask_name = bg_path.stem + "_mask.png"
        mask_path = os.path.join(masks_output_dir, mask_name)
        Image.fromarray(mask).save(mask_path)
        mask_paths.append(mask_path)

    print(f"[Mask] Generated {len(mask_paths)} hole masks -> {masks_output_dir}")
    return mask_paths


def prepare_lama_input(bg_renders_dir: str, masks_dir: str, lama_input_dir: str):
    os.makedirs(lama_input_dir, exist_ok=True)

    bg_images = sorted(Path(bg_renders_dir).glob("*.png"))
    masks = sorted(Path(masks_dir).glob("*_mask.png"))

    if not bg_images:
        raise FileNotFoundError(f"No background renders found in {bg_renders_dir}")

    for bg_img, mask in zip(bg_images, masks):
        base_name = bg_img.stem
        shutil.copy(str(bg_img), os.path.join(lama_input_dir, f"{base_name}.png"))
        shutil.copy(str(mask),   os.path.join(lama_input_dir, f"{base_name}_mask001.png"))

    print(f"[LaMa] Prepared {len(bg_images)} image-mask pairs in {lama_input_dir}")


def run_lama(lama_dir: str, lama_input_dir: str, lama_output_dir: str, lama_checkpoint: str):
    lama_dir        = os.path.abspath(lama_dir)
    lama_input_dir  = os.path.abspath(lama_input_dir)
    lama_output_dir = os.path.abspath(lama_output_dir)
    lama_checkpoint = os.path.abspath(lama_checkpoint)

    os.makedirs(lama_output_dir, exist_ok=True)
    predict_script = os.path.join(lama_dir, "bin", "predict.py")

    if not os.path.exists(predict_script):
        raise FileNotFoundError(
            f"LaMa predict.py not found at {predict_script}.\n"
            "Clone: git clone https://github.com/advimman/lama"
        )

    cmd = [
        sys.executable, predict_script,
        f"model.path={lama_checkpoint}",
        f"indir={lama_input_dir}",
        f"outdir={lama_output_dir}",
    ]
    print(f"[LaMa] Running inpainting:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=lama_dir)
    print(f"[LaMa] Inpainting complete -> {lama_output_dir}")


def prepare_finetune_dataset(source_path: str, inpainted_dir: str, finetune_dataset_dir: str):
    source_path          = os.path.abspath(source_path)
    inpainted_dir        = os.path.abspath(inpainted_dir)
    finetune_dataset_dir = os.path.abspath(finetune_dataset_dir)

    os.makedirs(finetune_dataset_dir, exist_ok=True)

    sparse_src = os.path.join(source_path, "sparse")
    sparse_dst = os.path.join(finetune_dataset_dir, "sparse")
    if os.path.exists(sparse_src) and not os.path.exists(sparse_dst):
        shutil.copytree(sparse_src, sparse_dst)

    images_dst = os.path.join(finetune_dataset_dir, "images")
    if os.path.exists(images_dst):
        shutil.rmtree(images_dst)
    os.makedirs(images_dst, exist_ok=True)

    inpainted_images = sorted(Path(inpainted_dir).glob("*.png"))
    if not inpainted_images:
        inpainted_images = sorted(Path(inpainted_dir).glob("*.jpg"))

    orig_images = sorted(Path(source_path, "images").glob("*"))
    for i, inpainted in enumerate(inpainted_images):
        dest_name = orig_images[i].name if i < len(orig_images) else inpainted.name
        shutil.copy(str(inpainted), os.path.join(images_dst, dest_name))

    print(f"[Finetune] Prepared {len(inpainted_images)} inpainted images at: {finetune_dataset_dir}")
    return finetune_dataset_dir


def finetune_gaussians(bg_ply_path: str, finetune_dataset_dir: str,
                       output_model_dir: str, gs_dir: str, iterations: int = 2000):
    gs_dir               = os.path.abspath(gs_dir)
    bg_ply_path          = os.path.abspath(bg_ply_path)
    finetune_dataset_dir = os.path.abspath(finetune_dataset_dir)
    output_model_dir     = os.path.abspath(output_model_dir)

    train_script = os.path.join(gs_dir, "train.py")
    os.makedirs(output_model_dir, exist_ok=True)

    cmd = [
        sys.executable, train_script,
        "-s", finetune_dataset_dir,
        "-m", output_model_dir,
        "--iterations", str(iterations),
    ]
    print(f"[Finetune] Fine-tuning Gaussians:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=gs_dir)
    print(f"[Finetune] Done. Refined model: {output_model_dir}")


def main():
    parser = argparse.ArgumentParser(description="Step 4: Inpaint gap and fine-tune Gaussians")
    parser.add_argument("--bg_ply_path", required=True,
                        help="Path to background_only.ply (from step3)")
    parser.add_argument("--source_path", required=True,
                        help="Original dataset folder")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory")
    parser.add_argument("--gs_dir", default="./gaussian-splatting")
    parser.add_argument("--lama_dir", default="./lama")
    parser.add_argument("--lama_checkpoint", default="./lama/big-lama")
    parser.add_argument("--original_renders_dir", default=None,
                        help="Optional: original scene renders for better hole masks")
    parser.add_argument("--finetune_iterations", type=int, default=2000)
    parser.add_argument("--skip_finetune", action="store_true")
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("\n=== Stage 1: Rendering background scene ===")
    bg_renders_dir, tmp_model = render_background(
        bg_ply_path=args.bg_ply_path,
        source_path=args.source_path,
        render_output=output_dir,
        gs_dir=args.gs_dir,
    )

    print("\n=== Stage 2: Computing hole masks ===")
    masks_dir = os.path.join(output_dir, "hole_masks")
    compute_hole_masks(
        original_renders_dir=args.original_renders_dir,
        bg_renders_dir=bg_renders_dir,
        masks_output_dir=masks_dir,
    )

    print("\n=== Stage 3: LaMa inpainting ===")
    lama_input_dir  = os.path.join(output_dir, "lama_input")
    lama_output_dir = os.path.join(output_dir, "lama_output")
    prepare_lama_input(bg_renders_dir, masks_dir, lama_input_dir)
    run_lama(args.lama_dir, lama_input_dir, lama_output_dir, args.lama_checkpoint)

    if not args.skip_finetune:
        print("\n=== Stage 4: Fine-tuning Gaussians on inpainted images ===")
        finetune_dataset = os.path.join(output_dir, "finetune_dataset")
        prepare_finetune_dataset(args.source_path, lama_output_dir, finetune_dataset)
        finetune_model = os.path.join(output_dir, "finetuned_model")
        finetune_gaussians(
            bg_ply_path=args.bg_ply_path,
            finetune_dataset_dir=finetune_dataset,
            output_model_dir=finetune_model,
            gs_dir=args.gs_dir,
            iterations=args.finetune_iterations,
        )
        print(f"\n[Done] Final model: {finetune_model}")
    else:
        print(f"\n[Done] Inpainted images: {lama_output_dir}")


if __name__ == "__main__":
    main()