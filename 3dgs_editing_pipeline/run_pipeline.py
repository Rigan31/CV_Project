"""
run_pipeline.py — Full end-to-end pipeline for Interactive 3D Scene Editing
via Segmented Gaussian Splatting (translation only, no rotation).

Pipeline:
  Step 1: Train 3DGS on your images
  Step 2: Segment the target object (SAGA)   [optional if using bbox/sphere selection]
  Step 3: Translate selected Gaussians
  Step 4: Inpaint the gap with LaMa + fine-tune

QUICK START — Hardcoded demo (tractor in a garden scene):
  python run_pipeline.py \
    --mode full \
    --source_path ./data/garden \
    --workspace ./output/garden_edit \
    --select_mode sphere \
    --sphere_center 0.1 0.0 0.05 \
    --sphere_radius 0.3 \
    --dx 1.0 --dy 0.0 --dz 0.0

SAGA-based selection:
  python run_pipeline.py \
    --mode full \
    --source_path ./data/garden \
    --workspace ./output/garden_edit \
    --select_mode saga \
    --query_image frame_0001.jpg \
    --query_x 320 --query_y 240 \
    --dx 1.0 --dy 0.0 --dz 0.0
"""

import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path

# ─────────────────────────────────────────────────────────
# Paths to cloned repos (edit these if needed)
# ─────────────────────────────────────────────────────────
GS_DIR = "./gaussian-splatting"
SAGA_DIR = "./SegAnyGAussians"
LAMA_DIR = "./lama"
SAM_CHECKPOINT = "./sam_vit_h_4b8939.pth"
LAMA_CHECKPOINT = "./lama/big-lama"


def step_train(source_path, model_path, iterations):
    print("\n" + "="*60)
    print("STEP 1: Training 3DGS")
    print("="*60)
    subprocess.run([
        sys.executable, "step1_train.py",
        "--source_path", source_path,
        "--model_path", model_path,
        "--iterations", str(iterations),
        "--gs_dir", GS_DIR,
    ], check=True)
    return model_path


def step_segment_saga(model_path, source_path, saga_output, query_image, query_x, query_y):
    print("\n" + "="*60)
    print("STEP 2: Segmenting with SAGA")
    print("="*60)
    subprocess.run([
        sys.executable, "step2_segment.py",
        "--model_path", model_path,
        "--source_path", source_path,
        "--saga_dir", SAGA_DIR,
        "--output_path", saga_output,
        "--sam_checkpoint", SAM_CHECKPOINT,
        "--query_image", query_image,
        "--query_x", str(query_x),
        "--query_y", str(query_y),
    ], check=True)
    mask_path = os.path.join(saga_output, "mask_3d.pt")
    return mask_path


def step_translate(ply_path, output_dir, select_mode, dx, dy, dz,
                   mask_path=None, bbox=None, sphere=None):
    print("\n" + "="*60)
    print("STEP 3: Translating selected Gaussians")
    print("="*60)

    cmd = [
        sys.executable, "step3_translate.py",
        "--ply_path", ply_path,
        "--output_dir", output_dir,
        "--dx", str(dx),
        "--dy", str(dy),
        "--dz", str(dz),
    ]

    if select_mode == "saga":
        cmd += ["--mask_path", mask_path]
    elif select_mode == "bbox":
        cmd += ["--bbox"] + [str(v) for v in bbox]
    elif select_mode == "sphere":
        cmd += ["--sphere"] + [str(v) for v in sphere]

    subprocess.run(cmd, check=True)

    bg_ply = os.path.join(output_dir, "background_only.ply")
    translated_ply = os.path.join(output_dir, "translated.ply")
    return bg_ply, translated_ply


def step_inpaint(bg_ply_path, source_path, output_dir, finetune_iterations):
    print("\n" + "="*60)
    print("STEP 4: Inpainting and fine-tuning")
    print("="*60)
    subprocess.run([
        sys.executable, "step4_inpaint.py",
        "--bg_ply_path", bg_ply_path,
        "--source_path", source_path,
        "--output_dir", output_dir,
        "--gs_dir", GS_DIR,
        "--lama_dir", LAMA_DIR,
        "--lama_checkpoint", LAMA_CHECKPOINT,
        "--finetune_iterations", str(finetune_iterations),
    ], check=True)


def find_ply(model_path):
    """Find the trained point_cloud.ply in model_path."""
    # 3DGS saves PLY at: model_path/point_cloud/iteration_XXXXX/point_cloud.ply
    candidates = sorted(Path(model_path).glob("point_cloud/iteration_*/point_cloud.ply"))
    if not candidates:
        raise FileNotFoundError(f"No point_cloud.ply found under {model_path}")
    # Pick the last (highest iteration)
    return str(candidates[-1])


def main():
    parser = argparse.ArgumentParser(
        description="Full 3DGS editing pipeline: train → segment → translate → inpaint"
    )
    parser.add_argument("--mode", choices=["full", "translate_only", "inpaint_only"],
                        default="full",
                        help="Which stages to run")

    # Paths
    parser.add_argument("--source_path", required=True,
                        help="Dataset path (COLMAP-ready, with images/ and sparse/)")
    parser.add_argument("--workspace", required=True,
                        help="Output workspace directory")

    # Training
    parser.add_argument("--train_iterations", type=int, default=30000)

    # Object selection
    parser.add_argument("--select_mode", choices=["saga", "bbox", "sphere"],
                        default="sphere",
                        help="How to select the object to translate")

    # SAGA options
    parser.add_argument("--query_image", default=None,
                        help="Image filename for SAGA query (e.g. frame_0001.jpg)")
    parser.add_argument("--query_x", type=int, default=None)
    parser.add_argument("--query_y", type=int, default=None)

    # BBox selection
    parser.add_argument("--bbox_min", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Bounding box min corner")
    parser.add_argument("--bbox_max", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Bounding box max corner")

    # Sphere selection
    parser.add_argument("--sphere_center", nargs=3, type=float, metavar=("CX", "CY", "CZ"),
                        default=[0.0, 0.0, 0.0],
                        help="Sphere center for object selection")
    parser.add_argument("--sphere_radius", type=float, default=0.3,
                        help="Sphere radius for object selection")

    # Translation
    parser.add_argument("--dx", type=float, default=1.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--dz", type=float, default=0.0)

    # Inpainting
    parser.add_argument("--finetune_iterations", type=int, default=2000)

    args = parser.parse_args()

    # Create workspace structure
    model_dir = os.path.join(args.workspace, "3dgs_model")
    saga_dir = os.path.join(args.workspace, "saga_output")
    translate_dir = os.path.join(args.workspace, "translated")
    inpaint_dir = os.path.join(args.workspace, "inpainting")

    # ── Step 1: Train ──────────────────────────────────────
    if args.mode == "full":
        step_train(args.source_path, model_dir, args.train_iterations)
    else:
        if not os.path.exists(model_dir):
            raise FileNotFoundError(
                f"Model not found at {model_dir}. Run with --mode full first, "
                "or make sure your trained model is at this path."
            )

    ply_path = find_ply(model_dir)
    print(f"\n[Pipeline] Using PLY: {ply_path}")

    # ── Step 2: Segment ────────────────────────────────────
    mask_path = None
    if args.mode in ("full",) and args.select_mode == "saga":
        if not all([args.query_image, args.query_x is not None, args.query_y is not None]):
            parser.error("--select_mode saga requires --query_image, --query_x, --query_y")
        mask_path = step_segment_saga(
            model_path=model_dir,
            source_path=args.source_path,
            saga_output=saga_dir,
            query_image=args.query_image,
            query_x=args.query_x,
            query_y=args.query_y,
        )

    # ── Step 3: Translate ──────────────────────────────────
    if args.mode in ("full", "translate_only"):
        bbox = None
        sphere = None

        if args.select_mode == "bbox":
            if not (args.bbox_min and args.bbox_max):
                parser.error("--select_mode bbox requires --bbox_min and --bbox_max")
            bbox = args.bbox_min + args.bbox_max
        elif args.select_mode == "sphere":
            sphere = args.sphere_center + [args.sphere_radius]

        bg_ply, translated_ply = step_translate(
            ply_path=ply_path,
            output_dir=translate_dir,
            select_mode=args.select_mode,
            dx=args.dx, dy=args.dy, dz=args.dz,
            mask_path=mask_path,
            bbox=bbox,
            sphere=sphere,
        )
    else:
        bg_ply = os.path.join(translate_dir, "background_only.ply")
        translated_ply = os.path.join(translate_dir, "translated.ply")

    # ── Step 4: Inpaint ────────────────────────────────────
    if args.mode in ("full", "inpaint_only"):
        step_inpaint(
            bg_ply_path=bg_ply,
            source_path=args.source_path,
            output_dir=inpaint_dir,
            finetune_iterations=args.finetune_iterations,
        )

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"  Workspace      : {args.workspace}")
    print(f"  Trained model  : {model_dir}")
    print(f"  Translated PLY : {translated_ply}")
    print(f"  Background PLY : {bg_ply}")
    print(f"  Inpaint output : {inpaint_dir}")
    print()
    print("To view results, use the SIBR viewer from gaussian-splatting:")
    print(f"  ./SIBR_viewers/bin/SIBR_gaussianViewer_app -m {model_dir}")


if __name__ == "__main__":
    main()