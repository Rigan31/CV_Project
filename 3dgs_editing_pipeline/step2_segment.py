"""
Step 2: Segment 3D Gaussians using SAGA (Segment Any 3D Gaussians).

Usage:
    python step2_segment.py \
        --model_path ./output/model \
        --source_path ./data/counter \
        --saga_dir ./SegAnyGAussians \
        --output_path ./output/saga \
        --sam_checkpoint ./sam_vit_h_4b8939.pth \
        --query_image DSCF5857.JPG \
        --query_x 320 --query_y 240 \
        --iteration 7000
"""

import subprocess
import argparse
import os
import sys
import shutil


def run_saga_feature_training(
    model_path: str,
    source_path: str,
    saga_dir: str,
    output_path: str,
    sam_checkpoint: str,
    iteration: int = 7000,
    iterations: int = 10000,
):
    # Resolve ALL paths to absolute before subprocess changes cwd
    saga_dir       = os.path.abspath(saga_dir)
    model_path     = os.path.abspath(model_path)
    source_path    = os.path.abspath(source_path)
    output_path    = os.path.abspath(output_path)
    sam_checkpoint = os.path.abspath(sam_checkpoint)

    train_script = os.path.join(saga_dir, "train_contrastive_feature.py")
    if not os.path.exists(train_script):
        raise FileNotFoundError(
            f"train_contrastive_feature.py not found at {train_script}.\n"
            "Clone: git clone https://github.com/Jumpat/SegAnyGAussians"
        )

    # Copy SAM checkpoint into SAGA dir if not already there
    sam_dest = os.path.join(saga_dir, os.path.basename(sam_checkpoint))
    if not os.path.exists(sam_dest):
        print(f"[SAGA] Copying SAM checkpoint to SAGA dir: {sam_dest}")
        shutil.copy(sam_checkpoint, sam_dest)

    os.makedirs(output_path, exist_ok=True)

    cmd = [
        sys.executable, train_script,
        "--model_path", model_path,
        "-s", source_path,
        "--iteration", str(iteration),       # which 3DGS checkpoint iteration to load
        "--iterations", str(iterations),     # how many feature training iterations to run
        "--feature_model_path", output_path,
        "--target", "contrastive_feature",
        "--num_sampled_rays", "1000",
        "--feature_dim", "32",
        "--need_features",
        "--need_masks",
    ]
    print(f"[SAGA] Running feature training:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=saga_dir)
    print(f"[SAGA] Feature training complete. Output: {output_path}")


def query_segment(
    saga_dir: str,
    model_path: str,
    source_path: str,
    output_path: str,
    query_image: str,
    query_point_x: int,
    query_point_y: int,
    iteration: int = 7000,
):
    saga_dir    = os.path.abspath(saga_dir)
    model_path  = os.path.abspath(model_path)
    source_path = os.path.abspath(source_path)
    output_path = os.path.abspath(output_path)

    # Find the query script
    query_script = None
    for candidate in ["query_anything.py", "interactive_query.py", "query.py"]:
        path = os.path.join(saga_dir, candidate)
        if os.path.exists(path):
            query_script = path
            break
    if query_script is None:
        scripts = [f for f in os.listdir(saga_dir) if f.endswith(".py")]
        raise FileNotFoundError(
            f"Could not find a query script in {saga_dir}.\n"
            f"Available .py files: {scripts}"
        )

    cmd = [
        sys.executable, query_script,
        "--model_path", model_path,
        "--feature_model_path", output_path,
        "-s", source_path,
        "--iteration", str(iteration),
        "--query_image", query_image,
        "--query_point", str(query_point_x), str(query_point_y),
    ]
    print(f"[SAGA] Querying segment:\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=saga_dir)

    for candidate in ["mask_3d.pt", "seg_result.pt", "object_mask.pt"]:
        mask_path = os.path.join(output_path, candidate)
        if os.path.exists(mask_path):
            print(f"[SAGA] 3D mask saved to: {mask_path}")
            return mask_path

    print(f"[SAGA] Query done. Files in {output_path}:")
    for f in os.listdir(output_path):
        print(f"  {f}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Step 2: Segment 3D Gaussians with SAGA")
    parser.add_argument("--model_path", required=True,
                        help="Path to trained 3DGS model (from step1)")
    parser.add_argument("--source_path", required=True,
                        help="Path to dataset folder")
    parser.add_argument("--saga_dir", default="./SegAnyGAussians",
                        help="Path to SAGA repo clone")
    parser.add_argument("--output_path", required=True,
                        help="Where to save SAGA feature model outputs")
    parser.add_argument("--sam_checkpoint", default="./sam_vit_h_4b8939.pth",
                        help="Path to SAM checkpoint")
    parser.add_argument("--iteration", type=int, default=7000,
                        help="Which saved 3DGS iteration to load (check output/model/point_cloud/)")
    parser.add_argument("--iterations", type=int, default=10000,
                        help="SAGA feature training iterations")
    parser.add_argument("--query_image", default=None,
                        help="Image filename for object query (e.g. 'DSCF5857.JPG')")
    parser.add_argument("--query_x", type=int, default=None,
                        help="X pixel coordinate of query point")
    parser.add_argument("--query_y", type=int, default=None,
                        help="Y pixel coordinate of query point")
    args = parser.parse_args()

    run_saga_feature_training(
        model_path=args.model_path,
        source_path=args.source_path,
        saga_dir=args.saga_dir,
        output_path=args.output_path,
        sam_checkpoint=args.sam_checkpoint,
        iteration=args.iteration,
        iterations=args.iterations,
    )

    if args.query_image and args.query_x is not None and args.query_y is not None:
        mask_path = query_segment(
            saga_dir=args.saga_dir,
            model_path=args.model_path,
            source_path=args.source_path,
            output_path=args.output_path,
            query_image=args.query_image,
            query_point_x=args.query_x,
            query_point_y=args.query_y,
            iteration=args.iteration,
        )
        print(f"[SAGA] Mask saved to: {mask_path}")
    else:
        print(
            "\n[SAGA] Feature training done.\n"
            "Re-run with --query_image, --query_x, --query_y to segment a specific object."
        )


if __name__ == "__main__":
    main()