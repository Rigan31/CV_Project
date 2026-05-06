"""
Step 1: Train 3D Gaussian Splatting model on your multi-view images.

Usage:
    python step1_train.py --source_path /path/to/images --output_path /path/to/output

Prerequisites:
    - Clone gaussian-splatting: git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive
    - Install deps: pip install -r requirements.txt
    - Run COLMAP on your images first (or use the colmap_helper below)
"""

import subprocess
import argparse
import os
import sys


def run_colmap(image_dir: str, output_dir: str):
    """
    Run COLMAP to estimate camera poses from images.
    Assumes COLMAP is installed on the system.
    """
    db_path = os.path.join(output_dir, "database.db")
    sparse_dir = os.path.join(output_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)

    print("[COLMAP] Running feature extraction...")
    subprocess.run([
        "colmap", "feature_extractor",
        "--database_path", db_path,
        "--image_path", image_dir,
        "--ImageReader.single_camera", "1",
    ], check=True)

    print("[COLMAP] Running feature matching...")
    subprocess.run([
        "colmap", "exhaustive_matcher",
        "--database_path", db_path,
    ], check=True)

    print("[COLMAP] Running sparse reconstruction (mapper)...")
    subprocess.run([
        "colmap", "mapper",
        "--database_path", db_path,
        "--image_path", image_dir,
        "--output_path", sparse_dir,
    ], check=True)

    print("[COLMAP] Converting to TXT format...")
    subprocess.run([
        "colmap", "model_converter",
        "--input_path", os.path.join(sparse_dir, "0"),
        "--output_path", os.path.join(sparse_dir, "0"),
        "--output_type", "TXT",
    ], check=True)

    print(f"[COLMAP] Done. Sparse model saved to: {sparse_dir}")


def train_3dgs(source_path: str, model_path: str, iterations: int = 30000, gaussian_splatting_dir: str = "./gaussian-splatting"):
    """
    Train 3DGS model.
    source_path: path to COLMAP-preprocessed dataset (contains images/ and sparse/)
    model_path:  where to save the trained .ply and checkpoints
    """
    # Resolve everything to absolute paths so subprocess cwd changes don't break anything
    gaussian_splatting_dir = os.path.abspath(gaussian_splatting_dir)
    source_path = os.path.abspath(source_path)
    model_path = os.path.abspath(model_path)

    train_script = os.path.join(gaussian_splatting_dir, "train.py")
    if not os.path.exists(train_script):
        raise FileNotFoundError(
            f"train.py not found at {train_script}. "
            "Please clone gaussian-splatting repo: "
            "git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive"
        )

    os.makedirs(model_path, exist_ok=True)
    cmd = [
        sys.executable, train_script,
        "-s", source_path,
        "-m", model_path,
        "--iterations", str(iterations),
    ]
    print(f"[3DGS] Training with command:\n  {' '.join(cmd)}")
    # cwd set to gaussian_splatting_dir so relative imports inside train.py work correctly
    subprocess.run(cmd, check=True, cwd=gaussian_splatting_dir)
    print(f"[3DGS] Training complete. Model saved to: {model_path}")


def main():
    parser = argparse.ArgumentParser(description="Step 1: Train 3DGS model")
    parser.add_argument("--source_path", required=True,
                        help="Path to dataset folder (should contain images/ and sparse/ from COLMAP)")
    parser.add_argument("--model_path", required=True,
                        help="Where to save the trained 3DGS model")
    parser.add_argument("--iterations", type=int, default=30000,
                        help="Number of training iterations (default: 30000)")
    parser.add_argument("--gs_dir", default="./gaussian-splatting",
                        help="Path to the gaussian-splatting repo clone")
    parser.add_argument("--run_colmap", action="store_true",
                        help="If set, run COLMAP on source_path/images/ first")
    args = parser.parse_args()

    if args.run_colmap:
        image_dir = os.path.join(args.source_path, "images")
        if not os.path.exists(image_dir):
            raise FileNotFoundError(f"Expected images at: {image_dir}")
        run_colmap(image_dir, args.source_path)

    train_3dgs(args.source_path, args.model_path, args.iterations, args.gs_dir)


if __name__ == "__main__":
    main()