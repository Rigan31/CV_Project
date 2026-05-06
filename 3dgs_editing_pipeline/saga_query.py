"""
SAGA Query Script: Given a 2D point on an image, extract the 3D Gaussian mask.

Usage:
    python saga_query.py \
        --model_path ./output/model \
        --feature_model_path ./output/model \
        --source_path ./data/counter \
        --saga_dir ./SegAnyGAussians \
        --query_image DSCF5857.JPG \
        --query_x 320 --query_y 240 \
        --iteration 7000 \
        --output_mask ./output/saga/mask_3d.pt
"""

import argparse
import os
import sys
import glob
import torch
import numpy as np
import torch.nn.functional as F


def load_colmap_cameras(sparse_path):
    """Load cameras and images from COLMAP binary files."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'SegAnyGAussians'))
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    # Try binary first, then text
    try:
        cameras_extrinsic = read_extrinsics_binary(os.path.join(sparse_path, "images.bin"))
        cameras_intrinsic = read_intrinsics_binary(os.path.join(sparse_path, "cameras.bin"))
    except:
        cameras_extrinsic = read_extrinsics_text(os.path.join(sparse_path, "images.txt"))
        cameras_intrinsic = read_intrinsics_text(os.path.join(sparse_path, "cameras.txt"))

    return cameras_extrinsic, cameras_intrinsic


def get_camera_for_image(cameras_extrinsic, cameras_intrinsic, query_image_name):
    """Find the camera extrinsics/intrinsics for a given image name."""
    for img_id, img_data in cameras_extrinsic.items():
        if query_image_name in img_data.name or img_data.name in query_image_name:
            cam_id = img_data.camera_id
            intr = cameras_intrinsic[cam_id]
            return img_data, intr
    # fallback: return first camera
    print(f"[Query] Warning: '{query_image_name}' not found, using first camera")
    first = list(cameras_extrinsic.values())[0]
    return first, cameras_intrinsic[first.camera_id]


def qvec2rotmat(qvec):
    """Convert quaternion to rotation matrix."""
    return np.array([
        [1 - 2*qvec[2]**2 - 2*qvec[3]**2,
             2*qvec[1]*qvec[2] - 2*qvec[0]*qvec[3],
             2*qvec[3]*qvec[1] + 2*qvec[0]*qvec[2]],
        [2*qvec[1]*qvec[2] + 2*qvec[0]*qvec[3],
             1 - 2*qvec[1]**2 - 2*qvec[3]**2,
             2*qvec[2]*qvec[3] - 2*qvec[0]*qvec[1]],
        [2*qvec[3]*qvec[1] - 2*qvec[0]*qvec[2],
             2*qvec[2]*qvec[3] + 2*qvec[0]*qvec[1],
             1 - 2*qvec[1]**2 - 2*qvec[2]**2]])


def project_gaussians(xyz, R, T, fx, fy, cx, cy, device):
    """Project 3D Gaussian centers to 2D image coordinates."""
    xyz_t = torch.tensor(xyz, dtype=torch.float32, device=device)
    R_t = torch.tensor(R, dtype=torch.float32, device=device)
    T_t = torch.tensor(T, dtype=torch.float32, device=device)

    # World to camera
    xyz_cam = (R_t @ xyz_t.T).T + T_t  # [N, 3]

    z = xyz_cam[:, 2]
    valid = z > 0.1

    u = fx * xyz_cam[:, 0] / z.clamp(min=1e-6) + cx
    v = fy * xyz_cam[:, 1] / z.clamp(min=1e-6) + cy

    return u, v, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--feature_model_path", required=True)
    parser.add_argument("--source_path", required=True)
    parser.add_argument("--saga_dir", required=True)
    parser.add_argument("--query_image", required=True)
    parser.add_argument("--query_x", type=int, required=True)
    parser.add_argument("--query_y", type=int, required=True)
    parser.add_argument("--iteration", type=int, default=7000)
    parser.add_argument("--output_mask", default="./output/saga/mask_3d.pt")
    parser.add_argument("--top_k", type=int, default=20,
                        help="Number of seed Gaussians nearest to query pixel")
    parser.add_argument("--sim_threshold", type=float, default=0.8,
                        help="Cosine similarity threshold (0-1, higher=stricter)")
    args = parser.parse_args()

    saga_dir           = os.path.abspath(args.saga_dir)
    model_path         = os.path.abspath(args.model_path)
    feature_model_path = os.path.abspath(args.feature_model_path)
    source_path        = os.path.abspath(args.source_path)
    output_mask        = os.path.abspath(args.output_mask)

    sys.path.insert(0, saga_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Query] Device: {device}")

    # ── Load 3DGS Gaussians ────────────────────────────────
    ply_path = os.path.join(model_path, "point_cloud",
                            f"iteration_{args.iteration}", "point_cloud.ply")
    print(f"[Query] Loading Gaussians: {ply_path}")
    from scene.gaussian_model import GaussianModel
    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(ply_path)
    xyz = gaussians.get_xyz.detach()
    print(f"[Query] Loaded {xyz.shape[0]} Gaussians")

    # ── Load feature Gaussians ─────────────────────────────
    candidates = glob.glob(os.path.join(feature_model_path, "point_cloud",
                                        "iteration_*", "contrastive_feature_point_cloud.ply"))
    if not candidates:
        raise FileNotFoundError(f"No contrastive_feature_point_cloud.ply found under {feature_model_path}")
    feature_ply = sorted(candidates)[-1]
    print(f"[Query] Loading feature PLY: {feature_ply}")

    from scene.gaussian_model_ff import FeatureGaussianModel
    feature_gaussians = FeatureGaussianModel(feature_dim=32)
    feature_gaussians.load_ply(feature_ply)
    features = feature_gaussians.get_features.detach()  # [N, 32]
    print(f"[Query] Feature shape: {features.shape}")

    # ── Load COLMAP cameras ────────────────────────────────
    sparse_path = os.path.join(source_path, "sparse", "0")
    if not os.path.exists(sparse_path):
        sparse_path = os.path.join(source_path, "sparse")
    print(f"[Query] Loading cameras from {sparse_path}")

    cam_extr, cam_intr = load_colmap_cameras(sparse_path)
    img_data, intr = get_camera_for_image(cam_extr, cam_intr, args.query_image)
    print(f"[Query] Using image: {img_data.name}")

    # Build R, T
    R = qvec2rotmat(img_data.qvec)
    T = img_data.tvec

    # Get focal lengths and principal point
    if intr.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        fx = fy = intr.params[0]
        cx = intr.params[1]
        cy = intr.params[2]
    elif intr.model in ("PINHOLE",):
        fx = intr.params[0]
        fy = intr.params[1]
        cx = intr.params[2]
        cy = intr.params[3]
    else:
        # Fallback
        fx = fy = intr.params[0]
        cx = intr.width / 2
        cy = intr.height / 2

    # Account for 3DGS downscaling (images_2 = half res)
    scale = intr.width / 1600.0  # 3DGS rescales to 1.6K
    scale = max(scale, 1.0)
    fx /= scale; fy /= scale; cx /= scale; cy /= scale
    qx = args.query_x / scale
    qy = args.query_y / scale

    print(f"[Query] Camera: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    print(f"[Query] Query pixel (scaled): ({qx:.1f}, {qy:.1f})")

    # ── Project Gaussians → find nearest to query point ───
    u, v, valid = project_gaussians(xyz.cpu().numpy(), R, T, fx, fy, cx, cy, device)

    dist = torch.sqrt((u - qx)**2 + (v - qy)**2)
    dist[~valid] = 1e9

    k = min(args.top_k, valid.sum().item())
    seed_idx = torch.topk(dist, k, largest=False).indices
    print(f"[Query] Found {k} seed Gaussians near pixel ({args.query_x}, {args.query_y})")
    print(f"[Query] Nearest Gaussian distance: {dist[seed_idx[0]]:.1f} pixels")

    # ── Compute cosine similarity ──────────────────────────
    query_feat = features[seed_idx].mean(dim=0)          # [32]
    feat_norm  = F.normalize(features, dim=1)             # [N, 32]
    query_norm = F.normalize(query_feat.unsqueeze(0), dim=1)  # [1, 32]
    similarity = (feat_norm @ query_norm.T).squeeze()     # [N]

    # Use seed similarity as reference for threshold
    seed_sim = similarity[seed_idx]
    threshold = seed_sim.min().item() * args.sim_threshold
    threshold = max(threshold, 0.3)  # floor

    mask = similarity >= threshold
    print(f"[Query] Threshold: {threshold:.3f}")
    print(f"[Query] Mask: {mask.sum().item()} / {mask.shape[0]} Gaussians selected")

    # ── Save ───────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_mask), exist_ok=True)
    torch.save(mask.cpu(), output_mask)
    print(f"\n[Query] Mask saved → {output_mask}")
    print(f"Next step:")
    print(f"  python ./3dgs_editing_pipeline/step3_translate.py \\")
    print(f"    --ply_path {ply_path} \\")
    print(f"    --mask_path {output_mask} \\")
    print(f"    --output_dir ./output/translated \\")
    print(f"    --dx 1.0 --dy 0.0 --dz 0.0")


if __name__ == "__main__":
    main()