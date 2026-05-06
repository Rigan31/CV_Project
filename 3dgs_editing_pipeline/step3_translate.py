"""
Step 3: Translate a selected group of 3D Gaussians by (dx, dy, dz).

This script:
  1. Loads a trained 3DGS .ply file
  2. Loads a 3D mask (boolean tensor from SAGA) that identifies the target object
  3. Applies translation µ'_i = µ_i + t  for selected Gaussians
  4. Saves two outputs:
       - translated.ply      : full scene with object translated
       - background_only.ply : scene with object REMOVED (for inpainting step)

Usage:
    python step3_translate.py \
        --ply_path /path/to/point_cloud.ply \
        --mask_path /path/to/mask_3d.pt \
        --dx 0.5 --dy 0.0 --dz 0.0 \
        --output_dir /path/to/output

For hardcoded object selection (when you don't have a SAGA mask):
    Use --select_by_bbox to select Gaussians inside a 3D bounding box.
    e.g. --bbox_min -0.2 0.0 -0.1  --bbox_max 0.2 0.5 0.1

Dependencies:
    pip install numpy torch plyfile
"""

import argparse
import os
import numpy as np
import torch

try:
    from plyfile import PlyData, PlyElement
except ImportError:
    raise ImportError("Install plyfile: pip install plyfile")


# ─────────────────────────────────────────────────────────
# PLY I/O helpers
# ─────────────────────────────────────────────────────────

def load_ply(ply_path: str):
    """
    Load a 3DGS .ply file.
    Returns a dict of numpy arrays keyed by property name,
    plus the list of property names to preserve order.
    """
    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"]
    props = {prop.name: np.array(vertex[prop.name]) for prop in vertex.properties}
    return props, [prop.name for prop in vertex.properties]


def save_ply(props: dict, prop_names: list, output_path: str):
    """
    Save a 3DGS .ply from the property dict.
    """
    n = len(props[prop_names[0]])
    dtypes = []
    for name in prop_names:
        arr = props[name]
        dtypes.append((name, arr.dtype))

    vertex_data = np.zeros(n, dtype=dtypes)
    for name in prop_names:
        vertex_data[name] = props[name]

    el = PlyElement.describe(vertex_data, "vertex")
    PlyData([el]).write(output_path)
    print(f"[PLY] Saved {n} Gaussians → {output_path}")


# ─────────────────────────────────────────────────────────
# Mask helpers
# ─────────────────────────────────────────────────────────

def load_saga_mask(mask_path: str, n_gaussians: int) -> np.ndarray:
    """
    Load SAGA 3D mask (boolean array of shape [N]).
    SAGA saves masks as .pt tensors.
    """
    mask_tensor = torch.load(mask_path, map_location="cpu")
    if isinstance(mask_tensor, torch.Tensor):
        mask = mask_tensor.bool().numpy()
    else:
        raise ValueError(f"Unexpected mask type: {type(mask_tensor)}")

    if len(mask) != n_gaussians:
        raise ValueError(
            f"Mask length {len(mask)} != Gaussian count {n_gaussians}. "
            "Make sure mask was generated from the same .ply file."
        )
    print(f"[Mask] Loaded SAGA mask: {mask.sum()} / {n_gaussians} Gaussians selected")
    return mask


def select_by_bbox(props: dict, bbox_min: list, bbox_max: list) -> np.ndarray:
    """
    Select Gaussians whose (x, y, z) position falls within an axis-aligned bounding box.
    bbox_min and bbox_max are [x_min, y_min, z_min] and [x_max, y_max, z_max].
    """
    x = props["x"]
    y = props["y"]
    z = props["z"]
    mask = (
        (x >= bbox_min[0]) & (x <= bbox_max[0]) &
        (y >= bbox_min[1]) & (y <= bbox_max[1]) &
        (z >= bbox_min[2]) & (z <= bbox_max[2])
    )
    print(f"[BBox] Selected {mask.sum()} / {len(x)} Gaussians inside bbox "
          f"{bbox_min} → {bbox_max}")
    return mask


def select_by_cluster_center(props: dict, center: list, radius: float) -> np.ndarray:
    """
    Select Gaussians within a sphere of 'radius' around 'center'.
    Useful for quickly selecting a blob/object.
    """
    x, y, z = props["x"], props["y"], props["z"]
    dist = np.sqrt(
        (x - center[0])**2 +
        (y - center[1])**2 +
        (z - center[2])**2
    )
    mask = dist <= radius
    print(f"[Sphere] Selected {mask.sum()} / {len(x)} Gaussians within radius "
          f"{radius} of center {center}")
    return mask


# ─────────────────────────────────────────────────────────
# Translation
# ─────────────────────────────────────────────────────────

def apply_translation(props: dict, mask: np.ndarray, dx: float, dy: float, dz: float) -> dict:
    """
    Translate selected Gaussians: µ'_i = µ_i + t
    Only (x, y, z) positions are updated. No SH rotation needed for pure translation.
    Covariance (shape) is also unchanged for translation.
    """
    translated = {k: v.copy() for k, v in props.items()}
    translated["x"][mask] += dx
    translated["y"][mask] += dy
    translated["z"][mask] += dz

    n_moved = mask.sum()
    print(f"[Translate] Moved {n_moved} Gaussians by (dx={dx}, dy={dy}, dz={dz})")
    return translated


def remove_object(props: dict, prop_names: list, mask: np.ndarray):
    """
    Remove selected Gaussians (for background-only rendering before inpainting).
    Returns filtered props dict and prop_names.
    """
    keep = ~mask
    filtered = {k: v[keep] for k, v in props.items()}
    print(f"[Remove] Kept {keep.sum()} Gaussians, removed {mask.sum()}")
    return filtered, prop_names


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Step 3: Translate selected 3D Gaussians")
    parser.add_argument("--ply_path", required=True,
                        help="Path to trained 3DGS point_cloud.ply")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to save output .ply files")

    # Translation amounts
    parser.add_argument("--dx", type=float, default=0.0, help="X translation")
    parser.add_argument("--dy", type=float, default=0.0, help="Y translation")
    parser.add_argument("--dz", type=float, default=0.0, help="Z translation")

    # Object selection options (choose one)
    sel_group = parser.add_mutually_exclusive_group(required=True)
    sel_group.add_argument("--mask_path",
                           help="Path to SAGA 3D mask .pt file (from step2_segment.py)")
    sel_group.add_argument("--bbox",
                           nargs=6, type=float,
                           metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                           help="Select by bounding box: xmin ymin zmin xmax ymax zmax")
    sel_group.add_argument("--sphere",
                           nargs=4, type=float,
                           metavar=("CX", "CY", "CZ", "RADIUS"),
                           help="Select by sphere: cx cy cz radius")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load PLY
    print(f"[PLY] Loading: {args.ply_path}")
    props, prop_names = load_ply(args.ply_path)
    n = len(props["x"])
    print(f"[PLY] Loaded {n} Gaussians")

    # Select object
    if args.mask_path:
        mask = load_saga_mask(args.mask_path, n)
    elif args.bbox:
        bbox_min = args.bbox[:3]
        bbox_max = args.bbox[3:]
        mask = select_by_bbox(props, bbox_min, bbox_max)
    elif args.sphere:
        center = args.sphere[:3]
        radius = args.sphere[3]
        mask = select_by_cluster_center(props, center, radius)
    else:
        raise ValueError("Specify --mask_path, --bbox, or --sphere")

    if mask.sum() == 0:
        print("[Warning] No Gaussians selected! Check your selection parameters.")
        return

    # Save background-only (object removed) .ply for inpainting
    bg_props, bg_prop_names = remove_object(props, prop_names, mask)
    bg_ply_path = os.path.join(args.output_dir, "background_only.ply")
    save_ply(bg_props, bg_prop_names, bg_ply_path)

    # Translate and save full scene
    translated_props = apply_translation(props, mask, args.dx, args.dy, args.dz)
    trans_ply_path = os.path.join(args.output_dir, "translated.ply")
    save_ply(translated_props, prop_names, trans_ply_path)

    print("\n[Done] Outputs:")
    print(f"  Translated scene : {trans_ply_path}")
    print(f"  Background only  : {bg_ply_path}  (use this for inpainting)")
    print("\nNext step: run step4_inpaint.py with --bg_ply_path and --source_path")


if __name__ == "__main__":
    main()