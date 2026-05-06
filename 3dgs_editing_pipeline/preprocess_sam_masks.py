"""
Preprocess: Generate SAM masks for all training images.

SAGA requires SAM masks pre-saved as .pt files in data/SCENE/sam_masks/.
This script runs SAM on every image and saves the masks.

Usage:
    python preprocess_sam_masks.py \
        --image_dir ./data/counter/images \
        --output_dir ./data/counter/sam_masks \
        --sam_checkpoint ./sam_vit_h_4b8939.pth

Run this BEFORE step2_segment.py.
"""

import argparse
import os
import torch
import numpy as np
from pathlib import Path
from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, help="Path to training images folder")
    parser.add_argument("--output_dir", required=True, help="Where to save .pt mask files")
    parser.add_argument("--sam_checkpoint", required=True, help="Path to SAM checkpoint .pth")
    parser.add_argument("--model_type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    except ImportError:
        raise ImportError(
            "Install segment-anything: pip install git+https://github.com/facebookresearch/segment-anything.git"
        )

    print(f"[SAM] Loading model ({args.model_type}) from {args.sam_checkpoint} ...")
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint)
    sam.to(device=args.device)
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        min_mask_region_area=100,
    )

    image_exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    image_paths = [p for p in Path(args.image_dir).iterdir() if p.suffix in image_exts]
    image_paths = sorted(image_paths)

    print(f"[SAM] Processing {len(image_paths)} images -> {args.output_dir}")

    for i, img_path in enumerate(image_paths):
        out_name = img_path.stem + ".pt"
        out_path = os.path.join(args.output_dir, out_name)

        if os.path.exists(out_path):
            print(f"[{i+1}/{len(image_paths)}] Skipping (exists): {out_name}")
            continue

        print(f"[{i+1}/{len(image_paths)}] {img_path.name} -> {out_name}")

        image = np.array(Image.open(img_path).convert("RGB"))
        masks = mask_generator.generate(image)

        # Save as list of dicts with tensors (SAGA format)
        # Each mask dict: {"segmentation": bool tensor H×W, "area": int, ...}
        mask_data = []
        for m in masks:
            mask_data.append({
                "segmentation": torch.from_numpy(m["segmentation"]),
                "area": m["area"],
                "bbox": m["bbox"],
                "predicted_iou": m["predicted_iou"],
                "stability_score": m["stability_score"],
            })

        torch.save(mask_data, out_path)

    print(f"\n[SAM] Done. {len(image_paths)} mask files saved to: {args.output_dir}")
    print("Now run step2_segment.py with --need_masks to use them.")


if __name__ == "__main__":
    main()