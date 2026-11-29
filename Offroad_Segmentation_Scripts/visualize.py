import argparse
import os
from pathlib import Path
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from dataset_contract import (
    COLOR_PALETTE as color_palette,
    N_CLASSES as n_classes,
    VALUE_MAP as value_map,
)


def build_default_bgr_color_map():
    """Build BGR color map from the canonical 11-class terrain palette."""
    return {
        int(raw_val): color_palette[cls_id][::-1].copy()
        for raw_val, cls_id in value_map.items()
    }


def colorize_folder(input_folder, output_folder=None):
    """Colorize raw or predicted segmentation masks in ``input_folder``."""
    in_path = Path(input_folder)
    if not in_path.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: '{in_path}'")

    out_dir = output_folder or os.path.join(str(in_path), "colorized")
    os.makedirs(out_dir, exist_ok=True)

    image_extensions = [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"]
    image_files = [
        f
        for f in in_path.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]

    print(f"Found {len(image_files)} image files to process ({n_classes} canonical classes)")

    color_map = build_default_bgr_color_map()

    for image_file in sorted(image_files):
        print(f"Processing: {image_file.name}")

        im = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
        if im is None:
            print(f"  Skipped: Could not read {image_file.name}")
            continue

        u = np.unique(im)
        im2 = np.zeros((im.shape[0], im.shape[1], 3), dtype=np.uint8)

        for v in u:
            key = int(v)
            if key not in color_map:
                color_map[key] = np.random.randint(0, 255, (3,), dtype=np.uint8)
            im2[im == v] = color_map[key]

        output_path = os.path.join(out_dir, f"{image_file.stem}.png")
        cv2.imwrite(output_path, im2)
        print(f"  Saved: {output_path}")

    print(f"\nProcessing complete! Colorized images saved to: {out_dir}")
    print(f"Total unique values mapped: {len(color_map)}")
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="Colorize segmentation mask images.")
    parser.add_argument(
        "--input-folder",
        type=str,
        required=True,
        help="Input directory containing segmentation mask files.",
    )
    parser.add_argument(
        "--output-folder",
        type=str,
        default=None,
        help="Output directory for colorized PNGs (defaults to <input-folder>/colorized).",
    )
    args = parser.parse_args(argv)
    colorize_folder(args.input_folder, args.output_folder)


if __name__ == "__main__":
    main(sys.argv[1:])
