#!/usr/bin/env python3
"""
scripts/generate_custom_stego.py

Generate custom stego images from Landscape 12K for E6/E7 cross-tool experiments.

LSB capacity of Landscape images (~275×183 px):
  capacity_bytes = width * height * 3_channels / 8 ≈ 18,893 bytes
  We use MESSAGE_BYTES = 10,000 to stay safely within all images.

Output layout (mirrors the Kaggle stego structure):
  data/train/CustomLSBTrain/
  data/train/CustomPVDTrain/
  data/test/CustomLSBTest/
  data/test/CustomPVDTest/
  data/val/CustomLSBVal/
  data/val/CustomPVDVal/

Usage:
  python3 scripts/generate_custom_stego.py [--dry-run]
"""

import argparse
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LANDSCAPE = (
    REPO_ROOT
    / "data"
    / "Landscape Images 12K"
    / "Landscape Classification"
    / "Landscape Classification"
)
DATA = REPO_ROOT / "data"

MESSAGE_BYTES = 10_000   # safely below ~18,893-byte LSB capacity for smallest images

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SPLITS = [
    ("Training Data",   "train", "Train"),
    ("Testing Data",    "test",  "Test"),
    ("Validation Data", "val",   "Val"),
]

METHODS = ["LSB", "PVD"]


def list_images(directory: Path) -> list[Path]:
    """Return sorted list of image files in directory (non-recursive)."""
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return files


def generate_lsb(img_np, message_bytes: int):
    """Encode random bits into image using LSB. Returns numpy array."""
    import cv2
    secret_bin = ''.join(str(random.randint(0, 1)) for _ in range(message_bytes * 8))

    # import encoder from custom_stego_implement
    encoder_dir = str(REPO_ROOT / "custom_stego_implement")
    if encoder_dir not in sys.path:
        sys.path.insert(0, encoder_dir)
    from LSB_random_bit import lsb_hide_rgb
    return lsb_hide_rgb(img_np, secret_bin)


def generate_pvd(img_np, message_bytes: int):
    """Encode random bits into image using PVD. Returns numpy array."""
    import cv2
    secret_bin = ''.join(str(random.randint(0, 1)) for _ in range(message_bytes * 8))

    encoder_dir = str(REPO_ROOT / "custom_stego_implement")
    if encoder_dir not in sys.path:
        sys.path.insert(0, encoder_dir)
    from PVD_random_bit import pvd_hide_rgb
    return pvd_hide_rgb(img_np, secret_bin)


def process_split(
    landscape_split_name: str,
    data_split: str,
    split_suffix: str,
    apply: bool,
    methods: list[str],
):
    """Process all classes in one landscape split for all methods."""
    import cv2

    split_dir = LANDSCAPE / landscape_split_name
    classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())

    totals = {m: 0 for m in methods}
    skipped = {m: 0 for m in methods}

    for cls in classes:
        src_class_dir = split_dir / cls
        images = list_images(src_class_dir)
        print(f"  {landscape_split_name}/{cls}: {len(images)} images")

        for method in methods:
            dst_dir = DATA / data_split / f"Custom{method}{split_suffix}"

            if apply:
                dst_dir.mkdir(parents=True, exist_ok=True)

            gen_fn = generate_lsb if method == "LSB" else generate_pvd

            for img_path in images:
                out_name = f"{cls}_{img_path.stem}.png"
                out_path = dst_dir / out_name

                if not apply:
                    totals[method] += 1
                    continue

                if out_path.exists():
                    totals[method] += 1
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"    WARN: could not read {img_path}")
                    skipped[method] += 1
                    continue

                # Check capacity
                h, w = img.shape[:2]
                capacity_bytes = (h * w * 3) // 8
                if capacity_bytes < MESSAGE_BYTES:
                    print(f"    WARN: {img_path.name} capacity={capacity_bytes}B < {MESSAGE_BYTES}B, skipping")
                    skipped[method] += 1
                    continue

                try:
                    stego = gen_fn(img, MESSAGE_BYTES)
                    cv2.imwrite(str(out_path), stego)
                    totals[method] += 1
                except Exception as e:
                    print(f"    ERROR: {img_path.name} {method}: {e}")
                    skipped[method] += 1

    return totals, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be generated without writing files")
    parser.add_argument("--method", choices=["LSB", "PVD", "both"], default="both",
                        help="Which method to generate (default: both)")
    args = parser.parse_args()

    apply = not args.dry_run
    methods = METHODS if args.method == "both" else [args.method]

    mode_str = "DRY RUN" if not apply else "APPLYING"
    print(f"\n  generate_custom_stego.py — {mode_str}")
    print(f"  Message size: {MESSAGE_BYTES:,} bytes")
    print(f"  Methods: {methods}")
    print(f"  Landscape source: {LANDSCAPE}\n")

    if not LANDSCAPE.exists():
        print(f"ERROR: Landscape dataset not found at {LANDSCAPE}")
        sys.exit(1)

    grand_total = {m: 0 for m in methods}
    grand_skip  = {m: 0 for m in methods}

    for landscape_split, data_split, split_suffix in SPLITS:
        print(f"\n── {landscape_split} → data/{data_split}/Custom{{method}}{split_suffix}/")
        totals, skipped = process_split(landscape_split, data_split, split_suffix, apply, methods)
        for m in methods:
            grand_total[m] += totals[m]
            grand_skip[m]  += skipped[m]

    print("\n── Summary ──────────────────────────────")
    for m in methods:
        action = "would generate" if not apply else "generated/existing"
        print(f"  {m}: {grand_total[m]} images {action}, {grand_skip[m]} skipped")
    print()

    if not apply:
        print("  Run with --apply to generate the images.\n")


if __name__ == "__main__":
    main()
