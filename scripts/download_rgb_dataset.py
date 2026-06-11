#!/usr/bin/env python3
"""
Download the tea leaf disease RGB dataset and restore the image files.

Two methods available:
  1. Roboflow (recommended) — requires API key
  2. Kaggle — requires kaggle account

The label files are already in place under AeroTea-Multimodal/labels/.
This script only downloads the missing RGB images.
"""

import argparse
import os
import sys
import shutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RGB_DIR = os.path.join(REPO_ROOT, "AeroTea-Multimodal", "images", "rgb")


def download_roboflow(api_key: str) -> None:
    """Download via Roboflow Universe API."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Error: roboflow not installed. Run: pip install roboflow")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    # Dataset: tea-disease-4b5uq by North Bengal University
    # This dataset contains all 8 classes matching our labels
    project = rf.workspace("north-bengal-university").project("tea-disease-4b5uq")
    version = project.version(1)
    dataset = version.download("yolov8", location=os.path.dirname(RGB_DIR))

    # Roboflow downloads into a subdirectory; move images to our structure
    download_dir = os.path.join(os.path.dirname(RGB_DIR), "tea-disease-1")
    if os.path.exists(download_dir):
        for split in ["train", "valid", "test"]:
            src = os.path.join(download_dir, split, "images")
            dst_split = "val" if split == "valid" else split
            dst = os.path.join(RGB_DIR, dst_split)
            if os.path.exists(src):
                os.makedirs(dst, exist_ok=True)
                for f in os.listdir(src):
                    src_file = os.path.join(src, f)
                    dst_file = os.path.join(dst, f)
                    if not os.path.exists(dst_file):
                        shutil.copy2(src_file, dst_file)
                print(f"  Copied {len(os.listdir(dst))} images to rgb/{dst_split}/")
        shutil.rmtree(download_dir)
    print("RGB images restored successfully via Roboflow.")


def download_kaggle() -> None:
    """Download via KaggleHub."""
    try:
        import kagglehub
    except ImportError:
        print("Error: kagglehub not installed. Run: pip install kagglehub")
        sys.exit(1)

    # Kaggle: saikatdatta1994/tea-leaf-disease
    path = kagglehub.dataset_download("saikatdatta1994/tea-leaf-disease")
    print(f"Downloaded to: {path}")

    # Copy images into our structure
    # The Kaggle dataset has a different structure; adapt as needed
    for root, dirs, files in os.walk(path):
        for f in files:
            if f.endswith((".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")):
                src = os.path.join(root, f)
                # Place in train by default; user can reorganize
                dst_dir = os.path.join(RGB_DIR, "train")
                os.makedirs(dst_dir, exist_ok=True)
                dst = os.path.join(dst_dir, f)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
    print(f"Copied images to {RGB_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Recover RGB images for AeroTea-Multimodal dataset"
    )
    parser.add_argument(
        "--method", choices=["roboflow", "kaggle"], default="roboflow",
        help="Download method (default: roboflow)"
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var)"
    )
    args = parser.parse_args()

    os.makedirs(RGB_DIR, exist_ok=True)

    if args.method == "roboflow":
        if not args.api_key:
            print("Error: Roboflow API key required.")
            print("  1. Get your key at https://app.roboflow.com/")
            print("  2. Run: python download_rgb_dataset.py --method roboflow --api-key YOUR_KEY")
            print("  OR set: export ROBOFLOW_API_KEY=YOUR_KEY")
            sys.exit(1)
        download_roboflow(args.api_key)
    elif args.method == "kaggle":
        download_kaggle()

    # Verify
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(RGB_DIR, split)
        if os.path.exists(split_dir):
            count = len(os.listdir(split_dir))
            print(f"  rgb/{split}/: {count} images")


if __name__ == "__main__":
    main()
