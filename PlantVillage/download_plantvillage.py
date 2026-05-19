#!/usr/bin/env python3
"""
Download the PlantVillage dataset from official sources.

PlantVillage is a public benchmark dataset with 54,303 leaf images across
38 disease classes (14 crop species). Used in the AeroTea-VLM paper for
cross-domain evaluation (paper §4.1.1, Table 2).

Source options:
  1. TensorFlow Datasets (recommended)
  2. Kaggle (requires account)
  3. Mendeley Data (DOI: 10.17632/tywbtsjrjv.1)

Original paper: Hughes & Salathe (2015) "An open access repository of images
on plant health to enable the development of mobile disease diagnostics"
arXiv:1511.08060

License: CC0 1.0 (Public Domain)
"""

import argparse
import os
import sys

PLANTVILLAGE_CLASSES = [
    # Apple
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    # Blueberry
    "Blueberry___healthy",
    # Cherry
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    # Corn
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot", "Corn_(maize)___Common_rust",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    # Grape
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    # Orange
    "Orange___Haunglongbing_(Citrus_greening)",
    # Peach
    "Peach___Bacterial_spot", "Peach___healthy",
    # Bell Pepper
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    # Potato
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    # Raspberry
    "Raspberry___healthy",
    # Soybean
    "Soybean___healthy",
    # Squash
    "Squash___Powdery_mildew",
    # Strawberry
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    # Tomato
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def download_tfds(output_dir: str) -> None:
    """Download PlantVillage via TensorFlow Datasets."""
    try:
        import tensorflow_datasets as tfds
    except ImportError:
        print("Error: tensorflow-datasets not installed. Run: pip install tensorflow-datasets")
        sys.exit(1)

    print("Downloading PlantVillage via TensorFlow Datasets...")
    ds = tfds.load("plant_village", split="train", data_dir=output_dir, download=True)
    print(f"Downloaded to {output_dir}")
    print(f"Dataset size: {len(list(ds))} images")

    # Also save metadata
    os.makedirs(os.path.join(output_dir, "plantvillage_metadata"), exist_ok=True)
    with open(os.path.join(output_dir, "plantvillage_metadata", "classes.txt"), "w") as f:
        f.write("\n".join(PLANTVILLAGE_CLASSES))
    print("Metadata saved.")


def download_kaggle(output_dir: str) -> None:
    """Download PlantVillage via KaggleHub."""
    try:
        import kagglehub
    except ImportError:
        print("Error: kagglehub not installed. Run: pip install kagglehub")
        sys.exit(1)

    print("Downloading PlantVillage via KaggleHub...")
    path = kagglehub.dataset_download("emmarex/plantdisease")
    print(f"Downloaded to: {path}")

    # Copy to output directory
    import shutil
    for item in os.listdir(path):
        src = os.path.join(path, item)
        dst = os.path.join(output_dir, item)
        if os.path.isdir(src):
            if not os.path.exists(dst):
                shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    print(f"Copied to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Download PlantVillage dataset for AeroTea-VLM evaluation"
    )
    parser.add_argument(
        "--method", choices=["tfds", "kaggle"], default="tfds",
        help="Download method (default: tfds)"
    )
    parser.add_argument(
        "--output", "-o", default="./PlantVillage",
        help="Output directory (default: ./PlantVillage)"
    )
    args = parser.parse_args()

    if args.method == "tfds":
        download_tfds(args.output)
    elif args.method == "kaggle":
        download_kaggle(args.output)

    print("\nPlantVillage dataset ready.")
    print(f"Classes: {len(PLANTVILLAGE_CLASSES)} (14 crop species)")
    print("For use with AeroTea-VLM, use 80/20 train/test split as specified in paper §4.1.1.")


if __name__ == "__main__":
    main()
