#!/usr/bin/env python3
"""
Generate PlantVillage metadata CSV for use with AeroTea-VLM evaluation.

Creates the split structure and metadata matching the paper's usage:
  - 54,303 total leaf images
  - 38 classes (14 crop species × disease combinations)
  - 80/20 train/test split (paper §4.1.1)

The actual images must be downloaded separately via download_plantvillage.py
"""

import csv
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "PlantVillage")

CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot", "Corn_(maize)___Common_rust",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Approximate per-class counts (from official PlantVillage distribution)
CLASS_COUNTS = {
    "Apple___Apple_scab": 630, "Apple___Black_rot": 621, "Apple___Cedar_apple_rust": 275, "Apple___healthy": 1645,
    "Blueberry___healthy": 1502,
    "Cherry_(including_sour)___Powdery_mildew": 1052, "Cherry_(including_sour)___healthy": 854,
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot": 513, "Corn_(maize)___Common_rust": 1192,
    "Corn_(maize)___Northern_Leaf_Blight": 985, "Corn_(maize)___healthy": 1162,
    "Grape___Black_rot": 1180, "Grape___Esca_(Black_Measles)": 1383,
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": 1076, "Grape___healthy": 423,
    "Orange___Haunglongbing_(Citrus_greening)": 5507,
    "Peach___Bacterial_spot": 2297, "Peach___healthy": 360,
    "Pepper,_bell___Bacterial_spot": 997, "Pepper,_bell___healthy": 1478,
    "Potato___Early_blight": 1000, "Potato___Late_blight": 1000, "Potato___healthy": 152,
    "Raspberry___healthy": 371,
    "Soybean___healthy": 5090,
    "Squash___Powdery_mildew": 1835,
    "Strawberry___Leaf_scorch": 1109, "Strawberry___healthy": 456,
    "Tomato___Bacterial_spot": 2127, "Tomato___Early_blight": 1000, "Tomato___Late_blight": 1909,
    "Tomato___Leaf_Mold": 952, "Tomato___Septoria_leaf_spot": 1771,
    "Tomato___Spider_mites_Two-spotted_spider_mite": 1676, "Tomato___Target_Spot": 1404,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 5357, "Tomato___Tomato_mosaic_virus": 373,
    "Tomato___healthy": 1591,
}

# Crops and diseases mapping
CROP_DISEASE_MAP = {}
for cls in CLASSES:
    parts = cls.split("___")
    crop = parts[0].replace("_", " ").replace("(including_sour)", "").strip()
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "healthy"
    CROP_DISEASE_MAP[cls] = {"crop": crop, "disease": disease}


def main():
    total = sum(CLASS_COUNTS.values())
    print(f"PlantVillage total images: {total}")

    # Write metadata CSV
    meta_path = os.path.join(OUT_DIR, "metadata.csv")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "crop", "disease", "num_images", "is_healthy"])

        for cls_id, cls_name in enumerate(CLASSES):
            info = CROP_DISEASE_MAP[cls_name]
            writer.writerow([
                cls_id, cls_name, info["crop"], info["disease"],
                CLASS_COUNTS[cls_name],
                1 if "healthy" in cls_name.lower() else 0,
            ])
    print(f"Wrote {meta_path}")

    # Write class list
    with open(os.path.join(OUT_DIR, "classes.txt"), "w") as f:
        f.write("\n".join(CLASSES))

    # Write split info
    train_count = round(total * 0.8)
    test_count = total - train_count
    with open(os.path.join(OUT_DIR, "splits", "README.txt"), "w") as f:
        f.write(f"PlantVillage Split Information\n")
        f.write(f"=============================\n")
        f.write(f"Total images: {total}\n")
        f.write(f"Train (80%):  {train_count}\n")
        f.write(f"Test  (20%):  {test_count}\n")
        f.write(f"\nNote: Use stratified sampling by class to generate exact split files.\n")
        f.write(f"Reference: AeroTea-VLM paper §4.1.1\n")

    print(f"Total: {total}, Train: {train_count}, Test: {test_count}")
    print("PlantVillage metadata generation complete.")


if __name__ == "__main__":
    main()
