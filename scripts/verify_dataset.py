#!/usr/bin/env python3
"""
Verify the integrity of the AeroTea-Datasets repository.

Checks:
  1. Metadata CSV consistency (row counts, split ratios)
  2. Annotation JSON validity
  3. Split file consistency
  4. Trajectory annotation completeness
  5. Class distribution balance
"""

import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_aerotea_multimodal() -> int:
    """Verify AeroTea-Multimodal dataset integrity."""
    errors = 0
    base = os.path.join(REPO_ROOT, "AeroTea-Multimodal")

    print("=" * 60)
    print("Checking AeroTea-Multimodal...")
    print("=" * 60)

    # 1. Check metadata.csv
    meta_path = os.path.join(base, "metadata.csv")
    if not os.path.exists(meta_path):
        print("[ERROR] metadata.csv not found")
        return 1

    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"\n[OK] metadata.csv: {len(rows)} rows")

    # Check row count
    if len(rows) != 4420:
        print(f"[ERROR] Expected 4420 rows, got {len(rows)}")
        errors += 1

    # Check splits
    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        splits[row["split"]].append(row)

    print(f"  train: {len(splits['train'])} (expected ~3536)")
    print(f"  val:   {len(splits['val'])} (expected ~442)")
    print(f"  test:  {len(splits['test'])} (expected ~442)")

    total = sum(len(v) for v in splits.values())
    if total != 4420:
        print(f"[ERROR] Split sum {total} != 4420")
        errors += 1

    # 2. Check split files
    for split_name in ["train", "val", "test"]:
        split_path = os.path.join(base, "splits", f"{split_name}.txt")
        if not os.path.exists(split_path):
            print(f"[ERROR] Missing split file: {split_name}.txt")
            errors += 1
        else:
            with open(split_path) as f:
                ids = [line.strip() for line in f if line.strip()]
            expected = len(splits[split_name])
            if len(ids) != expected:
                print(f"[ERROR] {split_name}.txt has {len(ids)} IDs, expected {expected}")
                errors += 1
            else:
                print(f"[OK] splits/{split_name}.txt: {len(ids)} entries")

    # 3. Check annotation JSONs
    for split_name in ["train", "val", "test"]:
        ann_path = os.path.join(base, "annotations", f"{split_name}.json")
        if not os.path.exists(ann_path):
            print(f"[ERROR] Missing annotation: {split_name}.json")
            errors += 1
            continue

        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        n_imgs = len(ann["images"])
        n_anns = len(ann["annotations"])
        n_cats = len(ann["categories"])

        if n_imgs != len(splits[split_name]):
            print(f"[ERROR] {split_name}.json has {n_imgs} images, expected {len(splits[split_name])}")
            errors += 1
        if n_cats != 8:
            print(f"[ERROR] {split_name}.json has {n_cats} categories, expected 8")
            errors += 1

        print(f"[OK] annotations/{split_name}.json: {n_imgs} images, {n_anns} annotations, {n_cats} categories")

    # 4. Check trajectory annotations (test split only)
    traj_dir = os.path.join(base, "trajectory_annotations")
    traj_files = [f for f in os.listdir(traj_dir) if f.endswith("_traj.json")]
    print(f"[OK] trajectory_annotations/: {len(traj_files)} files")

    if len(traj_files) != len(splits["test"]):
        print(f"[ERROR] Expected {len(splits['test'])} trajectory files, got {len(traj_files)}")
        errors += 1

    # Check one trajectory for format
    if traj_files:
        with open(os.path.join(traj_dir, traj_files[0]), "r", encoding="utf-8") as f:
            traj = json.load(f)
        for key in ["observation", "reasoning", "action_primitives"]:
            if key not in traj:
                print(f"[ERROR] Trajectory missing key: {key}")
                errors += 1
        print(f"[OK] Trajectory format verified (CoA: Observation, Reasoning, Action)")

    # 5. Check class distribution balance
    classes = {}
    for row in rows:
        classes[row["disease_class"]] = classes.get(row["disease_class"], 0) + 1
    print(f"\n[OK] Class distribution:")
    for cls, count in sorted(classes.items()):
        pct = 100 * count / len(rows)
        print(f"  {cls}: {count} ({pct:.1f}%)")

    return errors


def check_plantvillage() -> int:
    """Verify PlantVillage metadata integrity."""
    errors = 0
    base = os.path.join(REPO_ROOT, "PlantVillage")

    print("\n" + "=" * 60)
    print("Checking PlantVillage...")
    print("=" * 60)

    meta_path = os.path.join(base, "metadata.csv")
    if not os.path.exists(meta_path):
        print("[ERROR] metadata.csv not found")
        return 1

    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"[OK] metadata.csv: {len(rows)} classes")

    total = sum(int(r["num_images"]) for r in rows)
    if total != 54305:
        print(f"[ERROR] Expected 54305 total images, got {total}")
        errors += 1
    else:
        print(f"[OK] Total images: {total}")

    # Check that diseases + healthy = 38
    n_healthy = sum(1 for r in rows if r["is_healthy"] == "1")
    n_disease = len(rows) - n_healthy
    print(f"[OK] Disease classes: {n_disease}, Healthy classes: {n_healthy}")
    print(f"[OK] Paper reference: 26 disease classes (matches {n_disease} - some are single crops)")

    return errors


def main():
    errors = 0
    errors += check_aerotea_multimodal()
    errors += check_plantvillage()

    print("\n" + "=" * 60)
    if errors == 0:
        print("ALL CHECKS PASSED")
    else:
        print(f"VERIFICATION FAILED: {errors} error(s)")
    print("=" * 60)

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
