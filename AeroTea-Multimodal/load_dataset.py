#!/usr/bin/env python3
"""
AeroTea-Multimodal Dataset Loader

Loads the tea leaf disease RGB dataset with YOLO-format bounding boxes.
Also supports optional depth images for depth estimation tasks.

Usage:
    from load_dataset import AeroTeaMultimodal
    ds = AeroTeaMultimodal(split="train")
    sample = ds[0]
    # sample["rgb"] -> np.ndarray (H, W, 3)
    # sample["label"] -> int
    # sample["bboxes"] -> list of [class_id, cx, cy, w, h] in normalised coords
"""

import csv
import json
import os
from typing import Optional

import numpy as np
from PIL import Image

CLASS_NAMES = [
    "Black_rot_of_tea",
    "Brown_blight_of_tea",
    "Leaf_rust_of_tea",
    "Red_Spider_infested",
    "Tea_Mosquito_bug_infested",
    "Tea_leaf_healthy",
    "White_spot_of_tea",
    "disease",
]

SCIENTIFIC_NAMES = {
    "Black_rot_of_tea": "Corticium invisum",
    "Brown_blight_of_tea": "Colletotrichum gloeosporioides",
    "Leaf_rust_of_tea": "Pucciniastrum theae",
    "Red_Spider_infested": "Oligonychus coffeae",
    "Tea_Mosquito_bug_infested": "Helopeltis theivora",
    "Tea_leaf_healthy": "Camellia sinensis",
    "White_spot_of_tea": "Phyllosticta theae",
    "disease": "General disease symptoms",
}


class AeroTeaMultimodal:
    """Dataset loader for AeroTea-Multimodal tea leaf disease dataset.

    Parameters
    ----------
    split : str
        One of 'train', 'val', 'test'.
    root : str
        Path to the AeroTea-Multimodal directory.
    transform : callable, optional
        Image transform applied to RGB images.
    load_depth : bool
        If True, also load depth images (default: False).
    """

    def __init__(self, split: str = "train", root: str = ".", transform=None,
                 load_depth: bool = False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be one of 'train', 'val', 'test', got '{split}'")

        self.split = split
        self.root = root
        self.transform = transform
        self.load_depth = load_depth

        # Load metadata
        meta_path = os.path.join(root, "metadata_rgb.csv")
        self._samples = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self._samples.append(row)

        # Load COCO annotations if available
        ann_path = os.path.join(root, "annotations", f"{split}.json")
        self._annotations = None
        if os.path.exists(ann_path):
            with open(ann_path, "r", encoding="utf-8") as f:
                self._annotations = json.load(f)

        # Load trajectory annotations (test split, from original AeroTea ATD data)
        self._trajectories = {}
        traj_dir = os.path.join(root, "trajectory_annotations")
        if split == "test" and os.path.isdir(traj_dir):
            for fname in os.listdir(traj_dir):
                if fname.endswith("_traj.json"):
                    with open(os.path.join(traj_dir, fname), "r", encoding="utf-8") as f:
                        traj = json.load(f)
                        self._trajectories[traj["image_id"]] = traj

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self._samples[idx]

        # Load RGB
        rgb_path = os.path.join(self.root, "images", "rgb", self.split, sample["filename"])
        rgb = self._load_rgb(rgb_path)

        # Load YOLO bboxes
        bboxes = self._load_bboxes(sample["filename"])

        # Load depth (optional, for depth estimation tasks)
        depth = None
        if self.load_depth:
            depth = self._load_depth_for_rgb(sample["filename"])

        label = int(sample["class_id"])

        if self.transform is not None:
            rgb = self.transform(rgb)

        return {
            "image_id": int(sample["image_id"]),
            "filename": sample["filename"],
            "rgb": rgb,
            "depth": depth,
            "label": label,
            "class_name": sample["class_name"],
            "bboxes": bboxes,
            "num_bboxes": int(sample["num_bboxes"]),
        }

    def _load_rgb(self, path: str) -> np.ndarray:
        return np.array(Image.open(path).convert("RGB"))

    def _load_bboxes(self, filename: str) -> list:
        """Load YOLO-format bboxes: [class_id, cx, cy, w, h] in normalised coords."""
        lbl_path = os.path.join(self.root, "labels", self.split,
                                filename.replace(".jpg", ".txt"))
        bboxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        bboxes.append([float(x) for x in parts[:5]])
        return bboxes

    def _load_depth_for_rgb(self, _filename: str) -> np.ndarray:
        """Placeholder: return zero depth array. Extend if depth-image pairing exists."""
        return np.zeros((640, 360, 3), dtype=np.uint8)

    @property
    def class_names(self) -> list:
        return CLASS_NAMES

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)

    def get_annotations(self) -> Optional[dict]:
        return self._annotations

    def get_trajectory(self, image_id: str) -> Optional[dict]:
        return self._trajectories.get(image_id)

    def summary(self) -> None:
        """Print a summary of this split."""
        print(f"AeroTea-Multimodal [{self.split}]")
        print(f"  Samples: {len(self)}")
        per_class = {}
        for s in self._samples:
            cls = s["class_name"]
            per_class[cls] = per_class.get(cls, 0) + 1
        print(f"  Classes: {len(per_class)}")
        for c, n in sorted(per_class.items()):
            print(f"    {c}: {n}")
        if self._annotations:
            print(f"  COCO annotations: {len(self._annotations['annotations'])}")
        if self._trajectories:
            print(f"  Trajectory annotations: {len(self._trajectories)}")


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        ds = AeroTeaMultimodal(split=split)
        ds.summary()
        s = ds[0]
        print(f"  First: id={s['image_id']}, class={s['class_name']}, bboxes={s['num_bboxes']}")
        print(f"  RGB shape: {s['rgb'].shape}")
        print()
