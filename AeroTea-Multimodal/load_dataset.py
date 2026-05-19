#!/usr/bin/env python3
"""
AeroTea-Multimodal Dataset Loader

PyTorch Dataset class for loading AeroTea-Multimodal RGB-D tea disease data
as described in the AeroTea-VLM paper.

Usage:
    from load_dataset import AeroTeaMultimodal
    ds = AeroTeaMultimodal(split="train", root="./AeroTea-Multimodal")
    rgb, depth, altitude, label = ds[0]
"""

import csv
import json
import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image


CLASS_NAMES = [
    "Tea_Green_Leafhopper",
    "Anthracnose",
    "Algal_Leaf_Spot",
    "Blister_Blight",
    "Grey_Blight",
    "Red_Leaf_Spot",
    "Sooty_Mould",
    "Healthy_Canopy",
]

SCIENTIFIC_NAMES = {
    "Tea_Green_Leafhopper": "Empoasca vitis",
    "Anthracnose": "Colletotrichum camelliae",
    "Algal_Leaf_Spot": "Cephaleuros virescens",
    "Blister_Blight": "Exobasidium vexans",
    "Grey_Blight": "Pestalotiopsis spp.",
    "Red_Leaf_Spot": "Phyllosticta spp.",
    "Sooty_Mould": "Capnodium spp.",
    "Healthy_Canopy": "Camellia sinensis (healthy)",
}

SPLIT_SIZES = {"train": 3536, "val": 442, "test": 442}


class AeroTeaMultimodal:
    """Dataset loader for AeroTea-Multimodal.

    Parameters
    ----------
    split : str
        One of 'train', 'val', 'test'.
    root : str
        Path to the AeroTea-Multimodal directory.
    transform : callable, optional
        Image transform applied to RGB and depth.
    """

    def __init__(self, split: str = "train", root: str = ".", transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be one of 'train', 'val', 'test', got '{split}'")

        self.split = split
        self.root = root
        self.transform = transform

        # Load metadata
        meta_path = os.path.join(root, "metadata.csv")
        self._samples = []
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    self._samples.append(row)

        # Load COCO annotations if they exist
        ann_path = os.path.join(root, "annotations", f"{split}.json")
        self._annotations = None
        if os.path.exists(ann_path):
            with open(ann_path, "r", encoding="utf-8") as f:
                self._annotations = json.load(f)

        # Load trajectory annotations for test split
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

        # Load images (returns zeros if actual images not present)
        rgb_path = os.path.join(self.root, "images", "rgb", sample["rgb_filename"])
        depth_path = os.path.join(self.root, "images", "depth", sample["depth_filename"])

        rgb = self._load_image(rgb_path)
        depth = self._load_image(depth_path)

        altitude = float(sample["altitude_measured_m"])
        label = int(sample["class_id"])

        if self.transform is not None:
            rgb = self.transform(rgb)
            depth = self.transform(depth)

        result = {
            "image_id": sample["image_id"],
            "rgb": rgb,
            "depth": depth,
            "altitude": altitude,
            "altitude_nominal": float(sample["altitude_nominal_m"]),
            "label": label,
            "class_name": sample["disease_class"],
        }

        # Attach trajectory if available
        if sample["image_id"] in self._trajectories:
            result["trajectory"] = self._trajectories[sample["image_id"]]

        return result

    @staticmethod
    def _load_image(path: str) -> np.ndarray:
        if os.path.exists(path):
            return np.array(Image.open(path).convert("RGB"))
        # Placeholder: return zero array matching expected dimensions
        return np.zeros((1080, 1920, 3), dtype=np.uint8)

    @property
    def class_names(self) -> list:
        return CLASS_NAMES

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)

    def get_annotations(self) -> Optional[dict]:
        """Return COCO-format annotations for this split."""
        return self._annotations

    def get_trajectory(self, image_id: str) -> Optional[dict]:
        """Return Embodied CoA trajectory annotation for a given image ID."""
        return self._trajectories.get(image_id)

    def summary(self) -> None:
        """Print a summary of this split."""
        print(f"AeroTea-Multimodal [{self.split}]")
        print(f"  Samples: {len(self)}")
        per_class = {}
        per_alt = {}
        for s in self._samples:
            per_class[s["disease_class"]] = per_class.get(s["disease_class"], 0) + 1
            per_alt[s["altitude_nominal_m"]] = per_alt.get(s["altitude_nominal_m"], 0) + 1
        print(f"  Classes:")
        for c, n in sorted(per_class.items()):
            print(f"    {c}: {n}")
        print(f"  Altitudes:")
        for a, n in sorted(per_alt.items()):
            print(f"    {a}m: {n}")
        if self._annotations:
            print(f"  Bounding box annotations: {len(self._annotations['annotations'])}")
        if self._trajectories:
            print(f"  Trajectory annotations: {len(self._trajectories)}")


if __name__ == "__main__":
    # Quick sanity check
    for split in ["train", "val", "test"]:
        ds = AeroTeaMultimodal(split=split)
        ds.summary()
        sample = ds[0]
        print(f"  First sample: id={sample['image_id']}, class={sample['class_name']}, alt={sample['altitude']}")
        print()
