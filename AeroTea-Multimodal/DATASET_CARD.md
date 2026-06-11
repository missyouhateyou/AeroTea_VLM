# AeroTea-Multimodal Dataset Card

## Dataset Overview

**AeroTea-Multimodal** is a tea leaf disease detection dataset combining RGB images with YOLO-format bounding box annotations, designed for object detection and disease classification in tea plantations.

- **Paper**: AeroTea-VLM: A UAV-Assisted Multimodal Visual Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## Dataset Composition

### Images

| Property | Value |
|----------|-------|
| Total samples | 9,591 |
| Splits | Train 7,260 / Val 784 / Test 1,547 |
| Modalities | RGB (640×640) + Depth (640×360, 4,420 samples) |
| Format | JPG |
| Annotation format | YOLO (normalised bboxes) + COCO JSON |

### Class Distribution

| # | Class | Scientific Name | Train | Val | Test |
|---|-------|-----------------|-------|-----|------|
| 0 | Black rot of tea | *Corticium invisum* | 71 | 6 | 22 |
| 1 | Brown blight of tea | *Colletotrichum gloeosporioides* | 4 | 0 | 4 |
| 2 | Leaf rust of tea | *Pucciniastrum theae* | 1,978 | 197 | 409 |
| 3 | Red Spider infested | *Oligonychus coffeae* | 435 | 42 | 128 |
| 4 | Tea Mosquito bug infested | *Helopeltis theivora* | 4,229 | 443 | 868 |
| 5 | Tea leaf (healthy) | *Camellia sinensis* | 299 | 57 | 71 |
| 6 | White spot of tea | *Phyllosticta theae* | 240 | 39 | 45 |
| 7 | Disease (general) | — | 4 | 0 | 0 |

### Directory Structure

```
AeroTea-Multimodal/
├── metadata_rgb.csv              # Sample metadata
├── load_dataset.py               # PyTorch dataset loader
├── DATASET_CARD.md
├── images/
│   ├── rgb/
│   │   ├── train/                # 7,260 RGB images
│   │   ├── val/                  # 784 RGB images
│   │   └── test/                 # 1,547 RGB images
│   └── depth/                    # 4,420 depth maps
├── labels/
│   ├── train/                    # YOLO-format labels
│   ├── val/
│   └── test/
├── annotations/
│   ├── train.json                # COCO-format annotations
│   ├── val.json
│   └── test.json
├── splits/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
└── trajectory_annotations/       # Embodied CoA annotations (test set, 442)
```

---

## Usage

```python
from load_dataset import AeroTeaMultimodal

ds = AeroTeaMultimodal(split="train")
ds.summary()

sample = ds[0]
# sample["rgb"]        -> np.ndarray (H, W, 3)
# sample["label"]      -> int (class_id)
# sample["class_name"] -> str
# sample["bboxes"]     -> list of [class_id, cx, cy, w, h] (normalised)
# sample["num_bboxes"] -> int

# COCO annotations
ann = ds.get_annotations()

# Trajectory (test split only)
ds = AeroTeaMultimodal(split="test")
traj = ds.get_trajectory("ATD_00001")
```

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 2.0 | 2025-05 | Updated to actual RGB dataset with YOLO+COCO annotations |
| 1.0 | 2025-05 | Initial release |
