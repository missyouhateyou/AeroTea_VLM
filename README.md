# AeroTea-Datasets

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Companion dataset repository for the paper:

> **AeroTea-VLM: A UAV-Assisted Multimodal Visual Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations**

This repository contains two datasets used to evaluate the AeroTea-VLM framework:

| Dataset | Type | Samples | Classes | Modality | Source |
|---------|------|---------|---------|----------|--------|
| [AeroTea-Multimodal](./AeroTea-Multimodal/) | Self-constructed | 4,420 | 8 | RGB-D + Altitude | UAV field collection |
| [PlantVillage](./PlantVillage/) | Public benchmark | 54,303 | 38 (26 diseases) | RGB | Laboratory |

---

## Dataset 1: AeroTea-Multimodal

A novel RGB-D dataset collected from terraced tea plantations for altitude-variant disease identification and embodied UAV action reasoning.

### Key Statistics

| Property | Value |
|----------|-------|
| Total image pairs | 4,420 (RGB + Depth) |
| Disease classes | 8 |
| Flight altitudes | 1 m, 5 m (above canopy) |
| Collection period | October 2024 – October 2025 |
| Collection site | Liannan Yao Autonomous County, Qingyuan, Guangdong, China |
| UAV platform | AmovLab F410 quadrotor |
| Sensor | 1080p RGB-D (optical-flow ranging) |
| Altitude accuracy | Centimetre-level |
| Annotation types | Bounding boxes + Embodied CoA trajectories |
| Train / Val / Test | 3,536 / 442 / 442 (80% / 10% / 10%) |

### Disease Classes

| # | Class | Scientific Name | Type |
|---|-------|-----------------|------|
| 0 | Tea Green Leafhopper | *Empoasca vitis* | Insect damage |
| 1 | Anthracnose | *Colletotrichum camelliae* | Fungal |
| 2 | Algal Leaf Spot | *Cephaleuros virescens* | Algal |
| 3 | Blister Blight | *Exobasidium vexans* | Fungal |
| 4 | Grey Blight | *Pestalotiopsis* spp. | Fungal |
| 5 | Red Leaf Spot | *Phyllosticta* spp. | Fungal |
| 6 | Sooty Mould | *Capnodium* spp. | Fungal |
| 7 | Healthy Canopy | *Camellia sinensis* | — |

### Directory Structure

```
AeroTea-Multimodal/
├── metadata.csv                 # Full sample metadata
├── load_dataset.py              # PyTorch dataset loader
├── DATASET_CARD.md              # Detailed dataset documentation
├── images/
│   ├── rgb/                     # RGB images (placeholders)
│   └── depth/                   # Depth maps (placeholders)
├── annotations/
│   ├── train.json               # COCO-format training annotations
│   ├── val.json                 # COCO-format validation annotations
│   └── test.json                # COCO-format test annotations
├── splits/
│   ├── train.txt                # Training split image IDs
│   ├── val.txt                  # Validation split image IDs
│   └── test.txt                 # Test split image IDs
└── trajectory_annotations/      # Embodied CoA annotations (test set)
    └── ATD_xxxxx_traj.json      # <Observation, Reasoning, Action> format
```

### Quick Start

```python
from load_dataset import AeroTeaMultimodal

# Load training split
train_ds = AeroTeaMultimodal(split="train")
train_ds.summary()

# Access a sample
sample = train_ds[0]
print(sample["image_id"], sample["class_name"], sample["altitude"])

# Access COCO annotations
ann = train_ds.get_annotations()

# Access Embodied CoA trajectory (test split only)
test_ds = AeroTeaMultimodal(split="test")
traj = test_ds.get_trajectory("ATD_00001")
print(traj["observation"])
print(traj["reasoning"])
print(traj["action_primitives"])
```

---

## Dataset 2: PlantVillage

Public benchmark dataset used for cross-domain evaluation (Table 2 in the paper).

### Key Statistics

| Property | Value |
|----------|-------|
| Total images | 54,303 |
| Crop species | 14 |
| Disease classes | 26 (+ 12 healthy) |
| Collection setting | Laboratory, uniform background |
| Camera distance | Fixed |
| License | CC0 1.0 (Public Domain) |
| Train / Test | 80% / 20% |

### Download

```bash
# Option 1: TensorFlow Datasets (recommended)
python PlantVillage/download_plantvillage.py --method tfds

# Option 2: KaggleHub
python PlantVillage/download_plantvillage.py --method kaggle
```

---

## Citation

If you use these datasets in your research, please cite:

```bibtex
@article{aerotea-vlm-2025,
  title={AeroTea-VLM: A UAV-Assisted Multimodal Visual Language Model for
         Intelligent Disease and Pest Management in Terraced Tea Plantations},
  author={Anonymous},
  journal={Under review},
  year={2025}
}

@article{hughes2015open,
  title={An open access repository of images on plant health to enable the
         development of mobile disease diagnostics},
  author={Hughes, David P and Salath{\'e}, Marcel},
  journal={arXiv preprint arXiv:1511.08060},
  year={2015}
}
```

## Related Real-World Datasets

The AeroTea-Multimodal dataset was informed by the following public tea disease datasets:

- [Kaggle Tea Leaf Disease](https://www.kaggle.com/datasets/saikatdatta1994/tea-leaf-disease) — 5,867 UAV images, 6 classes
- [Mendeley Real-Life Tea Leaf Disease](https://data.mendeley.com/datasets/rrff4vb35m/2) — 967 images, 5 classes
- [Mendeley Low-Shot Tea Disease](https://data.mendeley.com/datasets/dbjyfkn6jr/1) — 120 images, DJI Phantom 4 Pro

## License

- **AeroTea-Multimodal**: Creative Commons Attribution 4.0 (CC BY 4.0)
- **PlantVillage**: CC0 1.0 (Public Domain) — see original source
- **Code**: MIT License
