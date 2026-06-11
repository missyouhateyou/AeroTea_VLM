<<<<<<< HEAD
# AeroTea_VLM
=======
# AeroTea-Datasets

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Companion dataset repository for the paper:

> **AeroTea-VLM: A UAV-Assisted Multimodal Visual Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations**

This repository contains two datasets used to evaluate the AeroTea-VLM framework:

| Dataset | Type | Samples | Classes | Modality | Source |
|---------|------|---------|---------|----------|--------|
| [AeroTea-Multimodal](./AeroTea-Multimodal/) | Self-constructed | 9,591 | 8 | RGB + Depth | UAV + field collection |
| [PlantVillage](./PlantVillage/) | Public benchmark | 54,303 | 38 (26 diseases) | RGB | Laboratory |

---

## Dataset 1: AeroTea-Multimodal

A tea leaf disease detection dataset with RGB images and YOLO-format bounding box annotations, designed for object detection and disease classification in tea plantations.

### Key Statistics

| Property | Value |
|----------|-------|
| Total images | 9,591 (RGB) + 4,420 (Depth) |
| Disease classes | 8 |
| Image resolution | RGB 640×640, Depth 640×360 |
| Format | JPG |
| Annotation types | YOLO bounding boxes + COCO JSON + Embodied CoA trajectories |
| Train / Val / Test | 7,260 / 784 / 1,547 |

### Disease Classes

| # | Class | Scientific Name | Type |
|---|-------|-----------------|------|
| 0 | Black rot of tea | *Corticium invisum* | Fungal |
| 1 | Brown blight of tea | *Colletotrichum gloeosporioides* | Fungal |
| 2 | Leaf rust of tea | *Pucciniastrum theae* | Fungal |
| 3 | Red Spider infested | *Oligonychus coffeae* | Mite damage |
| 4 | Tea Mosquito bug infested | *Helopeltis theivora* | Insect damage |
| 5 | Tea leaf (healthy) | *Camellia sinensis* | — |
| 6 | White spot of tea | *Phyllosticta theae* | Fungal |
| 7 | Disease (general) | — | — |

### Directory Structure

```
AeroTea-Multimodal/
├── metadata_rgb.csv              # Full sample metadata
├── load_dataset.py               # PyTorch dataset loader
├── DATASET_CARD.md               # Detailed dataset documentation
├── images/
│   ├── rgb/
│   │   ├── train/                # 7,260 images
│   │   ├── val/                  # 784 images
│   │   └── test/                 # 1,547 images
│   └── depth/                    # 4,420 depth images
├── labels/
│   ├── train/                    # YOLO-format labels
│   ├── val/
│   └── test/
├── annotations/
│   ├── train.json                # COCO-format annotations
│   ├── val.json
│   └── test.json
├── splits/
│   ├── train.txt                 # Split image filenames
│   ├── val.txt
│   └── test.txt
└── trajectory_annotations/       # Embodied CoA annotations (test set)
    └── ATD_xxxxx_traj.json       # <Observation, Reasoning, Action> format
```

### Quick Start

```python
from load_dataset import AeroTeaMultimodal

# Load training split
train_ds = AeroTeaMultimodal(split="train")
train_ds.summary()

# Access a sample
sample = train_ds[0]
print(sample["filename"], sample["class_name"])
print(sample["rgb"].shape)       # (H, W, 3)
print(sample["bboxes"])          # YOLO format: [class_id, cx, cy, w, h]

# Access COCO annotations
ann = train_ds.get_annotations()

# Access Embodied CoA trajectory (test split only)
test_ds = AeroTeaMultimodal(split="test")
traj = test_ds.get_trajectory("ATD_00001")
if traj:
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
>>>>>>> a7dc2dbd8e697a4b1702f7c53e51bb515b1feed6
