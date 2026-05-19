# PlantVillage Dataset

Public benchmark dataset used for cross-domain evaluation in AeroTea-VLM (Table 2).

## Source

- **Original paper**: Hughes, D.P. & Salathé, M. (2015). "An open access repository of images on plant health to enable the development of mobile disease diagnostics." arXiv:1511.08060.
- **License**: CC0 1.0 (Public Domain)

## Dataset Statistics

| Property | Value |
|----------|-------|
| Total images | 54,303 |
| Crop species | 14 |
| Disease classes | 26 (+ 12 healthy = 38 total classes) |
| Setting | Laboratory, fixed distance, uniform background |
| Usage in paper | 80/20 train/test split |

## Crop Species and Diseases

| Crop | Diseases / Conditions |
|------|----------------------|
| Apple | Scab, Black Rot, Cedar Rust, Healthy |
| Blueberry | Healthy |
| Cherry | Powdery Mildew, Healthy |
| Corn | Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| Orange | Huanglongbing (Citrus Greening) |
| Peach | Bacterial Spot, Healthy |
| Bell Pepper | Bacterial Spot, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery Mildew |
| Strawberry | Leaf Scorch, Healthy |
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Mosaic Virus, Yellow Leaf Curl Virus, Healthy |

## Download

```bash
# Method 1: TensorFlow Datasets (recommended)
pip install tensorflow-datasets
python download_plantvillage.py --method tfds

# Method 2: KaggleHub
pip install kagglehub
python download_plantvillage.py --method kaggle
```

## Usage in AeroTea-VLM Paper

Per paper Section 4.1.1, PlantVillage is used to verify that the altitude-aware modules (Alt-PE, CATA) do NOT degrade performance when altitude is fixed. Since PlantVillage images are taken from a constant distance in laboratory conditions, the 3D perception modules should be neutral — and experimental results confirm this (AeroTea-VLM: 86.9% vs Qwen3-VL: 84.7%, Table 2).
