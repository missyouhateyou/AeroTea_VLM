<div align="center">

# AeroTea-VLM

### A UAV-Assisted Multimodal Visual Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations

**Ziyuan Liu**¹ · **Xue Li**¹\* · **Yunling Zeng**¹ · **Xingzhi Zou**² · **Xuanrong Zhang**¹

¹ *College of Computer Engineering, Guangzhou City University of Technology, Guangzhou, China*<br>
² *School of Computer Science & Technology, Beijing Jiaotong University, Beijing, China*

[Paper (under review)](#citation) · [Dataset](#aerotea-multimodal-dataset) · [Results](#main-results) · [License](#license)

</div>

---

## ✨ Highlights

- **"Heavy perception, light control"** paradigm for UAV-based disease inspection: heavy computation on altitude-aware perception, lightweight text-only action planning.
- **Alt-PE (Altitude-Aware Position Encoding)** injects real-time flight altitude into visual tokenization, enabling **scale-invariant perception** across the 1 m–5 m flight band over terraced tea plantations.
- **CATA (Cross-Altitude Topological Attention)** modulates self-attention with a depth-derived topological penalty matrix, suppressing **visual aliasing** between repetitive terrace levels.
- **Embodied Chain-of-Action (CoA)** replaces autoregressive image generation with a structured text `<Observation, Reasoning, Action>` flow mapped to discrete UAV flight primitives: **385 ms end-to-end latency** (−86.5%) with **14.2 GB** peak GPU memory.
- Built on **Qwen3-VL** with **LoRA** fine-tuning (<1% trainable parameters, single RTX 4090).


## 📄 Abstract

Current vision-language models (VLMs) used in UAV agricultural inspection encounter challenges due to scale distortion at varying flight altitudes and significant latencies from visual action planning. We present **AeroTea-VLM**, which addresses these issues by introducing a unique paradigm of "heavy perception, light control." To ensure scale-invariant perception in 3D terraced environments, we propose **Altitude-Aware Position Encoding (Alt-PE)** and **Cross-Altitude Topological Attention (CATA)**, which integrate real-time altimeter and depth data to mitigate feature aliasing. For drone navigation, our **Embodied Chain-of-Action (CoA)** module eliminates slow autoregressive image generation by directly outputting text commands, reducing end-to-end latency by 86.5% (to 385 ms) while maintaining peak GPU memory usage at 14.2 GB. Evaluation on the newly collected AeroTea-Multimodal RGB-D dataset demonstrates that AeroTea-VLM achieves **88.5% accuracy** in disease identification and an **84.2% success rate** in reasoning tasks, surpassing current baselines.

## 🧩 Method

AeroTea-VLM consists of a terrain-aware perception stack and a lightweight control stack:

| Module | Role |
| --- | --- |
| **Alt-PE** | Injects the drone's real-time flight altitude *h* into the patch-tokenization phase via sinusoidal position mapping and broadcasting, so the encoder correlates apparent lesion size with physical altitude. |
| **CATA** | Adds a topological penalty matrix `M_topo(i,j) = −(d_i − d_j)² / τ²` (pooled from the depth map) to the self-attention logits, constraining feature aggregation to the same terrace level. |
| **Embodied CoA** | Generates a templated `<Observation, Reasoning, Action>` text sequence mapped to a library of 12 discrete UAV action primitives, decoupling semantic reasoning from low-level control. |

## 📊 Main Results

**Altitude-variant disease identification & action reasoning** (AeroTea-Multimodal test set):

| Model | Disease Acc. @1 m | Disease Acc. @5 m | Reasoning Success Rate (%) | Safety Score (1–10) |
| --- | --- | --- | --- | --- |
| LLaVA-v1.6 | 68.1 | 41.2 | 18.4 | 4.1 |
| PaliGemma | 76.2 | 44.8 | 14.5 | 3.8 |
| Agile-Autonomy | – | – | 62.4 | 7.4 |
| DeepSeek-VL | 77.8 | 47.5 | 48.6 | 5.8 |
| Qwen3-VL | 78.5 | 48.3 | 52.8 | 6.2 |
| OpenVLA | 65.4 | 38.5 | 76.5 | 8.0 |
| **AeroTea-VLM (Ours)** | **88.5** | **63.2** | **84.2** | **9.2** |

**Cross-domain classification** (PlantVillage, 80/20 split):

| Model | Acc. (%) | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | --- | --- | --- |
| LLaVA-v1.6 | 74.3 | 71.9 | 69.7 | 70.8 |
| PaliGemma | 81.6 | 79.8 | 78.2 | 79.0 |
| DeepSeek-VL | 83.1 | 81.3 | 80.1 | 80.7 |
| Qwen3-VL | 84.7 | 83.1 | 81.9 | 82.5 |
| OpenVLA | 71.8 | 69.2 | 65.9 | 67.5 |
| **AeroTea-VLM (Ours)** | **86.9** | **85.7** | **84.9** | **85.3** |

**Ablation study** (contribution of each module):

| Variant | Disease Acc. @1 m | Disease Acc. @5 m | Reasoning Success Rate (%) | Safety Score (1–10) |
| --- | --- | --- | --- | --- |
| w/o Alt-PE | 87.1 | 48.4 | 76.5 | 8.8 |
| w/o CATA | 88.3 | 62.8 | 61.2 | 6.1 |
| w/o CoA | 88.6 | 63.0 | 38.4 | 5.2 |
| **AeroTea-VLM (Full)** | **88.5** | **63.2** | **84.2** | **9.2** |

**Computational efficiency** (distributed deployment, RTX 4090):

| Reasoning Paradigm | Peak Server VRAM (GB) | Latency (ms) |
| --- | --- | --- |
| Visual CoT (image generation) | 28.5 | 2,850 |
| **AeroTea-VLM (text CoA, ours)** | **14.2** | **385** |

## 📦 AeroTea-Multimodal Dataset

A UAV-collected **RGB-D** dataset for disease/pest identification and vision-language-guided flight reasoning in **terraced tea plantations**, designed for altitude-variant perception and embodied action planning.

### Overview

- **4,420 high-resolution RGB-D image pairs** across **8 disease/condition categories**
- Collected in the tea gardens of **Liannan Yao Autonomous County** (Guangdong, China) from **October 2024 to October 2025**, covering both spring and autumn harvests (diverse lighting and canopy densities)
- Platform: **AmovLab F410 quadrotor UAV** with a 1080p RGB-D sensor, flying at **1 m and 5 m above the nearest canopy surface**
- Motion-blurred and over-/under-exposed frames were discarded during curation
- Every sample includes: RGB image, depth map, bounding-box annotations, nominal flight altitude, and an Embodied Chain-of-Action trajectory annotation

## Data Split

The dataset is divided using **stratified sampling** (80% / 10% / 10%) to preserve the distribution of both disease categories and flight altitudes across all splits:

| Split | Samples |
|-------|---------|
| Train | 3,536 |
| Val   | 442   |
| Test  | 442   |
| **Total** | **4,420** |

### Disease Categories

The dataset covers 8 disease and condition categories representative of real-world terraced tea plantations:

| ID | Class | Description |
|----|-------|-------------|
| 0 | Grey Blight | *Pestalotiopsis* spp. fungal infection |
| 1 | Anthracnose | *Colletotrichum* spp. fungal leaf spot |
| 2 | Blister Blight | *Exobasidium vexans* fungal blister disease |
| 3 | Red Leaf Spot | Fungal red leaf spot disease |
| 4 | Tea Green Leafhopper | *Empoasca onukii* leafhopper feeding damage |
| 5 | Healthy Canopy | Healthy tea leaves (*Camellia sinensis*) |
| 6 | Algal Leaf Spot | *Cephaleuros virescens* algal infection |
| 7 | Sooty Mould | Fungal sooty mould on leaf surface |


### Directory Structure

```
├── README.md
└── AeroTea-Multimodal/
    ├── annotations/
    │   ├── train.json                # COCO-style annotations (train split)
    │   ├── val.json
    │   └── test.json
    ├── images/
    │   ├── rgb/{train,val,test}/     # ATD_xxxxx_rgb.jpg   — 640×640×3 JPEG
    │   └── depth/{train,val,test}/   # ATD_xxxxx_depth.jpg — 640×360×1 JPEG
    ├── labels/{train,val,test}/      # YOLO-format boxes, ATD_xxxxx_rgb.txt
    ├── metadata.csv                  # per-sample metadata (class, altitude, filenames)
    ├── splits/{train,val,test}.txt   # sample IDs per split
    └── trajectory_annotations/       # ATD_xxxxx_traj.json — CoA annotations
```

### Annotation Formats

**1. COCO-style JSON** (`annotations/*.json`) — `info` block (dataset version, license, class list), `categories`, `images` (`id`, `file_name`, `width`, `height`), and `annotations` with absolute-pixel boxes:

```json
{ "id": 1, "image_id": 1, "category_id": 0,
  "bbox": [269.6, 265.2, 112.0, 102.8], "area": 11513.6, "iscrowd": 0 }
```

**2. YOLO-format labels** (`labels/*/ATD_xxxxx_rgb.txt`) — one row per box, normalized to 0–1:

```
<class_id> <x_center> <y_center> <width> <height>
```

**3. `metadata.csv`** — one row per sample with columns:
`image_id, split, disease_class, class_id, altitude_nominal_m, rgb_filename, depth_filename, num_bboxes`

**4. `splits/*.txt`** — plain lists of sample IDs per split.

**5. Trajectory annotations** (`trajectory_annotations/ATD_xxxxx_traj.json`) — Embodied Chain-of-Action triples for the flight-reasoning task:

```json
{
  "image_id": "ATD_00001",
  "disease_class": "Grey_Blight",
  "altitude_m": 5,
  "instruction": "Conduct a detailed inspection of the tea plants for signs of Grey Blight.",
  "observation": "...",
  "reasoning": "...",
  "action_primitives": "hover; move_forward; descend to 3.0m; rotate_cw 45deg",
  "metadata": { "annotator": "Gemini 3 Pro expert model distillation pipeline", ... }
}
```

The action primitive library contains 12 commands: `ascend, descend, hover, move_forward, move_backward, move_left, move_right, rotate_cw, rotate_ccw, land, takeoff, return_to_launch`.

### Quick Start

```python
import json, csv

BASE = "AeroTea-Multimodal"

# COCO-style boxes
with open(f"{BASE}/annotations/train.json") as f:
    coco = json.load(f)
print(coco["info"]["classes"], len(coco["images"]), len(coco["annotations"]))

# Per-sample metadata (class + altitude)
with open(f"{BASE}/metadata.csv") as f:
    rows = list(csv.DictReader(f))
print(rows[0])

# Chain-of-Action trajectory
with open(f"{BASE}/trajectory_annotations/ATD_00001_traj.json") as f:
    traj = json.load(f)
print(traj["instruction"], "->", traj["action_primitives"])
```

## 🔗 External Benchmark: PlantVillage

The paper additionally evaluates the disease-classification head on the public **PlantVillage** dataset: 54,000+ leaf images across 26 disease classes of 14 crop species, captured under controlled laboratory conditions at a constant camera distance. It is used with an 80/20 train/test split to verify that Alt-PE and CATA do not degrade performance when altitude is fixed.

PlantVillage is **not included in this repository**. Download it from one of the following sources (links verified 2026-08):

| Source | Link | Note |
| --- | --- | --- |
| Mendeley Data (official) | https://data.mendeley.com/datasets/tywbtsjrjv/1 | DOI: `10.17632/tywbtsjrjv.1` |
| GitHub | https://github.com/spMohanty/PlantVillage-Dataset | Official companion repository |
| Kaggle mirror | https://www.kaggle.com/datasets/emmarex/plantdisease | Re-packaged from the GitHub source (~340 MB) |


## 📜 License

The AeroTea-Multimodal dataset is released under the **CC BY 4.0** license.

## 🙏 Acknowledgments

This work was supported by the Guangdong Provincial Science and Technology Innovation Strategy Special Fund (University Students' Science and Technology Innovation Cultivation Program), Grant No. **pdjh2025bk304**.
