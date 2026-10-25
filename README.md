<div align="center">

# AeroTea-VLM

### A UAV-Assisted Multimodal Vision-Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations

**Ziyuan Liu**¹ · **Xue Li**¹\* · **Yunling Zeng**¹ · **Xingzhi Zou**² · **Xuanrong Zhang**¹

¹ *College of Computer Engineering, Guangzhou City University of Technology, Guangzhou 510800, China*<br>
² *School of Computer Science & Technology, Beijing Jiaotong University, Beijing 100044, China*

\* Corresponding author: Xue Li

[Paper](#-citation) · [Method](#-method) · [Results](#-results) · [Dataset](#-aerotea-multimodal-dataset) · [License](#-license)

</div>

---

## ✨ Highlights

- **"Heavy perception, light control."** Heavy computation is spent on altitude-aware perception; control is reduced to short text so that a single ground-station GPU can close the loop.
- **Alt-PE (Altitude-Aware Position Encoding)** injects the drone's real-time barometric/optical-flow altitude into patch tokenization, so the encoder learns how apparent lesion size relates to physical flight height. This **substantially reduces** scale-induced feature distortion across the 1 m–5 m band — it does **not** remove altitude effects: accuracy still drops from 88.5% at 1 m to 63.2% at 5 m.
- **CATA (Cross-Altitude Topological Attention)** adds a depth-derived topological penalty to self-attention, **attenuating** the visual aliasing caused by repetitive terrace levels — foreground attention concentration rises from 44.6% (CATA-free) to 89.5% (**+44.9 points**).
- **Embodied Chain-of-Action (CoA)** **avoids** autoregressive image-token generation in favour of a structured text `<Observation, Reasoning, Action>` stream mapped to discrete UAV flight primitives, cutting end-to-end latency from 2,850 ms to **385 ms** (**−86.5%**) and peak GPU memory from 28.5 GB to **14.2 GB** (**−50.2%**) — comfortably inside the 400–500 ms flight-safety budget.
- Built on **Qwen3-VL** with **LoRA** (`r=16`, `α=32`), **<1%** trainable parameters, trained in **~44 h** on a single RTX 4090.
- **88.5%** disease accuracy @1 m, **63.2%** @5 m, **84.2%** reasoning success, **9.2/10** safety score; **86.9%** top-1 on PlantVillage — beating six baselines on every axis.

## 📄 Abstract

Current vision-language models (VLMs) that are used for UAV agricultural inspection encounter significant challenges. These problems come from scale distortion when drones fly at different heights, and also from really long delays that happen during visual action planning. In this paper, we introduce AeroTea-VLM, which fixes these issues by using a special new idea called "heavy perception, light control." To make sure perception stays the same regardless of scale in 3D terraced farm areas, we came up with two new methods: Altitude-Aware Position Encoding (Alt-PE) and Cross-Altitude Topological Attention (CATA). These two methods work together by adding real-time altimeter and depth data, which helps cut down on feature aliasing problems. For how the drone moves around, our Embodied Chain-of-Action (CoA) module gets rid of the slow autoregressive image generation step. Instead, it just outputs text commands directly. This change cuts total end-to-end delay by 86.5% (down to 385 ms), and it also keeps peak GPU memory usage at 14.2 GB. We tested this whole system on a new dataset that we collected ourselves, which we call AeroTea-Multimodal RGB-D. The tests show that AeroTea-VLM gets 88.5% accuracy when identifying plant diseases, and has an 84.2% success rate on reasoning tasks. Both of these numbers are better than what existing baseline methods can get.

## 🧩 Method

<img src="docs/figures/architecture.png" alt="AeroTea-VLM architecture" width="100%">

*Left: multimodal inputs (RGB frame, altimeter reading, depth map, mission instruction). Centre: terrain-aware vision encoder with Alt-PE and CATA. Right: Embodied CoA engine emitting `<Observation, Reasoning, Action>` text, which is mapped to the flight-controller primitive library.*

| Module | Role |
| --- | --- |
| **Alt-PE** | Maps the continuous barometric altitude *h* into a high-dimensional sinusoidal embedding, then **broadcasts** it over every visual token and applies a learnable scaling factor. The encoder is thereby encouraged to correlate apparent feature size with physical altitude, **reducing — though not eliminating —** altitude-dependent variation in feature scale. |
| **CATA** | Pools the depth map to patch level and builds a topographic penalty `M_topo(i,j) = −(d_i − d_j)² / τ²`, added to the self-attention logits with temperature *τ*; attention is **biased towards** patches at the same terrace level, **attenuating** cross-altitude aliasing. |
| **Embodied CoA** | Generates a strict `<Observation, Reasoning, Action>` text sequence, optimised by the standard token-level negative log-likelihood, and maps the action segment to a **12-command** UAV primitive library. The output space stays text-only — no visual subgoals are generated. |
| **LoRA adaptation** | Low-rank adapters (`r=16`, `α=32`) are inserted **only** into the key/value projections of the vision encoder and the attention layers of the reasoning engine; the backbone stays frozen. |

Alt-PE and CATA add **no trainable parameters**: Alt-PE is a broadcasted element-wise addition at patch embedding, CATA is an `O(n²)` element-wise bias on the pre-computed penalty matrix. The dominant cost remains backbone attention, so neither module moves the latency budget.

## 🧪 Experimental Setup

**Datasets.** AeroTea-Multimodal (4,420 RGB-D pairs, 8 classes, stratified 80/10/10) for in-domain evaluation; PlantVillage (54,000+ leaf images, 26 classes, 80/20) for cross-domain evaluation under constant camera distance.

**Tasks.** (i) *Altitude-variant disease identification* — accuracy reported separately at 1 m and 5 m; (ii) *Vision-language-guided action reasoning* — Reasoning Success Rate (expert-judged semantic correctness + physical feasibility + collision-free), a 1–10 Safety Score, and end-to-end latency.

**Baselines.** LLaVA-v1.6, PaliGemma, DeepSeek-VL, Qwen3-VL, OpenVLA and Agile-Autonomy, run on identical hardware. As the paper notes, the baselines are evaluated **without domain fine-tuning**, whereas AeroTea-VLM is LoRA-tuned on the AeroTea-Multimodal training split; the ablation study isolates each module under an identical LoRA protocol.

**Training.** Qwen3-VL backbone, LoRA `r=16, α=32`, 30 epochs, AdamW (lr `2×10⁻⁴`, weight decay `0.01`, cosine schedule), FP16 mixed precision + gradient checkpointing, single **RTX 4090 (24 GB)**, ~44 h wall-clock.

**Deployment.** Frames are streamed over **ROS** to a ground station (RTX 4090); the station returns a **50–200 character** text command (< 5 kbps) that a **Pixhawk 6C** running **PX4** executes. Average link latency over the test plantation: **42 ms**; round trip **< 385 ms**.

## 📊 Results

### 1) Disease identification & action reasoning

| Model | Disease Acc. @1 m | Disease Acc. @5 m | Reasoning Success Rate (%) | Safety Score (1–10) |
| --- | --- | --- | --- | --- |
| LLaVA-v1.6 | 68.1 | 41.2 | 18.4 | 4.1 |
| PaliGemma | 76.2 | 44.8 | 14.5 | 3.8 |
| Agile-Autonomy | – | – | 62.4 | 7.4 |
| DeepSeek-VL | 77.8 | 47.5 | 48.6 | 5.8 |
| Qwen3-VL | 78.5 | 48.3 | 52.8 | 6.2 |
| OpenVLA | 65.4 | 38.5 | 76.5 | 8.0 |
| **AeroTea-VLM (Ours)** | **88.5** | **63.2** | **84.2** | **9.2** |

Conventional 2D VLMs hold up reasonably at 1 m (76–79%) but fall to 38–48% at 5 m; AeroTea-VLM leads every competitor by **≥15 points** at 5 m while remaining far from altitude-invariant itself (see the Limitations section). Purely reactive policies (OpenVLA, Agile-Autonomy) plan safely but cannot diagnose. AeroTea-VLM is the only model in this comparison that performs strongly on **both** axes.

### 2) Per-class precision / recall / F1

| Disease Class | @1 m P | @1 m R | @1 m F1 | @5 m P | @5 m R | @5 m F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Tea Green Leafhopper | 0.847 | 0.856 | 0.851 | 0.533 | 0.552 | 0.542 |
| Blister Blight | 0.901 | 0.936 | 0.918 | 0.688 | 0.688 | 0.688 |
| Red Leaf Spot | 0.884 | 0.897 | 0.890 | 0.583 | 0.583 | 0.583 |
| Healthy Canopy | 0.954 | 0.939 | 0.946 | 0.800 | 0.800 | 0.800 |
| Algal Leaf Spot | 0.857 | 0.811 | 0.833 | 0.667 | 0.750 | 0.706 |
| Grey Blight | 0.833 | 0.833 | 0.833 | 0.600 | 0.750 | 0.667 |
| Anthracnose | 0.778 | 0.700 | 0.737 | 0.500 | 0.500 | 0.500 |
| Sooty Mould | 0.750 | 1.000 | 0.857 | 0.500 | 1.000 | 0.667 |

Every class degrades from 1 m to 5 m, so scale distortion affects the whole label space. Degradation is class-dependent and tracks symptom size/contrast: broad, high-contrast symptoms (Healthy Canopy 0.946 → 0.800, Algal Leaf Spot 0.833 → 0.706) survive 5 m, while fine-grained symptoms (Tea Green Leafhopper 0.851 → 0.542, Red Leaf Spot 0.890 → 0.583) suffer most — exactly the regime Alt-PE is meant to protect and cannot fully recover once lesions fall below patch size.

### 3) Cross-domain classification (PlantVillage, 80/20)

| Model | Acc. (%) | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | --- | --- | --- |
| LLaVA-v1.6 | 74.3 | 71.9 | 69.7 | 70.8 |
| PaliGemma | 81.6 | 79.8 | 78.2 | 79.0 |
| DeepSeek-VL | 83.1 | 81.3 | 80.1 | 80.7 |
| Qwen3-VL | 84.7 | 83.1 | 81.9 | 82.5 |
| OpenVLA | 71.8 | 69.2 | 65.9 | 67.5 |
| **AeroTea-VLM (Ours)** | **86.9** | **85.7** | **84.9** | **85.3** |

The margin over Qwen3-VL narrows to **+2.2 points** — expected, because PlantVillage has no altitude variation for Alt-PE/CATA to exploit. This is the intended control condition: the 3D-aware modules do **not** degrade ordinary 2D processing.

### 4) Ablation study

| Variant | Disease Acc. @1 m | Disease Acc. @5 m | Reasoning Success Rate (%) | Safety Score (1–10) |
| --- | --- | --- | --- | --- |
| w/o Alt-PE | 87.1 | 48.4 | 76.5 | 8.8 |
| w/o CATA | 88.3 | 62.8 | 61.2 | 6.1 |
| w/o CoA | 88.6 | 63.0 | 38.4 | 5.2 |
| **AeroTea-VLM (Full)** | **88.5** | **63.2** | **84.2** | **9.2** |

All variants are fine-tuned under the same LoRA protocol, so the deltas are attributable to the modules rather than to domain adaptation: Alt-PE is worth **+14.8 points @5 m**, CATA **+3.1 safety**, CoA **+45.8 reasoning success**.

### 5) CATA under severe visual aliasing

Evaluated on an *Ambiguity-Heavy* subset of **310 held-out test images** in which background terrace covers **>40%** of the frame (never used in training or validation).

| Model Variant | Ambiguity Resolution Acc. (%) | Foreground Attention Concentration Ratio (%) |
| --- | --- | --- |
| Qwen3-VL | 41.5 | 38.2 |
| AeroTea-VLM w/o CATA | 59.8 | 44.6 |
| **AeroTea-VLM (Full)** | **82.3** | **89.5** |

Fine-tuning alone buys +6.4 points of attention concentration; CATA adds another **+44.9**. CATA operates on **relative** depth differences between patches, so it is robust to global depth offsets from sensor bias; nearest-neighbour interpolation before patch pooling handles isolated dropouts. The penalty stays discriminative as long as depth noise amplitude remains below the separation of adjacent terrace levels.

### 6) Blind expert evaluation of flight plans

Four domain experts (2 locally certified agronomists, 2 experienced mountain-terrain UAV pilots) blindly scored **150 plans** generated by three models on a 1–10 scale, with strong inter-rater agreement (**Krippendorff's α = 0.74**).

| Model | Diagnostic Professionalism | Spatial Awareness | Navigational Practicality |
| --- | --- | --- | --- |
| Qwen3-VL | 8.3 | 4.5 | 4.2 |
| OpenVLA | 6.2 | 8.1 | 7.5 |
| **AeroTea-VLM (Ours)** | **9.1** | **9.4** | **9.3** |

The baselines split along the same fault line as in the automatic metrics: a strong diagnostician with unsafe plans, or a safe pilot with no agronomy.

### 7) Computational efficiency

| Reasoning Paradigm | Hardware | Transmission Payload | Peak Server VRAM (GB) | Latency (ms) |
| --- | --- | --- | --- | --- |
| Visual CoT (image generation) | RTX 4090 | High | 28.5 | 2,850 |
| **AeroTea-VLM (text CoA, ours)** | RTX 4090 | Low | **14.2** | **385** |

Visual CoT needs 28.5 GB and ~2.85 s — almost six times over the 400–500 ms safety budget. Restricting the output space to text cuts VRAM by **50.2%** and latency by **86.5%**, and keeps the uplink under 5 kbps. With INT4 quantisation of encoder + LM, peak memory is estimated at **~4 GB**, which would fit NVIDIA Jetson Orin-class companion computers; end-to-end on-board benchmarking is left as future work.

## 📦 AeroTea-Multimodal Dataset

A UAV-collected **RGB-D** dataset for disease/pest identification and vision-language-guided flight reasoning in **terraced tea plantations**, designed for altitude-variant perception and embodied action planning.

### Overview

- **4,420 RGB-D image pairs** across **8 disease/condition categories**
- Collected in the tea gardens of **Liannan Yao Autonomous County** (Qingyuan, Guangdong, China) between **October 2024 and October 2025**, covering both spring and autumn harvests (diverse lighting and canopy density)
- Platform: **AmovLab F410 quadrotor UAV** with a 1080p RGB-D sensor, flying at **1 m and 5 m above the nearest canopy surface**; relative altitude was verified with an **onboard optical-flow ranging module** (centimetre-level accuracy at close range, where barometric altimetry is unreliable)
- Motion-blurred and over-/under-exposed frames were discarded during curation; because several conditions occur only occasionally in the region, **additional targeted flights** were conducted over areas where they were known to occur, so that every category received adequate coverage
- Every sample carries: RGB image, depth map, bounding boxes, absolute altitude, and an Embodied Chain-of-Action trajectory annotation

### Data Split

**Stratified sampling (80% / 10% / 10%)**, stratified jointly by disease category and flight altitude:

| Split | Samples |
|-------|---------|
| Train | 3,536 |
| Val   | 442   |
| Test  | 442   |
| **Total** | **4,420** |

### Disease Categories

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

```csv
image_id,split,disease_class,class_id,altitude_nominal_m,rgb_filename,depth_filename,num_bboxes
ATD_01862,test,Anthracnose,1,1,ATD_01862_rgb.jpg,ATD_01862_depth.jpg,1
```

**4. `splits/*.txt`** — plain lists of sample IDs per split.

**5. Trajectory annotations** (`trajectory_annotations/ATD_xxxxx_traj.json`) — Embodied Chain-of-Action triples for the flight-reasoning task, distilled with the Gemini 3 Pro expert-model pipeline:

```json
{
  "image_id": "ATD_00001",
  "disease_class": "Grey_Blight",
  "altitude_m": 5,
  "instruction": "Conduct a detailed inspection of the tea plants for signs of Grey Blight.",
  "observation": "Blurred image shows dense tea plant foliage; potential early-stage Grey Blight symptoms may be present but require closer inspection.",
  "reasoning": "At 5 meters altitude, the resolution is sufficient to identify general disease patterns; however, further descent may be needed for precise symptom detection.",
  "action_primitives": "hover; move_forward; descend to 3.0m; rotate_cw 45deg",
  "metadata": { "annotator": "Gemini 3 Pro expert model distillation pipeline", "format": "Embodied Chain-of-Action: <Observation, Reasoning, Action>" }
}
```

The canonical action primitive library contains 12 commands: `ascend, descend, hover, move_forward, move_backward, move_left, move_right, rotate_cw, rotate_ccw, land, takeoff, return_to_launch`. A small number of trajectories additionally carry the auxiliary commands `capture_high_res` and `inspect_foliage`; parsers should tolerate out-of-library tokens.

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

## ⚠️ Limitations

- **Scale sensitivity is reduced, not abolished.** Alt-PE narrows the altitude gap but accuracy still falls from 88.5% (1 m) to 63.2% (5 m), and symptoms that become smaller than a patch at 5 m cannot be recovered by conditioning alone. Likewise CATA biases attention towards the correct depth band rather than guaranteeing separation: once depth noise exceeds the spacing between adjacent terrace levels, the penalty stops being discriminative.
- **Alt-PE is calibrated to discrete operating points** (1 m, 5 m). Continuous descent with fast altitude change degrades the encoding; continuous altitude conditioning is future work.
- **RGB only.** Symptoms invisible in the visible spectrum are missed; multi-spectral or thermal input would raise diagnostic sensitivity.
- **Single region, two seasons.** All imagery comes from one plantation area in Liannan Yao, Guangdong, over the 2024–2025 spring/autumn harvests. Several target conditions occur only sporadically there, so their representation stays modest even after targeted flights.
- **Ground-station inference.** Full on-board operation is architecturally feasible (est. ~4 GB after INT4) but has not been benchmarked on embedded UAV computers.
- **Cultivar coverage.** Validation on other high-value terraced cultivars (Longjing, Tieguanyin) is outstanding.

## 📚 Citation

```bibtex
@article{liu2026aerotea,
  title   = {AeroTea-VLM: A UAV-Assisted Multimodal Vision-Language Model for
             Intelligent Disease and Pest Management in Terraced Tea Plantations},
  author  = {Liu, Ziyuan and Li, Xue and Zeng, Yunling and Zou, Xingzhi and Zhang, Xuanrong},
  journal = {Manuscript under review},
  year    = {2026},
  note    = {Dataset: https://github.com/Deadcoderzzz/AeroTea_VLM}
}
```

## 📜 License

The AeroTea-Multimodal dataset is released under the **CC BY 4.0** license.

## 🙏 Acknowledgments

This work was supported by the Guangdong Provincial Science and Technology Innovation Strategy Special Fund (University Students' Science and Technology Innovation Cultivation Program), Grant No. **pdjh2025bk304**.

## 📮 Data Availability

The AeroTea-Multimodal dataset is publicly available at <https://github.com/Deadcoderzzz/AeroTea_VLM>. PlantVillage is a public benchmark and is not redistributed here.
