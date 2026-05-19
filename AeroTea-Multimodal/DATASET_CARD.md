# AeroTea-Multimodal Dataset Card

## Dataset Overview

**AeroTea-Multimodal** is a novel RGB-D dataset specifically designed for vision-language model (VLM) training and evaluation in UAV-based precision agriculture. Collected from terraced tea plantations in southern China, it is the first dataset to pair altitude-aware visual data with embodied action trajectory annotations for intelligent disease management.

- **Paper**: AeroTea-VLM: A UAV-Assisted Multimodal Visual Language Model for Intelligent Disease and Pest Management in Terraced Tea Plantations
- **Point of Contact**: See paper for author contact information
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## Dataset Composition

### Images

| Property | Value |
|----------|-------|
| Total samples | 4,420 |
| Modalities | RGB (1920×1080) + Depth (1920×1080) |
| Format | PNG (lossless) |
| Colour space | RGB |
| Altitude telemetry | Per-image optical-flow ranging (metres) |

### Splits

| Split | Samples | Percentage |
|-------|---------|------------|
| Train | 3,536 | 80% |
| Validation | 442 | 10% |
| Test | 442 | 10% |

Stratification is performed by (disease_class, altitude) to ensure balanced representation across altitude levels and disease categories.

### Class Distribution

| Class ID | Disease | Train | Val | Test | Total |
|----------|---------|-------|-----|------|-------|
| 0 | Tea Green Leafhopper | ~517 | ~65 | ~64 | ~646 |
| 1 | Anthracnose | ~447 | ~56 | ~56 | ~559 |
| 2 | Algal Leaf Spot | ~444 | ~56 | ~54 | ~554 |
| 3 | Blister Blight | ~468 | ~58 | ~59 | ~585 |
| 4 | Grey Blight | ~397 | ~50 | ~49 | ~496 |
| 5 | Red Leaf Spot | ~389 | ~48 | ~50 | ~487 |
| 6 | Sooty Mould | ~409 | ~51 | ~52 | ~512 |
| 7 | Healthy Canopy | ~465 | ~58 | ~58 | ~581 |

### Altitude Distribution

| Altitude | Approximate Samples | Percentage |
|----------|--------------------|------------|
| 1 metre | ~2,189 | ~49.5% |
| 5 metre | ~2,231 | ~50.5% |

---

## Collection Methodology

### Site Description

- **Location**: Liannan Yao Autonomous County, Qingyuan City, Guangdong Province, China
- **Terrain**: Terraced tea plantations (Camelia sinensis) on hillside slopes
- **Collection seasons**: Spring harvest (April–May 2024) and Autumn harvest (September–October 2024–2025)
- **Environmental conditions**: Natural outdoor lighting, variable canopy density

### Hardware Platform

| Component | Specification |
|-----------|---------------|
| UAV frame | AmovLab F410 quadrotor |
| RGB-D sensor | 1080p stereo depth camera |
| Altitude sensor | Optical-flow ranging module (cm-level accuracy) |
| Flight controller | Pixhawk 6C / PX4 autopilot |
| Companion computer | Ground station with NVIDIA RTX 4090 |

### Collection Protocol

1. UAV operates at two strictly controlled relative altitudes: 1.0 m and 5.0 m above the nearest canopy surface
2. Altitude is verified by optical-flow ranging (not barometric altimeter, which is insufficiently precise at low ranges)
3. Flights cover each terrace level independently to ensure adequate coverage of all disease categories
4. Frames with motion blur, overexposure, or underexposure are discarded during quality control
5. For under-represented categories, supplementary flights are conducted in plantation zones where those conditions were previously identified

### Data Augmentation

No synthetic augmentation is applied to the released dataset. However, the paper notes that additional data was collected for minority classes by planning extra UAV flights in affected plantation zones.

---

## Annotation Schema

### Bounding Box Annotations (COCO Format)

Each image in the dataset includes bounding box annotations for visible disease lesions:

```json
{
  "id": 0,
  "image_id": 0,
  "category_id": 0,
  "bbox": [0.15, 0.23, 0.12, 0.08],
  "area": 0.0096,
  "iscrowd": 0
}
```

- **bbox**: [x, y, width, height] in normalised coordinates [0, 1]
- **category_id**: Integer index into the 8 disease classes
- **iscrowd**: Always 0 (individual lesion annotations)

### Embodied CoA Trajectory Annotations

Each test-set sample includes an action trajectory in the Embodied Chain-of-Action format:

```json
{
  "image_id": "ATD_00001",
  "disease_class": "Anthracnose",
  "altitude_m": 1.0,
  "instruction": "Inspect tea canopy for Anthracnose at 1.0 m altitude.",
  "observation": "Brown necrotic lesions with concentric rings observed...",
  "reasoning": "Concentric ring pattern with brown margins matches Colletotrichum camelliae...",
  "action_primitives": "hover; capture_high_res(lower_left); rotate_cw 15deg; move_right 0.3m",
  "metadata": {
    "annotator": "Gemini-3-Pro (expert model distillation)",
    "format": "Embodied Chain-of-Action: <Observation, Reasoning, Action>",
    "action_library": ["ascend", "descend", "hover", "move_forward", "move_backward", ...]
  }
}
```

The trajectory follows the **<Observation, Reasoning, Action>** tripartite structure defined in paper §3.3. Action primitives map to a predefined library of discrete UAV commands:

| Primitive | Description |
|-----------|-------------|
| `ascend` | Increase altitude |
| `descend` | Decrease altitude |
| `hover` | Maintain position |
| `move_forward` / `move_backward` | Horizontal translation |
| `move_left` / `move_right` | Lateral translation |
| `rotate_cw` / `rotate_ccw` | Yaw rotation |
| `land` | Touchdown |
| `takeoff` | Launch |
| `return_to_launch` | Return to home point |
| `capture_high_res(region)` | High-resolution capture of specified region |
| `continue_mission` | Proceed to next waypoint |

---

## Usage

### For Disease Identification (Task 1 in Paper)

Evaluate classification accuracy at 1 m and 5 m altitudes separately:

```python
from load_dataset import AeroTeaMultimodal

for split in ["train", "val", "test"]:
    ds = AeroTeaMultimodal(split=split)
    for sample in ds:
        # sample["rgb"], sample["depth"], sample["altitude"], sample["label"]
        ...
```

Paper results (AeroTea-VLM): 88.5% @ 1m, 63.2% @ 5m (Table 1).

### For Action Reasoning (Task 2 in Paper)

Evaluate on the test split using trajectory annotations:

```python
ds = AeroTeaMultimodal(split="test")
traj = ds.get_trajectory("ATD_00001")
# traj["observation"], traj["reasoning"], traj["action_primitives"]
```

Paper results (AeroTea-VLM): 84.2% Reasoning Success Rate, 9.2 Safety Score (Table 1).

---

## Ethical Considerations

- **Collection authorisation**: Data collected under agreement with tea plantation management in Liannan Yao Autonomous County
- **Privacy**: No personally identifiable information; all images depict agricultural scenes only
- **Bias awareness**: Dataset represents Camellia sinensis varieties grown in Guangdong terraced plantations; generalisability to other cultivars (e.g., Longjing, Tieguanyin) requires further validation
- **Environmental impact**: UAV flights were conducted during routine inspection schedules to minimise additional carbon footprint

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-05 | Initial release accompanying AeroTea-VLM paper |

---

## References

1. AeroTea-VLM paper (under review, 2025)
2. Datta, S. & Gupta, N. (2023). "A novel approach for the detection of tea leaf disease using deep neural network." *Procedia Computer Science*, 218, 2273-2286.
3. Hughes, D.P. & Salathé, M. (2015). "An open access repository of images on plant health." arXiv:1511.08060.
