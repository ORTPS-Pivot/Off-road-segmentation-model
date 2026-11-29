
# Off-Road Terrain Perception System

### AI Powered Semantic Segmentation for Autonomous Terrain Understanding

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-orange)
![CUDA](https://img.shields.io/badge/CUDA-GPU-green)
![Status](https://img.shields.io/badge/Project-Hackathon-purple)

An AI powered perception system designed to interpret **off-road environments** using semantic segmentation. The system classifies terrain types such as trees, rocks, grass, bushes, and landscape at the **pixel level**, enabling autonomous systems to understand and navigate unstructured environments.

This project demonstrates how modern **transformer based vision models** can be used for **terrain perception in robotics and exploration systems**.

---

# Demo

### Example Perception Output

```
Camera Feed | Segmentation Map | Terrain Perception Dashboard
```
<img width="1428" height="266" alt="0000129" src="https://github.com/user-attachments/assets/9f5be520-dd82-4202-9143-c7ac215aa308" />

Example pipeline:

```
Input Frame → AI Segmentation → Terrain Interpretation → Rover Dashboard
```

The final output simulates a **rover style perception interface** similar to systems used in autonomous exploration vehicles.


---

# Problem Statement

Autonomous systems are typically designed for structured environments such as roads and cities.

However many real-world applications require navigation through **unstructured terrain**, including:

• deserts
• forests
• agricultural environments
• remote exploration zones

Understanding terrain is essential for:

• obstacle detection
• path planning
• safe navigation

This project builds an AI perception system capable of **interpreting complex off-road terrain**.

---

# System Architecture

The system processes camera images through multiple stages.

```
Camera Frame
     │
     ▼
Image Preprocessing
     │
     ▼
Feature Extraction (DINOv2 Vision Transformer)
     │
     ▼
ConvNeXt Segmentation Head
     │
     ▼
Semantic Segmentation Map
     │
     ▼
Visualization Engine
     │
     ▼
Terrain Perception Dashboard
```

---

# Model Architecture

The segmentation model combines **transformer feature extraction** with a lightweight segmentation head.

## Backbone

**DINOv2 Vision Transformer (ViT-S/14)**

DINOv2 is a self supervised model capable of producing powerful visual representations without requiring large labeled datasets.

Advantages:

• strong visual embeddings
• generalizable features
• robust representation learning

---

## Segmentation Head

A ConvNeXt style segmentation head converts transformer tokens into pixel level predictions.

Architecture:

```
Patch Tokens
    │
    ▼
Conv2D Stem
    │
    ▼
Depthwise Convolution
    │
    ▼
Pointwise Convolution
    │
    ▼
Segmentation Classifier
    │
    ▼
Upsampled Segmentation Map
```

---

# Terrain Classes

The system detects the following terrain categories.

| ID | Raw Mask Value | Terrain Class  |
| -- | -------------- | -------------- |
| 0  | `0`            | Background     |
| 1  | `100`          | Trees          |
| 2  | `200`          | Lush Bushes    |
| 3  | `300`          | Dry Grass      |
| 4  | `500`          | Dry Bushes     |
| 5  | `550`          | Ground Clutter |
| 6  | `600`          | Flowers        |
| 7  | `700`          | Logs           |
| 8  | `800`          | Rocks          |
| 9  | `7100`         | Landscape      |
| 10 | `10000`        | Sky            |

Each pixel in raw 16-bit `Segmentation` masks is mapped through `dataset_contract.py` into one of these 11 contiguous class IDs (`0`–`10`) across all active root scripts and legacy `Offroad_Segmentation_Scripts/` scripts.

---

# Dataset

The model is trained and evaluated on a simulated off-road segmentation dataset. By default, dataset splits are resolved relative to the repository root (and excluded from Git via `.gitignore`):

```
<dataset-root>/
├── Offroad_Segmentation_Training_Dataset/
│   ├── train/
│   │   ├── Color_Images/
│   │   └── Segmentation/
│   └── val/
│       ├── Color_Images/
│       └── Segmentation/
└── Offroad_Segmentation_testImages/
    ├── Color_Images/
    └── Segmentation/
```

Dataset statistics (enforced by default):

- Training pairs (`train`): **2857**
- Validation pairs (`val`): **317**
- Test pairs (`test`): **1002**

### Configurable Dataset Root

Store dataset archives anywhere on disk and point the verifier, training, or evaluation scripts to that directory via `--dataset-root` or the `ORTPS_DATASET_ROOT` environment variable:

```bash
# Via CLI flag
python verify_dataset.py --dataset-root /path/to/datasets
python train_segmentation.py --dataset-root /path/to/datasets
python train_segmentation_deeplabv3.py --dataset-root /path/to/datasets
python test_segmentation.py --dataset-root /path/to/datasets

# Or via environment variable
export ORTPS_DATASET_ROOT=/path/to/datasets
python train_segmentation.py
```

When working with smaller custom subsets, pass `--allow-custom-counts` explicitly.

---

# Pre-Flight Dataset Verification & Testing

Every training and evaluation script (`train_segmentation.py`, `train_segmentation_deeplabv3.py`, `test_segmentation.py`, and `Offroad_Segmentation_Scripts/*.py`) automatically runs the pre-flight gate before initializing `dinov2_vits14`, `deeplabv3_resnet50`, model checkpoints, or GPU memory.

### Standalone Verifier CLI

Run pre-flight checks directly and write a deterministic JSON manifest (`dataset_verification_manifest.json`):

```bash
# Verify canonical train (2857), val (317), and test (1002) splits + tracked binaries
python verify_dataset.py --dataset-root /path/to/datasets

# Verify a custom subset and write manifest to an explicit path
python verify_dataset.py --dataset-root /path/to/subset --allow-custom-counts --manifest-path /tmp/manifest.json

# Validate tracked binary files (PDF /FlateDecode streams, images, checkpoints) only
python verify_dataset.py --check-binaries-only
```

The verifier blocks runs with actionable remediation steps if any check fails:
- Missing split directories or unsorted/unpaired files between `Color_Images/` and `Segmentation/`
- Non-canonical split counts (unless `--allow-custom-counts` is provided) or empty splits
- Unreadable/truncated images or masks, non-2D masks, or mismatched `(width, height)` dimensions
- Raw mask pixel values outside the 11-class terrain taxonomy (`0`–`10000`)
- Duplicate images within a split or leaked images across `train`, `val`, and `test` via SHA-256 hashing
- Corrupted tracked binary streams (such as broken PDF `/FlateDecode` zlib streams)

### Offline Clean-Clone Unit Tests

Run the synthetic `pytest` suite from a clean clone without external dataset zips or network downloads:

```bash
pytest -v
```

---

# Training Pipeline

### Image Resolution

```
480 × 270
```

### Data Augmentation

• random horizontal flip
• brightness and contrast jitter
• normalization

### Loss Function

```
CrossEntropy Loss
```

### Optimizer

```
AdamW
learning rate: 1e-4
```

### Training Configuration

Batch size: 2
Epochs: 20
GPU: NVIDIA RTX 3050

---

# Model Performance

| Metric         | Score |
| -------------- | ----- |
| Mean IoU       |<img width="1000" height="500" alt="iou_curve" src="https://github.com/user-attachments/assets/d21644dc-9361-4eac-a7e0-5e0a740fcc15" /> |
 Pixel Accuracy |<img width="1000" height="500" alt="accuracy_curve" src="https://github.com/user-attachments/assets/3e962c33-98a0-4c48-ae4e-9b7f777798fd" /> |

While the system demonstrates good pixel accuracy, segmentation performance can be further improved with advanced architectures.

---

# Visualization Pipeline

To simulate real robotics perception systems, the output is visualized as a **terrain perception dashboard**.

Each frame includes:

```
Camera View | Semantic Segmentation | AI Terrain Interpretation
```

Features:

• colored terrain segmentation
• labeled terrain regions
• bounding boxes for detected terrain
• rover style perception interface

Small fragmented segments are filtered to maintain clean visualization.

---

# Output Structure

```
predictions
│
├── masks
│   Raw predicted segmentation masks
│
├── masks_color
│   Colored segmentation maps
│
└── overlay
    Terrain perception dashboard frames
```

---

# Video Generation

After inference, frames can be converted into a demo video.

Example command:

```
ffmpeg -framerate 24 -pattern_type glob -i "predictions/overlay/*.png" -pix_fmt yuv420p terrain_perception_demo.mp4
```

---

# Applications

This system can support multiple real world domains.

• autonomous off-road vehicles
• agricultural robotics
• search and rescue robots
• exploration rovers
• autonomous drones

Terrain perception is critical for **navigation in environments without structured infrastructure**.

---

# Future Improvements

Potential improvements include:

• DeepLabV3 or SegFormer segmentation architectures
• fine tuning the transformer backbone
• class balancing techniques
• terrain traversability estimation
• deployment on embedded robotics platforms

---

# Repository Structure

```
Off-road-segmentation-model/
│
├── dataset_contract.py                   # Shared 11-class taxonomy & path resolver
├── verify_dataset.py                     # Standalone dataset verifier CLI & pre-flight gate
├── train_segmentation.py                 # DINOv2 + ConvNeXt segmentation training
├── train_segmentation_deeplabv3.py       # DeepLabV3-ResNet50 training
├── test_segmentation.py                  # Evaluation & rover perception dashboard
├── visualize.py                          # Mask colorization utility
│
├── Offroad_Segmentation_Scripts/         # Legacy training, evaluation & setup scripts
├── tests/                                # Offline synthetic pytest suite
│
├── Offroad_Segmentation_Training_Dataset/ # Extracted train/val splits (gitignored)
├── Offroad_Segmentation_testImages/       # Extracted test split (gitignored)
├── predictions/                          # Saved evaluation outputs
└── README.md
```

---

# Tech Stack

Python
PyTorch
Torchvision
OpenCV
DINOv2
FFmpeg

---

# Conclusion

This project demonstrates how modern vision transformers combined with semantic segmentation can enable **terrain understanding in unstructured environments**.

Such systems are essential for the next generation of **autonomous robotics and exploration platforms**.


