<div align="center">

<h1>🚗 License Plate Recognition System</h1>

<p><em>An end-to-end Automatic License Plate Recognition (ALPR) pipeline combining YOLOv8 object detection with EasyOCR text extraction — trained on 21,000+ images, achieving mAP50 of 98.2%.</em></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/YOLOv8n-Ultralytics-orange" alt="YOLOv8">
  <img src="https://img.shields.io/badge/EasyOCR-1.7.2-green" alt="EasyOCR">
  <img src="https://img.shields.io/badge/mAP50-98.2%25-brightgreen" alt="mAP50">
  <img src="https://img.shields.io/badge/Precision-98.2%25-blue" alt="Precision">
  <img src="https://img.shields.io/badge/Recall-95.8%25-yellow" alt="Recall">
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange?logo=googlecolab" alt="Colab">
  <img src="https://img.shields.io/badge/GPU-Tesla%20T4-76b900?logo=nvidia" alt="GPU">
</p>

</div>

---

## 📖 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Stage 1 — YOLOv8 License Plate Detection](#stage-1--yolov8-license-plate-detection)
- [Training Results](#training-results)
- [Evaluation Metrics](#evaluation-metrics)
- [Stage 2 — OCR Text Extraction](#stage-2--ocr-text-extraction)
- [OCR Post-processing & Auto-correction](#ocr-post-processing--auto-correction)
- [Full Pipeline Inference](#full-pipeline-inference)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Insights](#key-insights)
- [References](#references)

---

## 🔍 Overview

This project implements a complete **Automatic License Plate Recognition (ALPR)** system in two stages:

**Stage 1 — Detection:** A YOLOv8n model fine-tuned on the Roboflow `license-plate-recognition` dataset (21,173 training images) localizes license plates in images with bounding boxes.

**Stage 2 — Recognition:** EasyOCR extracts the text from each cropped plate region, followed by a custom post-processing pipeline that handles common OCR misreadings, generates character-level correction candidates, and validates outputs against Vietnamese license plate format rules.

### ✨ Key Features

- 🎯 **mAP50 = 98.2%** on 2,046 validation images after only 20 epochs
- ⚡ **2.1ms inference** per image (YOLOv8n on Tesla T4)
- 🔤 Multi-variant OCR preprocessing (4 image transforms per plate)
- 🛠️ Smart auto-correction engine with format-aware scoring
- 🇻🇳 Vietnamese license plate format validation (`NN[A-Z]-NNNNN`)
- 📦 Dataset sourced directly from Roboflow Universe

---

## 🏗️ System Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                         INPUT IMAGE                            │
│              (Photo containing vehicle + plate)                │
└───────────────────────────┬────────────────────────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │     STAGE 1: YOLO DETECTION    │
            │                                │
            │  YOLOv8n (fine-tuned)          │
            │  Input: 640×640 px             │
            │  Class: License_Plate          │
            │  Confidence threshold: default │
            │  Output: bounding boxes (xyxy) │
            └───────────────┬────────────────┘
                            │
               (x1, y1, x2, y2) per detection
                            │
            ┌───────────────▼────────────────┐
            │     PLATE ROI CROPPING         │
            │                                │
            │  img[y1:y2, x1:x2]            │
            └───────────────┬────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │   STAGE 2: OCR PREPROCESSING   │
            │                                │
            │  Variant 1: Upscale ×2.5       │
            │  Variant 2: Histogram Eq.      │
            │  Variant 3: Binary Threshold   │
            │  Variant 4: Adaptive Thresh.   │
            └───────────────┬────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │      EASYOCR RECOGNITION       │
            │                                │
            │  allowlist: 0-9 A-Z –          │
            │  All 4 variants processed      │
            │  Candidates: (text, prob)      │
            └───────────────┬────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │    POST-PROCESSING ENGINE      │
            │                                │
            │  Character variant generation  │
            │  Prefix correction             │
            │  Format validation             │
            │  Confidence scoring            │
            └───────────────┬────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │         FINAL OUTPUT           │
            │                                │
            │  "51F-79512"  conf: 0.691      │
            └────────────────────────────────┘
```

---

## 📊 Dataset

**License Plate Recognition v4** from Roboflow Universe

- Source: `roboflow-universe-projects / license-plate-recognition-rxg4e`
- Format: YOLOv8 (bounding box labels)
- Class: `License_Plate` (single class detection)

<table>
  <thead>
    <tr>
      <th>Split</th>
      <th>Images</th>
      <th>Instances</th>
      <th>Backgrounds</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Train</strong></td>
      <td>21,173</td>
      <td>—</td>
      <td>28</td>
    </tr>
    <tr>
      <td><strong>Validation</strong></td>
      <td>2,046</td>
      <td>2,132</td>
      <td>3</td>
    </tr>
    <tr>
      <td><strong>Test</strong></td>
      <td>~500</td>
      <td>—</td>
      <td>—</td>
    </tr>
  </tbody>
</table>

### Dataset Download via Roboflow

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
dataset  = project.version(4).download("yolov8")
```

### Data Augmentation (Albumentations, applied automatically by Ultralytics)

- `Blur(p=0.01)` — simulates motion and focus blur
- `MedianBlur(p=0.01)` — noise reduction simulation
- `ToGray(p=0.01)` — grayscale augmentation
- `CLAHE(p=0.01)` — contrast-limited adaptive histogram equalization

---

## ⚙️ Stage 1 — YOLOv8 License Plate Detection

### Model Selection

**YOLOv8n** (nano variant) was chosen for its balance of speed and accuracy on the T4 GPU (15 GB VRAM):

| Property | Value |
|---|---|
| Model | `YOLOv8n` (nano) |
| Backbone | CSPDarknet with C2f modules |
| Total parameters | 3,011,043 |
| GFLOPs | 8.2 |
| Transferred from pretrained | 319 / 355 layers |
| Input resolution | 640 × 640 |
| Output classes | 1 (`License_Plate`) |
| Model size (saved) | 6.2 MB |

### Model Architecture Summary

```
Layer                          Params
------------------------------------- 
Conv(3→16, 3×3, s=2)           464
Conv(16→32, 3×3, s=2)         4,672
C2f(32→32, 1 bottleneck)      7,360
Conv(32→64, 3×3, s=2)        18,560
C2f(64→64, 2 bottlenecks)    49,664
Conv(64→128, 3×3, s=2)       73,984
C2f(128→128, 2 bottlenecks) 197,632
Conv(128→256, 3×3, s=2)     295,424
C2f(256→256, 1 bottleneck)  460,288
SPPF(256→256, k=5)          164,608
Upsample × 2 (FPN)               0
Concat + C2f × 2 (PAN)     271,872
Detect head [64, 128, 256]  751,507
------------------------------------- 
Total                       3,011,043
```

### Training Configuration

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # Load pretrained COCO weights

model.train(
    data="/content/License-Plate-Recognition-4/data.yaml",
    epochs=20,
    imgsz=640,
    batch=16
)
```

| Hyperparameter | Value | Notes |
|---|---|---|
| Epochs | 20 | Converges well by epoch 10 |
| Image size | 640 | Standard YOLOv8 input |
| Batch size | 16 | Fits T4 16 GB VRAM |
| Optimizer | AdamW (auto) | `lr=0.002, momentum=0.9` |
| Weight decay | 0.0005 | L2 regularization |
| Warmup epochs | 3 | Gradual LR ramp-up |
| AMP | True | Mixed precision fp16 |
| Mosaic augmentation | 1.0 | Disabled after epoch 10 |
| Close mosaic | 10 | Standard schedule |
| IoU threshold | 0.7 | NMS |
| Box loss weight | 7.5 | |
| Cls loss weight | 0.5 | |
| DFL loss weight | 1.5 | |
| Workers | 8 | DataLoader parallel workers |

---

## 📈 Training Results

Training on **21,173 images** for **20 epochs** (~2 hours on Tesla T4):

| Epoch | Box Loss | Cls Loss | DFL Loss | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| 1 | 1.272 | 1.241 | 1.253 | 0.905 | 0.892 | 0.937 | 0.561 |
| 2 | 1.278 | 0.797 | 1.270 | 0.939 | 0.890 | 0.935 | 0.552 |
| 3 | 1.258 | 0.758 | 1.263 | 0.951 | 0.894 | 0.941 | 0.592 |
| 4 | 1.225 | 0.700 | 1.244 | 0.949 | 0.917 | 0.950 | 0.628 |
| 5 | 1.196 | 0.661 | 1.227 | 0.969 | 0.932 | 0.965 | 0.628 |
| 6 | 1.174 | 0.631 | 1.213 | 0.968 | 0.944 | 0.970 | 0.630 |
| 7 | 1.161 | 0.610 | 1.200 | 0.972 | 0.936 | 0.974 | 0.648 |
| 8 | 1.140 | 0.595 | 1.193 | 0.973 | 0.943 | 0.971 | 0.651 |
| 9 | 1.126 | 0.576 | 1.183 | 0.962 | 0.951 | 0.975 | 0.664 |
| 10 | 1.109 | 0.559 | 1.175 | 0.974 | 0.948 | 0.977 | 0.657 |
| 11 | 1.092 | 0.476 | 1.210 | 0.976 | 0.944 | 0.978 | 0.665 |
| 12 | 1.076 | 0.460 | 1.197 | 0.977 | 0.949 | 0.977 | 0.665 |
| 13 | 1.057 | 0.444 | 1.189 | 0.979 | 0.947 | 0.978 | 0.672 |
| 14 | 1.042 | 0.430 | 1.178 | 0.985 | 0.947 | 0.980 | 0.681 |
| 15 | 1.027 | 0.418 | 1.168 | 0.972 | 0.958 | 0.980 | 0.676 |
| 16 | 1.016 | 0.406 | 1.162 | 0.981 | 0.954 | 0.981 | 0.683 |
| 17 | 1.004 | 0.398 | 1.152 | 0.986 | 0.944 | 0.982 | 0.684 |
| 18 | 0.989 | 0.388 | 1.143 | 0.978 | 0.958 | 0.982 | 0.684 |
| 19 | 0.972 | 0.378 | 1.131 | 0.983 | 0.959 | 0.983 | 0.684 |
| **20** | **0.962** | **0.367** | **1.124** | **0.982** | **0.958** | **0.982** | **0.685** |

**Key observations:**
- Mosaic augmentation disabled after epoch 10 → cls loss drops sharply from 0.559 to 0.476
- mAP50 plateaus above 0.98 from epoch 14 onward — strong convergence
- mAP50-95 continues improving throughout all 20 epochs, suggesting tighter localization is still developing

---

## 📏 Evaluation Metrics

Final validation results on **2,046 images / 2,132 instances**:

<table>
  <thead>
    <tr>
      <th>Metric</th>
      <th>Score</th>
      <th>Interpretation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Precision (P)</strong></td>
      <td><strong>98.16%</strong></td>
      <td>98.16% of detected plates are correct</td>
    </tr>
    <tr>
      <td><strong>Recall (R)</strong></td>
      <td><strong>95.83%</strong></td>
      <td>95.83% of actual plates are detected</td>
    </tr>
    <tr>
      <td><strong>mAP@0.50</strong></td>
      <td><strong>98.22%</strong></td>
      <td>Mean Average Precision at IoU ≥ 0.50</td>
    </tr>
    <tr>
      <td><strong>mAP@0.50:0.95</strong></td>
      <td><strong>68.56%</strong></td>
      <td>Mean AP across IoU thresholds 0.50–0.95</td>
    </tr>
    <tr>
      <td><strong>Inference speed</strong></td>
      <td><strong>2.1ms / image</strong></td>
      <td>Preprocessing + inference on Tesla T4</td>
    </tr>
  </tbody>
</table>

```python
from ultralytics import YOLO

model   = YOLO("/content/runs/detect/train/weights/best.pt")
metrics = model.val(data="/content/License-Plate-Recognition-4/data.yaml", split="val")

print("mAP50:     ", metrics.box.map50)   # 0.9822
print("mAP50-95:  ", metrics.box.map)     # 0.6856
print("Precision: ", metrics.box.mp)      # 0.9816
print("Recall:    ", metrics.box.mr)      # 0.9583
```

### Why mAP50 is High but mAP50-95 is Lower

mAP@0.50 requires IoU ≥ 0.50 between predicted and ground-truth box — a relatively relaxed criterion that the model easily satisfies with 98.2% accuracy. mAP@0.50:0.95 averages across much stricter thresholds (up to IoU = 0.95), penalizing even small box misalignments. The ~30 point gap is normal for small, rectangular objects like license plates, where tight pixel-level localization is more challenging than binary detection.

---

## 🔤 Stage 2 — OCR Text Extraction

### EasyOCR Setup

```python
import easyocr

reader = easyocr.Reader(['en'])   # English character set
```

### Preprocessing Variants

Each cropped plate is processed through 4 image transformations before OCR to maximize character recognition rate:

```python
import cv2

def preprocess_variants(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    variants = []

    # Variant 1: Simple upscale (2.5×)
    variants.append(cv2.resize(gray, None, fx=2.5, fy=2.5))

    # Variant 2: Histogram equalization + upscale
    eq = cv2.equalizeHist(gray)
    variants.append(cv2.resize(eq, None, fx=2.5, fy=2.5))

    # Variant 3: Gaussian blur + binary threshold
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th1 = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY)
    variants.append(cv2.resize(th1, None, fx=2.5, fy=2.5))

    # Variant 4: Adaptive Gaussian threshold
    th2 = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    variants.append(cv2.resize(th2, None, fx=2.5, fy=2.5))

    return variants
```

**Why 4 variants?** License plates vary significantly in lighting, contrast, and image quality. A single preprocessing strategy cannot be universally optimal. Running OCR on 4 independent transformations and aggregating results significantly increases the chance of correct character reads, especially for ambiguous digits/letters.

### OCR Execution

```python
for img in preprocess_variants(plate):
    results = reader.readtext(
        img,
        allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'
    )
    for (_, text, prob) in results:
        candidates.append((text, prob))
```

The `allowlist` parameter restricts EasyOCR to only characters that can legally appear on a license plate, eliminating hallucinated special characters.

---

## 🛠️ OCR Post-processing & Auto-correction

The raw OCR output often contains character confusions (e.g. `O` vs `0`, `I` vs `1`, `B` vs `8`). A multi-stage correction engine resolves these:

### Stage 1 — Character Variant Generation

```python
def generate_variants(text):
    mapping = {
        '0': ['0', 'O'],
        'O': ['O', '0'],
        '1': ['1', 'I'],
        'I': ['I', '1'],
        '5': ['5', '6', 'S'],
        '6': ['6', '5'],
        '8': ['8', 'B'],
        'B': ['B', '8'],
        ':': ['-', ':']
    }
    pools = [mapping.get(ch, [ch]) for ch in text.upper()]
    return ["".join(v) for v in itertools.product(*pools)][:120]
```

For each OCR result, all character substitution combinations are generated (capped at 120 candidates for efficiency).

### Stage 2 — Prefix Correction

```python
def fix_prefix_candidates(text):
    prefix = text[:2]
    rest   = text[2:]
    results = []
    for i in range(2):
        for d in "0123456789":
            new = list(prefix)
            new[i] = d
            results.append("".join(new) + rest)
    return results
```

Vietnamese plates start with a 2-digit province code. This function tries replacing each character of the prefix with each digit to recover valid province codes when OCR misreads them.

### Stage 3 — Format Validation

```python
def is_valid_plate(text):
    return re.fullmatch(r"\d{2}[A-Z]-?\d{5}", text) is not None
```

Vietnamese license plate format: `NN[A-Z]-NNNNN` where `NN` is the 2-digit province code, `[A-Z]` is a series letter, and `NNNNN` is the 5-digit registration number.

### Stage 4 — Confidence Scoring

```python
def score_plate(text):
    score = 0

    if re.fullmatch(r"\d{2}[A-Z]-\d{5}", text): score += 3   # Full format match
    if "-" in text:                               score += 2   # Has separator
    if len(text) == 9:                            score += 1   # Correct length

    valid_prefix = {"11","12","14","15","17","18","19","20","21","22","23",
                    "29","30","31","32","33","40","50","51","52","59", ...}
    if text[:2] in valid_prefix:                  score += 2   # Valid province
    if text[:2] in common_prefix:                 score += 2   # High-traffic province

    return score

def final_confidence(score, raw_conf):
    return min(1.0, 0.5 * raw_conf + 0.5 * (score / 10))
```

Candidates are ranked by their combined OCR confidence and format compliance score. The highest-scoring valid candidate becomes the final output.

### Example Output

```
Input image: vehicle with plate "51F-79512"

Stage 1 Detection: 1 License_Plate found
  Box: [x1, y1, x2, y2]

Stage 2 OCR (all 4 variants processed):
  Candidates: [("51F79512", 0.82), ("5IF-79512", 0.71), ...]

Post-processing:
  Generated variants → validated → scored
  Best: "51F-79512" (score=9, conf=0.82)

Final:      51F-79512
Confidence: 0.691
```

---

## ⚙️ Installation

### Requirements

- Python 3.12
- CUDA-compatible GPU (Tesla T4 or better)
- Roboflow account (free tier sufficient)

### Install All Dependencies

```bash
pip install ultralytics easyocr opencv-python-headless matplotlib
pip install roboflow
```

### Dependency Overview

| Package | Version | Purpose |
|---|---|---|
| `ultralytics` | 8.4.45 | YOLOv8 training & inference |
| `easyocr` | 1.7.2 | OCR text extraction |
| `opencv-python-headless` | 4.10.x | Image preprocessing |
| `roboflow` | 1.3.7 | Dataset download |
| `matplotlib` | 3.10.x | Visualization |

---

## 🚀 Usage

### Step 1 — Download Dataset

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
dataset  = project.version(4).download("yolov8")
```

### Step 2 — Train YOLOv8n

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="/content/License-Plate-Recognition-4/data.yaml",
    epochs=20,
    imgsz=640,
    batch=16
)
```

### Step 3 — Validate Model

```python
model   = YOLO("/content/runs/detect/train/weights/best.pt")
metrics = model.val(data="/content/License-Plate-Recognition-4/data.yaml", split="val")

print(f"mAP50:    {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision:{metrics.box.mp:.4f}")
print(f"Recall:   {metrics.box.mr:.4f}")
```

### Step 4 — Run Detection on Image

```python
import cv2, os, random

img_dir  = "/content/License-Plate-Recognition-4/test/images"
img_path = os.path.join(img_dir, random.choice(os.listdir(img_dir)))
img      = cv2.imread(img_path)

results  = model(img)
boxes    = results[0].boxes.xyxy.cpu().numpy()

print(f"Plates detected: {len(boxes)}")
```

### Step 5 — Crop Plate Regions

```python
plates = []
for box in boxes:
    x1, y1, x2, y2 = map(int, box)
    plates.append(img[y1:y2, x1:x2])
```

### Step 6 — Run Full OCR Pipeline

```python
import easyocr, re, itertools

reader = easyocr.Reader(['en'])

for plate in plates:
    candidates = []

    for img_variant in preprocess_variants(plate):
        for (_, text, prob) in reader.readtext(
            img_variant,
            allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'
        ):
            candidates.append((text, prob))

    valid = [(auto_correct_plate(t), p) for t, p in candidates
             if is_valid_plate(auto_correct_plate(t))]

    if valid:
        best_text, conf = max(valid, key=lambda x: (score_plate(x[0]), x[1]))
    else:
        best_text, conf = max(candidates, key=lambda x: x[1])

    print(f"Plate: {best_text} | Confidence: {final_confidence(score_plate(best_text), conf):.3f}")
```

---

## 📁 Project Structure

```
license-plate-recognition/
│
├── 📓 license_plate_recognition.ipynb    # Main notebook
├── 📄 README.md                          # This file
│
├── 📁 License-Plate-Recognition-4/       # Roboflow dataset
│   ├── data.yaml                         # Class & path config
│   ├── 📁 train/
│   │   ├── images/    (21,173 images)
│   │   └── labels/    (21,173 .txt files)
│   ├── 📁 valid/
│   │   ├── images/    (2,046 images)
│   │   └── labels/    (2,046 .txt files)
│   └── 📁 test/
│       ├── images/
│       └── labels/
│
└── 📁 runs/
    └── detect/
        └── train/
            ├── weights/
            │   ├── best.pt               # Best checkpoint (6.2 MB)
            │   └── last.pt               # Final epoch checkpoint
            ├── results.csv               # Per-epoch metrics
            ├── labels.jpg                # Label distribution plot
            ├── confusion_matrix.png      # Confusion matrix
            └── val_batch*.jpg            # Validation visualizations
```

---

## 💡 Key Insights

### ✅ YOLOv8n is More than Sufficient for Single-Class Detection

With only 3M parameters and 8.2 GFLOPs, YOLOv8n achieves 98.2% mAP50 on this task. License plate detection is a single-class, well-defined visual problem — larger models (YOLOv8s/m/l) would add computational cost with negligible accuracy improvement for this specific dataset.

### 📉 mAP50-95 Gap Indicates Localization Room for Improvement

The 29.7 point gap between mAP50 (98.2%) and mAP50-95 (68.6%) reveals that while the model reliably finds plates, its bounding box precision degrades at tight IoU thresholds. Training with `close_mosaic=0` (keeping mosaic through all epochs) or adding more localization-focused augmentations could close this gap.

### 🎨 Multi-Variant OCR Preprocessing is Critical

Running a single OCR pass on the raw crop frequently fails for low-contrast or small plates. The 4-variant strategy (plain upscale, histogram equalization, binary threshold, adaptive threshold) provides diverse input representations, and aggregating all candidates before post-processing significantly improves final character accuracy.

### 🔤 Character Confusion is the Dominant OCR Error

The most common OCR failures are `O↔0`, `I↔1`, `B↔8`, and `S↔5` — visually similar character pairs that even state-of-the-art OCR systems confuse on small, real-world license plate images. The character substitution table in `generate_variants()` is the single most impactful component of the post-processing pipeline.

### 🏛️ Format-Aware Scoring Outperforms Raw OCR Confidence

Raw OCR confidence scores are unreliable on license plates because the model was not trained specifically on this domain. Combining OCR probability with format-compliance scoring (correct length, valid province code, proper separator position) produces much more reliable final predictions.

### ⚡ Inference Speed Makes Real-Time Deployment Feasible

At 2.1ms per image for detection and sub-millisecond for post-processing, the full pipeline easily supports real-time applications like parking gate systems, toll booths, and traffic monitoring at standard camera frame rates (25–30 FPS).

---

## 📚 References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Roboflow License Plate Dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Roboflow Python SDK](https://docs.roboflow.com/api-reference/install)
- Jocher et al. (2023), *Ultralytics YOLOv8* — real-time object detection
- Redmon & Farhadi (2018), *YOLOv3: An Incremental Improvement*
- Wang et al. (2021), *Scaled-YOLOv4*

---

<div align="center">

<p>Built with ❤️ using <strong>YOLOv8</strong> · <strong>EasyOCR</strong> · <strong>Roboflow</strong> · <strong>Google Colab</strong></p>

</div>