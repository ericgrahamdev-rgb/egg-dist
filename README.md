# Egg Sex Classification

Non-invasive estimation of chick sex from egg photographs using **classical image processing** and morphological analysis. No deep learning is required for the default workflow.

Published morphology studies report a statistical relationship between egg shape and hatch sex. This project turns that idea into a practical pipeline: extract a binary egg silhouette, measure geometric features (especially **Shape Index**), and classify the egg as male or female.

> **Important:** Results are probabilistic and breed-dependent. Typical published accuracies for shape-based methods are roughly **70–80%**. This tool is intended for research, prototyping, and farm decision support—not as a guaranteed sexing method.

---

## Table of Contents

1. [Method Overview](#1-method-overview)
2. [Project Structure](#2-project-structure)
3. [Prerequisites](#3-prerequisites)
4. [Installation](#4-installation)
5. [Quick Start (Synthetic Demo)](#5-quick-start-synthetic-demo)
6. [Using Your Own Egg Images](#6-using-your-own-egg-images)
7. [Training a Machine Learning Model](#7-training-a-machine-learning-model)
8. [Command Reference](#8-command-reference)
9. [Engine Logic in Detail](#9-engine-logic-in-detail)
10. [Tuning and Best Practices](#10-tuning-and-best-practices)
11. [Limitations](#11-limitations)
12. [References](#12-references)

---

## 1. Method Overview

The core geometric descriptor is the **Shape Index (SI)**:

```text
SI = (short_axis / long_axis) × 100
```

| Tendency | Shape Index | Morphology |
|----------|-------------|------------|
| Female   | Higher SI   | Rounder egg |
| Male     | Lower SI    | More elongated / pointed egg |

**Two classification modes are supported:**

| Mode | Description | When to use |
|------|-------------|-------------|
| `shape_index` (default) | Threshold rule on SI (default cut-off: **74**) | No labeled data available |
| `ml` | Random Forest on multiple morphological features | You have labeled hatch outcomes |

Additional features extracted from the silhouette include eccentricity, extent, solidity, circularity, aspect ratio, ovality, and compactness.

---

## 2. Project Structure

```text
egg/
├── main.py                      # Command-line interface
├── requirements.txt             # Python dependencies
├── README.md
├── data/
│   ├── labels.csv.example       # Example label file format
│   ├── samples/                 # Place your own egg photos here
│   └── synthetic/               # Generated demo images (optional)
├── scripts/
│   └── generate_synthetic.py    # Creates synthetic male/female eggs
├── src/
│   ├── preprocess.py            # Grayscale → binary silhouette
│   ├── features.py              # Morphological feature extraction
│   ├── classify.py              # Shape-index and Random Forest classifiers
│   └── pipeline.py              # End-to-end orchestration
└── output/                      # Predictions, models, debug overlays
```

---

## 3. Prerequisites

- **Python** 3.10 or newer
- A terminal with `pip` (or [`uv`](https://github.com/astral-sh/uv))
- Egg images in common formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.webp`

---

## 4. Installation

### Step 1 — Open the project directory

```bash
cd /path/to/egg
```

### Step 2 — Create and activate a virtual environment

**Using standard `venv`:**

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows
```

**Using `uv` (recommended if `venv`/pip is unavailable):**

```bash
uv venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
# or: uv pip install -r requirements.txt
```

### Step 4 — Verify the install

```bash
python -c "import cv2, numpy, sklearn; print('Ready:', cv2.__version__)"
```

You should see a message such as `Ready: 4.x.x`.

---

## 5. Quick Start (Synthetic Demo)

If you do not yet have real egg photos, generate a synthetic dataset and walk through the full workflow.

### Step 1 — Generate synthetic eggs

Creates 20 female and 20 male silhouette-based images plus `labels.csv`:

```bash
python scripts/generate_synthetic.py --n 20
```

Output directory: `data/synthetic/`

### Step 2 — Classify a single image

```bash
python main.py predict data/synthetic/female_000.png \
  --debug output/debug_female.png
```

Example console output:

```json
{
  "image": "data/synthetic/female_000.png",
  "sex": "female",
  "confidence": 0.99,
  "method": "shape_index_threshold",
  "shape_index": 78.922,
  "features": { "...": "..." }
}
```

The debug image (`output/debug_female.png`) shows three panels: original photo, binary mask, and annotated contour/ellipse.

### Step 3 — Batch-classify a folder

```bash
python main.py batch data/synthetic \
  --out output/predictions.csv \
  --debug-dir output/debug
```

### Step 4 — Train and use the Random Forest model

```bash
python main.py train data/synthetic/labels.csv \
  --data-root data/synthetic \
  --model-out output/egg_sex_rf.joblib

python main.py predict data/synthetic/male_000.png \
  --method ml \
  --model output/egg_sex_rf.joblib
```

---

## 6. Using Your Own Egg Images

### Step 1 — Capture consistent photographs

For reliable silhouettes:

1. Place each egg on a **plain, contrasting background**.
2. Shoot from **directly above** (top-down).
3. Keep **distance, lighting, and scale** similar across eggs.
4. Avoid strong shadows, reflections, and overlapping objects.
5. Prefer one egg per image.

### Step 2 — Organize files

```bash
mkdir -p data/samples
# Copy your images into data/samples/
```

### Step 3 — Inspect one prediction with a debug overlay

```bash
python main.py predict data/samples/egg001.jpg \
  --debug output/debug_egg001.png
```

Open the debug image and confirm:

- The binary mask covers the full egg.
- The green contour follows the outer edge.
- The blue ellipse fit looks reasonable.

If the mask is inverted or noisy, try:

```bash
python main.py predict data/samples/egg001.jpg --invert --debug output/debug_egg001.png
python main.py predict data/samples/egg001.jpg --binarize adaptive --debug output/debug_egg001.png
```

### Step 4 — Run batch prediction

```bash
python main.py batch data/samples \
  --out output/predictions.csv \
  --debug-dir output/debug
```

### Step 5 — Calibrate the Shape Index threshold (optional)

The default threshold is **74** (female if `SI >= 74`). Breeds differ, so adjust after reviewing known outcomes:

```bash
python main.py batch data/samples --threshold 76 --out output/predictions.csv
```

---

## 7. Training a Machine Learning Model

Use this path when you know the true hatch sex for a set of eggs.

### Step 1 — Create a labels file

Copy the example and edit it:

```bash
cp data/labels.csv.example data/samples/labels.csv
```

Format:

```csv
path,sex
egg001.jpg,female
egg002.jpg,male
egg003.jpg,female
```

- `path` — filename or relative path to the image  
- `sex` — exactly `male` or `female`

### Step 2 — Train the model

```bash
python main.py train data/samples/labels.csv \
  --data-root data/samples \
  --model-out output/egg_sex_rf.joblib
```

Training prints cross-validation accuracy when enough samples are available. A practical minimum is **at least several dozen labeled eggs per class**; more data improves reliability.

### Step 3 — Predict with the trained model

```bash
python main.py predict data/samples/egg_new.jpg \
  --method ml \
  --model output/egg_sex_rf.joblib \
  --debug output/debug_new.png
```

```bash
python main.py batch data/samples \
  --method ml \
  --model output/egg_sex_rf.joblib \
  --out output/ml_predictions.csv
```

---

## 8. Command Reference

### `predict` — classify one image

```bash
python main.py predict <image> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--method` | `shape_index` | `shape_index` or `ml` |
| `--model` | — | Path to `.joblib` model (required for `ml`) |
| `--threshold` | `74.0` | SI cut-off for rule-based mode |
| `--binarize` | `otsu` | `otsu` or `adaptive` |
| `--invert` / `--no-invert` | auto | Force binary polarity |
| `--debug` | — | Write side-by-side debug PNG |

### `batch` — classify a directory

```bash
python main.py batch <directory> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--out` | — | Write results CSV |
| `--debug-dir` | — | Directory for debug overlays |
| *(plus same method/threshold/binarize options as `predict`)* | | |

### `features` — print measurements only

```bash
python main.py features data/samples/egg001.jpg
```

Useful for exploring Shape Index distributions before choosing a threshold.

### `train` — fit Random Forest from labels

```bash
python main.py train <labels.csv> --data-root <image_root> --model-out <model.joblib>
```

### Synthetic data generator

```bash
python scripts/generate_synthetic.py --n 20 --out data/synthetic --seed 42
```

---

## 9. Engine Logic in Detail

This section explains **how the engine decides male vs female**, from biological rationale through every software stage.

### 9.1 Biological / morphological rationale

Chick sex is determined genetically at fertilization. The egg shell itself does not “contain a visible gender label,” but statistical studies show that **egg outline geometry correlates with hatch sex** in many flocks:

- Eggs that are **rounder** (width closer to length) hatch **female** chicks more often.
- Eggs that are **more elongated or pointed** hatch **male** chicks more often.

The standard numeric summary of that idea is the **Shape Index**:

```text
                    short diameter (width)
Shape Index (SI) = ──────────────────────── × 100
                    long diameter (length)
```

| Example SI | Shape | Engine tendency |
|------------|-------|-----------------|
| ~80–85 | Nearly round | Prefer **female** |
| ~74 | Borderline | Low confidence either way |
| ~65–70 | Elongated | Prefer **male** |

Correlation reported in literature is strong but not perfect (often cited around **r ≈ 0.78** for SI vs sex in some datasets). Therefore the engine outputs a **prediction + confidence**, not a certainty.

> Why binary images? Sex cues used here are **shape cues**, not color or texture. A clean black-and-white silhouette is enough to measure length, width, and related geometry with classical OpenCV—no neural network required for the default path.

---

### 9.2 End-to-end data flow

```text
 Photograph of egg
        │
        ▼
 ┌──────────────────┐
 │ 1. Preprocess    │  src/preprocess.py
 │  → binary mask   │  white egg on black background
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐
 │ 2. Features      │  src/features.py
 │  → SI + geometry │  ellipse fit on outer contour
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐
 │ 3. Classify      │  src/classify.py
 │  → male/female   │  Shape Index rule  OR  Random Forest
 └────────┬─────────┘
          │
          ▼
   Prediction JSON / CSV (+ optional debug overlay)
```

Orchestration lives in `src/pipeline.py` (`classify_egg` / `classify_directory`).

---

### 9.3 Stage 1 — Preprocessing (image → binary egg)

**Goal:** Isolate the egg as a solid white region on a black background so measurements are not polluted by background clutter.

| Step | What happens | Why |
|------|----------------|-----|
| Load BGR image | `cv2.imread` | Standard OpenCV input |
| Grayscale | Drop color channels | Shape does not need color |
| CLAHE | Local contrast boost | Sharpens egg edge under dull lighting |
| Gaussian blur (5×5) | Smooth noise | Stable thresholding |
| Threshold | **Otsu** (global) or **adaptive** (local) | Separate egg pixels from background |
| Auto-invert | If image border is mostly white, invert | Guarantees egg = foreground (255) |
| Morphological open | Remove speckles | Clean tiny noise |
| Morphological close | Fill small gaps on the rim | Continuous outline |
| Largest blob | Keep biggest connected component | Discard crumbs / shadows |
| Hole fill | Flood-fill exterior, recover interior holes | Solid silhouette for area metrics |

If the first attempt yields a tiny blob (<1% of pixels), the engine retries with an inverted threshold. You can force polarity with `--invert` / `--no-invert`.

**Output of this stage:** a binary mask. Everything downstream depends on this mask being correct—always check `--debug` overlays.

---

### 9.4 Stage 2 — Feature extraction (binary → numbers)

**Goal:** Turn the silhouette into measurable geometric descriptors.

1. Find the **outer contour** (`cv2.findContours`, largest external contour).
2. Fit an **ellipse** to that contour (`cv2.fitEllipse`). OpenCV returns two axis lengths; the engine assigns:
   - `length` = longer axis (long diameter)
   - `width`  = shorter axis (short diameter)
3. Compute the primary sex cue:

```text
shape_index = (width / length) × 100
```

4. Compute supporting shape descriptors:

| Feature | Formula / meaning | Role in sexing |
|---------|-------------------|----------------|
| **shape_index** | `(width / length) × 100` | Primary cue: round vs elongated |
| **aspect_ratio** | `length / width` | Inverse view of elongation |
| **ovality** | `(length − width) / length` | How “stretched” the egg is |
| **eccentricity** | `√(1 − (width/length)²)` | 0 ≈ circle, →1 more elongated |
| **circularity** | `4π·area / perimeter²` | 1 ≈ perfect circle |
| **extent** | `area / bounding_rect_area` | How fully the egg fills its box |
| **solidity** | `area / convex_hull_area` | Smoothness vs indentations |
| **compactness** | `perimeter² / area` | Outline complexity |
| **area / perimeter** | Contour integrals | Scale / size context |

Only shape-related features are used for classification by default (not raw pixel brightness). Absolute `area`/`length` can vary with camera distance, so the **ratio-based** features (SI, aspect ratio, eccentricity, ovality) are the most transferable.

---

### 9.5 Stage 3A — Rule-based sex decision (default engine)

Implemented in `ShapeIndexClassifier` (`src/classify.py`).

**Decision rule:**

```text
if shape_index >= threshold:   # default threshold = 74
    sex = "female"             # rounder
else:
    sex = "male"               # more elongated
```

**Confidence:**

Confidence is not a biological probability; it measures **distance from the cut-off**:

```text
distance   = |SI − threshold|
confidence = clip( 0.5 + 0.5 × (distance / soft_margin) , 0.5 , 0.99 )
```

with `soft_margin = 3.0` by default.

| SI (threshold 74) | Prediction | Confidence behavior |
|-------------------|------------|---------------------|
| 80 | female | High (far above cut-off) |
| 74.5 | female | Low (~0.5x) near boundary |
| 71 | male | Moderate |
| 66 | male | High |

**Interpretation:** eggs near SI = 74 are morphologically ambiguous; treat those predictions cautiously and recalibrate `--threshold` using hatch records for your breed.

```text
                  male zone              │  female zone
     elongated ←─────────────────────────┼─────────────────────→ round
                      SI < 74            │         SI ≥ 74
                                         │
                                    threshold
```

---

### 9.6 Stage 3B — Machine-learning sex decision (optional)

Implemented in `MorphMLClassifier`.

When labeled hatch outcomes are available (`path,sex` CSV), the engine:

1. Extracts the same morphological feature vector for each training egg.
2. Standardizes features (`StandardScaler`).
3. Trains a **Random Forest** (200 trees, max depth 6, balanced class weights).
4. At inference, outputs the class with highest `predict_proba`.

**Features used by default:**

```text
shape_index, eccentricity, extent, solidity,
circularity, aspect_ratio, ovality, compactness
```

The forest can combine weak cues (for example SI + eccentricity + circularity) when a single threshold is insufficient for your flock. Confidence is the predicted class probability.

**When to prefer which mode:**

| Situation | Recommended mode |
|-----------|------------------|
| No hatch labels yet | `shape_index` |
| Stable imaging + labeled eggs | `ml` |
| Quick screening / demo | `shape_index` |
| Maximizing accuracy on your flock | `ml` after calibration |

---

### 9.7 Worked numeric example

Suppose the ellipse fit yields:

```text
length (long axis)  = 300 px
width  (short axis) = 237 px

SI = (237 / 300) × 100 = 79.0
```

With default threshold **74**:

```text
79.0 ≥ 74  →  predict female
distance   = 5.0
confidence ≈ 0.5 + 0.5 × (5 / 3) → capped near 0.99
```

If instead:

```text
length = 290 px
width  = 200 px
SI     = 69.0
```

```text
69.0 < 74  →  predict male
```

That is the entire default sexing logic: **measure roundness via SI, compare to a calibrated cut-off**.

---

### 9.8 Module map

| Module | Responsibility |
|--------|----------------|
| `src/preprocess.py` | Photograph → clean binary silhouette |
| `src/features.py` | Silhouette → Shape Index and geometry |
| `src/classify.py` | Geometry → male/female (+ confidence) |
| `src/pipeline.py` | Glue code, batching, debug collage |
| `main.py` | CLI entry point |

---

## 10. Tuning and Best Practices

1. **Always inspect `--debug` overlays** before trusting batch results.
2. **Keep imaging conditions fixed** when comparing eggs or training a model.
3. **Recalibrate `--threshold`** per breed and camera setup using known hatch outcomes.
4. Prefer **`otsu`** for clean desk photos; use **`adaptive`** under uneven lighting.
5. For ML mode, balance male/female labels and avoid training only on synthetic data if you need real-world performance.
6. Treat confidence scores near the decision boundary as uncertain—recheck those eggs manually.

---

## 11. Limitations

- Shape-based sexing is **correlational**, not deterministic.
- Accuracy varies by **breed, age of hen, nutrition, and imaging geometry**.
- Poor segmentation (cluttered background, shadows, multiple eggs) will produce incorrect features.
- Synthetic demo images are for pipeline testing only; they do not validate biological performance.

---

## 12. References

Morphology-based egg sex estimation is discussed in sources such as:

- Kayadan, M. & Uzun, Y. (2023). *High accuracy gender determination using the egg shape index.* Scientific Reports.
- Zhang, D. & Jacobs, L. (2025). *Morphology-Based In-Ovo Sexing of Chick Embryos Utilizing a Low-Cost Imaging Apparatus and Machine Learning.* Animals.

---

## License / Usage Note

Use this software for research and development. Always validate predictions against hatch records before operational deployment in a hatchery or farm setting.
