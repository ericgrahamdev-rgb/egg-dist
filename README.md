# Egg Sex Classification

Non-invasive estimation of chick sex from egg photographs using **image processing, morphological analysis and machine learning**. Following Zhang & Jacobs (2025), the trainable engine defaults to a **Wide Neural Network**, and a `compare` command benchmarks 16 neural-network and classical models across 4 literature-based feature sets, then keeps the best one.

Published morphology studies report a statistical relationship between egg shape and hatch sex. This project turns that idea into a practical pipeline: extract a binary egg silhouette, measure geometric features (especially **Shape Index**), and classify the egg as male or female.

> **Important:** Results are probabilistic and breed-dependent. Published accuracies for shape-based methods on chicken eggs are roughly **70–89%** (Zhang & Jacobs 2025: Wide NN, 81.5% mean, 88.9% best trial; Kayadan & Uzun 2023: 80.9%), and some studies find no effect at all. No model can promise a given accuracy before it has been validated on your own labelled eggs. This tool is intended for research, prototyping, and farm decision support—not as a guaranteed sexing method.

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
| `ml` | Trained model (Wide Neural Network by default, or the winner of `compare`) on morphological features | You have labeled hatch outcomes |

Features extracted from the silhouette (21 in total) include the five used by Zhang & Jacobs (2025): length, width, area, eccentricity and extent. They also cover shape-index descriptors (SI, ovality, aspect ratio), contour descriptors (solidity, circularity, compactness), egg-asymmetry descriptors (position of maximum breadth, blunt/pointed end ratio, tip angles) and solid-of-revolution estimates (volume, surface area, sphericity). See [9.4](#94-stage-2--feature-extraction-binary--numbers).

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
│   └── generate_synthetic.py    # Synthetic eggs (easy / realistic profiles)
├── src/
│   ├── preprocess.py            # Grayscale → binary silhouette
│   ├── features.py              # 21 morphological features + feature sets
│   ├── models.py                # Neural-network / classical model zoo + comparison
│   ├── classify.py              # Shape-index rule and trainable classifier
│   ├── dataset.py               # Labelled images / feature CSV → X, y
│   ├── report.py                # Leaderboard CSV/JSON + figures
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

### Step 4 — Compare models and use the best one

```bash
python main.py compare data/synthetic/labels.csv \
  --out-dir output/compare --model-out output/egg_sex_best.joblib

python main.py predict data/synthetic/male_000.png \
  --method ml --model output/egg_sex_best.joblib
```

> The default synthetic set is separable by construction, so every model scores 100% on it. For a harder smoke test, generate overlapping classes with `python scripts/generate_synthetic.py --profile realistic --n 60 --out output/synthetic_realistic`. Neither set says anything about accuracy on real eggs.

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

## 7. Training and Comparing Models

Use this path when you know the true hatch sex for a set of eggs. Zhang & Jacobs (2025) used 121 eggs; aim for **at least 50 eggs per sex**.

### Step 1 — Create a labels file

```bash
cp data/labels.csv.example data/samples/labels.csv
```

```csv
path,sex
egg001.jpg,female
egg002.jpg,male
egg003.jpg,female
```

- `path` — filename or relative path to the image (relative to the CSV's folder, or `--data-root`)
- `sex` — `male` / `female` (or `m` / `f`)

Already have measurements, such as calliper length and width? Pass `--features-csv file.csv` instead. It needs a `sex` column plus any feature names as columns; only feature sets whose columns are all present are evaluated.

### Step 2 — Compare all models and select the best (recommended)

```bash
python main.py compare data/samples/labels.csv \
  --px-per-mm 10.5 \
  --out-dir output/compare \
  --model-out output/egg_sex_best.joblib
```

**Candidates:** 16 models × 4 feature sets, plus a soft-voting ensemble of the top 3 (65 in total).

| Family | Models |
|--------|--------|
| Neural networks (MATLAB Classification Learner presets) | Wide NN (100), Medium NN (25), Narrow NN (10), Bilayered NN (10-10), Trilayered NN (10-10-10) |
| Improved wide networks | Wide NN with tuned L2 and width (inner CV), bagged Wide NN ×15, Wide & Deep NN |
| Classical (Zhang & Jacobs 2025 baselines) | Medium KNN, Cubic SVM, Boosted Trees |
| Classical (others) | Class-balanced boosted trees (RUSBoost stand-in, Kayadan & Uzun 2023), tuned Gaussian SVM, Gradient Boosting, Random Forest, Logistic Regression |

| Feature set | Features |
|-------------|----------|
| `zhang2025` | the paper's Table 1 definitions: max Feret length, min Feret width, area, eccentricity, bounding-box extent |
| `kayadan2023` | length, width, shape_index, eccentricity, ovality |
| `shape` | scale-free shape only (SI, eccentricity, extent, solidity, circularity, ovality, asymmetry, tip angles, sphericity) |
| `profile` | outline signature: breadth at 10 stations along the long axis (÷ max breadth) + SI, asymmetry |
| `full` | size + shape (15 features) |

**Protocol** — built to avoid reporting a lucky split:

1. A stratified **15% hold-out** set is put aside (as in Zhang & Jacobs).
2. Every candidate is scored with **repeated stratified 7-fold CV** (7 folds as in the paper, ×5 repeats). All candidates see identical splits.
3. The candidate with the highest **mean** CV accuracy wins (tie-breaks: ROC AUC, then lower SD).
4. The winner is scored once on the untouched hold-out set, then refit on all eggs and saved.

**Outputs** in `--out-dir`:

- `leaderboard.csv`, `comparison.json`: accuracy, balanced accuracy, F1, ROC AUC, and fold min/max for every candidate.
- `leaderboard.png`: bar chart of the comparison.
- `holdout_best.png`: confusion matrix and ROC curve of the winner.
- `features.csv`: the extracted features.

The console says whether the `--target` (default 85%) was met on mean CV accuracy.

Useful options:

- `--neural-only`: compare only the neural networks.
- `--models wide_nn wide_nn_bagged`: compare only the named models.
- `--feature-sets zhang2025 full`: compare only the named feature sets.
- `--repeats 10`: tighter accuracy estimates.

A full run on ~120 eggs takes about 10 minutes on a multi-core CPU.

> **Reading the numbers.** Zhang & Jacobs' 88.9% is their best of three 18-egg test splits; their mean was 81.5%. With ~100 eggs a single 18-egg split can swing by ±10 points, which is why this tool selects on the mean of many CV folds. If the mean falls short of 85%, the most effective levers are more labelled eggs, a fixed camera rig with `--px-per-mm` (size features carried the most signal in that study), and a single strain and flock age per model.

### Step 3 — Or train one specific model

```bash
python main.py train data/samples/labels.csv \
  --model wide_nn --feature-set zhang2025 \
  --model-out output/egg_sex_wnn.joblib
```

### Step 4 — Predict with the trained model

```bash
python main.py predict data/samples/egg_new.jpg \
  --method ml --model output/egg_sex_best.joblib --debug output/debug_new.png

python main.py batch data/samples \
  --method ml --model output/egg_sex_best.joblib --out output/ml_predictions.csv
```

The model remembers the `--px-per-mm` it was trained with and uses it at prediction time.

---

## 7b. Zhang & Jacobs (2025) dataset — `inovoEgg/`

The `inovoEgg/` folder is the authors' public repository (github.com/danjzg/inovoEgg). It contains:

- 141 smartphone photos (`egg <n>.jpg|JPG`, 3264×2448).
- `eggSexData.csv`: necropsy sex for 121 eggs (58 F, 63 M). The other 20 photos are infertile or failed eggs.
- `inovoegg.m`: the authors' MATLAB segmentation script (grey > 130, `imclearborder`, largest blob, `imfill`, `regionprops`).

### Reproduce

```bash
python scripts/prepare_inovoegg.py --src inovoEgg --out output/inovoegg/labels.csv

python main.py compare output/inovoegg/labels.csv --data-root inovoEgg --binarize rig   --paper-trials 300 --permutations 200   --out-dir output/inovoegg/compare --model-out output/inovoegg/egg_sex_best.joblib
```

`--binarize rig` segments the white egg against the dark background and drops the blue stand and the beige tubes. It mirrors the MATLAB steps with an adaptive threshold. All 141 eggs segment cleanly, and the ink numbers on the shells are filled in. Feature extraction takes about 20 s; the full comparison about 15 min. Re-runs can pass `--features-csv output/inovoegg/compare/features.csv` to skip the images.

### Results (this code, December 2026)

How much each feature separates the sexes on its own, as ROC AUC (0.5 = chance, 1.0 = perfect):

| Feature | AUC | Female mean | Male mean |
|---------|-----|-------------|-----------|
| length (max Feret, px) | 0.58 | 979 | 988 |
| width (min Feret, px) | 0.57 | 753 | 759 |
| area (px) | 0.58 | 573,300 | 582,800 |
| shape index | 0.53 | 77.1 | 76.9 |
| eccentricity | 0.52 | 0.637 | 0.638 |
| extent | 0.50 | — | — |
| outline profile (10 stations) | 0.51–0.54 | — | — |

Males are about 1% larger on average, which agrees with the paper's χ² ranking (width, then length). The spread within each sex is about 3%, so the classes overlap heavily.

Model comparison (16 models × 5 feature sets + ensemble; 7-fold × 5 repeated CV on 102 eggs; 19-egg hold-out):

| | Accuracy |
|--|---------|
| Always predict "male" (majority class) | 52.1% |
| Best: soft-voting ensemble (medium NN + wide NN on `kayadan2023`, cubic SVM on `profile`) | **59.8% ± 15.0%** CV, 57.9% hold-out |
| Best single model: medium NN (25) on `kayadan2023` | 59.7% ± 12.7% CV |
| Wide NN preset on `kayadan2023` | 57.8% ± 14.7% CV |
| Label-shuffle test of the winner | shuffled 50.2%, **p = 0.10** |

The paper's four models on the paper's five features, each scored on 300 random 85/15 splits (19 test eggs):

| Model | Mean | 5–95% of splits | Best split |
|-------|------|-----------------|------------|
| Wide NN | 52.7% | 36.8–68.4% | 84.2% |
| Boosted trees | 54.2% | 36.8–68.4% | 78.9% |
| Cubic SVM | 50.4% | 36.8–57.9% | 78.9% |
| Medium KNN | 49.5% | 31.6–68.4% | 84.2% |

**Interpretation.** On this dataset, morphology carries only a weak sex signal. About 60% accuracy is the best this code reaches, and it is not significant at p < 0.05. A single 19-egg test split varies by roughly ±15 points, so a best-of-3 result can look much better than the true accuracy. The paper's 81.5% mean and 88.9% best trial could not be reproduced with the paper's own data and features, and 85% is not reachable here. Reaching it would need a much stronger signal: for example many more eggs, eggs from one hen age and laying period, or non-morphological measurements.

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
| `--binarize` | `otsu` | `otsu`, `adaptive`, or `rig` (light egg on dark background with a coloured holder, as in the inovoEgg photos) |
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

### `compare` — benchmark all models, save the best

```bash
python main.py compare <labels.csv> [--features-csv F] [--models ...] [--neural-only]
    [--feature-sets ...] [--folds 7] [--repeats 5] [--test-size 0.15]
    [--ensemble-top 3] [--target 0.85] [--px-per-mm S]
    [--paper-trials 300] [--permutations 200]
    [--out-dir output/compare] [--model-out output/egg_sex_best.joblib]
```

### `train` — fit one model

```bash
python main.py train <labels.csv> [--model wide_nn] [--feature-set zhang2025]
    [--data-root DIR] [--features-csv F] [--px-per-mm S] [--model-out model.joblib]
```

Models: `wide_nn`, `medium_nn`, `narrow_nn`, `bilayered_nn`, `trilayered_nn`, `wide_nn_tuned`, `wide_nn_bagged`, `wide_deep_nn`, `medium_knn`, `cubic_svm`, `gaussian_svm`, `boosted_trees`, `balanced_boost`, `gradient_boosting`, `random_forest`, `logistic`.

`--paper-trials N` repeats the paper's random 85/15 split N times for the winner and plots the spread. `--permutations N` runs a label-shuffle test: a p-value above 0.05 means the winner is not reliably better than chance.

All commands accept `--px-per-mm` (convert size features to mm), `--binarize` and `--invert`.

### Synthetic data generator

```bash
python scripts/generate_synthetic.py --n 20 --out data/synthetic --seed 42
python scripts/generate_synthetic.py --n 60 --profile realistic --out output/synthetic_realistic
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
 │  → male/female   │  Shape Index rule  OR  best ML model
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

1. Find the **outer contour** (largest external contour) and fill it.
2. Compute the **second-order moment ellipse**, as MATLAB `regionprops` does (Zhang & Jacobs used `regionprops`). Its principal axis is the egg's long axis.
3. Rotate into that frame and measure the true **length** (extent along the long axis) and **width** (maximum breadth). Also record the **breadth profile** `w(x)` along the axis, with the blunt end placed first.
4. Compute the features:

| Feature | Formula / meaning | Set(s) |
|---------|-------------------|--------|
| **length**, **width**, **area**, **perimeter** | size (px, or mm with `--px-per-mm`) | zhang2025, kayadan2023, full |
| **shape_index** | `(width / length) × 100` | kayadan2023, shape, full |
| **eccentricity** | moment-ellipse `√(1 − (minor/major)²)` (regionprops definition) | all |
| **extent** | `area / (length × width)` (regionprops extent, rotation-normalised) | zhang2025, shape, full |
| **ovality**, **aspect_ratio** | `(L − W)/L`, `L/W` | kayadan2023, shape |
| **solidity**, **circularity**, **compactness** | hull ratio, `4π·A/P²`, `P²/A` | shape, full |
| **major_axis**, **minor_axis** | regionprops Major/MinorAxisLength | — |
| **breadth_offset** | shift of max breadth from mid-length toward the blunt end, ÷ L | shape, full |
| **end_ratio** | breadth at ¼ L from the pointed end ÷ breadth at ¼ L from the blunt end | shape, full |
| **pointed_tip_angle**, **blunt_tip_angle** | taper angle of the outer 10% at each end | shape, full |
| **volume**, **surface_area** | solid of revolution of `w(x)` | full |
| **sphericity** | `π^⅓ (6V)^⅔ / S` | shape, full |

Size features (length, width, area, volume) carried the most signal in Zhang & Jacobs (2025), but they are only comparable when the camera distance is fixed. The `shape` set is scale-free and transfers across setups.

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

### 9.6 Stage 3B — Machine-learning sex decision

Implemented in `MorphMLClassifier` (`src/classify.py`) on top of the model zoo in `src/models.py`.

Every model is the pipeline `select feature set → StandardScaler → classifier`. The **Wide Neural Network** reproduces MATLAB's preset as used by Zhang & Jacobs (2025):

| Setting | Value |
|---------|-------|
| Hidden layers | 1 fully connected layer, **100 neurons** |
| Activation | ReLU |
| Solver | L-BFGS, iteration limit 1000 |
| Regularisation | ≈ 0 (MATLAB Lambda = 0) |
| Inputs | standardised |

On ~100 eggs the unregularised preset tends to overfit. The comparison therefore also runs two variants:

- `wide_nn_tuned`: picks the L2 strength (1e-3 … 10) and width (100 / 300) by inner CV.
- `wide_nn_bagged`: averages 15 bootstrap-trained regularised Wide NNs.

Let `compare` choose between the variants. Confidence is the predicted class probability.

**When to prefer which mode:**

| Situation | Recommended mode |
|-----------|------------------|
| No hatch labels yet | `shape_index` |
| Labeled eggs available | `compare`, then `--method ml` with the saved best model |
| Quick screening / demo | `shape_index` |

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
| `src/features.py` | Silhouette → 21 morphological features, named feature sets |
| `src/models.py` | Neural-network and classical model zoo, comparison protocol |
| `src/classify.py` | Geometry → male/female (+ confidence) |
| `src/dataset.py` | Labelled images / feature CSV → training matrix |
| `src/report.py` | Leaderboard and figures |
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
- Reported accuracy is only as trustworthy as the labelled set behind it. With ~100 eggs, expect ±5–10 points of uncertainty, and re-validate when the strain, flock age or camera changes.
- The direction of the effect is not settled: Kayadan & Uzun (2023) link rounder eggs to females, Zhang & Jacobs (2025) review studies reporting both directions, and a 2025 study of 1,008 broiler eggs found no effect of SI. The trained models learn the direction from your data; the SI-threshold rule assumes it.

---

## 12. References

- Dataset: https://github.com/danjzg/inovoEgg (local copy in `inovoEgg/`; see [7b](#7b-zhang--jacobs-2025-dataset--inovoegg)).
- Zhang, D. & Jacobs, L. (2025). *Morphology-Based In-Ovo Sexing of Chick Embryos Utilizing a Low-Cost Imaging Apparatus and Machine Learning.* Animals 15(3):384. https://www.mdpi.com/2076-2615/15/3/384 — 121 Leghorn eggs; length, width, area, eccentricity and extent via `regionprops`; Medium KNN / Boosted trees / Cubic SVM / Wide NN with 7-fold CV and an 85/15 hold-out; Wide NN best (81.5% mean, 88.9% best trial).
- Kayadan, M. & Uzun, Y. (2023). *High accuracy gender determination using the egg shape index.* Scientific Reports 13:504. https://pmc.ncbi.nlm.nih.gov/articles/PMC9832119 — RUSBoost on 8 shape features, 5-fold CV, 80.9% on 47 chicken eggs; r = 0.78 between SI and sex.
- Studies on duck eggs cited by both papers report 86–87% accuracy with shape features (103 and 503 eggs).
- Counter-evidence: a 2025 study of 1,008 broiler hatching eggs (Turk. J. Agric. Food Sci. Technol.) found no effect of SI on chick sex.
- Cheng, H.-T. et al. (2016). *Wide & Deep Learning for Recommender Systems.* DLRS — architecture behind `wide_deep_nn`.

---

## License / Usage Note

Use this software for research and development. Always validate predictions against hatch records before operational deployment in a hatchery or farm setting.
