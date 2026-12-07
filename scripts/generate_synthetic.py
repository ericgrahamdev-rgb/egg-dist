#!/usr/bin/env python3
"""Generate synthetic binary egg silhouettes for demo / smoke tests.

Female eggs are drawn rounder (higher shape index);
male eggs are more elongated (lower shape index), matching the
morphology literature used by the shape-index classifier.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _egg_radius(theta: float, a: float, b: float, pointiness: float) -> float:
    """
    Parametric egg outline (slightly asymmetric oval).

    a = half-length (vertical), b = half-width (horizontal).
    pointiness > 0 makes the blunt/pointed ends differ (more egg-like).
    """
    # Standard oval + mild taper toward the pointed pole (theta near -π/2).
    taper = 1.0 - pointiness * np.sin(theta)  # thicker at top (blunt)
    # Avoid collapse at the pointed end.
    taper = max(0.55, taper)
    # Ellipse radius in polar form.
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    denom = (b * cos_t) ** 2 + (a * sin_t) ** 2
    if denom <= 0:
        return b
    r_ellipse = (a * b) / math.sqrt(denom)
    return r_ellipse * taper


def draw_egg(
    canvas_size: int = 400,
    length: float = 280.0,
    width: float = 200.0,
    pointiness: float = 0.18,
    rotation_deg: float = 0.0,
    center: tuple[float, float] | None = None,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a binary image (uint8) with a white egg on black background."""
    rng = rng or np.random.default_rng()
    img = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cx, cy = center or (canvas_size / 2.0, canvas_size / 2.0)
    a, b = length / 2.0, width / 2.0

    n = 360
    pts = []
    rot = math.radians(rotation_deg)
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        r = _egg_radius(theta, a, b, pointiness)
        if noise > 0:
            r *= 1.0 + float(rng.normal(0.0, noise))
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        # Rotate then translate.
        xr = x * math.cos(rot) - y * math.sin(rot)
        yr = x * math.sin(rot) + y * math.cos(rot)
        pts.append([cx + xr, cy + yr])

    contour = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [contour], 255)

    # Mild morphological smoothing so it looks like a processed photo mask.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return img


def _sample_params(sex: str, profile: str, rng: np.random.Generator):
    """Return (length, shape_index, pointiness, rotation) for one egg.

    easy      - non-overlapping classes (pipeline smoke test only).
    realistic - heavily overlapping Gaussian classes, roughly the size of
                effect reported for laying-hen eggs; fixed camera rig
                (eggs lying on their side, small rotation). Still synthetic:
                it does NOT tell you how well a model works on real eggs.
    """
    if profile == "realistic":
        female = sex == "female"
        length = float(rng.normal(292.0 if female else 298.0, 12.0))
        si = float(rng.normal(75.5 if female else 73.5, 2.5))
        pointiness = float(np.clip(rng.normal(0.15 if female else 0.19, 0.04), 0.02, 0.35))
        rotation = float(rng.uniform(-10, 10))
        return length, si, pointiness, rotation

    # Length around 250–310 px; SI target differs by sex.
    length = float(rng.uniform(250, 310))
    if sex == "female":
        si = float(rng.uniform(76.0, 84.0))         # SI ≈ 76–84
        pointiness = float(rng.uniform(0.10, 0.18))
    else:
        si = float(rng.uniform(64.0, 72.0))         # SI ≈ 64–72
        pointiness = float(rng.uniform(0.18, 0.28))
    rotation = float(rng.uniform(-25, 25))
    return length, si, pointiness, rotation


def generate_dataset(
    out_dir: Path,
    n_per_class: int = 20,
    seed: int = 42,
    profile: str = "easy",
) -> Path:
    """
    Create male/female synthetic eggs and a labels.csv.

    Female: higher SI (rounder) — width/length closer to 1
    Male:   lower SI (elongated)
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.csv"

    rows: list[dict[str, str]] = []

    for sex, n in (("female", n_per_class), ("male", n_per_class)):
        for i in range(n):
            length, si, pointiness, rotation = _sample_params(sex, profile, rng)
            width = length * (si / 100.0)
            # Small center jitter.
            cx = 200 + float(rng.uniform(-15, 15))
            cy = 200 + float(rng.uniform(-15, 15))

            img = draw_egg(
                canvas_size=400,
                length=length,
                width=width,
                pointiness=pointiness,
                rotation_deg=rotation,
                center=(cx, cy),
                noise=0.008,
                rng=rng,
            )

            # Optionally wrap binary in a fake "photo" (gray bg + egg) so
            # the full preprocess pipeline can be exercised.
            photo = _binary_to_photo(img, rng)

            name = f"{sex}_{i:03d}.png"
            path = out_dir / name
            cv2.imwrite(str(path), photo)
            rows.append({"path": name, "sex": sex})

    with labels_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "sex"])
        writer.writeheader()
        writer.writerows(rows)

    return labels_path


def _binary_to_photo(binary: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turn a clean mask into a soft gray photo-like image of the silhouette."""
    # Dark egg on lighter background (common desk photo of an egg).
    bg = int(rng.integers(190, 230))
    egg = int(rng.integers(40, 90))
    photo = np.full(binary.shape, bg, dtype=np.uint8)
    photo[binary > 0] = egg
    # Soft edges + sensor noise.
    photo = cv2.GaussianBlur(photo, (5, 5), 0)
    noise = rng.normal(0, 4, size=photo.shape)
    photo = np.clip(photo.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "synthetic",
    )
    parser.add_argument("--n", type=int, default=20, help="images per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--profile",
        choices=["easy", "realistic"],
        default="easy",
        help="easy = separable classes; realistic = overlapping classes",
    )
    args = parser.parse_args()

    labels = generate_dataset(
        args.out, n_per_class=args.n, seed=args.seed, profile=args.profile
    )
    print(f"wrote {args.n * 2} images to {args.out}")
    print(f"labels: {labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
