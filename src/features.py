"""Morphological feature extraction from binary egg silhouettes.

Literature (e.g. Kayadan & Uzun, Sci Rep 2023; Zhang & Jacobs, Animals 2025)
links chick sex to egg shape. Key descriptor:

    Shape Index (SI) = (short_axis / long_axis) * 100

Lower SI (more elongated/pointed) tends toward male;
higher SI (rounder) tends toward female — breed-dependent, so treat as a
statistical cue, not a certainty.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class EggFeatures:
    """Geometric descriptors of one egg silhouette."""

    area: float
    perimeter: float
    length: float          # major (long) axis of fitted ellipse
    width: float           # minor (short) axis of fitted ellipse
    shape_index: float     # (width / length) * 100
    eccentricity: float    # 0 = circle, →1 = elongated
    extent: float          # area / bounding-rect area
    solidity: float        # area / convex-hull area
    circularity: float     # 4π·area / perimeter²
    aspect_ratio: float    # length / width
    ovality: float         # (length - width) / length
    compactness: float     # perimeter² / area

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def feature_vector(self, keys: list[str] | None = None) -> np.ndarray:
        data = self.as_dict()
        if keys is None:
            keys = list(data.keys())
        return np.array([data[k] for k in keys], dtype=np.float64)


def find_egg_contour(binary: np.ndarray) -> np.ndarray:
    """Return the outer contour of the egg (largest external contour)."""
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("No egg contour found in binary image.")
    return max(contours, key=cv2.contourArea)


def extract_features(binary: np.ndarray) -> tuple[EggFeatures, np.ndarray]:
    """
    Extract morphological features from a binary egg mask.

    Returns (features, contour). Contour is useful for visualization.
    """
    contour = find_egg_contour(binary)
    area = float(cv2.contourArea(contour))
    if area < 50:
        raise ValueError("Egg contour too small to measure reliably.")

    perimeter = float(cv2.arcLength(contour, True))
    if len(contour) < 5:
        raise ValueError("Need ≥5 contour points to fit an ellipse.")

    (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    # OpenCV returns unordered axis lengths; long = length, short = width.
    length = float(max(axis_a, axis_b))
    width = float(min(axis_a, axis_b))
    if length <= 0 or width <= 0:
        raise ValueError("Invalid ellipse axes from contour.")

    shape_index = (width / length) * 100.0
    aspect_ratio = length / width
    ovality = (length - width) / length

    # Eccentricity of the fitted ellipse: sqrt(1 - (b/a)^2)
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (width / length) ** 2)))

    x, y, bw, bh = cv2.boundingRect(contour)
    extent = area / float(bw * bh) if bw * bh > 0 else 0.0

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0

    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    compactness = (perimeter ** 2) / area if area > 0 else 0.0

    features = EggFeatures(
        area=area,
        perimeter=perimeter,
        length=length,
        width=width,
        shape_index=shape_index,
        eccentricity=eccentricity,
        extent=extent,
        solidity=solidity,
        circularity=float(circularity),
        aspect_ratio=aspect_ratio,
        ovality=ovality,
        compactness=compactness,
    )
    return features, contour


# Default feature set used by the trainable classifier.
FEATURE_KEYS = [
    "shape_index",
    "eccentricity",
    "extent",
    "solidity",
    "circularity",
    "aspect_ratio",
    "ovality",
    "compactness",
]
