"""Convert egg photos into clean binary silhouettes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an image in BGR. Accepts color or already-grayscale inputs."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """CLAHE improves edge contrast before thresholding."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def binarize(
    gray: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
) -> np.ndarray:
    """
    Produce a binary mask where the egg is white (255) on black (0).

    method:
      - "otsu": global Otsu threshold (good for silhouette photos)
      - "adaptive": local adaptive threshold (uneven lighting)
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=51,
            C=5,
        )
    else:
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # Ensure the egg (usually the larger/darker object on a bright bg,
    # or vice versa) ends up as white foreground.
    if invert or _foreground_is_dark(binary):
        binary = cv2.bitwise_not(binary)

    return binary


def _foreground_is_dark(binary: np.ndarray) -> bool:
    """Heuristic: if most border pixels are white, the egg is likely dark."""
    h, w = binary.shape
    border = np.concatenate(
        [
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1],
        ]
    )
    return float(np.mean(border)) > 127.0


def clean_mask(binary: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Morphological open/close to remove speckles and fill small holes."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def largest_blob(binary: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component (the egg)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return binary

    # Label 0 is background; pick the largest non-background component.
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    mask = np.zeros_like(binary)
    mask[labels == best] = 255
    return mask


def fill_holes(binary: np.ndarray) -> np.ndarray:
    """Flood-fill from the border to fill interior holes in the egg mask."""
    flood = binary.copy()
    h, w = flood.shape
    canvas = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, canvas, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary, holes)


def to_binary_egg(
    image: np.ndarray,
    method: str = "otsu",
    invert: bool | None = None,
) -> np.ndarray:
    """Full preprocessing pipeline: image → clean binary egg silhouette."""
    gray = to_grayscale(image)
    enhanced = enhance_contrast(gray)

    # Auto-detect invert when not specified.
    if invert is None:
        trial = binarize(enhanced, method=method, invert=False)
        cleaned = clean_mask(trial)
        blob = largest_blob(cleaned)
        # If blob is tiny relative to image, try inverted threshold.
        if cv2.countNonZero(blob) < 0.01 * blob.size:
            trial = binarize(enhanced, method=method, invert=True)
            cleaned = clean_mask(trial)
            blob = largest_blob(cleaned)
    else:
        trial = binarize(enhanced, method=method, invert=invert)
        cleaned = clean_mask(trial)
        blob = largest_blob(cleaned)

    return fill_holes(blob)


def preprocess_path(
    path: str | Path,
    method: str = "otsu",
    invert: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and binarize an image. Returns (original BGR, binary mask)."""
    original = load_image(path)
    binary = to_binary_egg(original, method=method, invert=invert)
    return original, binary
