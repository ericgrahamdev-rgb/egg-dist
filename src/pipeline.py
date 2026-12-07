"""End-to-end egg sex classification pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .classify import MorphMLClassifier, Prediction, ShapeIndexClassifier
from .features import EggFeatures, extract_features
from .preprocess import preprocess_path, to_binary_egg


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def classify_egg(
    image_path: str | Path,
    method: str = "shape_index",
    model: MorphMLClassifier | None = None,
    si_threshold: float = 74.0,
    binarize_method: str = "otsu",
    invert: bool | None = None,
    save_debug: str | Path | None = None,
    px_per_mm: float | None = None,
) -> tuple[Prediction, EggFeatures, np.ndarray]:
    """
    Classify one egg image.

    method:
      - "shape_index": rule-based SI threshold (default)
      - "ml": trained MorphMLClassifier (pass `model=`)

    A trained model remembers the px_per_mm it was trained with; that value
    wins over the argument so size features stay in the same units.
    """
    original, binary = preprocess_path(
        image_path, method=binarize_method, invert=invert
    )
    if model is not None and getattr(model, "px_per_mm", None):
        px_per_mm = model.px_per_mm
    features, contour = extract_features(binary, px_per_mm=px_per_mm)

    if method == "ml":
        if model is None:
            raise ValueError("method='ml' requires a trained model.")
        prediction = model.predict(features)
    else:
        prediction = ShapeIndexClassifier(threshold=si_threshold).predict(features)

    if save_debug is not None:
        _write_debug_overlay(original, binary, contour, features, prediction, save_debug)

    return prediction, features, binary


def classify_directory(
    directory: str | Path,
    method: str = "shape_index",
    model: MorphMLClassifier | None = None,
    si_threshold: float = 74.0,
    binarize_method: str = "otsu",
    invert: bool | None = None,
    debug_dir: str | Path | None = None,
    px_per_mm: float | None = None,
) -> list[dict]:
    """Classify every image in a folder. Returns list of result dicts."""
    directory = Path(directory)
    results: list[dict] = []

    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        debug_path = None
        if debug_dir is not None:
            Path(debug_dir).mkdir(parents=True, exist_ok=True)
            debug_path = Path(debug_dir) / f"{path.stem}_debug.png"

        try:
            prediction, features, _ = classify_egg(
                path,
                method=method,
                model=model,
                si_threshold=si_threshold,
                binarize_method=binarize_method,
                invert=invert,
                save_debug=debug_path,
                px_per_mm=px_per_mm,
            )
            results.append(
                {
                    "path": str(path),
                    "sex": prediction.sex,
                    "confidence": prediction.confidence,
                    "method": prediction.method,
                    "shape_index": prediction.shape_index,
                    "features": features.as_dict(),
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 — collect per-file errors
            results.append(
                {
                    "path": str(path),
                    "sex": None,
                    "confidence": None,
                    "method": method,
                    "shape_index": None,
                    "features": None,
                    "error": str(exc),
                }
            )
    return results


def features_from_image(
    image_path: str | Path,
    binarize_method: str = "otsu",
    invert: bool | None = None,
    px_per_mm: float | None = None,
) -> EggFeatures:
    """Convenience: load → binary → features."""
    _, binary = preprocess_path(image_path, method=binarize_method, invert=invert)
    features, _ = extract_features(binary, px_per_mm=px_per_mm)
    return features


def binary_from_array(image: np.ndarray) -> np.ndarray:
    """Binarize an in-memory image array."""
    return to_binary_egg(image)


def _write_debug_overlay(
    original: np.ndarray,
    binary: np.ndarray,
    contour: np.ndarray,
    features: EggFeatures,
    prediction: Prediction,
    out_path: str | Path,
) -> None:
    """Side-by-side original | binary | annotated overlay for inspection."""
    vis = original.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)
    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        cv2.ellipse(vis, ellipse, (255, 0, 0), 2)

    label = f"{prediction.sex} ({prediction.confidence:.0%})  SI={features.shape_index:.1f}"
    cv2.putText(
        vis,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )

    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    # Match heights for hstack.
    h = max(vis.shape[0], binary_bgr.shape[0])
    panels = []
    for panel in (original if len(original.shape) == 3 else cv2.cvtColor(original, cv2.COLOR_GRAY2BGR),
                  binary_bgr,
                  vis):
        if panel.shape[0] != h:
            scale = h / panel.shape[0]
            panel = cv2.resize(panel, (int(panel.shape[1] * scale), h))
        panels.append(panel)

    collage = np.hstack(panels)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), collage)
