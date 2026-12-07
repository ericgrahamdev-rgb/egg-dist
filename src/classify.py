"""Classify egg sex from morphological features.

Two modes:
  1. Rule-based Shape Index threshold (no training data required).
  2. Trainable model on morphological features (needs labeled samples):
     Wide Neural Network by default, or any model from src.models.

Shape-index rule follows published morphology studies: rounder eggs
(higher SI) are more often female; elongated eggs (lower SI) more often male.
Default threshold ≈ 74 is a common literature midpoint and should be
re-calibrated per breed / imaging setup.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .features import ALL_FEATURES, FEATURE_SETS, EggFeatures
from .models import MODEL_SPECS, make_pipeline


@dataclass
class Prediction:
    sex: str                 # "male" | "female"
    confidence: float        # 0..1
    method: str
    shape_index: float
    details: dict


class ShapeIndexClassifier:
    """
    Simple threshold on Shape Index.

    SI >= threshold  → female (rounder)
    SI <  threshold  → male   (more elongated)
    """

    def __init__(self, threshold: float = 74.0, soft_margin: float = 3.0):
        self.threshold = threshold
        self.soft_margin = soft_margin

    def predict(self, features: EggFeatures) -> Prediction:
        si = features.shape_index
        female = si >= self.threshold
        sex = "female" if female else "male"

        # Confidence shrinks near the decision boundary.
        distance = abs(si - self.threshold)
        confidence = float(
            np.clip(0.5 + 0.5 * (distance / max(self.soft_margin, 1e-6)), 0.5, 0.99)
        )

        return Prediction(
            sex=sex,
            confidence=confidence,
            method="shape_index_threshold",
            shape_index=si,
            details={
                "threshold": self.threshold,
                "eccentricity": features.eccentricity,
                "aspect_ratio": features.aspect_ratio,
                "ovality": features.ovality,
            },
        )


class MorphMLClassifier:
    """Trainable classifier over morphological features.

    Wraps any model from :mod:`src.models` (Wide Neural Network by default)
    inside a ``select -> scale -> classifier`` pipeline. Models saved by the
    old Random Forest version still load and predict.
    """

    def __init__(
        self,
        feature_keys: list[str] | None = None,
        model_key: str = "wide_nn",
        feature_set: str = "zhang2025",
        px_per_mm: float | None = None,
    ):
        # Pipelines built by src.models consume the full ALL_FEATURES vector.
        self.feature_keys = feature_keys or list(ALL_FEATURES)
        self.model_key = model_key
        self.feature_set = feature_set
        self.px_per_mm = px_per_mm
        self.pipeline = None
        self.classes_: list[str] | None = None
        self.metrics: dict = {}

    def fit(self, feature_rows: list[EggFeatures], labels: list[str],
            cv_folds: int = 7) -> dict:
        X = np.vstack([f.feature_vector(self.feature_keys) for f in feature_rows])
        y = np.array(labels)

        self.pipeline = make_pipeline(self.model_key, self.feature_set)
        self.pipeline.fit(X, y)
        self.classes_ = [str(c) for c in self.pipeline.classes_]

        n = len(y)
        k = int(min(cv_folds, np.unique(y, return_counts=True)[1].min()))
        metrics: dict = {
            "n_samples": n,
            "model": self.model_key,
            "model_label": MODEL_SPECS[self.model_key].label,
            "feature_set": self.feature_set,
            "features": FEATURE_SETS.get(self.feature_set, self.feature_set),
        }
        if k >= 2:
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            scores = cross_val_score(
                make_pipeline(self.model_key, self.feature_set), X, y, cv=cv)
            metrics["cv_folds"] = k
            metrics["cv_accuracy_mean"] = float(scores.mean())
            metrics["cv_accuracy_std"] = float(scores.std())
        self.metrics = metrics
        return metrics

    @classmethod
    def from_pipeline(cls, pipeline, model_key: str, feature_set: str,
                      px_per_mm: float | None = None,
                      metrics: dict | None = None) -> "MorphMLClassifier":
        """Wrap an already-fitted pipeline (e.g. the winner of `compare`)."""
        obj = cls(model_key=model_key, feature_set=feature_set,
                  px_per_mm=px_per_mm)
        obj.pipeline = pipeline
        obj.classes_ = [str(c) for c in pipeline.classes_]
        obj.metrics = metrics or {}
        return obj

    def predict(self, features: EggFeatures) -> Prediction:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained. Call fit() or load().")

        x = features.feature_vector(self.feature_keys).reshape(1, -1)
        proba = self.pipeline.predict_proba(x)[0]
        idx = int(np.argmax(proba))
        sex = str(self.classes_[idx])
        return Prediction(
            sex=sex,
            confidence=float(proba[idx]),
            method=self.model_key,
            shape_index=features.shape_index,
            details={
                "probabilities": {
                    str(c): float(p) for c, p in zip(self.classes_, proba)
                },
                "feature_set": self.feature_set,
            },
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_keys": self.feature_keys,
            "classes": self.classes_,
            "pipeline": self.pipeline,
            "model_key": self.model_key,
            "feature_set": self.feature_set,
            "px_per_mm": self.px_per_mm,
            "metrics": self.metrics,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "MorphMLClassifier":
        payload = joblib.load(path)
        obj = cls(
            feature_keys=payload["feature_keys"],
            model_key=payload.get("model_key", "random_forest"),
            feature_set=payload.get("feature_set", "legacy"),
            px_per_mm=payload.get("px_per_mm"),
        )
        obj.pipeline = payload["pipeline"]
        obj.classes_ = payload["classes"]
        obj.metrics = payload.get("metrics", {})
        return obj


def save_prediction_json(prediction: Prediction, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "sex": prediction.sex,
                "confidence": prediction.confidence,
                "method": prediction.method,
                "shape_index": prediction.shape_index,
                "details": prediction.details,
            },
            indent=2,
        )
    )
