"""Classify egg sex from morphological features.

Two modes:
  1. Rule-based Shape Index threshold (no training data required).
  2. Random Forest on morphological features (needs labeled samples).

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_KEYS, EggFeatures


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
    """Random Forest over morphological features."""

    def __init__(self, feature_keys: list[str] | None = None):
        self.feature_keys = feature_keys or list(FEATURE_KEYS)
        self.pipeline: Pipeline | None = None
        self.classes_: list[str] | None = None

    def fit(self, feature_rows: list[EggFeatures], labels: list[str]) -> dict:
        X = np.vstack([f.feature_vector(self.feature_keys) for f in feature_rows])
        y = np.array(labels)

        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=6,
                        min_samples_leaf=2,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)

        # Leave-one-out style CV when the set is tiny; else 5-fold.
        n = len(y)
        cv = min(5, n) if n >= 3 else None
        metrics: dict = {"n_samples": n, "features": self.feature_keys}
        if cv and cv >= 2:
            scores = cross_val_score(self.pipeline, X, y, cv=cv)
            metrics["cv_accuracy_mean"] = float(scores.mean())
            metrics["cv_accuracy_std"] = float(scores.std())
        return metrics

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
            method="random_forest",
            shape_index=features.shape_index,
            details={
                "probabilities": {
                    str(c): float(p) for c, p in zip(self.classes_, proba)
                },
                "features_used": self.feature_keys,
            },
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_keys": self.feature_keys,
            "classes": self.classes_,
            "pipeline": self.pipeline,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "MorphMLClassifier":
        payload = joblib.load(path)
        obj = cls(feature_keys=payload["feature_keys"])
        obj.pipeline = payload["pipeline"]
        obj.classes_ = payload["classes"]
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
