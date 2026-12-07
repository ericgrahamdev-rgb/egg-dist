"""Build labelled feature matrices from images or from a feature CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from .features import ALL_FEATURES, FEATURE_SETS, extract_features
from .preprocess import preprocess_path


def _norm_sex(value: str) -> str | None:
    v = (value or "").strip().lower()
    return {"m": "male", "f": "female"}.get(v, v) if v else None


def load_from_images(
    labels_csv: str | Path,
    data_root: str | Path | None = None,
    binarize: str = "otsu",
    invert: bool | None = None,
    px_per_mm: float | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """labels CSV (path,sex) -> (X over ALL_FEATURES, y, paths)."""
    root = Path(data_root) if data_root else Path(labels_csv).parent
    X, y, paths = [], [], []
    with open(labels_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"path", "sex"} <= set(reader.fieldnames):
            raise ValueError("labels CSV must have columns: path,sex")
        for row in reader:
            sex = _norm_sex(row["sex"])
            path = Path(row["path"])
            if not path.is_file():
                path = root / row["path"]
            if sex not in {"male", "female"}:
                print(f"skip {path}: invalid sex '{row['sex']}'", file=sys.stderr)
                continue
            try:
                _, binary = preprocess_path(path, method=binarize, invert=invert)
                feats, _ = extract_features(binary, px_per_mm=px_per_mm)
            except Exception as exc:  # noqa: BLE001
                print(f"fail {path}: {exc}", file=sys.stderr)
                continue
            X.append(feats.feature_vector(ALL_FEATURES))
            y.append(sex)
            paths.append(str(path))
            if verbose:
                print(f"ok  {path}  SI={feats.shape_index:.2f}  label={sex}")
    if not X:
        raise ValueError("no valid labelled images found")
    return np.vstack(X), np.array(y), paths


def load_from_feature_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Feature CSV with a `sex` column plus any of ALL_FEATURES as columns
    (e.g. calliper measurements `length,width`). Missing feature columns are
    filled with NaN; use :func:`usable_feature_sets` to pick valid sets.
    """
    X, y, ids = [], [], []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        if "sex" not in cols:
            raise ValueError("feature CSV needs a 'sex' column")
        for i, row in enumerate(reader):
            sex = _norm_sex(row["sex"])
            if sex not in {"male", "female"}:
                continue
            vec = [float(row[k]) if k in cols and row[k] not in ("", None) else np.nan
                   for k in ALL_FEATURES]
            X.append(vec)
            y.append(sex)
            ids.append(row.get("path") or str(i))
    return np.array(X, dtype=float), np.array(y), ids


def usable_feature_sets(X: np.ndarray) -> dict[str, list[str]]:
    """Feature sets whose columns contain no missing values."""
    ok = {k for j, k in enumerate(ALL_FEATURES) if not np.isnan(X[:, j]).any()}
    return {name: cols for name, cols in FEATURE_SETS.items() if set(cols) <= ok}


def write_feature_csv(path: str | Path, X: np.ndarray, y: np.ndarray,
                      ids: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "sex", *ALL_FEATURES])
        for i, row in enumerate(X):
            w.writerow([ids[i], y[i], *[f"{v:.6g}" for v in row]])
