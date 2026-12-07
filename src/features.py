"""Morphological feature extraction from binary egg silhouettes.

References
----------
* Zhang, D. & Jacobs, L. (2025). Morphology-Based In-Ovo Sexing of Chick
  Embryos Utilizing a Low-Cost Imaging Apparatus and Machine Learning.
  Animals 15(3):384.  Five MATLAB ``regionprops`` features - length, width,
  area, eccentricity, extent - fed to KNN / boosted trees / cubic SVM /
  Wide Neural Network; the Wide NN was best (88.9 % best trial, 81.5 % mean).
* Kayadan, M. & Uzun, Y. (2023). High accuracy gender determination using the
  egg shape index. Scientific Reports 13:504.  Long/short axis, shape index,
  eccentricity, ovality, foci (RUSBoost, 5-fold CV, ~81 % on chicken eggs).
* Egg-geometry descriptors (position of maximum breadth, blunt/pointed end
  ratio, volume and surface area of the solid of revolution) follow the
  egg-shape modelling literature (e.g. Narushin, Romanov & Griffin) and are
  added as extra candidates for the classifier.

Lower Shape Index (more elongated) is reported as male-leaning in some
flocks and the opposite in others, so the trainable models learn the
direction from labelled data instead of assuming it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class EggFeatures:
    """Geometric descriptors of one egg silhouette.

    Size features (length, width, area, perimeter, volume, surface_area) are
    in pixels unless ``px_per_mm`` was given to :func:`extract_features`, in
    which case they are in mm / mm^2 / mm^3.
    """

    # --- size (Zhang & Jacobs 2025 core set: length, width, area) ---------
    area: float
    perimeter: float
    length: float          # egg length along the principal (long) axis
    width: float           # maximum breadth perpendicular to the long axis
    # --- classical shape descriptors -------------------------------------
    shape_index: float     # (width / length) * 100
    eccentricity: float    # regionprops-style, from 2nd-order moments
    extent: float          # area / (length * width), rotation-normalised
    solidity: float        # area / convex-hull area
    circularity: float     # 4*pi*area / perimeter^2
    aspect_ratio: float    # length / width
    ovality: float         # (length - width) / length
    compactness: float     # perimeter^2 / area
    # --- moment ellipse (regionprops MajorAxisLength / MinorAxisLength) ---
    major_axis: float
    minor_axis: float
    # --- egg-specific asymmetry descriptors ------------------------------
    breadth_offset: float  # shift of max breadth from mid-length toward the blunt end, / length
    end_ratio: float       # breadth at 1/4 length from pointed end / same from blunt end (<1 = pointed)
    pointed_tip_angle: float  # mean taper of the pointed 10 % (deg); larger = blunter
    blunt_tip_angle: float    # same for the blunt 10 %
    # --- solid-of-revolution estimates ------------------------------------
    volume: float
    surface_area: float
    sphericity: float      # pi^(1/3) (6V)^(2/3) / S  (1 = sphere)
    # --- exact Zhang & Jacobs (2025) Table 1 definitions -----------------
    feret_length: float    # maximum caliper (Feret) diameter
    feret_width: float     # minimum caliper (Feret) diameter
    bbox_extent: float     # area / axis-aligned bounding-box area (regionprops Extent)
    # --- outline profile: breadth at 5 %, 15 %, ... 95 % of length from the
    #     blunt end, divided by maximum breadth (scale-free shape signature) --
    profile_05: float = 0.0
    profile_15: float = 0.0
    profile_25: float = 0.0
    profile_35: float = 0.0
    profile_45: float = 0.0
    profile_55: float = 0.0
    profile_65: float = 0.0
    profile_75: float = 0.0
    profile_85: float = 0.0
    profile_95: float = 0.0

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
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("No egg contour found in binary image.")
    return max(contours, key=cv2.contourArea)


def _width_profile(u: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Breadth of the silhouette in 1-px slices along the long axis."""
    bins = np.floor(u - u.min()).astype(np.int64)
    n = int(bins.max()) + 1
    tmax = np.full(n, -np.inf)
    tmin = np.full(n, np.inf)
    np.maximum.at(tmax, bins, t)
    np.minimum.at(tmin, bins, t)
    prof = tmax - tmin + 1.0
    prof[~np.isfinite(prof)] = 0.0
    # Light smoothing against pixel staircase noise.
    if n >= 5:
        prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    return prof


def _feret(contour: np.ndarray) -> tuple[float, float]:
    """(max, min) Feret diameters via the convex hull (rotating calipers)."""
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        d = float(np.ptp(hull, axis=0).max()) + 1.0
        return d, d
    diff = hull[:, None, :] - hull[None, :, :]
    fmax = float(np.sqrt((diff ** 2).sum(-1)).max()) + 1.0
    fmin = np.inf
    nxt = np.roll(hull, -1, axis=0)
    for a, b in zip(hull, nxt):
        e = b - a
        n = np.hypot(*e)
        if n == 0:
            continue
        dist = np.abs(e[0] * (hull[:, 1] - a[1]) - e[1] * (hull[:, 0] - a[0])) / n
        fmin = min(fmin, float(dist.max()))
    return fmax, fmin + 1.0


def _tip_angle(profile: np.ndarray, frac: float = 0.10) -> float:
    """Average half-angle (deg) of the outline over the first `frac` of length."""
    k = max(2, int(round(frac * len(profile))))
    rise = profile[k] / 2.0
    return float(np.degrees(np.arctan2(rise, k)))


def extract_features(
    binary: np.ndarray, px_per_mm: float | None = None
) -> tuple[EggFeatures, np.ndarray]:
    """
    Extract morphological features from a binary egg mask (egg = 255).

    Returns (features, contour). Contour is useful for visualisation.
    """
    contour = find_egg_contour(binary)
    if len(contour) < 5:
        raise ValueError("Need >=5 contour points to measure the egg.")

    # Work on the filled largest contour only.
    mask = np.zeros(binary.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    ys, xs = np.nonzero(mask)
    area = float(len(xs))
    if area < 50:
        raise ValueError("Egg contour too small to measure reliably.")

    # --- second-order moments (same definition as MATLAB regionprops) ---
    pts = np.column_stack([xs, ys]).astype(np.float64)
    centre = pts.mean(axis=0)
    d = pts - centre
    cov = (d.T @ d) / len(d) + np.eye(2) / 12.0
    evals, evecs = np.linalg.eigh(cov)          # ascending
    major_axis = float(4.0 * np.sqrt(evals[1]))
    minor_axis = float(4.0 * np.sqrt(evals[0]))
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor_axis / major_axis) ** 2)))

    # --- true length / breadth in the principal frame -------------------
    v_long = evecs[:, 1]
    v_short = np.array([-v_long[1], v_long[0]])
    u = d @ v_long
    t = d @ v_short
    length = float(u.max() - u.min() + 1.0)
    profile = _width_profile(u, t)
    width = float(profile.max())
    if length <= 0 or width <= 0:
        raise ValueError("Invalid egg axes.")

    # Orient profile so index 0 is the blunt end.
    n = len(profile)
    q1, q3 = profile[int(0.25 * (n - 1))], profile[int(0.75 * (n - 1))]
    if q1 < q3:
        profile = profile[::-1]
        q1, q3 = q3, q1
    end_ratio = float(q3 / q1) if q1 > 0 else 1.0
    max_pos = float(np.argmax(profile)) / max(n - 1, 1)
    breadth_offset = 0.5 - max_pos              # >0: max breadth nearer blunt end
    blunt_tip_angle = _tip_angle(profile)
    pointed_tip_angle = _tip_angle(profile[::-1])

    # --- contour-based descriptors --------------------------------------
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    contour_area = float(cv2.contourArea(contour))
    solidity = contour_area / hull_area if hull_area > 0 else 0.0
    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    compactness = (perimeter ** 2) / area

    pos = np.linspace(0.05, 0.95, 10) * (n - 1)
    prof_norm = np.interp(pos, np.arange(n), profile) / width
    profile_feats = {f"profile_{int(round(q * 100)):02d}": float(v)
                     for q, v in zip(np.linspace(0.05, 0.95, 10), prof_norm)}

    feret_length, feret_width = _feret(contour)
    _, _, bw, bh = cv2.boundingRect(contour)
    bbox_extent = area / float(bw * bh)

    shape_index = (width / length) * 100.0
    aspect_ratio = length / width
    ovality = (length - width) / length
    extent = area / (length * width)

    # --- solid of revolution about the long axis ------------------------
    r = profile / 2.0
    volume = float(np.sum(np.pi * r ** 2))
    dr = np.gradient(r)
    surface_area = float(np.sum(2.0 * np.pi * r * np.sqrt(1.0 + dr ** 2)))
    sphericity = (
        float(np.pi ** (1 / 3) * (6.0 * volume) ** (2 / 3) / surface_area)
        if surface_area > 0 else 0.0
    )

    if px_per_mm:
        s = float(px_per_mm)
        length, width, perimeter = length / s, width / s, perimeter / s
        feret_length, feret_width = feret_length / s, feret_width / s
        major_axis, minor_axis = major_axis / s, minor_axis / s
        area, surface_area = area / s ** 2, surface_area / s ** 2
        volume = volume / s ** 3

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
        major_axis=major_axis,
        minor_axis=minor_axis,
        breadth_offset=breadth_offset,
        end_ratio=end_ratio,
        pointed_tip_angle=pointed_tip_angle,
        blunt_tip_angle=blunt_tip_angle,
        volume=volume,
        surface_area=surface_area,
        sphericity=sphericity,
        feret_length=feret_length,
        feret_width=feret_width,
        bbox_extent=bbox_extent,
        **profile_feats,
    )
    return features, contour


ALL_FEATURES: list[str] = list(EggFeatures.__dataclass_fields__.keys())

# Named feature sets compared by `main.py compare`.
FEATURE_SETS: dict[str, list[str]] = {
    # Exactly the five features of Zhang & Jacobs (2025), Table 1 definitions.
    "zhang2025": ["feret_length", "feret_width", "area", "eccentricity",
                  "bbox_extent"],
    # Kayadan & Uzun (2023) image features (mass not available from images).
    "kayadan2023": ["length", "width", "shape_index", "eccentricity", "ovality"],
    # Scale-free shape only - transferable across cameras / distances.
    "shape": [
        "shape_index", "eccentricity", "extent", "solidity", "circularity",
        "ovality", "breadth_offset", "end_ratio", "pointed_tip_angle",
        "blunt_tip_angle", "sphericity",
    ],
    # Outline signature: normalised breadth at 10 stations + global ratios.
    "profile": [
        "shape_index", "breadth_offset", "end_ratio",
        "profile_05", "profile_15", "profile_25", "profile_35", "profile_45",
        "profile_55", "profile_65", "profile_75", "profile_85", "profile_95",
    ],
    # Size + shape (requires a fixed imaging distance, as in the paper).
    "full": [
        "length", "width", "area", "volume", "surface_area",
        "shape_index", "eccentricity", "extent", "solidity", "circularity",
        "breadth_offset", "end_ratio", "pointed_tip_angle",
        "blunt_tip_angle", "sphericity",
    ],
}

# Feature set of the legacy Random Forest model (kept for compatibility).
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
