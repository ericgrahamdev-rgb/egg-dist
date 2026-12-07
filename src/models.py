"""Model zoo and comparison engine for morphology-based egg sexing.

The neural-network presets mirror MATLAB Classification Learner, which
Zhang & Jacobs (2025) used:

    Narrow NN      1 hidden layer,   10 neurons
    Medium NN      1 hidden layer,   25 neurons
    Wide NN        1 hidden layer,  100 neurons   <- best model in the paper
    Bilayered NN   2 hidden layers, 10-10
    Trilayered NN  3 hidden layers, 10-10-10
    (all ReLU, L-BFGS solver, iteration limit 1000, standardised inputs)

On top of the paper's presets we add variants that usually generalise
better on small tabular data sets (~100 eggs):

    Wide NN (tuned)   L2 strength and width chosen by an inner CV
    Wide NN (bagged)  bootstrap ensemble of 15 regularised Wide NNs
    Wide & Deep NN    linear (wide) + 2-layer MLP (deep) branches, soft-voted

and the classical baselines from the literature (Medium KNN, Cubic SVM,
Boosted trees - Zhang & Jacobs; boosted trees under class re-balancing as a
stand-in for Kayadan & Uzun's RUSBoost), plus Gaussian SVM, Random Forest,
Gradient boosting and Logistic regression. A soft-voting ensemble of the
top-3 candidates is evaluated last.

Model selection protocol (avoids the optimistic "best single split" figure):
  1. stratified hold-out test set (15 %, as in the paper) is set aside;
  2. every (model, feature set) candidate is scored with repeated stratified
     k-fold CV (default 7-fold x 5 repeats, the paper used 7-fold) on the
     remaining eggs - every candidate sees exactly the same splits;
  3. the candidate with the highest mean CV accuracy is chosen, refit on the
     training part and scored once on the untouched hold-out set;
  4. the chosen model is finally refit on all labelled eggs and saved.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    permutation_test_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .features import ALL_FEATURES, FEATURE_SETS

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
class ColumnSelector(BaseEstimator, TransformerMixin):
    """Pick named columns out of the full ALL_FEATURES matrix."""

    def __init__(self, columns: list[str] | None = None,
                 all_columns: list[str] | None = None):
        self.columns = columns
        self.all_columns = all_columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        all_cols = self.all_columns or ALL_FEATURES
        idx = [all_cols.index(c) for c in self.columns]
        return np.asarray(X)[:, idx]


class WideAndDeepClassifier(ClassifierMixin, BaseEstimator):
    """Wide & Deep (Cheng et al., 2016) for tabular data.

    Wide branch: L2 logistic regression (memorises linear cues such as SI).
    Deep branch: 2-layer ReLU MLP (learns non-linear interactions).
    Outputs are combined by averaging class probabilities.
    """

    def __init__(self, hidden=(64, 32), alpha=1.0, wide_C=1.0,
                 deep_weight=0.5, random_state=0):
        self.hidden = hidden
        self.alpha = alpha
        self.wide_C = wide_C
        self.deep_weight = deep_weight
        self.random_state = random_state

    def fit(self, X, y):
        self.wide_ = LogisticRegression(C=self.wide_C, max_iter=2000).fit(X, y)
        self.deep_ = MLPClassifier(
            hidden_layer_sizes=self.hidden, activation="relu", solver="lbfgs",
            alpha=self.alpha, max_iter=1000, random_state=self.random_state,
        ).fit(X, y)
        self.classes_ = self.wide_.classes_
        return self

    def predict_proba(self, X):
        w = self.deep_weight
        return (1 - w) * self.wide_.predict_proba(X) + w * self.deep_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _mlp(hidden, alpha=1e-5, seed=0) -> MLPClassifier:
    # MATLAB fitcnet presets: ReLU, L-BFGS, IterationLimit 1000, Lambda 0.
    return MLPClassifier(
        hidden_layer_sizes=hidden, activation="relu", solver="lbfgs",
        alpha=alpha, max_iter=1000, random_state=seed,
    )


def _inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=4, shuffle=True, random_state=0)


@dataclass
class ModelSpec:
    key: str
    label: str
    family: str             # "neural" | "classical"
    build: Callable[[], object]
    note: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {s.key: s for s in [
    # ---- neural networks (MATLAB Classification Learner presets) -------
    ModelSpec("wide_nn", "Wide Neural Network (100)", "neural",
              lambda: _mlp((100,)),
              "MATLAB preset; best model in Zhang & Jacobs 2025"),
    ModelSpec("medium_nn", "Medium Neural Network (25)", "neural",
              lambda: _mlp((25,))),
    ModelSpec("narrow_nn", "Narrow Neural Network (10)", "neural",
              lambda: _mlp((10,))),
    ModelSpec("bilayered_nn", "Bilayered Neural Network (10-10)", "neural",
              lambda: _mlp((10, 10))),
    ModelSpec("trilayered_nn", "Trilayered Neural Network (10-10-10)", "neural",
              lambda: _mlp((10, 10, 10))),
    # ---- improved wide networks ----------------------------------------
    ModelSpec("wide_nn_tuned", "Wide Neural Network, tuned L2/width", "neural",
              lambda: GridSearchCV(
                  _mlp((100,)),
                  {"hidden_layer_sizes": [(100,), (300,)],
                   "alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
                  cv=_inner_cv(), scoring="accuracy", n_jobs=1),
              "L2 strength and width picked by inner 4-fold CV"),
    ModelSpec("wide_nn_bagged", "Wide Neural Network, bagged x15", "neural",
              lambda: BaggingClassifier(
                  _mlp((100,), alpha=1.0), n_estimators=15,
                  random_state=0, n_jobs=1),
              "bootstrap ensemble - lowers variance on small data"),
    ModelSpec("wide_deep_nn", "Wide & Deep Neural Network", "neural",
              lambda: WideAndDeepClassifier()),
    # ---- classical baselines -------------------------------------------
    ModelSpec("medium_knn", "Medium KNN (k=10)", "classical",
              lambda: KNeighborsClassifier(n_neighbors=10),
              "Zhang & Jacobs 2025 baseline"),
    ModelSpec("cubic_svm", "Cubic SVM", "classical",
              lambda: CalibratedClassifierCV(
                  SVC(kernel="poly", degree=3, coef0=1.0, C=1.0, gamma="scale"),
                  ensemble=False),
              "Zhang & Jacobs 2025 baseline"),
    ModelSpec("gaussian_svm", "Gaussian SVM, tuned", "classical",
              lambda: CalibratedClassifierCV(
                  GridSearchCV(
                      SVC(kernel="rbf"),
                      {"C": [0.3, 1, 3, 10, 30], "gamma": ["scale", 0.03, 0.1, 0.3]},
                      cv=_inner_cv(), scoring="accuracy", n_jobs=1),
                  ensemble=False),
              "C / gamma by inner CV, Platt-calibrated probabilities"),
    ModelSpec("boosted_trees", "Boosted Trees (AdaBoost)", "classical",
              lambda: AdaBoostClassifier(
                  DecisionTreeClassifier(max_leaf_nodes=21),
                  n_estimators=30, learning_rate=0.1, random_state=0),
              "Zhang & Jacobs 2025 baseline"),
    ModelSpec("balanced_boost", "Boosted Trees, class-balanced", "classical",
              lambda: AdaBoostClassifier(
                  DecisionTreeClassifier(max_leaf_nodes=21,
                                         class_weight="balanced"),
                  n_estimators=30, learning_rate=0.1, random_state=0),
              "stand-in for RUSBoost (Kayadan & Uzun 2023)"),
    ModelSpec("gradient_boosting", "Gradient Boosting", "classical",
              lambda: GradientBoostingClassifier(
                  n_estimators=150, max_depth=2, learning_rate=0.05,
                  subsample=0.8, random_state=0)),
    ModelSpec("random_forest", "Random Forest", "classical",
              lambda: RandomForestClassifier(
                  n_estimators=300, max_depth=6, min_samples_leaf=2,
                  class_weight="balanced", random_state=0, n_jobs=1)),
    ModelSpec("logistic", "Logistic Regression (CV)", "classical",
              lambda: LogisticRegressionCV(Cs=10, cv=_inner_cv(), max_iter=2000)),
]}

NEURAL_MODELS = [k for k, s in MODEL_SPECS.items() if s.family == "neural"]


def make_pipeline(model_key: str, feature_set: str | list[str]) -> Pipeline:
    """Feature selection -> standardisation -> classifier."""
    cols = FEATURE_SETS[feature_set] if isinstance(feature_set, str) else list(feature_set)
    return Pipeline([
        ("select", ColumnSelector(columns=cols, all_columns=list(ALL_FEATURES))),
        ("scale", StandardScaler()),
        ("clf", MODEL_SPECS[model_key].build()),
    ])


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
}


@dataclass
class CandidateResult:
    name: str
    model_key: str
    feature_set: str
    label: str
    family: str
    scores: dict[str, np.ndarray]
    seconds: float
    pipeline: object = field(repr=False, default=None)

    def summary(self) -> dict:
        out = {
            "candidate": self.name,
            "model": self.model_key,
            "model_label": self.label,
            "family": self.family,
            "feature_set": self.feature_set,
            "seconds": round(self.seconds, 2),
        }
        for m, v in self.scores.items():
            out[f"cv_{m}_mean"] = float(np.mean(v))
            out[f"cv_{m}_std"] = float(np.std(v))
        acc = self.scores["accuracy"]
        out["cv_accuracy_min"] = float(np.min(acc))
        out["cv_accuracy_max"] = float(np.max(acc))
        return out


def _evaluate(pipe, X, y, cv, n_jobs) -> tuple[dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs,
                         error_score="raise")
    scores = {m: res[f"test_{m}"] for m in SCORING}
    return scores, time.perf_counter() - t0


def _rank_key(r: CandidateResult):
    s = r.summary()
    return (s["cv_accuracy_mean"], s["cv_roc_auc_mean"], -s["cv_accuracy_std"])


def holdout_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    classes = list(model.classes_)
    proba = model.predict_proba(X_test)[:, 1]
    pos = classes[1]
    out = {
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
    }
    if len(set(y_test)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_test == pos, proba))
        fpr, tpr, _ = roc_curve(y_test == pos, proba)
        out["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                            "positive_class": pos}
    return out


def split_lottery(pipe, X, y, n_trials: int = 200, test_size: float = 0.15,
                  seed: int = 0, n_jobs: int = -1) -> dict:
    """Replicate the paper's protocol many times: random stratified 85/15
    split -> fit on train -> accuracy on the small test set.

    Shows how much a single small test split can flatter (or punish) a model:
    the paper's 88.9 % is the best of 3 such trials on 18 eggs.
    """
    cv = StratifiedShuffleSplit(n_splits=n_trials, test_size=test_size,
                                random_state=seed)
    acc = cross_validate(pipe, X, y, cv=cv, scoring="accuracy",
                         n_jobs=n_jobs)["test_score"]
    best_of_3 = acc[: (len(acc) // 3) * 3].reshape(-1, 3).max(axis=1)
    return {
        "n_trials": int(n_trials),
        "test_size": test_size,
        "n_test": int(np.ceil(test_size * len(y))),   # sklearn rounds up
        "mean": float(acc.mean()),
        "std": float(acc.std()),
        "min": float(acc.min()),
        "p05": float(np.percentile(acc, 5)),
        "median": float(np.median(acc)),
        "p95": float(np.percentile(acc, 95)),
        "max": float(acc.max()),
        "share_at_or_above_0.85": float((acc >= 0.85 - 1e-9).mean()),
        "share_at_or_above_0.889": float((acc >= 16 / 18 - 1e-9).mean()),
        "best_of_3_mean": float(best_of_3.mean()),
        "accuracies": acc.tolist(),
    }


def permutation_check(pipe, X, y, cv, n_permutations: int = 100,
                      seed: int = 0, n_jobs: int = -1) -> dict:
    """Is the CV accuracy better than what the model gets on shuffled labels?"""
    score, perm, p = permutation_test_score(
        pipe, X, y, cv=cv, n_permutations=n_permutations, scoring="accuracy",
        random_state=seed, n_jobs=n_jobs)
    return {"cv_accuracy": float(score), "n_permutations": int(n_permutations),
            "shuffled_mean": float(perm.mean()),
            "shuffled_p95": float(np.percentile(perm, 95)),
            "p_value": float(p)}


def compare_models(
    X: np.ndarray,
    y: np.ndarray,
    models: list[str] | None = None,
    feature_sets: list[str] | None = None,
    n_splits: int = 7,
    n_repeats: int = 5,
    test_size: float = 0.15,
    seed: int = 42,
    n_jobs: int = -1,
    ensemble_top: int = 3,
    lottery_trials: int = 0,
    permutations: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Score every (model, feature set) candidate and pick the best one."""
    models = models or list(MODEL_SPECS)
    feature_sets = feature_sets or list(FEATURE_SETS)
    y = np.asarray(y)

    # 1. hold-out split -----------------------------------------------------
    classes, counts = np.unique(y, return_counts=True)
    n_test = int(round(test_size * len(y)))
    use_holdout = test_size > 0 and n_test >= 2 * len(classes) and counts.min() >= 6
    if use_holdout:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
    else:
        X_tr, y_tr, X_te, y_te = X, y, None, None
        log("note: too few samples for a hold-out set; reporting CV only")

    # 2. repeated stratified CV on the training part ----------------------
    k = int(min(n_splits, np.unique(y_tr, return_counts=True)[1].min()))
    if k < 2:
        raise ValueError("Need at least 2 samples of each class for CV.")
    cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=n_repeats, random_state=seed)
    log(f"train={len(y_tr)}  test={0 if y_te is None else len(y_te)}  "
        f"CV={k}-fold x {n_repeats} repeats  candidates="
        f"{len(models) * len(feature_sets)}")

    results: list[CandidateResult] = []
    for fs in feature_sets:
        for mk in models:
            spec = MODEL_SPECS[mk]
            pipe = make_pipeline(mk, fs)
            scores, secs = _evaluate(pipe, X_tr, y_tr, cv, n_jobs)
            r = CandidateResult(f"{mk}@{fs}", mk, fs, spec.label, spec.family,
                                scores, secs, pipe)
            results.append(r)
            s = r.summary()
            log(f"  {r.name:<34} acc {s['cv_accuracy_mean']:.3f} "
                f"+/- {s['cv_accuracy_std']:.3f}   AUC {s['cv_roc_auc_mean']:.3f}"
                f"   ({secs:.1f}s)")

    # 3. soft-voting ensemble of the top distinct models --------------------
    if ensemble_top and ensemble_top >= 2:
        ranked = sorted(results, key=_rank_key, reverse=True)
        picked, seen = [], set()
        for r in ranked:
            if r.model_key not in seen:
                picked.append(r)
                seen.add(r.model_key)
            if len(picked) == ensemble_top:
                break
        vote = VotingClassifier(
            [(r.name.replace("@", "_on_"), clone(r.pipeline)) for r in picked],
            voting="soft")
        scores, secs = _evaluate(vote, X_tr, y_tr, cv, n_jobs)
        names = " + ".join(r.name for r in picked)
        r = CandidateResult(f"ensemble_top{len(picked)}", "ensemble", "mixed",
                            f"Soft-voting ensemble ({names})", "ensemble",
                            scores, secs, vote)
        results.append(r)
        s = r.summary()
        log(f"  {r.name:<34} acc {s['cv_accuracy_mean']:.3f} "
            f"+/- {s['cv_accuracy_std']:.3f}   AUC {s['cv_roc_auc_mean']:.3f}"
            f"   ({secs:.1f}s)  [{names}]")

    results.sort(key=_rank_key, reverse=True)
    best = results[0]

    # 4. hold-out evaluation of the selected candidate ----------------------
    report: dict = {
        "n_samples": int(len(y)),
        "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
        "protocol": {
            "holdout_test_size": test_size if use_holdout else 0.0,
            "cv": f"RepeatedStratifiedKFold(n_splits={k}, n_repeats={n_repeats})",
            "seed": seed,
            "selection": "highest mean CV accuracy (tie-break: ROC AUC, lower std)",
        },
        "leaderboard": [r.summary() for r in results],
        "best": best.summary(),
    }
    wnn = [r for r in results if r.model_key == "wide_nn"]
    if wnn:
        report["best_wide_nn_preset"] = wnn[0].summary()

    if use_holdout:
        fitted = clone(best.pipeline).fit(X_tr, y_tr)
        report["holdout"] = holdout_metrics(fitted, X_te, y_te)

    if permutations:
        log(f"permutation test of the winner ({permutations} label shuffles)...")
        pcv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        report["permutation_test"] = permutation_check(
            clone(best.pipeline), X, y, pcv, permutations, seed, n_jobs)
    if lottery_trials:
        log(f"paper protocol: {lottery_trials} random {1 - test_size:.0%}/"
            f"{test_size:.0%} splits of the winner...")
        report["split_lottery"] = split_lottery(
            clone(best.pipeline), X, y, lottery_trials, test_size or 0.15,
            seed, n_jobs)

    final = clone(best.pipeline).fit(X, y)
    return {"report": report, "best_pipeline": final, "results": results}
