"""Write the model-comparison report: CSV leaderboard, JSON and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

# Reference palette (light mode).
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
ORANGE = "#f47230"
SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def write_leaderboard_csv(report: dict, path: Path) -> None:
    rows = report["leaderboard"]
    keys = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                        for k, v in r.items()})


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def plot_leaderboard(report: dict, path: Path, target: float, top: int = 25) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["leaderboard"][:top][::-1]
    names = [r["candidate"] for r in rows]
    means = np.array([r["cv_accuracy_mean"] for r in rows]) * 100
    stds = np.array([r["cv_accuracy_std"] for r in rows]) * 100
    best = report["best"]["candidate"]

    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rows) + 1.4), dpi=150)
    colors = [BLUE if n == best else BLUE_LIGHT for n in names]
    y = np.arange(len(rows))
    ax.barh(y, means, height=0.7, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(means, y, xerr=stds, fmt="none", ecolor=INK_2, elinewidth=1,
                capsize=2)
    ax.axvline(target * 100, color=ORANGE, linewidth=1.5, linestyle="--")
    ax.text(target * 100, len(rows) - 0.3, f" target {target:.0%}",
            color=INK, fontsize=8, va="bottom")
    ax.set_yticks(y, names)
    ax.set_xlabel("Mean CV accuracy (%) ± 1 SD")
    lo = max(0, min(means - stds) - 5)
    ax.set_xlim(lo, 100)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title("Model comparison - repeated stratified CV (best highlighted)",
                 color=INK, fontsize=10, loc="left")
    for yi, m, sd in zip(y, means, stds):
        ax.text(min(m + sd, 99) + 0.6, yi, f"{m:.1f}", va="center", fontsize=7,
                color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_holdout(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ho = report["holdout"]
    cm = np.array(ho["confusion_matrix"])
    classes = ho["classes"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=150)

    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(1, cm.max()))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark = cm[i, j] > 0.55 * cm.max()
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    _style(ax)
    ax.set_title(f"Hold-out confusion matrix (n={ho['n_test']}, "
                 f"acc {ho['accuracy']:.1%})", color=INK, fontsize=10, loc="left")

    ax = axes[1]
    if "roc_curve" in ho:
        rc = ho["roc_curve"]
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
        ax.plot(rc["fpr"], rc["tpr"], color=BLUE, linewidth=2)
        ax.set_title(f"Hold-out ROC (positive = {rc['positive_class']}, "
                     f"AUC {ho['roc_auc']:.3f})", color=INK, fontsize=10, loc="left")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax)
    fig.suptitle(report["best"]["candidate"], color=INK_2, fontsize=9, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_split_lottery(report: dict, path: Path, target: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sl = report["split_lottery"]
    acc = np.array(sl["accuracies"]) * 100
    n = sl["n_test"]
    edges = (np.arange(n + 2) - 0.5) / n * 100      # one bin per possible score
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.hist(acc, bins=edges, color=BLUE, edgecolor="white", linewidth=2)
    ax.axvline(sl["mean"] * 100, color=INK, linewidth=1.5)
    ax.text(sl["mean"] * 100, ax.get_ylim()[1] * 0.95,
            f" mean {sl['mean']:.1%}", color=INK, fontsize=8, va="top")
    ax.axvline(target * 100, color=ORANGE, linewidth=1.5, linestyle="--")
    ax.text(target * 100, ax.get_ylim()[1] * 0.80,
            f" target {target:.0%}" + chr(10) +
            f" {sl['share_at_or_above_0.85']:.0%} of splits",
            color=INK, fontsize=8, va="top")
    ax.set_xlim(max(0, acc.min() - 10), 100)
    ax.set_xlabel(f"Accuracy on one random {n}-egg test split (%)")
    ax.set_ylabel("Number of splits")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title(f"{report['best']['candidate']}: accuracy over {sl['n_trials']} "
                 f"random 85/15 splits (paper protocol)",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(report: dict, out_dir: Path, target: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    p = out_dir / "comparison.json"
    p.write_text(json.dumps(report, indent=2))
    written.append(p)
    p = out_dir / "leaderboard.csv"
    write_leaderboard_csv(report, p)
    written.append(p)
    p = out_dir / "leaderboard.png"
    plot_leaderboard(report, p, target)
    written.append(p)
    if "holdout" in report:
        p = out_dir / "holdout_best.png"
        plot_holdout(report, p)
        written.append(p)
    if "split_lottery" in report:
        p = out_dir / "paper_protocol_splits.png"
        plot_split_lottery(report, p, target)
        written.append(p)
    return written
