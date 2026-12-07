#!/usr/bin/env python3
"""CLI for egg sex classification via classical image processing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running as `python main.py` from the project root.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classify import MorphMLClassifier  # noqa: E402
from src.dataset import (  # noqa: E402
    load_from_feature_csv,
    load_from_images,
    usable_feature_sets,
    write_feature_csv,
)
from src.features import ALL_FEATURES, FEATURE_SETS  # noqa: E402
from src.models import MODEL_SPECS, compare_models  # noqa: E402
from src.pipeline import classify_directory, classify_egg, features_from_image  # noqa: E402


def cmd_predict(args: argparse.Namespace) -> int:
    model = None
    method = args.method
    if method == "ml":
        if not args.model:
            print("error: --model is required when --method ml", file=sys.stderr)
            return 2
        model = MorphMLClassifier.load(args.model)

    debug = args.debug
    prediction, features, _ = classify_egg(
        args.image,
        method=method,
        model=model,
        si_threshold=args.threshold,
        binarize_method=args.binarize,
        invert=args.invert,
        save_debug=debug,
        px_per_mm=args.px_per_mm,
    )

    result = {
        "image": str(args.image),
        "sex": prediction.sex,
        "confidence": round(prediction.confidence, 4),
        "method": prediction.method,
        "shape_index": round(prediction.shape_index, 3),
        "features": {k: round(v, 4) for k, v in features.as_dict().items()},
    }
    print(json.dumps(result, indent=2))
    if debug:
        print(f"debug overlay written to {debug}", file=sys.stderr)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    model = None
    if args.method == "ml":
        if not args.model:
            print("error: --model is required when --method ml", file=sys.stderr)
            return 2
        model = MorphMLClassifier.load(args.model)

    results = classify_directory(
        args.directory,
        method=args.method,
        model=model,
        si_threshold=args.threshold,
        binarize_method=args.binarize,
        invert=args.invert,
        debug_dir=args.debug_dir,
        px_per_mm=args.px_per_mm,
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "path",
                    "sex",
                    "confidence",
                    "method",
                    "shape_index",
                    "error",
                ],
            )
            writer.writeheader()
            for row in results:
                writer.writerow(
                    {
                        "path": row["path"],
                        "sex": row["sex"],
                        "confidence": row["confidence"],
                        "method": row["method"],
                        "shape_index": row["shape_index"],
                        "error": row["error"],
                    }
                )
        print(f"wrote {len(results)} rows to {out}")
    else:
        print(json.dumps(results, indent=2))
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    features = features_from_image(
        args.image, binarize_method=args.binarize, invert=args.invert,
        px_per_mm=args.px_per_mm,
    )
    print(json.dumps(features.as_dict(), indent=2))
    return 0


def _load_dataset(args: argparse.Namespace):
    if getattr(args, "features_csv", None):
        X, y, ids = load_from_feature_csv(args.features_csv)
        print(f"loaded {len(y)} labelled rows from {args.features_csv}")
    else:
        if not args.labels:
            raise ValueError("give a labels CSV or --features-csv")
        X, y, ids = load_from_images(
            args.labels, data_root=args.data_root, binarize=args.binarize,
            invert=args.invert, px_per_mm=args.px_per_mm,
        )
    return X, y, ids


def cmd_train(args: argparse.Namespace) -> int:
    """
    Train one model from labelled data.

    labels CSV columns: path,sex   (sex = male | female)
    """
    try:
        X, y, _ = _load_dataset(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if len(y) < 4:
        print("error: need at least 4 valid labeled samples to train", file=sys.stderr)
        return 2

    from src.features import EggFeatures

    rows = [EggFeatures(**dict(zip(ALL_FEATURES, map(float, r)))) for r in X]
    clf = MorphMLClassifier(model_key=args.model, feature_set=args.feature_set,
                            px_per_mm=args.px_per_mm)
    metrics = clf.fit(rows, list(y))
    out = Path(args.model_out)
    clf.save(out)
    print(json.dumps({"model_file": str(out), **metrics}, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare all neural / classical models x feature sets; keep the best."""
    try:
        X, y, ids = _load_dataset(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if not args.features_csv:
        write_feature_csv(out_dir / "features.csv", X, y, ids)

    available = usable_feature_sets(X)
    sets = args.feature_sets or list(available)
    missing = [s for s in sets if s not in available]
    if missing:
        print(f"error: feature set(s) {missing} need columns missing from the data",
              file=sys.stderr)
        return 2
    models = args.models or list(MODEL_SPECS)
    if args.neural_only:
        models = [m for m in models if MODEL_SPECS[m].family == "neural"]

    result = compare_models(
        X, y, models=models, feature_sets=sets, n_splits=args.folds,
        n_repeats=args.repeats, test_size=args.test_size, seed=args.seed,
        n_jobs=args.jobs, ensemble_top=args.ensemble_top,
        lottery_trials=args.paper_trials, permutations=args.permutations,
    )
    report = result["report"]
    report["target_accuracy"] = args.target
    best = report["best"]
    report["target_met_cv"] = best["cv_accuracy_mean"] >= args.target

    from src.report import write_report

    written = write_report(report, out_dir, args.target)

    model_key = best["model"]
    clf = MorphMLClassifier.from_pipeline(
        result["best_pipeline"], model_key=model_key,
        feature_set=best["feature_set"], px_per_mm=args.px_per_mm,
        metrics={"selected_by": "compare", **best,
                 "holdout": report.get("holdout", {}).get("accuracy")},
    )
    clf.save(args.model_out)

    print("\n=== top 10 (mean CV accuracy +/- SD) ===")
    for r in report["leaderboard"][:10]:
        print(f"  {r['candidate']:<34} {r['cv_accuracy_mean']:.3f} +/- "
              f"{r['cv_accuracy_std']:.3f}  AUC {r['cv_roc_auc_mean']:.3f}  "
              f"[{r['family']}]")
    if "best_wide_nn_preset" in report:
        w = report["best_wide_nn_preset"]
        print(f"\nbest Wide NN preset: {w['candidate']}  "
              f"{w['cv_accuracy_mean']:.3f} +/- {w['cv_accuracy_std']:.3f}")
    print(f"\nSELECTED: {best['candidate']}  ({best['model_label']})")
    print(f"  CV accuracy  {best['cv_accuracy_mean']:.3f} +/- {best['cv_accuracy_std']:.3f}"
          f"  (fold range {best['cv_accuracy_min']:.3f}-{best['cv_accuracy_max']:.3f})")
    if "holdout" in report:
        h = report["holdout"]
        print(f"  hold-out     {h['accuracy']:.3f}  on {h['n_test']} unseen eggs"
              f"  (AUC {h.get('roc_auc', float('nan')):.3f})")
    if "permutation_test" in report:
        pt = report["permutation_test"]
        print(f"  permutation  shuffled-label accuracy {pt['shuffled_mean']:.3f} "
              f"(95th pct {pt['shuffled_p95']:.3f}); p = {pt['p_value']:.3f}")
    if "split_lottery" in report:
        sl = report["split_lottery"]
        print(f"  paper protocol ({sl['n_trials']} random splits, {sl['n_test']} test eggs): "
              f"mean {sl['mean']:.3f}, 5-95% {sl['p05']:.3f}-{sl['p95']:.3f}, "
              f"max {sl['max']:.3f}; >=85% in {sl['share_at_or_above_0.85']:.0%} "
              f"of splits; best-of-3 averages {sl['best_of_3_mean']:.3f}")
    flag = "MET" if report["target_met_cv"] else "NOT met"
    print(f"  target {args.target:.0%} on mean CV accuracy: {flag}")
    print(f"\nmodel saved to {args.model_out}")
    for p in written:
        print(f"report: {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distinguish egg sex from images using egg morphology + machine learning."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--binarize",
            choices=["otsu", "adaptive", "rig"],
            default="otsu",
            help="threshold method for silhouette extraction",
        )
        p.add_argument(
            "--invert",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="force invert binary mask (default: auto)",
        )
        p.add_argument(
            "--px-per-mm",
            type=float,
            default=None,
            help="image scale; converts size features to mm (fixed camera rig)",
        )

    # predict
    p_predict = sub.add_parser("predict", help="classify a single egg image")
    p_predict.add_argument("image", type=Path)
    p_predict.add_argument(
        "--method", choices=["shape_index", "ml"], default="shape_index"
    )
    p_predict.add_argument("--model", type=Path, help="path to trained .joblib model")
    p_predict.add_argument(
        "--threshold",
        type=float,
        default=74.0,
        help="Shape Index threshold (female if SI >= threshold)",
    )
    p_predict.add_argument("--debug", type=Path, help="write debug overlay PNG")
    add_common(p_predict)
    p_predict.set_defaults(func=cmd_predict)

    # batch
    p_batch = sub.add_parser("batch", help="classify all images in a directory")
    p_batch.add_argument("directory", type=Path)
    p_batch.add_argument(
        "--method", choices=["shape_index", "ml"], default="shape_index"
    )
    p_batch.add_argument("--model", type=Path)
    p_batch.add_argument("--threshold", type=float, default=74.0)
    p_batch.add_argument("--out", type=Path, help="write CSV results")
    p_batch.add_argument("--debug-dir", type=Path)
    add_common(p_batch)
    p_batch.set_defaults(func=cmd_batch)

    # features
    p_feat = sub.add_parser("features", help="print morphological features only")
    p_feat.add_argument("image", type=Path)
    add_common(p_feat)
    p_feat.set_defaults(func=cmd_features)

    def add_data(p: argparse.ArgumentParser) -> None:
        p.add_argument("labels", type=Path, nargs="?",
                       help="CSV with columns path,sex")
        p.add_argument("--data-root", type=Path, default=None,
                       help="root for relative paths in the CSV "
                            "(default: the CSV's folder)")
        p.add_argument("--features-csv", type=Path, default=None,
                       help="use pre-computed / measured features instead of "
                            "images (columns: sex + feature names)")

    # train
    p_train = sub.add_parser("train", help="train one model from labeled data")
    add_data(p_train)
    p_train.add_argument("--model", choices=list(MODEL_SPECS), default="wide_nn")
    p_train.add_argument("--feature-set", choices=list(FEATURE_SETS),
                         default="zhang2025")
    p_train.add_argument(
        "--model-out",
        type=Path,
        default=Path("output/egg_sex_model.joblib"),
    )
    add_common(p_train)
    p_train.set_defaults(func=cmd_train)

    # compare
    p_cmp = sub.add_parser(
        "compare",
        help="compare neural networks and classical models, save the best",
    )
    add_data(p_cmp)
    p_cmp.add_argument("--models", nargs="+", choices=list(MODEL_SPECS))
    p_cmp.add_argument("--neural-only", action="store_true",
                       help="only neural-network models")
    p_cmp.add_argument("--feature-sets", nargs="+", choices=list(FEATURE_SETS))
    p_cmp.add_argument("--folds", type=int, default=7,
                       help="CV folds (Zhang & Jacobs used 7)")
    p_cmp.add_argument("--repeats", type=int, default=5)
    p_cmp.add_argument("--test-size", type=float, default=0.15,
                       help="hold-out fraction (0 = CV only)")
    p_cmp.add_argument("--ensemble-top", type=int, default=3,
                       help="soft-vote the N best models (0 = off)")
    p_cmp.add_argument("--target", type=float, default=0.85)
    p_cmp.add_argument("--paper-trials", type=int, default=0,
                       help="also repeat the paper's random 85/15 split N times "
                            "for the winner (shows split-to-split spread)")
    p_cmp.add_argument("--permutations", type=int, default=0,
                       help="label-permutation test of the winner (N shuffles)")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--jobs", type=int, default=-1)
    p_cmp.add_argument("--out-dir", type=Path, default=Path("output/compare"))
    p_cmp.add_argument("--model-out", type=Path,
                       default=Path("output/egg_sex_best.joblib"))
    add_common(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
