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
from src.features import extract_features  # noqa: E402
from src.pipeline import classify_directory, classify_egg, features_from_image  # noqa: E402
from src.preprocess import preprocess_path  # noqa: E402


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
        args.image, binarize_method=args.binarize, invert=args.invert
    )
    print(json.dumps(features.as_dict(), indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """
    Train Random Forest from a CSV of labeled images.

    CSV columns: path,sex
      path — image path (absolute or relative to --data-root)
      sex  — male | female
    """
    rows = []
    with open(args.labels, newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "path" not in reader.fieldnames or "sex" not in reader.fieldnames:
            print("error: labels CSV must have columns: path,sex", file=sys.stderr)
            return 2
        for row in reader:
            rows.append(row)

    if not rows:
        print("error: no labeled rows found", file=sys.stderr)
        return 2

    feature_rows = []
    labels = []
    data_root = Path(args.data_root) if args.data_root else Path(".")

    for row in rows:
        path = Path(row["path"])
        if not path.is_file():
            path = data_root / row["path"]
        sex = row["sex"].strip().lower()
        if sex not in {"male", "female"}:
            print(f"skip {path}: invalid sex '{row['sex']}'", file=sys.stderr)
            continue
        try:
            _, binary = preprocess_path(
                path, method=args.binarize, invert=args.invert
            )
            feats, _ = extract_features(binary)
            feature_rows.append(feats)
            labels.append(sex)
            print(f"ok  {path}  SI={feats.shape_index:.2f}  label={sex}")
        except Exception as exc:  # noqa: BLE001
            print(f"fail {path}: {exc}", file=sys.stderr)

    if len(feature_rows) < 4:
        print("error: need at least 4 valid labeled samples to train", file=sys.stderr)
        return 2

    clf = MorphMLClassifier()
    metrics = clf.fit(feature_rows, labels)
    out = Path(args.model_out)
    clf.save(out)
    print(json.dumps({"model": str(out), **metrics}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distinguish egg sex from images using classical image processing."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--binarize",
            choices=["otsu", "adaptive"],
            default="otsu",
            help="threshold method for silhouette extraction",
        )
        p.add_argument(
            "--invert",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="force invert binary mask (default: auto)",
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

    # train
    p_train = sub.add_parser("train", help="train Random Forest from labeled CSV")
    p_train.add_argument("labels", type=Path, help="CSV with columns path,sex")
    p_train.add_argument(
        "--model-out",
        type=Path,
        default=Path("output/egg_sex_rf.joblib"),
    )
    p_train.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="root for relative paths in the CSV",
    )
    add_common(p_train)
    p_train.set_defaults(func=cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
