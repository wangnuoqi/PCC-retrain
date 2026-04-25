#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from convert_images_to_npy import _ensure_label_dirs, _load_illuma_label, _save_label, _save_npy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the RGB clustering pipeline, collect images predicted as pure, "
            "and export min-max normalized image/label npy files."
        )
    )
    parser.add_argument(
        "--predictor-script",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/feat-vis-mean-median-q-hist-sw-eval-all.py"),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v3_pcc"),
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v3_pcc/label.csv"),
    )
    parser.add_argument(
        "--gt-label-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/gt(1)/gt"),
    )
    parser.add_argument(
        "--predict-output-dir",
        type=Path,
        default=Path("/tmp/split_v3_pcc_rgb_predpure_eval"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/split_v3_predpure"),
    )
    parser.add_argument(
        "--predict-max-images",
        type=int,
        default=0,
        help="Optional cap forwarded to the RGB predictor for quick smoke tests.",
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Reuse an existing predictor output under --predict-output-dir/predictions/rgb_coord/pure.csv.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing .npy files under the target output directories before exporting.",
    )
    return parser.parse_args()


def _run_rgb_predictor(args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        str(args.predictor_script),
        "--input_dir",
        str(args.input_dir),
        "--labels_csv",
        str(args.labels_csv),
        "--output_dir",
        str(args.predict_output_dir),
        "--no_visuals",
    ]
    if args.predict_max_images > 0:
        cmd.extend(["--max_images", str(args.predict_max_images)])

    print("running RGB predictor:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def _load_predicted_pure_images(predicted_csv: Path, input_dir: Path) -> List[Path]:
    if not predicted_csv.is_file():
        raise FileNotFoundError(f"Predicted pure csv not found: {predicted_csv}")

    image_paths: List[Path] = []
    seen = set()
    with predicted_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = str(row.get("image_name", "")).strip()
            image_path_str = str(row.get("image_path", "")).strip()
            if not image_name:
                raise ValueError(f"Missing image_name in {predicted_csv}")

            image_path = Path(image_path_str) if image_path_str else input_dir / image_name
            if not image_path.is_file():
                candidate = input_dir / image_name
                if candidate.is_file():
                    image_path = candidate
                else:
                    raise FileNotFoundError(f"Missing predicted-pure image: {image_path}")

            if image_path.name in seen:
                continue
            seen.add(image_path.name)
            image_paths.append(image_path)

    if not image_paths:
        raise RuntimeError(f"No predicted pure images found in: {predicted_csv}")
    return image_paths


def _clear_npy_files(output_dirs: Sequence[Path]) -> None:
    for output_dir in output_dirs:
        if not output_dir.exists():
            continue
        for npy_path in output_dir.glob("*.npy"):
            npy_path.unlink()


def _collect_export_records(image_paths: Sequence[Path], gt_label_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    missing_labels: List[str] = []

    for image_path in image_paths:
        label_path = gt_label_dir / f"{image_path.stem}.json"
        if not label_path.is_file():
            missing_labels.append(label_path.name)
            continue
        records.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "label_path": str(label_path),
            }
        )

    if missing_labels:
        preview = ", ".join(missing_labels[:10])
        raise RuntimeError(
            f"Missing {len(missing_labels)} GT label files under {gt_label_dir}. Examples: {preview}"
        )
    return records


def _export_predicted_pure_dataset(records: Sequence[Dict[str, str]], output_dir: Path, clean_output: bool) -> None:
    numpy_data_dir = output_dir / "numpy_data"
    numpy_data_dir.mkdir(parents=True, exist_ok=True)
    label_output_dirs = _ensure_label_dirs(output_dir)

    if clean_output:
        _clear_npy_files([numpy_data_dir, *label_output_dirs])

    for idx, record in enumerate(records, start=1):
        image_path = Path(record["image_path"])
        label_path = Path(record["label_path"])
        _save_npy(image_path, numpy_data_dir, use_minmax=True)
        _save_label(image_path.stem, _load_illuma_label(label_path), label_output_dirs)
        if idx % 50 == 0 or idx == len(records):
            print(f"exported {idx}/{len(records)}")


def _write_manifest(
    output_dir: Path,
    predict_output_dir: Path,
    predicted_csv: Path,
    records: Sequence[Dict[str, str]],
) -> None:
    manifest = {
        "count": int(len(records)),
        "prediction_output_dir": str(predict_output_dir),
        "predicted_pure_csv": str(predicted_csv),
        "numpy_data_dir": str(output_dir / "numpy_data"),
        "numpy_label_dir": str(output_dir / "numpy_label"),
    }
    (output_dir / "rgb_predpure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = ["image_name", "image_path", "label_path"]
    with (output_dir / "rgb_predpure_files.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def main() -> None:
    args = _parse_args()

    if not args.skip_predict:
        _run_rgb_predictor(args)

    predicted_csv = args.predict_output_dir / "predictions" / "rgb_coord" / "pure.csv"
    image_paths = _load_predicted_pure_images(predicted_csv, args.input_dir)
    records = _collect_export_records(image_paths, args.gt_label_dir)
    _export_predicted_pure_dataset(records, args.output_dir, clean_output=args.clean_output)
    _write_manifest(args.output_dir, args.predict_output_dir, predicted_csv, records)

    print(
        json.dumps(
            {
                "predicted_pure_count": len(records),
                "output_dir": str(args.output_dir),
                "predicted_pure_csv": str(predicted_csv),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
