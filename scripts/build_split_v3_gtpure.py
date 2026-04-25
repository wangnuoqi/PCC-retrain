#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from convert_images_to_npy import _ensure_label_dirs, _load_illuma_label, _save_label, _save_npy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export GT pure samples from label.csv into min-max normalized image/label npy files."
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
        "--output-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/split_v3_gtpure"),
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing .npy files under the target output directories before exporting.",
    )
    return parser.parse_args()


def _normalize_label(raw: str) -> Optional[str]:
    txt = str(raw).strip().lower()
    if txt.startswith("pure"):
        return "pure"
    if txt.startswith("mix"):
        return "mix"
    if txt == "0":
        return "pure"
    if txt == "1":
        return "mix"
    return None


def _clear_npy_files(output_dirs: Sequence[Path]) -> None:
    for output_dir in output_dirs:
        if not output_dir.exists():
            continue
        for npy_path in output_dir.glob("*.npy"):
            npy_path.unlink()


def _collect_gt_pure_records(input_dir: Path, labels_csv: Path, gt_label_dir: Path) -> List[Dict[str, str]]:
    if not labels_csv.is_file():
        raise FileNotFoundError(f"labels csv not found: {labels_csv}")

    records: List[Dict[str, str]] = []
    missing_images: List[str] = []
    missing_labels: List[str] = []
    seen = set()

    with labels_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = str(row.get("filename", "")).strip()
            label = _normalize_label(row.get("class_name", "")) or _normalize_label(row.get("label", ""))
            if label != "pure" or not image_name or image_name in seen:
                continue

            image_path = input_dir / image_name
            label_path = gt_label_dir / f"{Path(image_name).stem}.json"

            if not image_path.is_file():
                missing_images.append(image_name)
                continue
            if not label_path.is_file():
                missing_labels.append(label_path.name)
                continue

            seen.add(image_name)
            records.append(
                {
                    "image_name": image_name,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                }
            )

    if missing_images:
        preview = ", ".join(missing_images[:10])
        raise RuntimeError(f"Missing {len(missing_images)} GT pure images under {input_dir}. Examples: {preview}")
    if missing_labels:
        preview = ", ".join(missing_labels[:10])
        raise RuntimeError(f"Missing {len(missing_labels)} GT label files under {gt_label_dir}. Examples: {preview}")
    if not records:
        raise RuntimeError(f"No GT pure samples found in {labels_csv}")

    return records


def _export_dataset(records: Sequence[Dict[str, str]], output_dir: Path, clean_output: bool) -> None:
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


def _write_manifest(output_dir: Path, labels_csv: Path, records: Sequence[Dict[str, str]]) -> None:
    manifest = {
        "count": int(len(records)),
        "labels_csv": str(labels_csv),
        "numpy_data_dir": str(output_dir / "numpy_data"),
        "numpy_label_dir": str(output_dir / "numpy_label"),
    }
    (output_dir / "gtpure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = ["image_name", "image_path", "label_path"]
    with (output_dir / "gtpure_files.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def main() -> None:
    args = _parse_args()
    records = _collect_gt_pure_records(args.input_dir, args.labels_csv, args.gt_label_dir)
    _export_dataset(records, args.output_dir, clean_output=args.clean_output)
    _write_manifest(args.output_dir, args.labels_csv, records)

    print(
        json.dumps(
            {
                "gt_pure_count": len(records),
                "output_dir": str(args.output_dir),
                "labels_csv": str(args.labels_csv),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
