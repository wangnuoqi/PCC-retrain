#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

from convert_images_to_npy import (
    _collect_images,
    _load_illuma_label,
    _save_npy,
)

import numpy as np


Sample = Tuple[Path, str]


def _sample_images(image_dir: Path, sample_count: int, seed: int) -> List[Path]:
    image_paths = _collect_images(image_dir, recursive=False)
    if len(image_paths) < sample_count:
        raise ValueError(
            f"Requested {sample_count} images from {image_dir}, but only found {len(image_paths)}."
        )

    rng = random.Random(seed)
    sampled = rng.sample(image_paths, sample_count)
    return sorted(sampled, key=lambda path: path.name)


def _validate_labels(samples: Sequence[Sample], label_dir: Path) -> None:
    missing = []
    for image_path, _ in samples:
        label_path = label_dir / f"{image_path.stem}.json"
        if not label_path.is_file():
            missing.append(label_path.name)

    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(
            f"Missing {len(missing)} label files under {label_dir}. Examples: {preview}"
        )


def _ensure_unique_names(samples: Sequence[Sample]) -> None:
    names = [image_path.name for image_path, _ in samples]
    unique_names = set(names)
    if len(unique_names) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        preview = ", ".join(duplicates[:10])
        raise RuntimeError(f"Duplicate sampled file names detected: {preview}")


def _copy_images_and_write_csv(samples: Sequence[Sample], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "label.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])

        for idx, (image_path, class_label) in enumerate(samples, start=1):
            shutil.copy2(image_path, output_dir / image_path.name)
            writer.writerow([image_path.name, class_label])

            if idx % 200 == 0 or idx == len(samples):
                print(f"copied {idx}/{len(samples)} images to {output_dir}")

    return csv_path


def _export_numpy_dataset(
    samples: Sequence[Sample],
    dataset_dir: Path,
    label_dir: Path,
) -> Tuple[Path, Path]:
    numpy_data_dir = dataset_dir / "numpy_data"
    numpy_labels_dir = dataset_dir / "numpy_labels"
    numpy_data_dir.mkdir(parents=True, exist_ok=True)
    numpy_labels_dir.mkdir(parents=True, exist_ok=True)

    for idx, (image_path, _) in enumerate(samples, start=1):
        _save_npy(image_path, numpy_data_dir)
        label = _load_illuma_label(label_dir / f"{image_path.stem}.json")
        np.save(numpy_labels_dir / f"{image_path.stem}.npy", label.astype(np.float32, copy=False))

        if idx % 200 == 0 or idx == len(samples):
            print(f"exported {idx}/{len(samples)} numpy pairs to {dataset_dir}")

    return numpy_data_dir, numpy_labels_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample 2000 mixcolor and 2000 pure-test images, then export PCC npy data."
    )
    parser.add_argument(
        "--mix-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/mixcolor"),
        help="Directory containing mixcolor images.",
    )
    parser.add_argument(
        "--pure-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/pure-test"),
        help="Directory containing pure-test images.",
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/gt(1)/gt"),
        help="Directory containing JSON labels.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=2000,
        help="Number of images to sample from each source directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed used for deterministic sampling.",
    )
    parser.add_argument(
        "--image-output-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v3_pcc"),
        help="Output directory for copied PNG images and label.csv.",
    )
    parser.add_argument(
        "--dataset-output-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/split_v3_pcc"),
        help="Output directory for numpy_data and numpy_labels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    mix_samples = [(path, "mix") for path in _sample_images(args.mix_dir, args.sample_count, args.seed)]
    pure_samples = [(path, "pure") for path in _sample_images(args.pure_dir, args.sample_count, args.seed + 1)]
    all_samples = mix_samples + pure_samples

    _ensure_unique_names(all_samples)
    _validate_labels(all_samples, args.label_dir)

    print(f"mix samples: {len(mix_samples)} from {args.mix_dir}")
    print(f"pure samples: {len(pure_samples)} from {args.pure_dir}")
    print(f"total samples: {len(all_samples)}")

    csv_path = _copy_images_and_write_csv(all_samples, args.image_output_dir)
    numpy_data_dir, numpy_labels_dir = _export_numpy_dataset(
        samples=all_samples,
        dataset_dir=args.dataset_output_dir,
        label_dir=args.label_dir,
    )

    print(f"copied images saved to: {args.image_output_dir}")
    print(f"sample labels saved to: {csv_path}")
    print(f"numpy data saved to: {numpy_data_dir}")
    print(f"numpy labels saved to: {numpy_labels_dir}")


if __name__ == "__main__":
    main()
