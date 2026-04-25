#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EPS = 1e-7


def _collect_images(input_path: Path, recursive: bool = True) -> List[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMG_SUFFIXES else []
    if not input_path.is_dir():
        return []

    iterator: Iterable[Path]
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    return sorted([p for p in iterator if p.is_file() and p.suffix.lower() in IMG_SUFFIXES])


def _read_image(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _normalize_image(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32, copy=False)

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        if info.max > 0:
            arr = arr / float(info.max)

    # Follow the repository's expected preprocessing style:
    # normalize each image by its own maximum value.
    max_value = float(arr.max()) if arr.size else 0.0
    arr = arr / (max_value + EPS)

    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _minmax_normalize_image(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32, copy=False)
    valid_min = float(arr.min())
    valid_max = float(arr.max())
    denom = valid_max - valid_min
    if denom <= EPS:
        return np.zeros_like(arr, dtype=np.float32)
    arr = (arr - valid_min) / denom
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _save_npy(
    image_path: Path,
    output_dir: Path,
    use_minmax: bool = False,
) -> Path:
    img = _read_image(image_path)
    if use_minmax:
        img = _minmax_normalize_image(img)
    else:
        img = _normalize_image(img)
    out_path = output_dir / f"{image_path.stem}.npy"
    np.save(out_path, img.astype(np.float32, copy=False))
    return out_path


def _load_illuma_label(label_path: Path) -> np.ndarray:
    with label_path.open("r", encoding="utf-8") as f:
        label_data = json.load(f)

    illuma = label_data.get("illuma")
    if illuma is None:
        raise KeyError(f"Missing 'illuma' field in label file: {label_path}")

    label = np.asarray(illuma, dtype=np.float32)
    if label.shape != (3,):
        raise ValueError(f"Expected 3-channel illuma label in {label_path}, got shape {label.shape}")
    return label


def _copy_image(image_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / image_path.name
    shutil.copy2(image_path, out_path)
    return out_path


def _ensure_label_dirs(base_dir: Path) -> List[Path]:
    primary = base_dir / "numpy_label"
    compatibility = base_dir / "numpy_labels"
    primary.mkdir(parents=True, exist_ok=True)
    compatibility.mkdir(parents=True, exist_ok=True)
    return [primary, compatibility]


def _save_label(stem: str, label: np.ndarray, output_dirs: Sequence[Path]) -> None:
    for output_dir in output_dirs:
        np.save(output_dir / f"{stem}.npy", label.astype(np.float32, copy=False))


def _run_paired_label_export(
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    recursive: bool,
) -> None:
    image_paths = _collect_images(image_dir, recursive=recursive)
    if not image_paths:
        raise RuntimeError(f"No supported images found under: {image_dir}")

    missing_labels = []
    matched_pairs = []
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.json"
        if not label_path.is_file():
            missing_labels.append(label_path.name)
            continue
        matched_pairs.append((image_path, label_path))

    if missing_labels:
        preview = ", ".join(missing_labels[:10])
        raise RuntimeError(
            f"Missing {len(missing_labels)} label files under {label_dir}. "
            f"Examples: {preview}"
        )

    numpy_data_dir = output_dir / "numpy_data"
    numpy_data_dir.mkdir(parents=True, exist_ok=True)
    label_output_dirs = _ensure_label_dirs(output_dir)

    for idx, (image_path, label_path) in enumerate(matched_pairs, start=1):
        _save_npy(image_path, numpy_data_dir, use_minmax=True)
        _save_label(image_path.stem, _load_illuma_label(label_path), label_output_dirs)
        if idx % 50 == 0 or idx == len(matched_pairs):
            print(f"exported {idx}/{len(matched_pairs)}")

    print(f"minmax numpy data saved to: {numpy_data_dir}")
    print(f"numpy labels saved to: {label_output_dirs[0]}")


def _run_purecolor_split(
    image_dir: Path,
    label_dir: Path,
    train_count: int,
    purev3_dir: Path,
    puretest_dir: Path,
    seed: int,
) -> None:
    image_paths = _collect_images(image_dir, recursive=False)
    if not image_paths:
        raise RuntimeError(f"No supported images found under: {image_dir}")

    missing_labels = []
    valid_pairs = []
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.json"
        if not label_path.is_file():
            missing_labels.append(label_path.name)
            continue
        valid_pairs.append((image_path, label_path))

    if missing_labels:
        preview = ", ".join(missing_labels[:10])
        raise RuntimeError(
            f"Missing {len(missing_labels)} label files under {label_dir}. "
            f"Examples: {preview}"
        )

    if train_count <= 0:
        raise ValueError("--train-count must be positive.")
    if train_count > len(valid_pairs):
        raise ValueError(
            f"--train-count={train_count} exceeds the number of matched image/label pairs ({len(valid_pairs)})."
        )

    rng = random.Random(seed)
    selected_indices = set(rng.sample(range(len(valid_pairs)), train_count))
    selected_pairs = [pair for idx, pair in enumerate(valid_pairs) if idx in selected_indices]
    remaining_pairs = [pair for idx, pair in enumerate(valid_pairs) if idx not in selected_indices]

    numpy_data_dir = purev3_dir / "numpy_data"
    numpy_data_dir.mkdir(parents=True, exist_ok=True)
    label_output_dirs = _ensure_label_dirs(purev3_dir)
    puretest_dir.mkdir(parents=True, exist_ok=True)

    for idx, (image_path, label_path) in enumerate(selected_pairs, start=1):
        _save_npy(image_path, numpy_data_dir)
        _save_label(image_path.stem, _load_illuma_label(label_path), label_output_dirs)
        if idx % 50 == 0 or idx == len(selected_pairs):
            print(f"train converted {idx}/{len(selected_pairs)}")

    for idx, (image_path, _) in enumerate(remaining_pairs, start=1):
        _copy_image(image_path, puretest_dir)
        if idx % 200 == 0 or idx == len(remaining_pairs):
            print(f"test copied {idx}/{len(remaining_pairs)}")

    manifest = purev3_dir / "split_manifest.npz"
    np.savez(
        manifest,
        seed=np.int64(seed),
        train=np.array([image_path.name for image_path, _ in selected_pairs], dtype=object),
        test=np.array([image_path.name for image_path, _ in remaining_pairs], dtype=object),
    )

    print(f"purev3 numpy data saved to: {numpy_data_dir}")
    print(f"purev3 numpy labels saved to: {label_output_dirs[0]}")
    print(f"pure-test images copied to: {puretest_dir}")
    print(f"split manifest saved to: {manifest}")


def _regenerate_numpy_data_from_manifest(
    image_dir: Path,
    manifest_path: Path,
    output_dir: Path,
) -> None:
    manifest = np.load(manifest_path, allow_pickle=True)
    if "train" not in manifest.files:
        raise ValueError(f"Manifest does not contain 'train': {manifest_path}")

    train_files = [str(name) for name in manifest["train"]]
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, file_name in enumerate(train_files, start=1):
        image_path = image_dir / file_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing training image from manifest: {image_path}")
        _save_npy(
            image_path,
            output_dir,
            use_minmax=True,
        )
        if idx % 50 == 0 or idx == len(train_files):
            print(f"regenerated {idx}/{len(train_files)}")

    print(f"regenerated minmax numpy data to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PNG/JPG images into normalized float32 .npy files for Color-Constancy-PCC."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input image file or directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for .npy files. If omitted, no default is enforced.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories under --input.",
    )
    parser.add_argument(
        "--purecolor-split",
        action="store_true",
        help="Split a purecolor image set into a training npy set and a copied image test set.",
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=None,
        help="Directory containing JSON label files matched by image stem. Required for --purecolor-split and --paired-label-export.",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=2500,
        help="Number of images to sample into the training set when using --purecolor-split.",
    )
    parser.add_argument(
        "--puretest-dir",
        type=Path,
        default=None,
        help="Output directory for copied test images when using --purecolor-split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic train/test splitting in --purecolor-split mode.",
    )
    parser.add_argument(
        "--regenerate-from-manifest",
        type=Path,
        default=None,
        help="Regenerate training numpy_data from an existing split manifest using the listed train files.",
    )
    parser.add_argument(
        "--paired-label-export",
        action="store_true",
        help="Export matched image/JSON-label pairs into numpy_data/numpy_labels using min-max normalization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.purecolor_split:
        if args.output_dir is None:
            raise ValueError("Please provide --output-dir explicitly for --purecolor-split.")
        if args.label_dir is None:
            raise ValueError("Please provide --label-dir for --purecolor-split.")
        if args.puretest_dir is None:
            raise ValueError("Please provide --puretest-dir for --purecolor-split.")

        _run_purecolor_split(
            image_dir=args.input,
            label_dir=args.label_dir,
            train_count=args.train_count,
            purev3_dir=args.output_dir,
            puretest_dir=args.puretest_dir,
            seed=args.seed,
        )
        return

    if args.regenerate_from_manifest is not None:
        if args.output_dir is None:
            raise ValueError("Please provide --output-dir explicitly for --regenerate-from-manifest.")
        _regenerate_numpy_data_from_manifest(
            image_dir=args.input,
            manifest_path=args.regenerate_from_manifest,
            output_dir=args.output_dir,
        )
        return

    if args.paired_label_export:
        if args.output_dir is None:
            raise ValueError("Please provide --output-dir explicitly for --paired-label-export.")
        if args.label_dir is None:
            raise ValueError("Please provide --label-dir for --paired-label-export.")
        _run_paired_label_export(
            image_dir=args.input,
            label_dir=args.label_dir,
            output_dir=args.output_dir,
            recursive=args.recursive,
        )
        return

    if args.output_dir is None:
        raise ValueError("Please provide --output-dir explicitly.")

    image_paths = _collect_images(args.input, recursive=args.recursive)
    if not image_paths:
        raise RuntimeError(f"No supported images found under: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for idx, image_path in enumerate(image_paths, start=1):
        _save_npy(image_path, args.output_dir)
        if idx % 50 == 0 or idx == len(image_paths):
            print(f"converted {idx}/{len(image_paths)}")

    print(f"saved npy files to: {args.output_dir}")


if __name__ == "__main__":
    main()
