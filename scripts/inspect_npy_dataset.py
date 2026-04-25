#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect .npy samples in a dataset directory.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing .npy files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of samples to print.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(args.input_dir.glob("*.npy"))
    if not files:
        raise RuntimeError(f"No .npy files found under: {args.input_dir}")

    print(f"input_dir: {args.input_dir}")
    print(f"file_count: {len(files)}")

    for path in files[: args.limit]:
        arr = np.load(path)
        print(f"\nfile: {path.name}")
        print(f" shape: {arr.shape}")
        print(f" dtype: {arr.dtype}")
        print(f" min: {float(arr.min())}")
        print(f" max: {float(arr.max())}")
        print(f" mean: {float(arr.mean())}")

        if arr.ndim == 3:
            print(f" first_pixel: {arr[0, 0].tolist()}")
            print(f" center_pixel: {arr[arr.shape[0] // 2, arr.shape[1] // 2].tolist()}")
        else:
            print(f" values_preview: {arr.reshape(-1)[:10].tolist()}")


if __name__ == "__main__":
    main()
