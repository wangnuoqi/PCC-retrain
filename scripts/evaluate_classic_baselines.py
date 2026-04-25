#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.Evaluator import Evaluator  # noqa: E402


EPS = 1e-12
FEATURE_EPS = 1e-7
SUPPORTED_METHODS = ("grayworld", "grayedge", "pcc")
METRIC_KEYS = ("mean", "median", "trimean", "bst25", "wst25", "wst95", "bst")
DISPLAY_NAMES = {
    "grayworld": "Gray World",
    "grayedge": "Gray Edge",
    "pcc": "PCC",
}
DEFAULT_PCC_CHECKPOINT = Path("/mnt/d/nuoqi/log/purev3/fold_0_-23-2-45/model_cc_b1.pth")


def _print_metrics(current_metrics: Dict[str, float], best_metrics: Dict[str, float]) -> None:
    print(" Mean ......... : {:.4f} (Best: {:.4f})".format(current_metrics["mean"], best_metrics["mean"]))
    print(" Median ....... : {:.4f} (Best: {:.4f})".format(current_metrics["median"], best_metrics["median"]))
    print(" Trimean ...... : {:.4f} (Best: {:.4f})".format(current_metrics["trimean"], best_metrics["trimean"]))
    print(" Best 25% ..... : {:.4f} (Best: {:.4f})".format(current_metrics["bst25"], best_metrics["bst25"]))
    print(" Worst 25% .... : {:.4f} (Best: {:.4f})".format(current_metrics["wst25"], best_metrics["wst25"]))
    print(" Worst 5% ..... : {:.4f} (Best: {:.4f})".format(current_metrics["wst95"], best_metrics["wst95"]))
    print(" Best ......... : {:.4f} (Best: {:.4f})".format(current_metrics["bst"], best_metrics["bst"]))


def _safe_unit_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    if vector.ndim != 1 or vector.shape[0] != 3:
        raise ValueError(f"Expected a 3-channel illuminant, got shape {vector.shape}")

    norm = float(np.linalg.norm(vector))
    if norm <= EPS:
        return np.full(3, 1.0 / np.sqrt(3.0), dtype=np.float64)
    return vector / norm


def _angular_error_deg_rgb(pred_rgb: np.ndarray, label_rgb: np.ndarray) -> float:
    pred = _safe_unit_vector(pred_rgb)
    label = _safe_unit_vector(label_rgb)
    dot = float(np.clip(np.dot(pred, label), -0.999999, 0.999999))
    return float(np.degrees(np.arccos(dot)))


def _angular_error_deg_rg(pred_rg: np.ndarray, label_rgb: np.ndarray) -> float:
    pred_rg = np.asarray(pred_rg, dtype=np.float64)
    if pred_rg.ndim != 1 or pred_rg.shape[0] != 2:
        raise ValueError(f"Expected a 2-channel PCC prediction, got shape {pred_rg.shape}")
    pred_rgb = np.array([pred_rg[0], pred_rg[1], 1.0 - pred_rg.sum()], dtype=np.float64)
    return _angular_error_deg_rgb(pred_rgb, label_rgb)


def _load_pairs(dataset_dir: Path) -> List[Tuple[Path, Path]]:
    data_dir = dataset_dir / "numpy_data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing numpy_data directory: {data_dir}")

    label_dir = dataset_dir / "numpy_labels"
    if not label_dir.is_dir():
        compatibility_dir = dataset_dir / "numpy_label"
        if compatibility_dir.is_dir():
            label_dir = compatibility_dir
        else:
            raise FileNotFoundError(
                f"Missing numpy_labels directory under {dataset_dir}. "
                "Expected numpy_labels/ or numpy_label/."
            )

    image_paths = sorted(data_dir.glob("*.npy"))
    if not image_paths:
        raise RuntimeError(f"No .npy image files found under: {data_dir}")

    pairs: List[Tuple[Path, Path]] = []
    missing_labels: List[str] = []
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.npy"
        if not label_path.is_file():
            missing_labels.append(label_path.name)
            continue
        pairs.append((image_path, label_path))

    if missing_labels:
        preview = ", ".join(missing_labels[:10])
        raise RuntimeError(
            f"Missing {len(missing_labels)} label files under {label_dir}. Examples: {preview}"
        )

    return pairs


def _gray_world(image: np.ndarray) -> np.ndarray:
    pixels = image.reshape(-1, image.shape[-1]).astype(np.float64, copy=False)
    return pixels.mean(axis=0)


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)

    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    if kernel.size == 1:
        return image.astype(np.float64, copy=False)

    pad = kernel.size // 2
    pad_width = [(0, 0)] * image.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(image, pad_width, mode="reflect")
    padded = np.moveaxis(padded, axis, 0)

    output_slices = []
    output_length = image.shape[axis]
    for idx in range(output_length):
        window = padded[idx: idx + kernel.size]
        output_slices.append(np.tensordot(kernel, window, axes=(0, 0)))

    output = np.stack(output_slices, axis=0)
    return np.moveaxis(output, 0, axis)


def _gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    kernel = _gaussian_kernel1d(sigma)
    blurred = _convolve_axis(image, kernel, axis=0)
    blurred = _convolve_axis(blurred, kernel, axis=1)
    return blurred


def _gray_edge(image: np.ndarray, derivative_order: int, minkowski_p: float, sigma: float) -> np.ndarray:
    if derivative_order not in (1, 2):
        raise ValueError(f"Unsupported gray-edge derivative order: {derivative_order}")

    smoothed = _gaussian_blur(image.astype(np.float64, copy=False), sigma=sigma)
    grad_y, grad_x = np.gradient(smoothed, axis=(0, 1))

    if derivative_order == 1:
        magnitude = np.sqrt(np.square(grad_x) + np.square(grad_y))
    else:
        grad_yy = np.gradient(grad_y, axis=0)
        grad_xx = np.gradient(grad_x, axis=1)
        magnitude = np.sqrt(np.square(grad_xx) + np.square(grad_yy))

    if np.isinf(minkowski_p):
        return magnitude.reshape(-1, magnitude.shape[-1]).max(axis=0)

    if minkowski_p <= 0:
        raise ValueError("--gray-edge-p must be positive or 'inf'.")

    channel_response = np.mean(np.power(np.maximum(magnitude, 0.0), minkowski_p), axis=(0, 1))
    return np.power(channel_response, 1.0 / minkowski_p)


def _feature_select(
    image: np.ndarray,
    thresh_dark: float = 0.02,
    thresh_saturation: float = 0.98,
) -> np.ndarray:
    pixels = image.reshape(-1, 3).astype(np.float32, copy=False)
    mask = np.all((pixels > thresh_dark) & (pixels < thresh_saturation), axis=1)

    if not np.any(mask):
        feature_data = np.tile(pixels.mean(axis=0), (4, 1))
    else:
        filtered = pixels[mask]
        bright_v = filtered[np.argmax(filtered.sum(axis=1))]
        max_wp = filtered.max(axis=0)
        mean_v = filtered.mean(axis=0)
        dark_v = filtered[np.argmin(filtered.sum(axis=1))]
        feature_data = np.vstack([bright_v, max_wp, mean_v, dark_v])

    feature_data /= (feature_data.sum(axis=1, keepdims=True) + FEATURE_EPS)
    return feature_data[:, :2].astype(np.float32, copy=False)


def _run_classic_method(
    method_name: str,
    pairs: Sequence[Tuple[Path, Path]],
    gray_edge_order: int,
    gray_edge_p: float,
    gray_edge_sigma: float,
) -> Dict[str, float]:
    evaluator = Evaluator()

    for idx, (image_path, label_path) in enumerate(pairs, start=1):
        image = np.load(image_path).astype(np.float64, copy=False)
        label = np.load(label_path).astype(np.float64, copy=False)

        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image in {image_path}, got shape {image.shape}")

        if method_name == "grayworld":
            pred = _gray_world(image)
        elif method_name == "grayedge":
            pred = _gray_edge(
                image=image,
                derivative_order=gray_edge_order,
                minkowski_p=gray_edge_p,
                sigma=gray_edge_sigma,
            )
        else:
            raise ValueError(f"Unsupported classic method: {method_name}")

        evaluator.add_error(_angular_error_deg_rgb(pred, label))

        if idx % 500 == 0 or idx == len(pairs):
            print(f"{DISPLAY_NAMES[method_name]}: processed {idx}/{len(pairs)}")

    return evaluator.compute_metrics()


def _load_pcc_model(checkpoint_path: Path, device_name: str):
    try:
        import torch
        from src.PCC import JosaPcc
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PCC evaluation requires torch. Run this script with the project's conda environment."
        ) from exc

    device = torch.device(device_name)
    model = JosaPcc().to(device)
    raw_state = torch.load(checkpoint_path, map_location=device)

    if not isinstance(raw_state, dict):
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")

    model_state = model.state_dict()
    cleaned_state = {}
    for key, value in raw_state.items():
        if key in model_state:
            cleaned_state[key] = value
        elif key.startswith("module.") and key[7:] in model_state:
            cleaned_state[key[7:]] = value

    if not cleaned_state:
        raise RuntimeError(f"No compatible weights found in checkpoint: {checkpoint_path}")

    missing_keys, unexpected_keys = model.load_state_dict(cleaned_state, strict=False)
    if missing_keys:
        raise RuntimeError(f"Missing keys when loading PCC checkpoint: {missing_keys}")
    if unexpected_keys:
        print(f"Ignoring unexpected checkpoint keys: {unexpected_keys}")

    model.eval()
    return torch, model, device


def _run_pcc(
    pairs: Sequence[Tuple[Path, Path]],
    checkpoint_path: Path,
    device_name: str,
    batch_size: int,
) -> Dict[str, float]:
    if batch_size <= 0:
        raise ValueError("--pcc-batch-size must be positive.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"PCC checkpoint not found: {checkpoint_path}")

    torch, model, device = _load_pcc_model(checkpoint_path, device_name)
    evaluator = Evaluator()

    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            features = []
            labels = []
            for image_path, label_path in chunk:
                image = np.load(image_path).astype(np.float32, copy=False)
                label = np.load(label_path).astype(np.float64, copy=False)
                if image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(f"Expected HWC RGB image in {image_path}, got shape {image.shape}")
                features.append(_feature_select(image))
                labels.append(label)

            feature_tensor = torch.from_numpy(np.stack(features, axis=0)).to(device=device, dtype=torch.float32)
            pred_rg = model(feature_tensor).detach().cpu().numpy()

            for pred, label in zip(pred_rg, labels):
                evaluator.add_error(_angular_error_deg_rg(pred, label))

            processed = min(start + batch_size, len(pairs))
            if processed % 500 == 0 or processed == len(pairs):
                print(f"{DISPLAY_NAMES['pcc']}: processed {processed}/{len(pairs)}")

    return evaluator.compute_metrics()


def _best_metrics(all_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    return {
        metric_key: min(metrics[metric_key] for metrics in all_metrics.values())
        for metric_key in METRIC_KEYS
    }


def _to_serializable(value: float) -> float | None:
    if np.isnan(value):
        return None
    return float(value)


def _from_serializable(value: float | None) -> float:
    if value is None:
        return float("nan")
    return float(value)


def _load_existing_results(json_path: Path) -> Dict[str, Dict[str, float]]:
    if not json_path.is_file():
        return {}

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    results = payload.get("results", {})
    return {
        method_name: {
            metric_key: _from_serializable(metrics.get(metric_key))
            for metric_key in METRIC_KEYS
        }
        for method_name, metrics in results.items()
        if method_name in SUPPORTED_METHODS
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Gray World, Gray Edge, and PCC on a dataset with numpy_data/numpy_labels."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/pure-test"),
        help="Dataset directory containing numpy_data/ and numpy_labels/.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(SUPPORTED_METHODS),
        choices=SUPPORTED_METHODS,
        help="Methods to include in the comparison.",
    )
    parser.add_argument(
        "--gray-edge-order",
        type=int,
        default=1,
        help="Derivative order for Gray Edge. Supported values: 1, 2.",
    )
    parser.add_argument(
        "--gray-edge-p",
        type=str,
        default="6",
        help="Minkowski norm p for Gray Edge. Use a positive number or 'inf'.",
    )
    parser.add_argument(
        "--gray-edge-sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma for Gray Edge.",
    )
    parser.add_argument(
        "--reuse-json",
        type=Path,
        default=None,
        help="Optional JSON file to reuse existing metrics instead of recomputing them.",
    )
    parser.add_argument(
        "--ignore-existing-json",
        action="store_true",
        help="Ignore any existing JSON metrics file and recompute requested methods.",
    )
    parser.add_argument(
        "--pcc-checkpoint",
        type=Path,
        default=DEFAULT_PCC_CHECKPOINT,
        help="Checkpoint used for PCC inference.",
    )
    parser.add_argument(
        "--pcc-device",
        type=str,
        default="cpu",
        help="Torch device for PCC inference, for example 'cpu' or 'cuda:0'.",
    )
    parser.add_argument(
        "--pcc-batch-size",
        type=int,
        default=512,
        help="Batch size used for PCC inference.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the comparison metrics as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray_edge_p = math.inf if args.gray_edge_p.lower() == "inf" else float(args.gray_edge_p)

    pairs = _load_pairs(args.dataset_dir)
    default_json_path = args.dataset_dir / "classic_baselines_metrics.json"
    reuse_json_path = None
    if not args.ignore_existing_json:
        if args.reuse_json is not None:
            reuse_json_path = args.reuse_json
        elif default_json_path.is_file():
            reuse_json_path = default_json_path

    cached_metrics = _load_existing_results(reuse_json_path) if reuse_json_path is not None else {}
    all_metrics: Dict[str, Dict[str, float]] = {}

    print(f"Dataset: {args.dataset_dir}")
    print(f"Samples: {len(pairs)}")
    print(f"Methods: {', '.join(DISPLAY_NAMES[name] for name in args.methods)}")
    if "grayedge" in args.methods:
        print(
            "Gray Edge params: "
            f"order={args.gray_edge_order}, p={args.gray_edge_p}, sigma={args.gray_edge_sigma}"
        )
    if "pcc" in args.methods:
        print(f"PCC checkpoint: {args.pcc_checkpoint}")
        print(f"PCC device: {args.pcc_device}")
        print(f"PCC batch size: {args.pcc_batch_size}")
    if reuse_json_path is not None and cached_metrics:
        print(f"Reusing cached metrics from: {reuse_json_path}")

    for method_name in args.methods:
        if method_name in cached_metrics:
            all_metrics[method_name] = cached_metrics[method_name]
            print("*************************************")
            print(f"{DISPLAY_NAMES[method_name]}")
            print("Loaded cached metrics.")
            continue

        print("*************************************")
        print(f"{DISPLAY_NAMES[method_name]}")

        if method_name in ("grayworld", "grayedge"):
            metrics = _run_classic_method(
                method_name=method_name,
                pairs=pairs,
                gray_edge_order=args.gray_edge_order,
                gray_edge_p=gray_edge_p,
                gray_edge_sigma=args.gray_edge_sigma,
            )
        elif method_name == "pcc":
            metrics = _run_pcc(
                pairs=pairs,
                checkpoint_path=args.pcc_checkpoint,
                device_name=args.pcc_device,
                batch_size=args.pcc_batch_size,
            )
        else:
            raise ValueError(f"Unsupported method: {method_name}")

        all_metrics[method_name] = metrics

    best_metrics = _best_metrics(all_metrics)

    print("=====================================")
    print("Comparison Summary")
    for method_name in args.methods:
        print("*************************************")
        print(f"{DISPLAY_NAMES[method_name]}")
        _print_metrics(all_metrics[method_name], best_metrics)

    output_path = args.json_out
    if output_path is None:
        output_path = reuse_json_path or default_json_path

    payload = {
        "dataset_dir": str(args.dataset_dir),
        "num_samples": len(pairs),
        "methods": [method_name for method_name in SUPPORTED_METHODS if method_name in all_metrics],
        "gray_edge": {
            "order": args.gray_edge_order,
            "p": args.gray_edge_p,
            "sigma": args.gray_edge_sigma,
        },
        "pcc": {
            "checkpoint": str(args.pcc_checkpoint),
            "device": args.pcc_device,
            "batch_size": args.pcc_batch_size,
        },
        "best_metrics": {
            key: _to_serializable(value) for key, value in best_metrics.items()
        },
        "results": {
            method_name: {
                key: _to_serializable(value) for key, value in metrics.items()
            }
            for method_name, metrics in all_metrics.items()
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON metrics to: {output_path}")


if __name__ == "__main__":
    main()
