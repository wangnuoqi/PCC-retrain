#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List


SOURCE_SCRIPT_DEFAULT = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/feat-vis-mean-median-q-hist-sw-eval-all.py")
INPUT_DIR_DEFAULT = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf")
OUTPUT_DIR_DEFAULT = Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/pure_filter_testinput_blf")


def _load_module(module_path: Path):
    if not module_path.is_file():
        raise FileNotFoundError(f"Source logic script not found: {module_path}")

    module_dir = str(module_path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    spec = importlib.util.spec_from_file_location("pure_color_eval_logic", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _final_pred(stage1_pred: str, bd_mean: float, hist_bd_threshold: float) -> str:
    hist_applied = stage1_pred == "mix"
    hist_flipped = hist_applied and bd_mean < hist_bd_threshold
    return "pure" if hist_flipped else stage1_pred


def _classify_single_image(source_mod, image_path: Path, args) -> Dict[str, Any]:
    img = source_mod._read_image_lossless(image_path)
    q_ratios, rgb_ratio_points, rg_bg_points, patch_bboxes = source_mod._extract_patch_metrics(
        img=img,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )

    rg_result = source_mod._evaluate_feature(
        points=rg_bg_points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=img.shape[:2],
        metric_threshold=args.metric_threshold,
        dbscan_eps=args.rg_dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        image_pure_area_threshold=args.image_pure_area_threshold,
    )
    rgb_result = source_mod._evaluate_feature(
        points=rgb_ratio_points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=img.shape[:2],
        metric_threshold=args.metric_threshold,
        dbscan_eps=args.rgb_dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        image_pure_area_threshold=args.image_pure_area_threshold,
    )

    bd_mean = float(
        source_mod._compute_bd_mean(
            img=img,
            image_name=image_path.name,
            shuffle_patch_size=args.hist_shuffle_patch_size,
            analysis_patch_size=args.hist_analysis_patch_size,
            bins=args.hist_bins,
            base_seed=args.hist_seed,
        )
    )

    rg_stage1 = str(rg_result["pred_label"])
    rgb_stage1 = str(rgb_result["pred_label"])
    rg_final = _final_pred(rg_stage1, bd_mean, args.hist_bd_threshold)
    rgb_final = _final_pred(rgb_stage1, bd_mean, args.hist_bd_threshold)

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "bd_mean": bd_mean,
        "q_ratio_mean": float(q_ratios.mean()) if q_ratios.size else 0.0,
        "q_ratio_median": float(source_mod.np.median(q_ratios)) if q_ratios.size else 0.0,
        "q_ratio_min": float(q_ratios.min()) if q_ratios.size else 0.0,
        "q_ratio_max": float(q_ratios.max()) if q_ratios.size else 0.0,
        "rg_coord_pred_label_stage1": rg_stage1,
        "rg_coord_pred_label_final": rg_final,
        "rg_coord_pure_area_ratio": float(rg_result["pure_area_ratio"]),
        "rgb_coord_pred_label_stage1": rgb_stage1,
        "rgb_coord_pred_label_final": rgb_final,
        "rgb_coord_pure_area_ratio": float(rgb_result["pure_area_ratio"]),
        "is_pure_agreed": int(rg_final == "pure" and rgb_final == "pure"),
        "is_pure_any": int(rg_final == "pure" or rgb_final == "pure"),
    }


def _copy_subset(rows: List[Dict[str, Any]], pred_key: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        if row[pred_key] != "pure":
            continue
        src = Path(row["image_path"])
        shutil.copy2(src, out_dir / src.name)
        copied += 1
    return copied


def _copy_agreed_subset(rows: List[Dict[str, Any]], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        if not row["is_pure_agreed"]:
            continue
        src = Path(row["image_path"])
        shutil.copy2(src, out_dir / src.name)
        copied += 1
    return copied


def _copy_selected_input(rows: List[Dict[str, Any]], copy_rule: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        keep = False
        if copy_rule == "rg_coord":
            keep = row["rg_coord_pred_label_final"] == "pure"
        elif copy_rule == "rgb_coord":
            keep = row["rgb_coord_pred_label_final"] == "pure"
        elif copy_rule == "agreed":
            keep = bool(row["is_pure_agreed"])
        elif copy_rule == "either":
            keep = bool(row["is_pure_any"])
        else:
            raise ValueError(f"Unsupported copy rule: {copy_rule}")

        if not keep:
            continue
        src = Path(row["image_path"])
        shutil.copy2(src, out_dir / src.name)
        copied += 1
    return copied


def _write_outputs(rows: List[Dict[str, Any]], output_dir: Path, args) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    rg_dir = output_dir / "pure_by_rg_coord"
    rgb_dir = output_dir / "pure_by_rgb_coord"
    agreed_dir = output_dir / "pure_by_agreed"
    selected_dir = output_dir / "model_input"

    rg_count = _copy_subset(rows, "rg_coord_pred_label_final", rg_dir)
    rgb_count = _copy_subset(rows, "rgb_coord_pred_label_final", rgb_dir)
    agreed_count = _copy_agreed_subset(rows, agreed_dir)
    selected_count = _copy_selected_input(rows, args.copy_rule, selected_dir)

    summary = {
        "source_script": str(args.source_script),
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "copy_rule": args.copy_rule,
        "config": {
            "metric_threshold": args.metric_threshold,
            "image_pure_area_threshold": args.image_pure_area_threshold,
            "rg_dbscan_eps": args.rg_dbscan_eps,
            "rgb_dbscan_eps": args.rgb_dbscan_eps,
            "dbscan_min_samples": args.dbscan_min_samples,
            "hist_bd_threshold": args.hist_bd_threshold,
            "hist_shuffle_patch_size": args.hist_shuffle_patch_size,
            "hist_analysis_patch_size": args.hist_analysis_patch_size,
            "hist_bins": args.hist_bins,
            "hist_seed": args.hist_seed,
            "win_h": args.win_h,
            "win_w": args.win_w,
            "stride_h": args.stride_h,
            "stride_w": args.stride_w,
        },
        "counts": {
            "total_images": len(rows),
            "pure_by_rg_coord": rg_count,
            "pure_by_rgb_coord": rgb_count,
            "pure_by_agreed": agreed_count,
            "model_input": selected_count,
        },
        "folders": {
            "pure_by_rg_coord": str(rg_dir),
            "pure_by_rgb_coord": str(rgb_dir),
            "pure_by_agreed": str(agreed_dir),
            "model_input": str(selected_dir),
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "image_name",
        "image_path",
        "bd_mean",
        "q_ratio_mean",
        "q_ratio_median",
        "q_ratio_min",
        "q_ratio_max",
        "rg_coord_pred_label_stage1",
        "rg_coord_pred_label_final",
        "rg_coord_pure_area_ratio",
        "rgb_coord_pred_label_stage1",
        "rgb_coord_pred_label_final",
        "rgb_coord_pure_area_ratio",
        "is_pure_agreed",
        "is_pure_any",
    ]
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reuse the existing pure-color decision logic and copy predicted pure images into Color-Constancy-PCC/dataset."
    )
    parser.add_argument("--source-script", type=Path, default=SOURCE_SCRIPT_DEFAULT)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument(
        "--copy-rule",
        choices=["rg_coord", "rgb_coord", "agreed", "either"],
        default="rgb_coord",
        help="Rule used for the final model_input folder.",
    )
    parser.add_argument("--metric_threshold", type=float, default=1.9)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--rg_dbscan_eps", type=float, default=0.009)
    parser.add_argument("--rgb_dbscan_eps", type=float, default=0.0045)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--hist_bd_threshold", type=float, default=0.11)
    parser.add_argument("--hist_shuffle_patch_size", type=int, default=8)
    parser.add_argument("--hist_analysis_patch_size", type=int, default=16)
    parser.add_argument("--hist_bins", type=int, default=32)
    parser.add_argument("--hist_seed", type=int, default=20260420)
    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--random-sample", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=20260421)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    source_mod = _load_module(args.source_script)
    image_paths = source_mod._collect_images(
        path=args.input_dir,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    image_paths = [p for p in image_paths if p.suffix.lower() in source_mod.IMG_SUFFIXES]
    if not image_paths:
        raise RuntimeError(f"No images found in: {args.input_dir}")

    rows: List[Dict[str, Any]] = []
    for idx, image_path in enumerate(image_paths, start=1):
        rows.append(_classify_single_image(source_mod, image_path, args))
        if idx % 50 == 0 or idx == len(image_paths):
            print(f"processed {idx}/{len(image_paths)}")

    summary = _write_outputs(rows, args.output_dir, args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
