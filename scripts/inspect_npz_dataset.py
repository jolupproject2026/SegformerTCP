#!/usr/bin/env python
"""Inspect Bench2Drive occlusion-mask dataset npz samples.

This script validates occlusion_mask_dataset/<split>/*.npz before training.
It only depends on numpy and the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np


CSV_COLUMNS = [
    "path",
    "split",
    "status",
    "error",
    "frame_id",
    "rgb_shape",
    "rgb_dtype",
    "gt_mask_shape",
    "gt_mask_dtype",
    "mask_min",
    "mask_max",
    "active_pixel_ratio",
    "mask_non_empty",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect occlusion-mask dataset .npz samples before training."
    )
    # Dataset selection: samples are read from <data-root>/<split>/*.npz.
    parser.add_argument(
        "--data-root",
        default="occlusion_mask_dataset",
        type=Path,
        help="Root directory that contains split folders such as train/ and val/.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to inspect, for example train or val.",
    )
    # A limit keeps a quick inspection fast; non-positive values inspect the full split.
    parser.add_argument(
        "--max-files",
        default=100,
        type=int,
        help="Maximum number of .npz files to inspect. Use <= 0 to inspect all files.",
    )
    # The CSV keeps per-file failures and statistics for later review.
    parser.add_argument(
        "--csv-path",
        default=Path("outputs/dataset_inspection.csv"),
        type=Path,
        help="Path to write the per-file inspection CSV.",
    )
    return parser.parse_args()


def shape_to_str(array: np.ndarray | None) -> str:
    if array is None:
        return ""
    return "x".join(str(dim) for dim in array.shape)


def scalar_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return str(value.item())
        return str(value.tolist())
    return str(value)


def empty_row(path: Path, split: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "split": split,
        "status": "invalid",
        "error": "",
        "frame_id": "",
        "rgb_shape": "",
        "rgb_dtype": "",
        "gt_mask_shape": "",
        "gt_mask_dtype": "",
        "mask_min": "",
        "mask_max": "",
        "active_pixel_ratio": "",
        "mask_non_empty": "",
    }


def inspect_file(path: Path, split: str) -> dict[str, Any]:
    row = empty_row(path, split)

    try:
        with np.load(path, allow_pickle=False) as sample:
            missing_keys = [key for key in ("rgb", "gt_mask") if key not in sample]
            if missing_keys:
                row["error"] = "missing keys: " + ", ".join(missing_keys)
                return row

            rgb = sample["rgb"]
            gt_mask_raw = sample["gt_mask"]
            frame_id = sample["frame_id"] if "frame_id" in sample else ""

        row["frame_id"] = scalar_to_str(frame_id)
        row["rgb_shape"] = shape_to_str(rgb)
        row["rgb_dtype"] = str(rgb.dtype)
        row["gt_mask_shape"] = shape_to_str(gt_mask_raw)
        row["gt_mask_dtype"] = str(gt_mask_raw.dtype)

        errors = []

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            errors.append("rgb shape must be H x W x 3")

        if rgb.dtype not in (np.dtype("uint8"), np.dtype("float32")):
            errors.append("rgb dtype must be uint8 or float32")

        if gt_mask_raw.ndim != 2:
            errors.append("gt_mask shape must be H x W")

        if rgb.ndim >= 2 and gt_mask_raw.ndim >= 2 and rgb.shape[:2] != gt_mask_raw.shape[:2]:
            errors.append("rgb and gt_mask H,W mismatch")

        try:
            gt_mask = gt_mask_raw.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            row["error"] = f"gt_mask cannot be converted to float32: {exc}"
            return row

        try:
            if not np.isfinite(rgb).all():
                errors.append("rgb contains NaN or Inf")
        except TypeError:
            errors.append("rgb must be numeric")

        if not np.isfinite(gt_mask).all():
            errors.append("gt_mask contains NaN or Inf")

        if gt_mask.size == 0:
            errors.append("gt_mask is empty")
        else:
            mask_min = float(np.min(gt_mask))
            mask_max = float(np.max(gt_mask))
            active_pixel_ratio = float(np.mean(gt_mask > 0.5))
            mask_non_empty = bool(np.any(gt_mask > 0.0))

            row["mask_min"] = f"{mask_min:.8g}"
            row["mask_max"] = f"{mask_max:.8g}"
            row["active_pixel_ratio"] = f"{active_pixel_ratio:.8g}"
            row["mask_non_empty"] = str(mask_non_empty)

            if mask_min < 0.0 or mask_max > 1.0:
                errors.append("gt_mask values must be in [0, 1]")

        if errors:
            row["error"] = "; ".join(errors)
            return row

        row["status"] = "valid"
        return row

    except Exception as exc:  # noqa: BLE001 - inspection should continue after bad files.
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row


def write_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]], csv_path: Path) -> None:
    total_files = len(rows)
    valid_rows = [row for row in rows if row["status"] == "valid"]
    invalid_rows = [row for row in rows if row["status"] != "valid"]

    non_empty_rows = [
        row for row in valid_rows if row["mask_non_empty"].lower() == "true"
    ]
    active_ratios = [
        float(row["active_pixel_ratio"])
        for row in non_empty_rows
        if row["active_pixel_ratio"] != ""
    ]

    non_empty_ratio = len(non_empty_rows) / len(valid_rows) if valid_rows else 0.0
    mean_active_ratio = float(np.mean(active_ratios)) if active_ratios else 0.0

    print("Dataset inspection summary")
    print(f"- total files: {total_files}")
    print(f"- valid files: {len(valid_rows)}")
    print(f"- invalid files: {len(invalid_rows)}")
    print(f"- non-empty mask frame ratio: {non_empty_ratio:.6f}")
    print(f"- mean active pixel ratio in active frames: {mean_active_ratio:.6f}")
    print(f"- csv saved to: {csv_path}")

    if invalid_rows:
        print("\nInvalid file examples:")
        for row in invalid_rows[:10]:
            print(f"- {row['path']}: {row['error']}")


def main() -> int:
    args = parse_args()
    split_dir = args.data_root / args.split

    if not split_dir.exists():
        print(f"Split directory does not exist: {split_dir}")
        write_csv([], args.csv_path)
        print_summary([], args.csv_path)
        return 1

    npz_files = sorted(split_dir.glob("*.npz"))
    if args.max_files > 0:
        npz_files = npz_files[: args.max_files]

    rows = [inspect_file(path, args.split) for path in npz_files]
    write_csv(rows, args.csv_path)
    print_summary(rows, args.csv_path)

    return 0 if all(row["status"] == "valid" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
