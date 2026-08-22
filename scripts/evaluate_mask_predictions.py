#!/usr/bin/env python
"""Evaluate predicted occlusion masks against occlusion-mask dataset GT."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics.segmentation_metrics import (  # noqa: E402
    compute_binary_metrics,
    compute_binary_miou,
)


CSV_COLUMNS = [
    "gt_path",
    "pred_path",
    "frame_id",
    "status",
    "error",
    "precision",
    "recall",
    "f1",
    "iou",
    "miou",
    "tp",
    "fp",
    "fn",
    "tn",
    "gt_non_empty",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SegFormer predicted occlusion masks against GT masks."
    )
    # Ground truth and predictions are matched by frame_id.
    parser.add_argument(
        "--gt-root",
        default=Path("occlusion_mask_dataset/val"),
        type=Path,
        help="Directory containing GT .npz files with gt_mask keys.",
    )
    parser.add_argument(
        "--pred-root",
        default=Path("outputs/pred_masks"),
        type=Path,
        help="Directory containing predicted masks such as <frame_id>.npy.",
    )
    # Continuous risk scores become foreground/background labels at this cutoff.
    parser.add_argument(
        "--threshold",
        default=0.5,
        type=float,
        help="Threshold used to binarize predicted and GT masks.",
    )
    # One row per frame is saved so aggregate metrics can be traced to samples.
    parser.add_argument(
        "--out-csv",
        default=Path("outputs/mask_metrics.csv"),
        type=Path,
        help="Path to save per-frame mask metrics.",
    )
    return parser.parse_args()


def scalar_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return str(value.item())
        return str(value.tolist())
    return str(value)


def empty_row(gt_path: Path) -> Dict[str, Any]:
    return {
        "gt_path": str(gt_path),
        "pred_path": "",
        "frame_id": "",
        "status": "invalid",
        "error": "",
        "precision": "",
        "recall": "",
        "f1": "",
        "iou": "",
        "miou": "",
        "tp": "",
        "fp": "",
        "fn": "",
        "tn": "",
        "gt_non_empty": "",
    }


def load_gt(gt_path: Path) -> Tuple[np.ndarray, str]:
    try:
        with np.load(gt_path, allow_pickle=False) as sample:
            if "gt_mask" not in sample:
                raise KeyError("missing required key: gt_mask")
            gt_mask = sample["gt_mask"]
            frame_id = scalar_to_str(sample["frame_id"]) if "frame_id" in sample else ""
    except Exception as exc:
        raise RuntimeError(f"Failed to load GT npz '{gt_path}': {exc}") from exc

    return gt_mask, frame_id or gt_path.stem


def find_pred_path(pred_root: Path, frame_id: str, gt_stem: str) -> Optional[Path]:
    if pred_root.is_file():
        return pred_root

    candidates = [
        pred_root / f"{frame_id}.npy",
        pred_root / f"{frame_id}.npz",
        pred_root / f"{gt_stem}.npy",
        pred_root / f"{gt_stem}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_pred(pred_path: Path) -> np.ndarray:
    try:
        if pred_path.suffix.lower() == ".npy":
            return np.load(pred_path, allow_pickle=False)

        if pred_path.suffix.lower() == ".npz":
            with np.load(pred_path, allow_pickle=False) as sample:
                if "pred_mask" not in sample:
                    raise KeyError("missing required key: pred_mask")
                return sample["pred_mask"]
    except Exception as exc:
        raise RuntimeError(f"Failed to load prediction '{pred_path}': {exc}") from exc

    raise ValueError(f"Unsupported prediction file extension: {pred_path}")


def evaluate_one(gt_path: Path, pred_root: Path, threshold: float) -> Dict[str, Any]:
    row = empty_row(gt_path)

    try:
        gt_mask, frame_id = load_gt(gt_path)
        row["frame_id"] = frame_id

        pred_path = find_pred_path(pred_root, frame_id, gt_path.stem)
        if pred_path is None:
            raise FileNotFoundError(
                f"No prediction found for frame_id='{frame_id}' in {pred_root}"
            )

        row["pred_path"] = str(pred_path)
        pred_mask = load_pred(pred_path)
        metrics = compute_binary_metrics(pred_mask, gt_mask, threshold=threshold)
        miou = compute_binary_miou(
            metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]
        )

        # Recall alone can reward masks that mark too many pixels as risky.
        # Save precision, F1, IoU, and mIoU together to catch excessive false positives.
        row.update(
            {
                "status": "valid",
                "precision": f"{metrics['precision']:.8g}",
                "recall": f"{metrics['recall']:.8g}",
                "f1": f"{metrics['f1']:.8g}",
                "iou": f"{metrics['iou']:.8g}",
                "miou": f"{miou:.8g}",
                "tp": int(metrics["tp"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
                "tn": int(metrics["tn"]),
                "gt_non_empty": str(bool(np.any(np.asarray(gt_mask, dtype=np.float32) >= threshold))),
            }
        )
        return row

    except Exception as exc:  # noqa: BLE001 - evaluation should continue after bad files.
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def mean_metric(rows: List[Dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row["status"] == "valid" and row[key] != ""]
    return float(np.mean(values)) if values else 0.0


def print_summary(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    valid_rows = [row for row in rows if row["status"] == "valid"]
    invalid_rows = [row for row in rows if row["status"] != "valid"]
    non_empty = [row for row in valid_rows if row["gt_non_empty"].lower() == "true"]
    non_empty_frame_ratio = len(non_empty) / len(valid_rows) if valid_rows else 0.0

    print("Mask prediction evaluation summary")
    print(f"- total GT files: {len(rows)}")
    print(f"- evaluated files: {len(valid_rows)}")
    print(f"- skipped files: {len(invalid_rows)}")
    print(f"- mean precision: {mean_metric(rows, 'precision'):.6f}")
    print(f"- mean recall: {mean_metric(rows, 'recall'):.6f}")
    print(f"- mean f1: {mean_metric(rows, 'f1'):.6f}")
    print(f"- mean iou: {mean_metric(rows, 'iou'):.6f}")
    print(f"- mean miou: {mean_metric(rows, 'miou'):.6f}")
    print(f"- non_empty_frame_ratio: {non_empty_frame_ratio:.6f}")
    print(f"- csv saved to: {out_csv}")

    if invalid_rows:
        print("\nSkipped file examples:")
        for row in invalid_rows[:10]:
            print(f"- {row['gt_path']}: {row['error']}")


def main() -> int:
    args = parse_args()

    if not args.gt_root.exists():
        print(f"GT root does not exist: {args.gt_root}")
        write_csv([], args.out_csv)
        return 1

    if not args.pred_root.exists():
        print(f"Prediction root does not exist: {args.pred_root}")
        write_csv([], args.out_csv)
        return 1

    gt_files = sorted(args.gt_root.glob("*.npz"))
    rows = [evaluate_one(gt_path, args.pred_root, args.threshold) for gt_path in gt_files]

    write_csv(rows, args.out_csv)
    print_summary(rows, args.out_csv)

    return 0 if any(row["status"] == "valid" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
