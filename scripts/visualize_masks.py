#!/usr/bin/env python
"""Create RGB/mask/overlay panels from occlusion-mask dataset npz samples."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize GT occlusion masks by overlaying them on RGB images."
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
        help="Dataset split to visualize, for example train or val.",
    )
    # Limit the number of panels because visual inspection is normally sampled.
    parser.add_argument(
        "--max-files",
        default=50,
        type=int,
        help="Maximum number of .npz files to visualize. Use <= 0 for all files.",
    )
    parser.add_argument(
        "--out-dir",
        default=Path("outputs/overlays"),
        type=Path,
        help="Directory where visualization panels will be saved.",
    )
    # Risk values at or above this value are emphasized as active mask pixels.
    parser.add_argument(
        "--threshold",
        default=0.5,
        type=float,
        help="Mask threshold used to emphasize active occlusion-risk pixels.",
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


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", name.strip())
    return cleaned.strip("._") or "sample"


def load_sample(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    try:
        with np.load(path, allow_pickle=False) as sample:
            missing_keys = [key for key in ("rgb", "gt_mask") if key not in sample]
            if missing_keys:
                raise KeyError("missing required key(s): " + ", ".join(missing_keys))

            rgb = sample["rgb"]
            gt_mask = sample["gt_mask"]
            frame_id = scalar_to_str(sample["frame_id"]) if "frame_id" in sample else ""
    except Exception as exc:
        raise RuntimeError(f"Failed to read npz sample '{path}': {exc}") from exc

    return rgb, gt_mask, frame_id


def prepare_rgb(rgb: np.ndarray, path: Path) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must have shape H x W x 3 in '{path}', got {rgb.shape}")

    if rgb.dtype == np.uint8:
        rgb_uint8 = rgb
    elif np.issubdtype(rgb.dtype, np.floating):
        rgb_float = rgb.astype(np.float32)
        if not np.isfinite(rgb_float).all():
            raise ValueError(f"rgb contains NaN or Inf in '{path}'")
        rgb_uint8 = (np.clip(rgb_float, 0.0, 1.0) * 255.0).round()
        rgb_uint8 = rgb_uint8.astype(np.uint8)
    else:
        raise TypeError(f"rgb must be uint8 or floating dtype in '{path}', got {rgb.dtype}")

    return np.ascontiguousarray(rgb_uint8)


def prepare_mask(gt_mask: np.ndarray, path: Path) -> np.ndarray:
    if gt_mask.ndim != 2:
        raise ValueError(
            f"gt_mask must have shape H x W in '{path}', got {gt_mask.shape}"
        )

    try:
        mask = gt_mask.astype(np.float32, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"gt_mask must be convertible to float32 in '{path}', got {gt_mask.dtype}"
        ) from exc

    if not np.isfinite(mask).all():
        raise ValueError(f"gt_mask contains NaN or Inf in '{path}'")

    return np.clip(mask, 0.0, 1.0)


def mask_to_heatmap(mask: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] mask to a simple black-red-yellow-white heatmap."""
    x = np.clip(mask, 0.0, 1.0)
    red = np.clip(3.0 * x, 0.0, 1.0)
    green = np.clip(3.0 * x - 1.0, 0.0, 1.0)
    blue = np.clip(3.0 * x - 2.0, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255.0).round().astype(np.uint8)


def make_overlay(rgb: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray:
    heatmap = mask_to_heatmap(mask).astype(np.float32)
    rgb_float = rgb.astype(np.float32)

    active = mask >= threshold
    alpha = np.where(active, 0.55, 0.25 * mask).astype(np.float32)
    alpha = alpha[:, :, None]

    overlay = rgb_float * (1.0 - alpha) + heatmap * alpha
    return np.clip(overlay, 0.0, 255.0).round().astype(np.uint8)


def make_panel(rgb: np.ndarray, mask: np.ndarray, overlay: np.ndarray) -> Image.Image:
    mask_gray = (np.clip(mask, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mask_rgb = np.repeat(mask_gray[:, :, None], 3, axis=2)
    panel = np.concatenate([rgb, mask_rgb, overlay], axis=1)
    return Image.fromarray(panel, mode="RGB")


def visualize_file(path: Path, out_dir: Path, threshold: float) -> Path:
    rgb_raw, mask_raw, frame_id = load_sample(path)
    rgb = prepare_rgb(rgb_raw, path)
    mask = prepare_mask(mask_raw, path)

    if rgb.shape[:2] != mask.shape:
        raise ValueError(
            f"RGB/mask spatial shape mismatch in '{path}': "
            f"rgb={rgb.shape}, gt_mask={mask.shape}"
        )

    overlay = make_overlay(rgb, mask, threshold)
    panel = make_panel(rgb, mask, overlay)

    base_name = safe_filename(frame_id) if frame_id else safe_filename(path.stem)
    out_path = out_dir / f"{base_name}.png"
    panel.save(out_path)
    return out_path


def main() -> int:
    args = parse_args()
    split_dir = args.data_root / args.split

    if not split_dir.exists():
        print(f"Split directory does not exist: {split_dir}")
        return 1

    npz_files = sorted(split_dir.glob("*.npz"))
    if args.max_files > 0:
        npz_files = npz_files[: args.max_files]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    failed = 0
    for path in npz_files:
        try:
            visualize_file(path, args.out_dir, args.threshold)
            saved += 1
        except Exception as exc:  # noqa: BLE001 - visualization should skip bad files.
            failed += 1
            print(f"[skip] {path}: {exc}")

    print(f"Saved {saved} overlay image(s) to {args.out_dir}")
    if failed:
        print(f"Skipped {failed} file(s) due to errors")

    return 0 if saved > 0 or not npz_files else 1


if __name__ == "__main__":
    raise SystemExit(main())
