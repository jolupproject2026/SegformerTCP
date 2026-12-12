"""PyTorch Dataset for occlusion-mask npz training samples."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch.nn import functional as F


class OcclusionDataset(Dataset):
    """Load Bench2Drive occlusion-mask samples for SegFormer training.

    Expected directory layout:

    occlusion_mask_dataset/
      train/
        *.npz
      val/
        *.npz

    Each npz file must contain:
    - rgb: H x W x 3, uint8 or floating dtype
    - gt_mask: H x W, float-convertible, range [0, 1] (soft targets preserved)
    - frame_id: optional string-like value
    """

    def __init__(
        self,
        data_root: Union[str, Path] = "occlusion_mask_dataset",
        split: str = "train",
        image_size: tuple[int, int] | None = None,
        require_mask: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.require_mask = require_mask
        self.split_dir = self.data_root / split

        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"Split directory does not exist: {self.split_dir}. "
                "Expected occlusion_mask_dataset/<split>/*.npz."
            )
        if not self.split_dir.is_dir():
            raise NotADirectoryError(f"Split path is not a directory: {self.split_dir}")

        self.paths: List[Path] = sorted(self.split_dir.glob("*.npz"))
        if not self.paths:
            raise ValueError(f"No .npz files found in split directory: {self.split_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.paths[index]

        try:
            with np.load(path, allow_pickle=False) as sample:
                required = ("rgb", "gt_mask") if self.require_mask else ("rgb",)
                missing_keys = [key for key in required if key not in sample]
                if missing_keys:
                    raise KeyError(
                        "missing required key(s): " + ", ".join(missing_keys)
                    )

                rgb = sample["rgb"]
                gt_mask = sample["gt_mask"] if self.require_mask else None
                frame_id = self._read_frame_id(sample)
        except Exception as exc:
            raise RuntimeError(f"Failed to load npz sample '{path}': {exc}") from exc

        pixel_values = self._prepare_rgb(rgb, path)
        labels = self._prepare_mask(gt_mask, path) if gt_mask is not None else None

        if labels is not None and pixel_values.shape[1:] != labels.shape[1:]:
            raise ValueError(
                f"RGB/mask spatial shape mismatch in '{path}': "
                f"pixel_values={tuple(pixel_values.shape)}, labels={tuple(labels.shape)}"
            )

        if self.image_size is not None:
            pixel_values = F.interpolate(pixel_values[None], size=self.image_size, mode="bilinear",
                                         align_corners=False, antialias=True)[0].clamp_(0, 1)
            if labels is not None:
                # Continuous risk values, not integer semantic class IDs.
                labels = F.interpolate(labels[None], size=self.image_size, mode="bilinear",
                                       align_corners=False, antialias=True)[0].clamp_(0, 1)
        result = {
            "pixel_values": pixel_values,
            "frame_id": frame_id,
            "path": str(path),
        }
        if labels is not None:
            result["labels"] = labels
        return result

    @staticmethod
    def _read_frame_id(sample: np.lib.npyio.NpzFile) -> str:
        if "frame_id" not in sample:
            return ""

        try:
            frame_id = sample["frame_id"]
        except ValueError:
            return ""

        if isinstance(frame_id, np.ndarray):
            if frame_id.shape == ():
                return str(frame_id.item())
            return str(frame_id.tolist())
        return str(frame_id)

    @staticmethod
    def _prepare_rgb(rgb: np.ndarray, path: Path) -> Tensor:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(
                f"rgb must have shape H x W x 3 in '{path}', got {rgb.shape}"
            )

        if rgb.dtype == np.uint8:
            rgb_float = rgb.astype(np.float32) / 255.0
        elif np.issubdtype(rgb.dtype, np.floating):
            rgb_float = rgb.astype(np.float32)
        else:
            raise TypeError(
                f"rgb must be uint8 or floating dtype in '{path}', got {rgb.dtype}"
            )

        if not np.isfinite(rgb_float).all():
            raise ValueError(f"rgb contains NaN or Inf in '{path}'")
        if rgb_float.size == 0 or rgb_float.min() < 0 or rgb_float.max() > 1:
            raise ValueError(f"Floating RGB must be in [0, 1] in '{path}'; use uint8 for [0, 255].")

        return torch.from_numpy(np.ascontiguousarray(rgb_float.transpose(2, 0, 1)))

    @staticmethod
    def _prepare_mask(gt_mask: np.ndarray, path: Path) -> Tensor:
        if gt_mask.ndim != 2:
            raise ValueError(
                f"gt_mask must have shape H x W in '{path}', got {gt_mask.shape}"
            )

        try:
            mask_float = gt_mask.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"gt_mask must be convertible to float32 in '{path}', got {gt_mask.dtype}"
            ) from exc

        if not np.isfinite(mask_float).all():
            raise ValueError(f"gt_mask contains NaN or Inf in '{path}'")

        if mask_float.size == 0 or mask_float.min() < 0 or mask_float.max() > 1:
            raise ValueError(f"gt_mask must be nonempty with values in [0, 1] in '{path}'")
        mask_float = mask_float[None, :, :]
        return torch.from_numpy(np.ascontiguousarray(mask_float))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test OcclusionDataset by printing the first sample shapes."
    )
    # This CLI only loads the first sample from <data-root>/<split> for a quick check.
    parser.add_argument(
        "--data-root",
        default="occlusion_mask_dataset",
        type=Path,
        help="Root directory containing split folders.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to load, for example train or val.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = OcclusionDataset(data_root=args.data_root, split=args.split)
    sample = dataset[0]

    print(f"dataset size: {len(dataset)}")
    print(f"pixel_values shape: {tuple(sample['pixel_values'].shape)}")
    print(f"labels shape: {tuple(sample['labels'].shape)}")
    print(f"frame_id: {sample['frame_id']}")
    print(f"path: {sample['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
