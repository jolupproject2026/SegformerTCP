"""PyTorch Dataset for occlusion-mask npz training samples."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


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
    - gt_mask: H x W, float-convertible, range clipped to [0, 1]
    - frame_id: optional string-like value
    """

    def __init__(
        self,
        data_root: Union[str, Path] = "occlusion_mask_dataset",
        split: str = "train",
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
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
                missing_keys = [key for key in ("rgb", "gt_mask") if key not in sample]
                if missing_keys:
                    raise KeyError(
                        "missing required key(s): " + ", ".join(missing_keys)
                    )

                rgb = sample["rgb"]
                gt_mask = sample["gt_mask"]
                frame_id = self._read_frame_id(sample)
        except Exception as exc:
            raise RuntimeError(f"Failed to load npz sample '{path}': {exc}") from exc

        pixel_values = self._prepare_rgb(rgb, path)
        labels = self._prepare_mask(gt_mask, path)

        if pixel_values.shape[1:] != labels.shape[1:]:
            raise ValueError(
                f"RGB/mask spatial shape mismatch in '{path}': "
                f"pixel_values={tuple(pixel_values.shape)}, labels={tuple(labels.shape)}"
            )

        # TODO: Add shared RGB/mask resize and spatial preprocessing in
        # src/common/preprocess.py so both arrays receive identical transforms.
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "frame_id": frame_id,
            "path": str(path),
        }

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
            rgb_float = np.clip(rgb.astype(np.float32), 0.0, 1.0)
        else:
            raise TypeError(
                f"rgb must be uint8 or floating dtype in '{path}', got {rgb.dtype}"
            )

        if not np.isfinite(rgb_float).all():
            raise ValueError(f"rgb contains NaN or Inf in '{path}'")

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

        mask_float = np.clip(mask_float, 0.0, 1.0)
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
