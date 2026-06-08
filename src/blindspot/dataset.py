"""Dataset skeleton for blindspot or occlusion labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class BlindspotSample:
    image_path: Path
    mask_path: Path | None = None
    risk_label: float | None = None


class BlindspotDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load RGB images and masks for blindspot model training.

    TODO: Add metadata parsing for CARLA frame IDs, ego pose, obstacle pose, and
    occlusion labels once the data collection format is finalized.
    """

    def __init__(
        self,
        samples: list[BlindspotSample],
        image_transform: Callable[[Image.Image], Tensor] | None = None,
        mask_transform: Callable[[Image.Image], Tensor] | None = None,
    ):
        self.samples = samples
        self.image_transform = image_transform
        self.mask_transform = mask_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")

        if sample.mask_path is not None:
            mask_image = Image.open(sample.mask_path).convert("L")
            if self.mask_transform:
                mask = self.mask_transform(mask_image)
            else:
                mask = torch.from_numpy(np.array(mask_image)).float().unsqueeze(0) / 255.0
        elif sample.risk_label is not None:
            mask = torch.tensor([sample.risk_label], dtype=torch.float32)
        else:
            raise ValueError("Each sample needs either mask_path or risk_label.")

        if self.image_transform:
            rgb = self.image_transform(image)
        else:
            rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return rgb, mask
