"""Blindspot mask generation utilities."""

from __future__ import annotations

import numpy as np


def generate_dummy_blindspot_mask(image: np.ndarray, channel_first: bool = True) -> np.ndarray:
    """Generate a simple rule-based blindspot mask for early pipeline tests.

    The mask marks the lower-left and lower-right image regions as higher risk.

    Args:
        image: RGB image with shape `[H, W, 3]`.
        channel_first: If true, return shape `[1, H, W]`; otherwise `[H, W]`.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected image shape [H, W, C], got {tuple(image.shape)}")

    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)

    y_start = int(height * 0.55)
    left_end = int(width * 0.28)
    right_start = int(width * 0.72)
    mask[y_start:, :left_end] = 1.0
    mask[y_start:, right_start:] = 1.0

    if channel_first:
        return mask[None, :, :]
    return mask


def normalize_mask(mask: np.ndarray, channel_first: bool = True) -> np.ndarray:
    """Normalize a mask to float32 values in `[0, 1]`."""
    mask = mask.astype(np.float32)
    max_value = float(mask.max()) if mask.size else 0.0
    if max_value > 1.0:
        mask = mask / 255.0

    if channel_first and mask.ndim == 2:
        mask = mask[None, :, :]
    return mask
