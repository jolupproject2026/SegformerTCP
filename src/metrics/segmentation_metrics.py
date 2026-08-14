"""Binary segmentation metrics for occlusion-mask prediction."""

from __future__ import annotations

from typing import Dict, Union

import numpy as np


def compute_binary_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, Union[float, int]]:
    """Compute threshold-based binary metrics for predicted and target masks.

    Args:
        pred: Predicted mask scores. Values are clipped to [0, 1].
        target: Ground-truth mask scores. Values are clipped to [0, 1].
        threshold: Threshold used to binarize both masks.
        eps: Small value used to avoid division by zero.

    Returns:
        A dictionary with precision, recall, f1, iou, tp, fp, fn, and tn.
    """
    pred_mask = _prepare_mask(pred, "pred")
    target_mask = _prepare_mask(target, "target")

    if pred_mask.shape != target_mask.shape:
        raise ValueError(
            "pred and target must have the same shape, "
            f"got pred={pred_mask.shape}, target={target_mask.shape}"
        )

    pred_binary = pred_mask >= threshold
    target_binary = target_mask >= threshold

    tp = int(np.logical_and(pred_binary, target_binary).sum())
    fp = int(np.logical_and(pred_binary, np.logical_not(target_binary)).sum())
    fn = int(np.logical_and(np.logical_not(pred_binary), target_binary).sum())
    tn = int(np.logical_and(np.logical_not(pred_binary), np.logical_not(target_binary)).sum())

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * precision * recall) / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_binary_miou(
    tp: float,
    fp: float,
    fn: float,
    tn: float,
    eps: float = 1e-7,
) -> float:
    """Compute binary mIoU as the mean of foreground and background IoU."""
    foreground_iou = tp / (tp + fp + fn + eps)
    background_iou = tn / (tn + fp + fn + eps)
    return float((foreground_iou + background_iou) / 2.0)


def _prepare_mask(mask: np.ndarray, name: str) -> np.ndarray:
    try:
        mask_float = np.asarray(mask, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} mask must be convertible to float32") from exc

    if mask_float.ndim == 3 and mask_float.shape[0] == 1:
        mask_float = mask_float[0]
    elif mask_float.ndim == 3 and mask_float.shape[-1] == 1:
        mask_float = mask_float[:, :, 0]

    if mask_float.ndim != 2:
        raise ValueError(f"{name} mask must have shape H x W, got {mask_float.shape}")

    if not np.isfinite(mask_float).all():
        raise ValueError(f"{name} mask contains NaN or Inf")

    return np.clip(mask_float, 0.0, 1.0)
