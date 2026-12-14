"""Build TCP inputs from RGB images and occlusion risk maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def build_tcp_4ch_input(rgb_tensor: Tensor, mask_tensor: Tensor) -> Tensor:
    """Concatenate RGB and an occlusion mask into a TCP 4-channel input.

    The mask is moved to the RGB tensor's device and dtype. If its spatial
    resolution differs from the RGB input, it is resized with bilinear
    interpolation before being clamped to the ``[0, 1]`` range.

    Args:
        rgb_tensor: RGB input with shape ``[B, 3, H, W]``.
        mask_tensor: Risk mask with shape ``[B, 1, H, W]`` or ``[B, H, W]``.

    Returns:
        A tensor with shape ``[B, 4, H, W]``.

    Raises:
        TypeError: If either input is not a ``torch.Tensor``.
        ValueError: If an input shape is invalid or batch sizes differ.
    """
    if not isinstance(rgb_tensor, torch.Tensor):
        raise TypeError(
            "rgb_tensor must be a torch.Tensor, "
            f"but received {type(rgb_tensor).__name__}."
        )
    if not isinstance(mask_tensor, torch.Tensor):
        raise TypeError(
            "mask_tensor must be a torch.Tensor, "
            f"but received {type(mask_tensor).__name__}."
        )

    if rgb_tensor.ndim != 4:
        raise ValueError(
            "rgb_tensor must have shape [B, 3, H, W], "
            f"but received shape {tuple(rgb_tensor.shape)}."
        )
    if rgb_tensor.shape[1] != 3:
        raise ValueError(
            "rgb_tensor must have exactly 3 channels in shape [B, 3, H, W], "
            f"but received shape {tuple(rgb_tensor.shape)}."
        )

    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor.unsqueeze(1)
    elif mask_tensor.ndim == 4:
        if mask_tensor.shape[1] != 1:
            raise ValueError(
                "mask_tensor must have exactly 1 channel in shape [B, 1, H, W], "
                f"but received shape {tuple(mask_tensor.shape)}."
            )
    else:
        raise ValueError(
            "mask_tensor must have shape [B, 1, H, W] or [B, H, W], "
            f"but received shape {tuple(mask_tensor.shape)}."
        )

    if rgb_tensor.shape[0] != mask_tensor.shape[0]:
        raise ValueError(
            "rgb_tensor and mask_tensor must have the same batch size, "
            f"but received {rgb_tensor.shape[0]} and {mask_tensor.shape[0]}."
        )

    rgb_height, rgb_width = rgb_tensor.shape[-2:]
    if rgb_height <= 0 or rgb_width <= 0:
        raise ValueError(
            "rgb_tensor height and width must be positive, "
            f"but received {(rgb_height, rgb_width)}."
        )
    if mask_tensor.shape[-2] <= 0 or mask_tensor.shape[-1] <= 0:
        raise ValueError(
            "mask_tensor height and width must be positive, "
            f"but received {tuple(mask_tensor.shape[-2:])}."
        )

    output_dtype = rgb_tensor.dtype if rgb_tensor.is_floating_point() else torch.float32
    rgb_tensor = rgb_tensor.to(dtype=output_dtype)
    mask_tensor = mask_tensor.to(device=rgb_tensor.device, dtype=output_dtype)

    if mask_tensor.shape[-2:] != (rgb_height, rgb_width):
        mask_tensor = F.interpolate(
            mask_tensor,
            size=(rgb_height, rgb_width),
            mode="bilinear",
            align_corners=False,
        )

    mask_tensor = mask_tensor.clamp(0.0, 1.0)
    return torch.cat((rgb_tensor, mask_tensor), dim=1)
