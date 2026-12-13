"""Adapter skeleton for a 4-channel TCP image encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from src.tcp_agent.weight_utils import (
    AUTO_FIRST_CONV,
    find_first_conv2d_module,
    replace_first_conv_with_4ch,
)


@dataclass
class FourChannelTCPConfig:
    """Configuration for connecting this scaffold to the original TCP code."""

    first_conv_attr_path: str | None = AUTO_FIRST_CONV
    checkpoint_path: str | None = None


def get_nested_attr(root: object, dotted_path: str) -> object:
    current = root
    for part in dotted_path.split("."):
        current = getattr(current, part)
    return current


def set_nested_attr(root: object, dotted_path: str, value: object) -> None:
    parts = dotted_path.split(".")
    parent = get_nested_attr(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], value)


def convert_tcp_first_conv_to_4ch(
    tcp_model: nn.Module,
    first_conv_attr_path: str | None = AUTO_FIRST_CONV,
) -> nn.Module:
    """Replace the TCP image encoder first convolution with a 4-channel layer."""
    if first_conv_attr_path in (None, AUTO_FIRST_CONV):
        first_conv_attr_path, first_conv = find_first_conv2d_module(tcp_model)
    else:
        first_conv = get_nested_attr(tcp_model, first_conv_attr_path)
    new_conv = replace_first_conv_with_4ch(first_conv)
    set_nested_attr(tcp_model, first_conv_attr_path, new_conv)
    return tcp_model


class TCPFourChannelWrapper(nn.Module):
    """Thin wrapper that forwards `[B, 4, H, W]` tensors to a TCP model.

    TODO: Replace `Any` inputs/outputs with the real TCP interface after the
    upstream TCP repository is added as a dependency or submodule.
    """

    def __init__(self, tcp_model: nn.Module, config: FourChannelTCPConfig):
        super().__init__()
        self.tcp_model = convert_tcp_first_conv_to_4ch(tcp_model, config.first_conv_attr_path)
        self.config = config

    def forward(self, rgb_with_mask: Tensor, *args: Any, **kwargs: Any) -> Any:
        if rgb_with_mask.ndim != 4 or rgb_with_mask.shape[1] != 4:
            raise ValueError(f"Expected input shape [B, 4, H, W], got {tuple(rgb_with_mask.shape)}")
        return self.tcp_model(rgb_with_mask, *args, **kwargs)


def concat_rgb_and_mask(rgb: Tensor, mask: Tensor) -> Tensor:
    """Create a 4-channel tensor from RGB and a 1-channel blindspot mask."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected RGB shape [B, 3, H, W], got {tuple(rgb.shape)}")

    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(f"Expected mask shape [B, 1, H, W] or [B, H, W], got {tuple(mask.shape)}")
    if rgb.shape[0] != mask.shape[0] or rgb.shape[2:] != mask.shape[2:]:
        raise ValueError("RGB and mask batch/spatial dimensions must match.")

    return torch.cat([rgb, mask.to(dtype=rgb.dtype, device=rgb.device)], dim=1)
