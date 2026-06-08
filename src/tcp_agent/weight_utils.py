"""Utilities for adapting pretrained TCP image encoder weights."""

from __future__ import annotations

from collections.abc import MutableMapping

import torch
from torch import Tensor, nn


def expand_conv_weight_to_4ch(weight: Tensor) -> Tensor:
    """Expand `[out_channels, 3, kH, kW]` conv weights to 4 input channels.

    The RGB channels are copied unchanged. The fourth channel is initialized as
    the mean of the RGB input-channel weights.
    """
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D conv weight, got shape {tuple(weight.shape)}")
    if weight.shape[1] != 3:
        raise ValueError(f"Expected 3 input channels, got {weight.shape[1]}")

    mask_channel = weight.mean(dim=1, keepdim=True)
    return torch.cat([weight, mask_channel], dim=1)


def replace_first_conv_with_4ch(module: nn.Module) -> nn.Conv2d:
    """Replace a 3-channel Conv2d with a 4-channel Conv2d and copy weights."""
    if not isinstance(module, nn.Conv2d):
        raise TypeError("module must be an nn.Conv2d")
    if module.in_channels != 3:
        raise ValueError(f"Expected in_channels=3, got {module.in_channels}")

    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=module.out_channels,
        kernel_size=module.kernel_size,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
        bias=module.bias is not None,
        padding_mode=module.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight.copy_(expand_conv_weight_to_4ch(module.weight))
        if module.bias is not None:
            new_conv.bias.copy_(module.bias)
    return new_conv


def expand_state_dict_first_conv(
    state_dict: MutableMapping[str, Tensor],
    first_conv_key: str,
) -> MutableMapping[str, Tensor]:
    """Expand one first-conv weight tensor inside a TCP checkpoint state dict."""
    if first_conv_key not in state_dict:
        raise KeyError(f"Missing first conv key in checkpoint: {first_conv_key}")
    state_dict[first_conv_key] = expand_conv_weight_to_4ch(state_dict[first_conv_key])
    return state_dict
