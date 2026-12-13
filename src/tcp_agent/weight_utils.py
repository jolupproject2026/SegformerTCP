"""Utilities for adapting pretrained TCP image encoder weights."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import torch
from torch import Tensor, nn

AUTO_FIRST_CONV = "auto"
CHECKPOINT_STATE_DICT_KEYS = (
    "state_dict",
    "model_state_dict",
    "model",
    "net",
    "network",
)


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
    if module.groups != 1:
        raise ValueError(f"Expected groups=1 for RGB first conv, got {module.groups}")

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
    new_conv.to(device=module.weight.device, dtype=module.weight.dtype)
    new_conv.train(module.training)
    with torch.no_grad():
        new_conv.weight.copy_(expand_conv_weight_to_4ch(module.weight))
        if module.bias is not None:
            new_conv.bias.copy_(module.bias)
    new_conv.weight.requires_grad_(module.weight.requires_grad)
    if module.bias is not None and new_conv.bias is not None:
        new_conv.bias.requires_grad_(module.bias.requires_grad)
    return new_conv


def find_first_conv2d_module(
    model: nn.Module,
    input_channels: int = 3,
) -> tuple[str, nn.Conv2d]:
    """Find the first Conv2d module that consumes RGB-style input channels."""
    for name, module in model.named_modules():
        if name and isinstance(module, nn.Conv2d) and module.in_channels == input_channels:
            return name, module
    raise ValueError(f"Could not find an nn.Conv2d with in_channels={input_channels}")


def is_3ch_conv_weight(value: object) -> bool:
    return isinstance(value, Tensor) and value.ndim == 4 and value.shape[1] == 3


def find_first_conv_weight_key(state_dict: Mapping[str, Tensor]) -> str:
    """Find the first checkpoint tensor shaped like an RGB Conv2d weight."""
    candidates = [key for key, value in state_dict.items() if is_3ch_conv_weight(value)]
    if not candidates:
        raise KeyError("Could not find a 4D conv weight with 3 input channels in state_dict")

    def score(key: str) -> tuple[int, int]:
        lowered = key.lower()
        keyword_hits = sum(token in lowered for token in ("image", "rgb", "encoder", "stem", "conv"))
        return (-keyword_hits, candidates.index(key))

    return sorted(candidates, key=score)[0]


def expand_state_dict_first_conv(
    state_dict: MutableMapping[str, Tensor],
    first_conv_key: str | None = AUTO_FIRST_CONV,
) -> MutableMapping[str, Tensor]:
    """Expand one first-conv weight tensor inside a TCP checkpoint state dict."""
    if first_conv_key in (None, AUTO_FIRST_CONV):
        first_conv_key = find_first_conv_weight_key(state_dict)
    if first_conv_key not in state_dict:
        raise KeyError(f"Missing first conv key in checkpoint: {first_conv_key}")
    state_dict[first_conv_key] = expand_conv_weight_to_4ch(state_dict[first_conv_key])
    return state_dict


def get_state_dict_from_checkpoint(checkpoint: Any) -> MutableMapping[str, Tensor]:
    """Return the model state_dict from common PyTorch checkpoint layouts."""
    if _looks_like_state_dict(checkpoint):
        return checkpoint
    if isinstance(checkpoint, MutableMapping):
        for key in CHECKPOINT_STATE_DICT_KEYS:
            value = checkpoint.get(key)
            if _looks_like_state_dict(value):
                return value
    raise TypeError(
        "Checkpoint must be a state_dict or contain one of: "
        + ", ".join(CHECKPOINT_STATE_DICT_KEYS)
    )


def expand_checkpoint_first_conv(
    checkpoint: Any,
    first_conv_key: str | None = AUTO_FIRST_CONV,
) -> tuple[Any, str]:
    """Expand a checkpoint's first RGB Conv2d weight and return the resolved key."""
    state_dict = get_state_dict_from_checkpoint(checkpoint)
    resolved_key = (
        find_first_conv_weight_key(state_dict)
        if first_conv_key in (None, AUTO_FIRST_CONV)
        else first_conv_key
    )
    expand_state_dict_first_conv(state_dict, resolved_key)
    return checkpoint, resolved_key


def _looks_like_state_dict(value: object) -> bool:
    if not isinstance(value, MutableMapping) or not value:
        return False
    return all(isinstance(key, str) for key in value) and all(
        isinstance(item, Tensor) for item in value.values()
    )
