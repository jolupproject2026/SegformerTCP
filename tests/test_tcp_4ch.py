from __future__ import annotations

import unittest

import torch
from torch import nn

from src.tcp_agent.modified_tcp_4ch import convert_tcp_first_conv_to_4ch
from src.tcp_agent.weight_utils import (
    expand_checkpoint_first_conv,
    expand_conv_weight_to_4ch,
    find_first_conv_weight_key,
    replace_first_conv_with_4ch,
)


class TCPFourChannelTests(unittest.TestCase):
    def test_expand_conv_weight_copies_rgb_and_uses_mean_for_mask_channel(self) -> None:
        weight = torch.arange(2 * 3 * 3 * 3, dtype=torch.float32).reshape(2, 3, 3, 3)

        expanded = expand_conv_weight_to_4ch(weight)

        self.assertEqual(tuple(expanded.shape), (2, 4, 3, 3))
        torch.testing.assert_close(expanded[:, :3], weight)
        torch.testing.assert_close(expanded[:, 3:4], weight.mean(dim=1, keepdim=True))

    def test_replace_first_conv_preserves_conv_settings_and_bias(self) -> None:
        conv = nn.Conv2d(3, 8, kernel_size=5, stride=2, padding=2, bias=True).double()
        conv.eval()

        new_conv = replace_first_conv_with_4ch(conv)

        self.assertEqual(new_conv.in_channels, 4)
        self.assertEqual(new_conv.out_channels, conv.out_channels)
        self.assertEqual(new_conv.kernel_size, conv.kernel_size)
        self.assertEqual(new_conv.stride, conv.stride)
        self.assertEqual(new_conv.padding, conv.padding)
        self.assertEqual(new_conv.weight.dtype, conv.weight.dtype)
        self.assertFalse(new_conv.training)
        torch.testing.assert_close(new_conv.bias, conv.bias)

    def test_convert_tcp_first_conv_to_4ch_auto_finds_nested_module(self) -> None:
        model = nn.Sequential(nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU()), nn.Conv2d(4, 8, 3))

        converted = convert_tcp_first_conv_to_4ch(model, "auto")

        self.assertEqual(converted[0][0].in_channels, 4)
        self.assertEqual(converted[1].in_channels, 4)

    def test_checkpoint_conversion_auto_resolves_first_rgb_conv_weight(self) -> None:
        state_dict = {
            "image_encoder.stem.conv.weight": torch.ones(8, 3, 3, 3),
            "head.weight": torch.ones(2, 8),
        }
        checkpoint = {"state_dict": state_dict, "epoch": 12}

        converted, resolved_key = expand_checkpoint_first_conv(checkpoint)

        self.assertIs(converted, checkpoint)
        self.assertEqual(resolved_key, "image_encoder.stem.conv.weight")
        self.assertEqual(tuple(state_dict[resolved_key].shape), (8, 4, 3, 3))

    def test_find_first_conv_weight_key_prefers_image_encoder_names(self) -> None:
        state_dict = {
            "aux.conv.weight": torch.ones(8, 3, 1, 1),
            "image_encoder.stem.weight": torch.ones(8, 3, 7, 7),
        }

        self.assertEqual(find_first_conv_weight_key(state_dict), "image_encoder.stem.weight")


if __name__ == "__main__":
    unittest.main()
