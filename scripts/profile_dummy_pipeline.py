#!/usr/bin/env python
"""Profile a dummy RGB -> mask -> TCP 4-channel pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tcp_agent.modified_tcp_4ch import concat_rgb_and_mask  # noqa: E402
from src.utils.profiler import CSVLogger, ProfileBlock  # noqa: E402


class DummySegFormer(nn.Module):
    """Tiny stand-in that maps RGB [B, 3, H, W] to mask [B, 1, H, W]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, rgb: Tensor) -> Tensor:
        return self.net(rgb)


class DummyTCP(nn.Module):
    """Tiny stand-in that accepts RGB + mask [B, 4, H, W]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 3),
        )

    def forward(self, rgb_with_mask: Tensor) -> Tensor:
        return self.net(rgb_with_mask)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile dummy SegFormer, TCP, and total pipeline stages."
    )
    # Repeated runs append timing and memory rows to this CSV.
    parser.add_argument(
        "--out-csv",
        default=Path("outputs/dummy_profile.csv"),
        type=Path,
        help="CSV path where profile rows will be appended.",
    )
    # Use CPU for portability or CUDA to exercise GPU synchronization/memory logging.
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cpu or cuda.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but torch.cuda.is_available() is False.")

    logger = CSVLogger(args.out_csv)
    segformer = DummySegFormer().to(device).eval()
    tcp = DummyTCP().to(device).eval()

    rgb = torch.rand(1, 3, 224, 224, device=device)
    dummy_mask = torch.rand(1, 1, 224, 224, device=device)
    rgb_with_dummy_mask = concat_rgb_and_mask(rgb, dummy_mask)

    with torch.no_grad():
        with ProfileBlock(
            "segformer_forward",
            device=device,
            logger=logger,
            input_shape=tuple(rgb.shape),
            note="dummy RGB to predicted mask",
        ):
            pred_mask = segformer(rgb)

        rgb_with_pred_mask = concat_rgb_and_mask(rgb, pred_mask)

        with ProfileBlock(
            "tcp_forward",
            device=device,
            logger=logger,
            input_shape=tuple(rgb_with_dummy_mask.shape),
            note="dummy RGB+mask 4ch TCP forward",
        ):
            _ = tcp(rgb_with_dummy_mask)

        with ProfileBlock(
            "total_pipeline",
            device=device,
            logger=logger,
            input_shape=tuple(rgb.shape),
            note="dummy segformer + concat + tcp",
        ):
            mask = segformer(rgb)
            rgb_with_mask = concat_rgb_and_mask(rgb, mask)
            _ = tcp(rgb_with_mask)

    print(f"dummy RGB shape: {tuple(rgb.shape)}")
    print(f"dummy mask shape: {tuple(dummy_mask.shape)}")
    print(f"dummy RGB+mask shape: {tuple(rgb_with_pred_mask.shape)}")
    print(f"profile csv appended to: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
