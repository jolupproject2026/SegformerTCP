"""4-channel blindspot TCP experiment runner skeleton."""

from __future__ import annotations

import argparse

import torch

from src.blindspot.mask_generator import generate_dummy_blindspot_mask
from src.experiment.logger import ExperimentLogger
from src.tcp_agent.modified_tcp_4ch import concat_rgb_and_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run blindspot 4-channel TCP experiment.")
    parser.add_argument("--log-path", default="experiments/blindspot_4ch/control_log.csv")
    parser.add_argument("--config", default="configs/tcp_4ch.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dummy_rgb_image = torch.zeros(1, 3, 512, 1024)
    dummy_mask_np = generate_dummy_blindspot_mask(dummy_rgb_image[0].permute(1, 2, 0).numpy())
    dummy_mask = torch.from_numpy(dummy_mask_np).unsqueeze(0)
    four_channel_input = concat_rgb_and_mask(dummy_rgb_image, dummy_mask)

    with ExperimentLogger(args.log_path) as logger:
        # TODO: Feed `four_channel_input` into the converted TCP model once the
        # upstream TCP model interface is connected.
        logger.log_frame(0, 0.0, steer=0.0, throttle=0.0, brake=0.0, speed=0.0, blindspot_risk=0.0)

    print(f"4-channel input shape: {tuple(four_channel_input.shape)}")
    print(f"Blindspot skeleton wrote a smoke-test log row to {args.log_path}")


if __name__ == "__main__":
    main()
