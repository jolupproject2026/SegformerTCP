"""Baseline TCP experiment runner skeleton."""

from __future__ import annotations

import argparse

from src.experiment.logger import ExperimentLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline TCP experiment.")
    parser.add_argument("--log-path", default="experiments/baseline/control_log.csv")
    parser.add_argument("--config", default="configs/tcp_baseline.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with ExperimentLogger(args.log_path) as logger:
        # TODO: Connect CARLA sensors and baseline TCP inference loop.
        logger.log_frame(0, 0.0, steer=0.0, throttle=0.0, brake=0.0, speed=0.0)
    print(f"Baseline skeleton wrote a smoke-test log row to {args.log_path}")


if __name__ == "__main__":
    main()
