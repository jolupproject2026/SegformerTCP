"""Entry point skeleton for baseline TCP execution."""

from __future__ import annotations

import argparse

from src.tcp_agent.tcp_wrapper import TCPRuntimeConfig, TCPWrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline TCP.")
    parser.add_argument("--checkpoint", required=True, help="Path to TCP checkpoint.")
    parser.add_argument("--config", default=None, help="Path to TCP config file.")
    parser.add_argument("--device", default="cuda", help="Torch device.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = TCPWrapper(TCPRuntimeConfig(args.checkpoint, args.config, args.device))
    # TODO: Start CARLA loop and call wrapper.predict_control for each frame.
    wrapper.load()


if __name__ == "__main__":
    main()
