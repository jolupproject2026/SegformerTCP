"""Training entry point skeleton for the blindspot SegFormer model."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train blindspot SegFormer model.")
    parser.add_argument("--data-root", required=True, help="Root directory containing CARLA training data.")
    parser.add_argument("--output-dir", default="checkpoints/blindspot", help="Checkpoint output directory.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: Build BlindspotDataset from metadata, train BlindspotPredictor, and save checkpoints.
    raise NotImplementedError(f"Training loop is not implemented yet. Planned output: {args.output_dir}")


if __name__ == "__main__":
    main()
