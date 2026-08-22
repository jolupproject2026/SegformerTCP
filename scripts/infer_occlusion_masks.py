#!/usr/bin/env python
"""Run occlusion-mask inference and save predicted masks."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.occlusion_dataset import OcclusionDataset  # noqa: E402
from src.utils.profiler import CSVLogger, ProfileBlock  # noqa: E402


class DummyOcclusionCNN(nn.Module):
    """Small segmentation model that returns logits [B, 1, H, W]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, pixel_values: Tensor) -> Tensor:
        return self.net(pixel_values)


def create_model(model_name: str) -> nn.Module:
    """Create a segmentation model for occlusion-mask inference."""
    if model_name == "dummy":
        return DummyOcclusionCNN()

    # TODO: Keep this branch aligned with train_segformer_occlusion.py when the
    # real HuggingFace SegFormer backend is added in env-train.
    raise NotImplementedError(
        f"Unsupported model '{model_name}'. Only dummy checkpoints are supported now."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate predicted occlusion masks from a trained checkpoint."
    )
    # Input samples are read from <data-root>/<split>/*.npz.
    parser.add_argument(
        "--data-root",
        default=Path("occlusion_mask_dataset"),
        type=Path,
        help="Root directory containing occlusion-mask dataset split folders.",
    )
    parser.add_argument(
        "--split",
        default="val",
        help="Dataset split to run inference on, for example val or test.",
    )
    # The checkpoint contains model weights and the model backend name.
    parser.add_argument(
        "--checkpoint",
        default=Path("outputs/segformer_runs/run_001/best_model.pt"),
        type=Path,
        help="Path to a trained model checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        default=Path("outputs/pred_masks"),
        type=Path,
        help="Directory where predicted .npy masks will be saved.",
    )
    # auto selects CUDA when available and otherwise falls back to CPU.
    parser.add_argument(
        "--device",
        default="auto",
        help="Use auto, cpu, cuda, or a torch device string such as cuda:0.",
    )
    # Overlays are optional QA images; prediction .npy files are always saved.
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Also save RGB/pred-mask/overlay panels for visual inspection.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but torch.cuda.is_available() is False.")
    return device


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(checkpoint).__name__}")
    return checkpoint


def infer_model_name(checkpoint: Dict[str, Any]) -> str:
    if isinstance(checkpoint.get("model"), str):
        return checkpoint["model"]

    config = checkpoint.get("config")
    if isinstance(config, dict) and isinstance(config.get("model"), str):
        return config["model"]

    return "dummy"


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, str]:
    checkpoint = load_checkpoint(checkpoint_path, device)
    model_name = infer_model_name(checkpoint)
    model = create_model(model_name).to(device)

    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model, model_name


def make_loader(dataset: OcclusionDataset) -> DataLoader:
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", name.strip())
    return cleaned.strip("._") or "sample"


def get_first_string(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return str(value)


def save_prediction(
    pred_mask: np.ndarray,
    out_dir: Path,
    frame_id: str,
    sample_path: str,
) -> Path:
    base_name = safe_filename(frame_id) if frame_id else safe_filename(Path(sample_path).stem)
    out_path = out_dir / f"{base_name}.npy"
    np.save(out_path, pred_mask.astype(np.float32))
    return out_path


def tensor_rgb_to_uint8(pixel_values: Tensor) -> np.ndarray:
    rgb = pixel_values.detach().cpu()[0].permute(1, 2, 0).numpy()
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255.0).round().astype(np.uint8)


def mask_to_heatmap(mask: np.ndarray) -> np.ndarray:
    x = np.clip(mask, 0.0, 1.0)
    red = np.clip(3.0 * x, 0.0, 1.0)
    green = np.clip(3.0 * x - 1.0, 0.0, 1.0)
    blue = np.clip(3.0 * x - 2.0, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255.0).round().astype(np.uint8)


def save_overlay(
    pixel_values: Tensor,
    pred_mask: np.ndarray,
    overlay_dir: Path,
    frame_id: str,
    sample_path: str,
) -> Path:
    rgb = tensor_rgb_to_uint8(pixel_values)
    mask_gray = (np.clip(pred_mask, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mask_rgb = np.repeat(mask_gray[:, :, None], 3, axis=2)

    heatmap = mask_to_heatmap(pred_mask).astype(np.float32)
    alpha = (0.2 + 0.45 * np.clip(pred_mask, 0.0, 1.0))[:, :, None]
    overlay = rgb.astype(np.float32) * (1.0 - alpha) + heatmap * alpha
    overlay = np.clip(overlay, 0.0, 255.0).round().astype(np.uint8)

    panel = np.concatenate([rgb, mask_rgb, overlay], axis=1)
    base_name = safe_filename(frame_id) if frame_id else safe_filename(Path(sample_path).stem)
    out_path = overlay_dir / f"{base_name}.png"
    Image.fromarray(panel, mode="RGB").save(out_path)
    return out_path


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    model, model_name = load_model(args.checkpoint, device)

    dataset = OcclusionDataset(data_root=args.data_root, split=args.split)
    loader = make_loader(dataset)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.out_dir / "overlays"
    if args.save_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    latency_logger = CSVLogger(Path("outputs/inference_latency.csv"))

    saved = 0
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
            frame_id = get_first_string(batch["frame_id"])
            sample_path = get_first_string(batch["path"])

            with ProfileBlock(
                "segformer_inference",
                device=device,
                logger=latency_logger,
                input_shape=tuple(pixel_values.shape),
                note=f"frame_id={frame_id}",
            ):
                logits = model(pixel_values)
                pred = torch.sigmoid(logits)

            pred_mask = pred.detach().cpu().numpy()[0, 0].astype(np.float32)
            save_prediction(pred_mask, args.out_dir, frame_id, sample_path)
            if args.save_overlay:
                save_overlay(pixel_values, pred_mask, overlay_dir, frame_id, sample_path)
            saved += 1

    print(f"model: {model_name}")
    print(f"device: {device}")
    print(f"saved {saved} predicted mask(s) to: {args.out_dir}")
    print("latency csv appended to: outputs/inference_latency.csv")
    if args.save_overlay:
        print(f"overlay image(s) saved to: {overlay_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
