#!/usr/bin/env python
"""Train a SegFormer-style occlusion-mask segmentation model.

The default model is a tiny CNN so the training loop can run without
HuggingFace SegFormer dependencies. Replace create_model() later to instantiate
the real SegFormer model in env-train.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.occlusion_dataset import OcclusionDataset  # noqa: E402
from src.metrics.segmentation_metrics import compute_binary_metrics  # noqa: E402


CSV_COLUMNS = [
    "epoch",
    "train_loss",
    "val_precision",
    "val_recall",
    "val_f1",
    "val_iou",
]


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
    """Create a segmentation model that predicts occlusion-mask logits."""
    if model_name == "dummy":
        return DummyOcclusionCNN()

    # TODO: Add the real HuggingFace SegFormer branch here, for example by
    # loading SegformerForSemanticSegmentation and adapting it to 1 output class.
    raise NotImplementedError(
        f"Unsupported model '{model_name}'. Use --model dummy for the portable skeleton."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a SegFormer-style model with GT occlusion masks."
    )
    # Dataset layout: <data-root>/train/*.npz and optionally val/*.npz.
    parser.add_argument(
        "--data-root",
        default=Path("occlusion_mask_dataset"),
        type=Path,
        help="Root directory containing train/ and optional val/ occlusion-mask npz files.",
    )
    # Optimization settings. The defaults are smoke-test starting points, not tuned values.
    parser.add_argument(
        "--epochs",
        default=5,
        type=int,
        help="Number of complete passes over the training split.",
    )
    parser.add_argument(
        "--batch-size",
        default=4,
        type=int,
        help="Number of samples used for one optimizer step; larger values need more memory.",
    )
    parser.add_argument(
        "--lr",
        default=1e-4,
        type=float,
        help="AdamW learning rate controlling the optimizer update size.",
    )
    # Runtime selection: auto prefers CUDA when PyTorch can use it.
    parser.add_argument(
        "--device",
        default="auto",
        help="Use auto, cpu, cuda, or a torch device string such as cuda:0.",
    )
    # Model backend is explicit so the loop works before real SegFormer is installed.
    parser.add_argument(
        "--model",
        default="dummy",
        help="Model backend. Use dummy for a small portable CNN.",
    )
    # Each run keeps its config, epoch CSV, and best/last checkpoints together.
    parser.add_argument(
        "--out-dir",
        default=Path("outputs/segformer_runs/run_001"),
        type=Path,
        help="Directory for config, CSV logs, and checkpoints.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but torch.cuda.is_available() is False.")
    return device


def save_config(args: argparse.Namespace, device: torch.device) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["data_root"] = str(config["data_root"])
    config["out_dir"] = str(config["out_dir"])
    config["resolved_device"] = str(device)

    with (args.out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def make_loader(
    dataset: OcclusionDataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_samples,
    )


def collate_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    pixel_shapes = {tuple(sample["pixel_values"].shape) for sample in samples}
    label_shapes = {tuple(sample["labels"].shape) for sample in samples}
    if len(pixel_shapes) != 1 or len(label_shapes) != 1:
        raise ValueError(
            "All samples in a batch must have the same shape. "
            "Resize support is intentionally not implemented yet; use batch-size 1 "
            "or add shared RGB/mask preprocessing in src/common/preprocess.py."
        )

    return {
        "pixel_values": torch.stack([sample["pixel_values"] for sample in samples], dim=0),
        "labels": torch.stack([sample["labels"] for sample in samples], dim=0),
        "frame_id": [sample["frame_id"] for sample in samples],
        "path": [sample["path"] for sample in samples],
    }


def maybe_create_val_dataset(data_root: Path) -> Optional[OcclusionDataset]:
    val_dir = data_root / "val"
    if not val_dir.exists() or not any(val_dir.glob("*.npz")):
        return None
    return OcclusionDataset(data_root=data_root, split="val")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
        labels = batch["labels"].to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        logits = model(pixel_values)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = int(pixel_values.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
            labels = batch["labels"].to(device=device, dtype=torch.float32)

            logits = model(pixel_values)
            pred_masks = torch.sigmoid(logits).detach().cpu().numpy()
            target_masks = labels.detach().cpu().numpy()

            for pred, target in zip(pred_masks, target_masks):
                rows.append(compute_binary_metrics(pred, target, threshold=threshold))

    return {
        "precision": mean_metric(rows, "precision"),
        "recall": mean_metric(rows, "recall"),
        "f1": mean_metric(rows, "f1"),
        "iou": mean_metric(rows, "iou"),
    }


def mean_metric(rows: Iterable[Dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return float(np.mean(values)) if values else 0.0


def write_log_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()


def append_log_row(csv_path: Path, row: Dict[str, Any]) -> None:
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    best_score: float,
    args: argparse.Namespace,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model": args.model,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "best_score": best_score,
        "config": {
            "data_root": str(args.data_root),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "device": args.device,
            "model": args.model,
            "out_dir": str(args.out_dir),
        },
    }
    torch.save(checkpoint, path)


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    save_config(args, device)

    train_dataset = OcclusionDataset(data_root=args.data_root, split="train")
    val_dataset = maybe_create_val_dataset(args.data_root)

    train_loader = make_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = (
        make_loader(val_dataset, batch_size=args.batch_size, shuffle=False)
        if val_dataset is not None
        else None
    )

    model = create_model(args.model).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    log_path = args.out_dir / "train_log.csv"
    write_log_header(log_path)

    best_score = -float("inf")
    best_train_loss = float("inf")

    print(f"device: {device}")
    print(f"train samples: {len(train_dataset)}")
    print(f"val samples: {len(val_dataset) if val_dataset is not None else 0}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        val_metrics = {"precision": "", "recall": "", "f1": "", "iou": ""}
        if val_loader is not None:
            computed = validate(model, val_loader, device=device)
            val_metrics = {
                "precision": computed["precision"],
                "recall": computed["recall"],
                "f1": computed["f1"],
                "iou": computed["iou"],
            }

        append_log_row(
            log_path,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.8g}",
                "val_precision": _format_metric(val_metrics["precision"]),
                "val_recall": _format_metric(val_metrics["recall"]),
                "val_f1": _format_metric(val_metrics["f1"]),
                "val_iou": _format_metric(val_metrics["iou"]),
            },
        )

        if val_loader is not None:
            current_score = float(val_metrics["iou"])
            is_best = current_score > best_score
            if is_best:
                best_score = current_score
        else:
            is_best = train_loss < best_train_loss
            if is_best:
                best_train_loss = train_loss
                best_score = -train_loss

        save_checkpoint(
            args.out_dir / "last_model.pt",
            model,
            optimizer,
            epoch,
            train_loss,
            best_score,
            args,
        )

        if is_best:
            save_checkpoint(
                args.out_dir / "best_model.pt",
                model,
                optimizer,
                epoch,
                train_loss,
                best_score,
                args,
            )

        if val_loader is not None:
            print(
                f"epoch {epoch}/{args.epochs} "
                f"train_loss={train_loss:.6f} "
                f"val_precision={float(val_metrics['precision']):.6f} "
                f"val_recall={float(val_metrics['recall']):.6f} "
                f"val_f1={float(val_metrics['f1']):.6f} "
                f"val_iou={float(val_metrics['iou']):.6f}"
            )
        else:
            print(f"epoch {epoch}/{args.epochs} train_loss={train_loss:.6f}")

    print(f"checkpoints saved to: {args.out_dir}")
    print(f"training log saved to: {log_path}")
    return 0


def _format_metric(value: Any) -> str:
    if value == "":
        return ""
    return f"{float(value):.8g}"


if __name__ == "__main__":
    raise SystemExit(main())
