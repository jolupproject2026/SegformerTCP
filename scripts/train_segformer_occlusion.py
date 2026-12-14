#!/usr/bin/env python
"""Fine-tune SegFormer on continuous occlusion risk maps."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blindspot.segformer_risk import (
    DEFAULT_IMAGE_SIZE, DEFAULT_PRETRAINED, create_model, load_checkpoint, model_from_checkpoint,
)
from src.datasets.occlusion_dataset import OcclusionDataset

CSV_COLUMNS = [
    "epoch", "train_loss", "val_loss", "val_mae", "val_risk_mae", "val_background_mae",
    "val_balanced_mae", "val_zero_baseline_balanced_mae", "val_nonempty_frame_mae",
    "val_empty_frame_mae", "val_precision", "val_recall", "val_f1", "val_iou",
    "val_risk_pixels", "val_background_pixels",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True, help="Contains train/, val/, manifests/.")
    p.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, default=Path("outputs/segformer_runs/run_001"))
    p.add_argument("--model", choices=["segformer", "dummy"], default="segformer")
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    p.add_argument("--from-scratch", action="store_true", help="Offline architecture test; no pretrained weights.")
    p.add_argument("--image-size", nargs=2, type=int, default=list(DEFAULT_IMAGE_SIZE), metavar=("H", "W"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="CUDA float16 mixed precision.")
    p.add_argument("--sampling", choices=["balanced", "natural"], default="balanced",
                   help="balanced uses manifests/train.jsonl: equal expected empty/nonempty frame draws.")
    p.add_argument("--metric-threshold", type=float, default=0.05,
                   help="Auxiliary binary metrics only; never thresholds training targets.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=0, help="Smoke test subset; 0 means all.")
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--resume", type=Path, help="Epoch checkpoint; use a fresh out-dir. epochs is TOTAL epochs.")
    return p.parse_args()


def resolve_device(value):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but unavailable.")
    return device


def limit_dataset(dataset, count, seed):
    if count > 0 and count < len(dataset):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count].tolist()
        dataset.paths = [dataset.paths[i] for i in sorted(indices)]


def balanced_weights(dataset):
    manifest = dataset.data_root / "manifests" / f"{dataset.split}.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Balanced sampling needs {manifest}; alternatively use --sampling natural.")
    entries = {}
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = Path(row["file"]).as_posix()
            if key in entries or not isinstance(row.get("empty"), bool):
                raise ValueError(f"Duplicate file or invalid empty flag in {manifest}: {key}")
            entries[key] = row["empty"]
    empty = [entries[p.relative_to(dataset.data_root).as_posix()] for p in dataset.paths]
    n_empty, n_risk = sum(empty), len(empty) - sum(empty)
    if not n_empty or not n_risk:
        raise ValueError("Balanced training requires both empty and nonempty frames; check data/subset.")
    print(f"training frames: empty={n_empty}, nonempty={n_risk}; sampling each group with probability 0.5", flush=True)
    return torch.tensor([0.5 / (n_empty if flag else n_risk) for flag in empty], dtype=torch.double)


def make_loader(dataset, args, generator, training=False):
    sampler = None
    if training and args.sampling == "balanced":
        sampler = WeightedRandomSampler(balanced_weights(dataset), len(dataset), replacement=True, generator=generator)
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=training and sampler is None,
        sampler=sampler, num_workers=args.num_workers, generator=generator,
        pin_memory=resolve_device(args.device).type == "cuda", persistent_workers=args.num_workers > 0,
    )


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, amp=False):
    model.train()
    total_loss, samples = 0.0, 0
    for batch in tqdm(loader, desc="train", mininterval=10):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(pixels)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; previous epoch checkpoint remains usable.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(pixels)
        samples += len(pixels)
    return total_loss / samples


@torch.no_grad()
def validate(model, loader, device, threshold=0.05):
    """Pixel-aggregated metrics; no reward from averaging perfect empty-mask IoUs."""
    model.eval()
    loss_sum = error_sum = risk_error = bg_error = target_sum = 0.0
    pixels = risk_pixels = bg_pixels = frames = 0
    pos_frame_error = empty_frame_error = 0.0
    pos_frames = empty_frames = tp = fp = fn = 0
    for batch in tqdm(loader, desc="val", mininterval=10):
        rgb = batch["pixel_values"].to(device, non_blocking=True)
        target = batch["labels"].to(device, non_blocking=True)
        logits = model(rgb).float()
        pred = logits.sigmoid()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss.")
        loss_sum += loss.item() * len(rgb)
        frames += len(rgb)
        error = (pred - target).abs()
        risk = target > 0
        error_sum += error.sum().item()
        pixels += target.numel()
        risk_error += error[risk].sum().item()
        bg_error += error[~risk].sum().item()
        target_sum += target.sum().item()
        risk_pixels += risk.sum().item()
        bg_pixels += (~risk).sum().item()
        frame_error = error.flatten(1).mean(1)
        nonempty = risk.flatten(1).any(1)
        pos_frame_error += frame_error[nonempty].sum().item()
        empty_frame_error += frame_error[~nonempty].sum().item()
        pos_frames += nonempty.sum().item()
        empty_frames += (~nonempty).sum().item()
        pred_binary, target_binary = pred >= threshold, target >= threshold
        tp += (pred_binary & target_binary).sum().item()
        fp += (pred_binary & ~target_binary).sum().item()
        fn += (~pred_binary & target_binary).sum().item()
    risk_mae = risk_error / risk_pixels if risk_pixels else None
    bg_mae = bg_error / bg_pixels if bg_pixels else None
    components = [x for x in (risk_mae, bg_mae) if x is not None]
    baseline = ([target_sum / risk_pixels] if risk_pixels else []) + ([0.0] if bg_pixels else [])
    return {
        "val_loss": loss_sum / frames, "val_mae": error_sum / pixels,
        "val_risk_mae": risk_mae, "val_background_mae": bg_mae,
        "val_balanced_mae": sum(components) / len(components),
        "val_zero_baseline_balanced_mae": sum(baseline) / len(baseline),
        "val_nonempty_frame_mae": pos_frame_error / pos_frames if pos_frames else None,
        "val_empty_frame_mae": empty_frame_error / empty_frames if empty_frames else None,
        "val_precision": tp / max(tp + fp, 1), "val_recall": tp / max(tp + fn, 1),
        "val_f1": 2 * tp / max(2 * tp + fp + fn, 1), "val_iou": tp / max(tp + fp + fn, 1),
        "val_risk_pixels": risk_pixels, "val_background_pixels": bg_pixels,
    }


def serializable_args(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def save_checkpoint(path, model, optimizer, scaler, epoch, best_score, args, generator):
    checkpoint = {
        "format_version": 2, "epoch": epoch, "model": args.model,
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(), "best_score": best_score,
        "config": serializable_args(args), "torch_rng_state": torch.get_rng_state(),
        "loader_rng_state": generator.get_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "torch_version": str(torch.__version__),
    }
    if hasattr(model, "checkpoint_metadata"):
        checkpoint.update(model.checkpoint_metadata())
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    args = parse_args()
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if checkpoint is not None:
        if checkpoint.get("format_version") != 2:
            raise ValueError("Resume requires a version 2 training checkpoint.")
        # Runtime location, device, worker count and total epochs may change.
        for key in ("model", "pretrained", "from_scratch", "image_size", "batch_size", "lr",
                    "sampling", "metric_threshold", "seed", "amp", "max_train_samples", "max_val_samples"):
            setattr(args, key, checkpoint["config"][key])
        print("Resuming saved training settings into a new run directory.", flush=True)
    if (args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or min(args.image_size) < 32
            or args.max_train_samples < 0 or args.max_val_samples < 0
            or not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.metric_threshold < 1):
        raise ValueError("Invalid training arguments (positive epochs/batch/lr, image dimensions >=32).")
    start_epoch = checkpoint["epoch"] + 1 if checkpoint else 1
    if start_epoch > args.epochs:
        raise ValueError("--epochs must exceed the completed checkpoint epoch.")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Use a fresh --out-dir; refusing to overwrite {args.out_dir}.")
    device = resolve_device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA; omit it for CPU tests.")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_data = OcclusionDataset(args.data_root, "train", tuple(args.image_size))
    val_data = OcclusionDataset(args.data_root, "val", tuple(args.image_size))
    limit_dataset(train_data, args.max_train_samples, args.seed)
    limit_dataset(val_data, args.max_val_samples, args.seed)
    train_loader = make_loader(train_data, args, generator, training=True)
    val_loader = make_loader(val_data, args, generator)
    model = (model_from_checkpoint(checkpoint)[0] if checkpoint else create_model(
        args.model, args.pretrained, tuple(args.image_size), args.from_scratch)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        generator.set_state(checkpoint["loader_rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_state"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = serializable_args(args) | {"resolved_device": str(device), "train_samples": len(train_data),
                                       "val_samples": len(val_data), "best_selection": "min val_balanced_mae"}
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"model={args.model} device={device} train={len(train_data)} val={len(val_data)}", flush=True)
    # A resumed run selects its own best checkpoint, leaving the source run untouched.
    best_score = float("inf")
    with (args.out_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for epoch in range(start_epoch, args.epochs + 1):
            loss = train_one_epoch(model, train_loader, nn.BCEWithLogitsLoss(), optimizer, device, scaler, args.amp)
            metrics = validate(model, val_loader, device, args.metric_threshold)
            writer.writerow({"epoch": epoch, "train_loss": loss, **metrics})
            handle.flush()
            is_best = metrics["val_balanced_mae"] < best_score
            best_score = min(best_score, metrics["val_balanced_mae"])
            save_checkpoint(args.out_dir / "last_model.pt", model, optimizer, scaler, epoch, best_score, args, generator)
            if is_best:
                save_checkpoint(args.out_dir / "best_model.pt", model, optimizer, scaler, epoch, best_score, args, generator)
            print(f"epoch={epoch}/{args.epochs} loss={loss:.6f} "
                  f"val_balanced_mae={metrics['val_balanced_mae']:.6f} "
                  f"zero_baseline={metrics['val_zero_baseline_balanced_mae']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
