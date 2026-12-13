"""Fine-tune pinned Bench2Drive TCP with either RGB or RGB+predicted-mask inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tcp_integration.bench2drive_runtime import load_public_tcp, TCP_SHA256
from src.tcp_integration.training import forward_batch, tcp_loss
from src.tcp_integration.training_data import TCPTrainingDataset, RouteBatchSampler, file_sha256


def save_checkpoint(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def run_epoch(model, loader, device, optimizer=None, scaler=None, max_batches=None):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train(optimizer is not None)
    if optimizer is not None:
        # Small batches: preserve pretrained running statistics; affine weights train.
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
    sums, samples = {}, 0
    start = time.time()
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None and scaler.is_enabled()):
                pred = forward_batch(model, batch)
                loss, terms = tcp_loss(pred, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite TCP loss")
            if optimizer is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
            count = batch["front_img"].shape[0]
            samples += count
            for key, value in {"loss": loss, **terms}.items():
                sums[key] = sums.get(key, 0.) + float(value.detach()) * count
            if (step + 1) % 50 == 0:
                print(f"{'train' if optimizer else 'val'} batches={step+1}/{len(loader)} samples={samples} loss={sums['loss']/samples:.5f}", flush=True)
            if max_batches and step + 1 >= max_batches:
                break
    if samples == 0:
        raise ValueError("No samples processed")
    seconds = time.time() - start
    return {**{k: v / samples for k, v in sums.items()}, "samples": samples, "seconds": seconds,
            "samples_per_second": samples / seconds,
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tcp-repo", type=Path, required=True)
    p.add_argument("--tcp-checkpoint", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--masks-root", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--channels", type=int, choices=(3, 4), default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-val-batches", type=int)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.workers < 0:
        p.error("epochs/batch-size/lr must be positive; workers >= 0")
    if any(n is not None and n <= 0 for n in (args.max_train_batches, args.max_val_batches)):
        p.error("Batch limits must be positive")
    device = torch.device(args.device)
    index_meta = json.loads(args.index.read_text())
    if index_meta.get("purpose") == "smoke_only" and (not args.max_train_batches or not args.max_val_batches):
        p.error("Smoke indexes require explicit train and validation batch limits")
    if args.amp and device.type != "cuda":
        p.error("AMP is supported only for CUDA runs")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
        raise ValueError("Use an empty output directory, or --resume")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {"channels": args.channels, "index_sha256": file_sha256(args.index),
              "public_tcp_sha256": TCP_SHA256, "lr": args.lr, "seed": args.seed,
              "batch_size": args.batch_size, "amp": args.amp,
              "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
              "loss": "current+four-future actions; wp/speed/value/features v1", "batchnorm": "frozen statistics",
              "torch": str(torch.__version__)}
    if args.channels == 4:
        if args.masks_root is None:
            p.error("4 channels requires --masks-root")
        config["mask_metadata_sha256"] = file_sha256(args.masks_root / "metadata.json")
    loaders = {}
    for split in ("train", "val"):
        dataset = TCPTrainingDataset(args.index, split, args.clips_root, args.masks_root, args.channels)
        sampler = RouteBatchSampler(dataset, args.batch_size, split == "train", args.seed)
        loaders[split] = DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers,
                                    pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    torch.manual_seed(args.seed)
    model = load_public_tcp(args.tcp_repo, args.tcp_checkpoint, args.channels == 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    first_epoch, best = 0, float("inf")
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("format") != "tcp_finetune_v1" or saved["config"] != config:
            raise ValueError("Resume configuration/provenance mismatch (smoke weights cannot resume a full run)")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scaler.load_state_dict(saved["scaler_state_dict"])
        first_epoch, best = saved["epoch"] + 1, saved["best_val_loss"]
    if first_epoch >= args.epochs:
        raise ValueError("Requested epochs already completed")
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2))
    for epoch in range(first_epoch, args.epochs):
        # Epoch-local randomness makes epoch-boundary resume reproducible.
        random.seed(args.seed + epoch)
        np.random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        loaders["train"].batch_sampler.epoch = epoch
        train = run_epoch(model, loaders["train"], device, optimizer, scaler, args.max_train_batches)
        val = run_epoch(model, loaders["val"], device, max_batches=args.max_val_batches)
        improved = val["loss"] < best
        best = min(best, val["loss"])
        state = {"format": "tcp_finetune_v1", "epoch": epoch, "config": config,
                 "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                 "scaler_state_dict": scaler.state_dict(), "best_val_loss": best, "train": train, "val": val}
        save_checkpoint(args.out_dir / "last.pt", state)
        save_checkpoint(args.out_dir / f"epoch{epoch + 1}.pt", state)
        if improved:
            save_checkpoint(args.out_dir / "best.pt", state)
        row = {"epoch": epoch + 1, "train": train, "val": val, "best_val_loss": best}
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
