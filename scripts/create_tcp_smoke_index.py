"""Create a small train/val-only index for testing before the full mask cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_tcp_data import sha256, atomic_json


def create_smoke_index(index, out_dir, train_samples=64, val_samples=16):
    if min(train_samples, val_samples) < 1:
        raise ValueError("Positive sample counts required")
    metadata = json.loads(index.read_text())
    request = {"source_index_sha256": sha256(index), "train_samples": train_samples, "val_samples": val_samples}
    if (out_dir / "index.json").exists():
        existing = json.loads((out_dir / "index.json").read_text())
        if existing.get("smoke_request") != request:
            raise ValueError("Different smoke selection; use a new directory")
        for shard in existing["shards"]:
            if sha256(out_dir / shard["path"]) != shard["sha256"]:
                raise ValueError("Changed smoke shard")
        return out_dir / "index.json"
    out_dir.mkdir(parents=True, exist_ok=False)
    shards = []
    for split, limit in (("train", train_samples), ("val", val_samples)):
        remaining = limit
        for entry in metadata["shards"]:
            if entry["split"] != split or remaining == 0:
                continue
            path = index.parent / entry["path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError("Changed source index shard")
            data = np.load(path, allow_pickle=True).item()
            take = min(remaining, entry["samples"])
            subset = {key: values[:take] for key, values in data.items()}
            target = out_dir / entry["path"]
            np.save(target, subset)
            frame_ids = [Path(row[0]).stem for row in subset["front_img"]]
            shards.append({**entry, "samples": take, "frames": take, "frame_ids": frame_ids, "sha256": sha256(target)})
            remaining -= take
        if remaining:
            raise ValueError(f"Not enough {split} samples for smoke test")
    atomic_json(out_dir / "index.json", {**metadata, "purpose": "smoke_only", "smoke_request": request, "shards": shards})
    return out_dir / "index.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-samples", type=int, default=64)
    p.add_argument("--val-samples", type=int, default=16)
    a = p.parse_args()
    print(create_smoke_index(a.index, a.out_dir, a.train_samples, a.val_samples))


if __name__ == "__main__":
    main()
