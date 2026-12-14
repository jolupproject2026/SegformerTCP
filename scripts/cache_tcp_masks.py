"""Cache frozen SegFormer predictions for every front frame; resume verified files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.blindspot.segformer_risk import load_checkpoint, model_from_checkpoint
from src.tcp_integration.bench2drive_runtime import align_front_mask
from src.tcp_integration.training_data import file_sha256, load_rgb, read_mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    model, name = model_from_checkpoint(load_checkpoint(args.checkpoint))
    if name != "segformer":
        raise ValueError("A trained SegFormer checkpoint is required")
    model.to(device).eval().requires_grad_(False)
    metadata = {"schema": 1, "index_sha256": file_sha256(args.index),
                "segformer_sha256": file_sha256(args.checkpoint),
                "mask": "FP32 inference -> sigmoid at 900x1600 -> front crop/panorama -> 256x900 float16",
                "side_coverage": "zero: not predicted", "source": "stored front JPEG RGB, no GT"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "metadata.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Existing mask cache uses different provenance; use a new directory")
    else:
        if any(args.out_dir.iterdir()):
            raise ValueError("Nonempty cache without provenance")
        meta_path.write_text(json.dumps(metadata, indent=2))
    completion = args.out_dir / "complete.json"
    # An interrupted revalidation must not leave a misleading completion marker.
    if completion.exists():
        completion.replace(args.out_dir / "previous_complete.json")
    index = json.loads(args.index.read_text())
    processed = cached = 0
    with torch.inference_mode():
        for number, shard in enumerate(index["shards"], 1):
            source = args.clips_root / shard["route"] / "camera/rgb_front"
            if "frame_ids" in shard:
                if index.get("purpose") != "smoke_only":
                    raise ValueError("Explicit frame subset is allowed for smoke indexes only")
                if any(len(s) != 5 or not s.isdigit() for s in shard["frame_ids"]):
                    raise ValueError("Invalid smoke frame IDs")
                paths = [source / (stem + ".jpg") for stem in shard["frame_ids"]]
            else:
                paths = sorted(source.glob("*.jpg"))
            if len(paths) != shard["frames"]:
                raise ValueError(f"Source frame count changed: {source}")
            output = args.out_dir / shard["route"]
            output.mkdir(exist_ok=True)
            for path in paths:
                digest = file_sha256(path)
                target = output / (path.stem + ".npz")
                if target.exists():
                    try:
                        read_mask(target, digest)
                        cached += 1
                        processed += 1
                        continue
                    except (ValueError, OSError, KeyError, EOFError, BadZipFile):
                        pass  # Recompute a corrupted/obsolete generated file only.
                rgb = torch.from_numpy(load_rgb(path)).permute(2, 0, 1)[None].to(device).float() / 255.
                mask = align_front_mask(model(rgb).sigmoid())[0, 0].cpu().numpy()
                if not np.isfinite(mask).all():
                    raise ValueError(f"Nonfinite prediction: {path}")
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, mask=mask.astype(np.float16), source_sha256=np.array(digest))
                tmp.replace(target)
                processed += 1
            print(f"Routes {number}/{len(index['shards'])}; frames {processed}; reused {cached}", flush=True)
    completion.write_text(json.dumps({"frames": processed, "metadata_sha256": file_sha256(meta_path)}, indent=2))


if __name__ == "__main__":
    main()
