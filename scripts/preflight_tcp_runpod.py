"""Check transferred files and pinned models before consuming GPU training time."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.tcp_integration.training_data import file_sha256, load_rgb
from src.tcp_integration.bench2drive_runtime import TCP_SHA256
from scripts.runpod_tcp import TCP_COMMIT, SEGFORMER_SHA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--channels", type=int, choices=(3, 4), default=4)
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    index_path = a.root / "data/indexes/index.json"
    index = json.loads(index_path.read_text())
    if index.get("purpose") == "smoke_only":
        raise ValueError("Full dataset index required")
    revision = subprocess.check_output(["git", "-C", str(a.root / "Bench2DriveZoo"), "rev-parse", "HEAD"], text=True).strip()
    if revision != TCP_COMMIT:
        raise ValueError("Unexpected TCP source revision")
    checkpoints = [("tcp_b2d.ckpt", TCP_SHA256)]
    if a.channels == 4:
        checkpoints.append(("segformer_best_model.pt", SEGFORMER_SHA))
    for filename, digest in checkpoints:
        if file_sha256(a.root / "models" / filename) != digest:
            raise ValueError("Checkpoint checksum mismatch: " + filename)
    totals = {s: 0 for s in ("train", "val", "test")}
    frames = 0
    for n, shard in enumerate(index["shards"], 1):
        if file_sha256(index_path.parent / shard["path"]) != shard["sha256"]:
            raise ValueError("Index shard changed: " + shard["path"])
        totals[shard["split"]] += shard["samples"]
        frames += shard["frames"]
        expected = {f"{i:05}.jpg" for i in range(shard["frames"])}
        for camera in ("rgb_front", "rgb_front_left", "rgb_front_right"):
            folder = a.root / "data/clips" / shard["route"] / "camera" / camera
            paths = list(folder.glob("*.jpg"))
            if {p.name for p in paths} != expected or any(p.stat().st_size == 0 for p in paths):
                raise ValueError("Missing/empty camera files: " + str(folder))
            load_rgb(folder / "00000.jpg")
            load_rgb(folder / f"{shard['frames']-1:05}.jpg")
        if n % 50 == 0:
            print(f"Checked {n}/{len(index['shards'])} routes", flush=True)
    if not all(totals.values()):
        raise ValueError("Empty split")
    free = shutil.disk_usage(a.root).free
    mask_reserve = frames * (256 * 900 * 2 + 8192)
    # Existing mask files already occupy disk; this is a conservative first-run check.
    if a.channels == 4 and not (a.root / "data/masks/complete.json").exists() and free < mask_reserve + 5 * 1024 ** 3:
        raise ValueError(f"Insufficient free disk for mask cache: need ~{(mask_reserve+5*1024**3)/1e9:.1f} GB")
    result = {"status": "passed", "channels": a.channels, "routes": len(index["shards"]), "samples": totals,
              "front_frames": frames, "free_gb": free / 1e9, "torch": str(torch.__version__),
              "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU",
              "verification": "All filenames/nonzero sizes; first/last JPEG decode per camera per route; all index/model SHA256. Not a full image-content re-audit."}
    (a.root / "logs").mkdir(parents=True, exist_ok=True)
    (a.root / "logs/preflight.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
