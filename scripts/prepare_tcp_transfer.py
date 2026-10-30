"""Create an rsync list and storage estimate, without copying the camera dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_tcp_data import sha256, atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads(args.index.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    camera_bytes = files = frames = 0
    index_bytes = sum(p.stat().st_size for p in args.index.parent.iterdir() if p.is_file())
    with (args.out_dir / "camera_files.txt").open("x", encoding="utf-8", newline="\n") as listing:
        for shard in metadata["shards"]:
            if sha256(args.index.parent / shard["path"]) != shard["sha256"]:
                raise ValueError("Index shard changed: " + shard["path"])
            for camera in ("rgb_front", "rgb_front_left", "rgb_front_right"):
                folder = args.clips_root / shard["route"] / "camera" / camera
                paths = sorted(folder.glob("*.jpg"))
                if len(paths) != shard["frames"]:
                    raise ValueError(f"Frame count changed: {folder}")
                for path in paths:
                    listing.write(path.relative_to(args.clips_root).as_posix() + "\n")
                    camera_bytes += path.stat().st_size
                    files += 1
            frames += shard["frames"]
    # Cache is compressed but reserve enough for essentially uncompressed masks,
    # plus per-file filesystem overhead and room for models/results/environment.
    mask_reserve = frames * (256 * 900 * 2 + 8192)
    reserve = 20 * 1024 ** 3
    summary = {"index_sha256": sha256(args.index), "routes": len(metadata["shards"]),
               "camera_files": files, "front_frames": frames, "camera_bytes": camera_bytes,
               "index_bytes": index_bytes, "mask_reserve_bytes": mask_reserve,
               "environment_results_reserve_bytes": reserve,
               "recommended_workspace_gb_decimal": int((camera_bytes + index_bytes + mask_reserve + reserve) * 1.15 / 1e9) + 1,
               "split_samples": {s: sum(r["samples"] for r in metadata["shards"] if r["split"] == s)
                                 for s in ("train", "val", "test")}}
    atomic_json(args.out_dir / "transfer_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
