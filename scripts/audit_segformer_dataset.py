#!/usr/bin/env python
"""Read every NPZ and check manifests, soft targets and cross-split identity.

Only numpy is required. Never modifies source data. Outputs CSV plus JSON summary.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def inspect(job):
    path, split, record = job
    row = {"file": f"{split}/{path.name}", "split": split, "error": ""}
    try:
        with np.load(path, allow_pickle=False) as z:
            rgb, mask = z["rgb"], z["gt_mask"]
            frame = str(z["frame_id"].item())
            scenario = str(z["scenario_id"].item())
        errors = []
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or mask.ndim != 2 or rgb.shape[:2] != mask.shape:
            errors.append("RGB/mask shape mismatch")
        if not rgb.size or not mask.size:
            raise ValueError("Empty array")
        if rgb.dtype != np.uint8:
            if not np.issubdtype(rgb.dtype, np.floating) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
                errors.append("Invalid RGB dtype/range; expected uint8 or float [0,1]")
        if not np.issubdtype(mask.dtype, np.number) or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            errors.append("Invalid mask dtype/range")
        if not frame or not scenario:
            errors.append("Missing identity")
        row.update(frame_id=frame, scenario_id=scenario, rgb_shape=str(rgb.shape), mask_shape=str(mask.shape),
                   mask_dtype=str(mask.dtype), mask_min=float(mask.min()), mask_max=float(mask.max()),
                   nonzero_pixels=int(np.count_nonzero(mask)), pixels=mask.size,
                   rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest())
        if record is None:
            errors.append("Missing manifest row")
        else:
            if record["frame_id"] != frame or record["clip"] != scenario:
                errors.append("Manifest identity mismatch")
            if record["empty"] != (row["nonzero_pixels"] == 0):
                errors.append("Manifest empty flag mismatch")
            if abs(record["mask_max"] - row["mask_max"]) > 1e-5:
                errors.append("Manifest mask_max mismatch")
        row["error"] = "; ".join(errors)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be >=1")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("Use an empty output directory.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs, issues, inventory = [], [], {}
    for split in ("train", "val", "test"):
        manifest = {}
        with (args.data_root / "manifests" / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["file"] in manifest:
                    issues.append(f"Duplicate manifest file: {row['file']}")
                manifest[row["file"]] = row
        paths = sorted((args.data_root / split).glob("*.npz"))
        present = {f"{split}/{path.name}" for path in paths}
        issues.extend(f"Missing NPZ: {name}" for name in sorted(set(manifest) - present))
        if not paths:
            issues.append(f"Empty split: {split}")
        inventory[split] = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths)}
        jobs.extend((path, split, manifest.get(f"{split}/{path.name}")) for path in paths)
    ids = {split: {key: set() for key in ("frame_id", "scenario_id", "rgb_sha256")} for split in inventory}
    counts = {split: {"checked": 0, "invalid": 0, "empty": 0, "nonempty": 0, "duplicate_frame_ids": 0} for split in inventory}
    columns = ["file", "split", "error", "frame_id", "scenario_id", "rgb_shape", "mask_shape",
               "mask_dtype", "mask_min", "mask_max", "nonzero_pixels", "pixels", "rgb_sha256"]
    started = time.monotonic()
    invalid_examples = []
    with (args.out_dir / "files.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, row in enumerate(pool.map(inspect, jobs), 1):
                writer.writerow(row)
                c = counts[row["split"]]
                c["checked"] += 1
                if row["error"]:
                    c["invalid"] += 1
                    if len(invalid_examples) < 30:
                        invalid_examples.append(row)
                else:
                    c["empty" if row["nonzero_pixels"] == 0 else "nonempty"] += 1
                    if row["frame_id"] in ids[row["split"]]["frame_id"]:
                        c["duplicate_frame_ids"] += 1
                    for key in ids[row["split"]]:
                        ids[row["split"]][key].add(row[key])
                if index % 500 == 0 or index == len(jobs):
                    elapsed = time.monotonic() - started
                    status = {"checked": index, "total": len(jobs), "elapsed_sec": round(elapsed, 1),
                              "files_per_sec": round(index / max(elapsed, 0.001), 2), "counts": counts}
                    temp = args.out_dir / "progress.tmp"
                    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    temp.replace(args.out_dir / "progress.json")
                    handle.flush()
                    print(json.dumps(status), flush=True)
    overlaps = {}
    for a, b in itertools.combinations(inventory, 2):
        overlaps[f"{a}/{b}"] = {}
        for key in ids[a]:
            common = ids[a][key] & ids[b][key]
            overlaps[f"{a}/{b}"][key] = {"count": len(common), "examples": sorted(common)[:20]}
    identity_overlap = any(v[k]["count"] for v in overlaps.values() for k in ("frame_id", "scenario_id"))
    ok = not issues and not identity_overlap and not any(c["invalid"] or c["duplicate_frame_ids"] for c in counts.values())
    summary = {"integrity_ok": ok, "data_root": str(args.data_root), "inventory": inventory, "counts": counts,
               "inventory_issues": issues, "overlap": overlaps, "invalid_examples": invalid_examples,
               "elapsed_sec": round(time.monotonic() - started, 1)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FINISHED " + json.dumps(summary), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
