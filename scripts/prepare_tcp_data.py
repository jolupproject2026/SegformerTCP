"""Audit every Bench2Drive file and build route-sharded public TCP indexes.

Runs on the storage server with numpy and Pillow only (no torch/CARLA).
Never alters source files. Generated .npy dictionaries are trusted local files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

CAMERAS = ("rgb_front", "rgb_front_left", "rgb_front_right")
SCALARS = ("x", "y", "theta", "speed", "x_target", "y_target", "next_command", "only_ap_brake")
# Public Bench2Drive TCP's 39 expert action classes: throttle, steer, brake.
ACTIONS = ([(0., 0., 1.)]
           + [(0.7, s, 0.) for s in (-.5, -.3, -.2, -.1, 0., .1, .2, .3, .5)]
           + [(0.3, s, 0.) for s in (-.7, -.5, -.3, -.2, -.1, 0., .1, .2, .3, .5, .7)]
           + [(0., s, 0.) for s in (-1., -.6, -.3, -.1)]
           + [(1., 0., 0.)]
           + [(0., s, 0.) for s in (.1, .3, .6, 1.)]
           + [(0.5, s, 0.) for s in (-.5, -.3, -.2, -.1, 0., .1, .2, .3, .5)])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_annotation(route, stem):
    with gzip.open(route / "anno" / (stem + ".json.gz"), "rt", encoding="utf-8") as f:
        anno = json.load(f)
    for key in SCALARS:
        value = np.asarray(anno[key])
        if value.ndim != 0 or not np.isfinite(float(value)):
            raise ValueError(f"Invalid scalar {key}: {value}")
    command = float(anno["next_command"])
    if command != int(command) or not (command < 0 or 1 <= command <= 6):
        raise ValueError(f"Invalid command {command}")
    return anno


def read_expert(route, stem):
    with np.load(route / "expert_assessment" / (stem + ".npz"), allow_pickle=False) as f:
        expert = np.asarray(f["arr_0"])
    if expert.shape != (1538,) or not np.isfinite(expert).all():
        raise ValueError(f"Expected finite 1536 features + value + action, got {expert.shape}")
    action = float(expert[-1])
    if action != int(action) or not 0 <= action < len(ACTIONS):
        raise ValueError(f"Invalid expert action {action}")
    return expert.astype(np.float32)


def read_labels(route, stem):
    return read_annotation(route, stem), read_expert(route, stem)


def inventory(route):
    specs = [("anno", "*.json.gz"), ("expert_assessment", "*.npz")]
    specs += [("camera/" + name, "*.jpg") for name in CAMERAS]
    groups = {}
    digest = hashlib.sha256()
    for folder, pattern in specs:
        paths = sorted((route / folder).glob(pattern))
        groups[folder] = {p.name.split(".")[0]: p for p in paths}
        for p in paths:
            st = p.stat()
            digest.update(f"{p.relative_to(route).as_posix()}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return groups, digest.hexdigest()


def audit_route(route_string):
    route = Path(route_string)
    result = {"route": route.name, "ok": False, "errors": [], "error_count": 0}

    def error(message):
        result["error_count"] += 1
        if len(result["errors"]) < 30:
            result["errors"].append(message)

    try:
        groups, result["inventory_sha256"] = inventory(route)
        result["counts"] = {name: len(paths) for name, paths in groups.items()}
        expected = set(groups["anno"])
        if not expected:
            error("No annotations")
        for name, paths in groups.items():
            if name == "expert_assessment":
                # Recorded expert stream can contain initialization -0001 instead
                # of the final sensor frame. Upstream drops that final frame.
                shifted = (expected - {max(expected)}) | {"-0001"} if expected else set()
                if set(paths) not in (expected, shifted):
                    error(f"{name}: missing required={sorted((expected-{max(expected)})-set(paths))[:8] if expected else []}, unexpected IDs")
                result["expert_layout"] = "initial_minus_one_final_absent" if set(paths) == shifted else "same_ids"
                continue
            if set(paths) != expected:
                error(f"{name}: missing={sorted(expected-set(paths))[:8]}, extra={sorted(set(paths)-expected)[:8]}")
        if expected:
            numeric = sorted(int(s) for s in expected)
            if numeric != list(range(len(numeric))) or any(s != f"{int(s):05d}" for s in expected):
                error("Frame IDs must be contiguous zero-based five-digit names")
        # Fully decode every image, even if another modality has a missing frame.
        for camera in CAMERAS:
            for stem, path in groups["camera/" + camera].items():
                try:
                    with Image.open(path) as img:
                        img.load()
                        if img.size != (1600, 900) or img.mode != "RGB":
                            raise ValueError(f"Unexpected image {img.size}/{img.mode}")
                except Exception as exc:
                    error(f"{camera}/{stem}: {exc}")
        for stem in sorted(expected):
            try:
                read_annotation(route, stem)
            except Exception as exc:
                error(f"anno/{stem}: {exc}")
        for stem in sorted(groups["expert_assessment"]):
            try:
                read_expert(route, stem)
            except Exception as exc:
                error(f"expert/{stem}: {exc}")
        # Match upstream exactly: drop last frame, then its conservative 25-frame tail.
        result["training_samples"] = max(0, len(expected) - 26)
        if not result["training_samples"]:
            error("Route too short for public TCP sampling")
        _, final_digest = inventory(route)
        if final_digest != result["inventory_sha256"]:
            error("Source changed during audit")
        result["ok"] = result["error_count"] == 0
    except Exception as exc:
        error(str(exc))
    return result


def route_splits(manifests, route_names):
    assignments = {}
    hashes = {}
    for split in ("train", "val", "test"):
        path = manifests / (split + ".jsonl")
        hashes[split] = sha256(path)
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                name = row["clip"]
                if row.get("split", split) != split:
                    raise ValueError(f"Wrong split in {path}")
                if name in assignments and assignments[name] != split:
                    raise ValueError(f"Route leakage: {name}")
                assignments[name] = split
    if set(assignments) - set(route_names):
        raise ValueError(f"Unknown manifest routes: {sorted(set(assignments)-set(route_names))[:10]}")
    # SegFormer manifests contain sampled frames, so some raw routes are absent.
    # Preserve ALL observed assignments; assign only unseen routes reproducibly.
    for name in sorted(set(route_names) - set(assignments)):
        bucket = int(hashlib.sha256(("tcp-split-42:" + name).encode()).hexdigest(), 16) % 100
        assignments[name] = "train" if bucket < 80 else "val" if bucket < 90 else "test"
    if set(assignments.values()) != {"train", "val", "test"}:
        raise ValueError("All three route splits must be nonempty")
    return assignments, hashes


def build_route_index(route):
    stems = sorted(p.name.split(".")[0] for p in (route / "anno").glob("*.json.gz"))
    labels = [read_labels(route, stem) for stem in stems[:-1]]
    keys = ("front_img input_x input_y input_theta speed value feature action action_index "
            "future_x future_y future_theta future_feature future_action future_action_index "
            "future_only_ap_brake x_target y_target target_command only_ap_brake").split()
    data = {k: [] for k in keys}
    for i in range(max(0, len(stems) - 26)):
        a, e = labels[i]
        future = [labels[i + offset] for offset in (5, 10, 15, 20)]
        row = {"front_img": [str((route / "camera/rgb_front" / (stems[i] + ".jpg")).resolve())],
               "input_x": [a["x"]], "input_y": [a["y"]], "input_theta": [a["theta"]],
               "speed": a["speed"], "value": e[-2], "feature": e[:-2],
               "action": np.array(ACTIONS[int(e[-1])], dtype=np.float32), "action_index": int(e[-1]),
               "x_target": a["x_target"], "y_target": a["y_target"],
               "target_command": a["next_command"], "only_ap_brake": a["only_ap_brake"]}
        for key in ("x", "y", "theta", "only_ap_brake"):
            row["future_" + key] = [b[key] for b, _ in future]
        row["future_feature"] = [f[:-2] for _, f in future]
        row["future_action_index"] = [int(f[-1]) for _, f in future]
        row["future_action"] = [np.array(ACTIONS[int(f[-1])], dtype=np.float32) for _, f in future]
        for key in keys:
            data[key].append(row[key])
    return data


def select_audited_routes(summary, rows, route_names, exclude_invalid=False):
    """Require a completed, consistent audit; exclusions must be explicit."""
    audits = {r["route"]: r for r in rows}
    if len(audits) != len(rows) or set(audits) != set(route_names):
        raise ValueError("Audit route mismatch/duplicates")
    invalid = [r for r in rows if not r["ok"]]
    if (summary["checked"] != len(rows) or summary["total"] != len(rows)
            or summary["invalid"] != len(invalid)
            or summary["integrity_ok"] != (not invalid)):
        raise ValueError("Incomplete or inconsistent audit summary")
    if invalid and not exclude_invalid:
        raise ValueError("Audit contains invalid routes; review them and explicitly use --exclude-invalid-routes")
    valid = [name for name in route_names if audits[name]["ok"]]
    if not valid:
        raise ValueError("No valid routes")
    return valid, invalid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "index"))
    p.add_argument("--clips-root", required=True, type=Path)
    p.add_argument("--manifests", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--expected-routes", type=int, default=998)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--exclude-invalid-routes", action="store_true",
                   help="Index only passed routes, recording every excluded route; source data unchanged")
    args = p.parse_args()
    routes = sorted(p for p in args.clips_root.iterdir() if p.is_dir())
    if len(routes) != args.expected_routes or args.workers < 1:
        raise ValueError(f"Expected {args.expected_routes} routes and positive workers, got {len(routes)}")
    splits, hashes = route_splits(args.manifests, [r.name for r in routes])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / "audit.jsonl"
    summary_path = args.out_dir / "audit_summary.json"
    if args.mode == "audit":
        if args.exclude_invalid_routes:
            p.error("--exclude-invalid-routes applies to index only")
        # Refuse overwrite: a separate output directory makes each audit traceable.
        started = time.time()
        atomic_json(args.out_dir / "route_splits.json", {"routes": splits,
                    "policy": "Preserve SegFormer manifests; unseen routes SHA256(tcp-split-42:<route>) % 100, 80/10/10",
                    "manifest_sha256": hashes})
        with report.open("x", encoding="utf-8") as f, ProcessPoolExecutor(args.workers) as pool:
            results = []
            for result in pool.map(audit_route, map(str, routes)):
                results.append(result)
                f.write(json.dumps(result) + "\n")
                f.flush()
                progress = {"checked": len(results), "total": len(routes),
                            "invalid": sum(not r["ok"] for r in results),
                            "elapsed_s": round(time.time() - started, 1)}
                atomic_json(args.out_dir / "progress.json", progress)
                print(json.dumps({**progress, "route": result["route"]}), flush=True)
        summary = {**progress, "integrity_ok": all(r["ok"] for r in results),
                   "clips_root": str(args.clips_root.resolve()), "manifest_sha256": hashes,
                   "audit_sha256": sha256(report), "split_routes": {
                       s: sum(v == s for v in splits.values()) for s in ("train", "val", "test")}}
        atomic_json(summary_path, summary)
        if not summary["integrity_ok"]:
            raise SystemExit(1)
    else:
        summary = json.loads(summary_path.read_text())
        if (summary["manifest_sha256"] != hashes
                or summary["clips_root"] != str(args.clips_root.resolve())
                or summary["audit_sha256"] != sha256(report)):
            raise ValueError("A matching completed full audit is required")
        rows = list(map(json.loads, report.read_text().splitlines()))
        selected, excluded = select_audited_routes(summary, rows, list(splits), args.exclude_invalid_routes)
        audits = {r["route"]: r for r in rows}
        if set(splits[name] for name in selected) != {"train", "val", "test"}:
            raise ValueError("Exclusion would empty a split")
        index_dir = args.out_dir / "indexes"
        index_dir.mkdir(exist_ok=False)
        atomic_json(index_dir / "excluded_routes.json", {
            "policy": "exclude entire failed routes; no source modification or theta imputation",
            "audit_sha256": summary["audit_sha256"], "routes": excluded})
        shards = []
        for route in [r for r in routes if r.name in set(selected)]:
            if inventory(route)[1] != audits[route.name]["inventory_sha256"]:
                raise ValueError(f"Source changed since audit: {route}")
            data = build_route_index(route)
            path = index_dir / (route.name + ".npy")
            np.save(path, data, allow_pickle=True)
            shards.append({"route": route.name, "split": splits[route.name],
                           "path": path.name, "samples": len(data["front_img"]),
                           "frames": audits[route.name]["counts"]["anno"], "sha256": sha256(path)})
            print(f"Indexed {len(shards)}/{len(selected)}: {route.name}", flush=True)
        atomic_json(index_dir / "index.json", {"schema": 1, "clips_root": str(args.clips_root.resolve()),
                    "manifest_sha256": hashes, "audit_sha256": summary["audit_sha256"],
                    "sampling": "public TCP: N-26 samples, future offsets 5/10/15/20 at 10 Hz",
                    "selection": {"audited_routes": len(routes), "included_routes": len(selected),
                                  "excluded_routes": len(excluded), "policy": "passed_routes_only"},
                    "shards": shards})


if __name__ == "__main__":
    main()
