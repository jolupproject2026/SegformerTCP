"""Run the official Bench2Drive closed-loop evaluator for selected TCP variants.

Use a fresh output directory for every comparison. CARLA, the Bench2Drive
leaderboard, the pinned TCP zoo and all checkpoints must already be installed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TCP_SHA256 = "e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe"
SEGFORMER_SHA256 = "23c790ffb73145a04e6858e473d4ca5a32d8bad6fe8fa2ab54a1ab9e453e026f"
TCP_ZOO_COMMIT = "8a08b07883f10b7d83f6bf5dd475bda91a91c50a"
VARIANTS = ("public", "rgb3", "rgb4")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_file(path: Path, name: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name}: {path}")
    return path


def git_head(path: Path) -> str:
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def git_diff_sha256(path: Path) -> str:
    result = subprocess.run(["git", "-C", str(path), "diff"],
                            capture_output=True, check=True)
    return hashlib.sha256(result.stdout).hexdigest()


def checkpoint_details(path: Path, expected_channels: int) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "tcp_finetune_v1":
        raise ValueError(f"Not a TCP fine-tuning checkpoint: {path}")
    config = checkpoint["config"]
    if config["channels"] != expected_channels:
        raise ValueError(f"Wrong channel count in {path}")
    if config.get("public_tcp_sha256") != TCP_SHA256:
        raise ValueError(f"Wrong public TCP source in {path}")
    return {"epoch_one_based": checkpoint["epoch"] + 1,
            "channels": expected_channels,
            "index_sha256": config.get("index_sha256")}


def summarize_checkpoint(path: Path, expected_routes: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    checkpoint = data.get("_checkpoint", {})
    records = checkpoint.get("records", [])
    global_record = checkpoint.get("global_record", {})
    summary = {
        "entry_status": data.get("entry_status"),
        "expected_routes": expected_routes,
        "recorded_routes": len(records),
        "global_status": global_record.get("status"),
        "global_scores_mean": global_record.get("scores_mean", {}),
        "routes": [],
    }
    for record in records:
        summary["routes"].append({
            "route_id": record.get("route_id"),
            "status": record.get("status"),
            "score_route": record.get("scores", {}).get("score_route"),
            "score_composed": record.get("scores", {}).get("score_composed"),
            "infractions": {key: len(value) if isinstance(value, list) else value
                            for key, value in record.get("infractions", {}).items()},
        })
    return summary


def write_comparison(out_root: Path, variants: list[str]) -> None:
    rows = []
    for variant in variants:
        summary_path = out_root / variant / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        scores = summary["global_scores_mean"]
        rows.append({
            "variant": variant,
            "expected_routes": summary["expected_routes"],
            "recorded_routes": summary["recorded_routes"],
            "global_status": summary["global_status"],
            "driving_score": scores.get("score_composed"),
            "route_completion": scores.get("score_route"),
        })
    if rows:
        with (out_root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, required=True)
    parser.add_argument("--zoo-root", type=Path, required=True)
    parser.add_argument("--carla-root", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--public-checkpoint", type=Path, required=True)
    parser.add_argument("--rgb3-checkpoint", type=Path)
    parser.add_argument("--rgb4-checkpoint", type=Path)
    parser.add_argument("--segformer-checkpoint", type=Path)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--planner-type", choices=("only_traj", "only_ctrl", "merge_ctrl_traj"),
                        default="merge_ctrl_traj")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tm-port", type=int, default=50000)
    parser.add_argument("--gpu-rank", type=int, default=0)
    args = parser.parse_args()
    if len(args.variants) != len(set(args.variants)):
        parser.error("Each variant must appear once")

    bench = args.bench_root.resolve()
    zoo = args.zoo_root.resolve()
    carla = args.carla_root.resolve()
    evaluator = required_file(bench / "leaderboard/leaderboard/leaderboard_evaluator.py", "evaluator")
    required_file(zoo / "team_code/tcp_b2d_agent.py", "upstream TCP agent")
    zoo_commit = git_head(zoo)
    if zoo_commit != TCP_ZOO_COMMIT:
        raise ValueError(f"TCP zoo must be at {TCP_ZOO_COMMIT}, found {zoo_commit}")
    required_file(carla / "CarlaUE4.sh", "CARLA server")
    routes = required_file(args.routes, "routes XML")
    expected_routes = len(ET.parse(routes).getroot().findall("route"))
    if not expected_routes:
        raise ValueError("Routes XML has no <route> entries")
    public = required_file(args.public_checkpoint, "public TCP checkpoint")
    if file_sha256(public) != TCP_SHA256:
        raise ValueError("Public TCP checkpoint SHA-256 mismatch")
    checkpoints = {}
    details = {}
    for variant, path, channels in (("rgb3", args.rgb3_checkpoint, 3),
                                    ("rgb4", args.rgb4_checkpoint, 4)):
        if variant in args.variants:
            if path is None:
                parser.error(f"--{variant}-checkpoint is required for {variant}")
            checkpoints[variant] = required_file(path, f"{variant.upper()} checkpoint")
            details[variant] = checkpoint_details(checkpoints[variant], channels)
    segformer = None
    if "rgb4" in args.variants:
        if args.segformer_checkpoint is None:
            parser.error("--segformer-checkpoint is required for rgb4")
        segformer = required_file(args.segformer_checkpoint, "SegFormer checkpoint")
        if file_sha256(segformer) != SEGFORMER_SHA256:
            raise ValueError("SegFormer checkpoint SHA-256 mismatch")
    if ("rgb3" in details and "rgb4" in details
            and details["rgb3"]["index_sha256"] != details["rgb4"]["index_sha256"]):
        raise ValueError("RGB3 and RGB4 were trained on different route indexes")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Closed-loop evaluation requires a CUDA GPU")
    for module_name in ("carla", "cv2", "scipy", "torchvision", "transformers"):
        __import__(module_name)
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.out_root}")
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    base_info = {
        "routes": str(routes), "routes_sha256": file_sha256(routes),
        "expected_routes": expected_routes, "planner_type": args.planner_type,
        "bench2drive_commit": git_head(bench),
        "bench2drive_diff_sha256": git_diff_sha256(bench),
        "tcp_zoo_commit": zoo_commit,
        "agent_sha256": file_sha256(PROJECT_ROOT / "scripts/tcp_closed_loop_agent.py"),
        "runner_sha256": file_sha256(Path(__file__)),
        "torch_version": torch.__version__,
        "public_checkpoint_sha256": TCP_SHA256,
    }
    if segformer is not None:
        base_info["segformer_checkpoint_sha256"] = SEGFORMER_SHA256
    for variant, checkpoint in checkpoints.items():
        base_info[variant] = {**details[variant], "checkpoint_sha256": file_sha256(checkpoint)}
    (out_root / "experiment.json").write_text(json.dumps(base_info, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update({
        "CARLA_ROOT": str(carla), "CARLA_SERVER": str(carla / "CarlaUE4.sh"),
        "SCENARIO_RUNNER_ROOT": str(bench / "scenario_runner"),
        "LEADERBOARD_ROOT": str(bench / "leaderboard"),
        "CHALLENGE_TRACK_CODENAME": "SENSORS", "IS_BENCH2DRIVE": "True",
        "PLANNER_TYPE": args.planner_type, "TCP_ZOO_ROOT": str(zoo),
        "CUDA_VISIBLE_DEVICES": str(args.gpu_rank),
        "SDL_VIDEODRIVER": "dummy",
        "PYTHONPATH": os.pathsep.join(filter(None, (
            str(PROJECT_ROOT), str(zoo), str(bench), str(bench / "leaderboard"),
            str(bench / "scenario_runner"), str(carla / "PythonAPI"),
            str(carla / "PythonAPI/carla"), os.environ.get("PYTHONPATH", ""),
        ))),
    })

    for variant in args.variants:
        run_dir = out_root / variant
        run_dir.mkdir()
        agent_logs = run_dir / "agent_logs"
        agent_logs.mkdir()
        config = {"variant": variant, "public_checkpoint": str(public)}
        if variant != "public":
            config["trained_checkpoint"] = str(checkpoints[variant])
        if variant == "rgb4":
            assert segformer is not None
            config["segformer_checkpoint"] = str(segformer)
        config_path = run_dir / "agent_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        env["SAVE_PATH"] = str(agent_logs)
        env["ROUTES"] = str(routes)
        command = [sys.executable, str(evaluator),
                   "--routes", str(routes), "--repetitions", "1", "--track", "SENSORS",
                   "--agent", str(PROJECT_ROOT / "scripts/tcp_closed_loop_agent.py"),
                   "--agent-config", str(config_path),
                   "--checkpoint", str(run_dir / "checkpoint.json"),
                   "--debug-checkpoint", str(run_dir / "live_results.txt"),
                   "--port", str(args.port), "--traffic-manager-port", str(args.tm_port),
                   "--traffic-manager-seed", "42", "--gpu-rank", "0"]
        print(f"Running {variant}: {expected_routes} routes", flush=True)
        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=bench, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        (run_dir / "exit_code.txt").write_text(str(return_code), encoding="utf-8")
        checkpoint_path = run_dir / "checkpoint.json"
        if checkpoint_path.exists():
            summary = summarize_checkpoint(checkpoint_path, expected_routes)
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_comparison(out_root, args.variants)
            print(f"{variant}: {summary['recorded_routes']}/{expected_routes} route records", flush=True)
        if return_code != 0:
            raise SystemExit(f"{variant} evaluator exited {return_code}; see {run_dir / 'console.log'}")
        if not checkpoint_path.exists() or summary["recorded_routes"] != expected_routes:
            raise SystemExit(f"{variant} did not produce all route records")


if __name__ == "__main__":
    main()
