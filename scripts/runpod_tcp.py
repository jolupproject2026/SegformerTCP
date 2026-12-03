"""One entry point for a teammate's RunPod: preflight, smoke, cache, train, resume."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TCP_COMMIT = "8a08b07883f10b7d83f6bf5dd475bda91a91c50a"
SEGFORMER_SHA = "23c790ffb73145a04e6858e473d4ca5a32d8bad6fe8fa2ab54a1ab9e453e026f"


def build_commands(stage, root, config, channels=4, device="cuda"):
    def cmd(script, *args):
        return [sys.executable, str(REPO / "scripts" / script), *map(str, args)]
    index = root / "data/indexes/index.json"
    smoke_index = root / "data/smoke_indexes/index.json"
    masks = root / "data/masks"
    smoke_masks = root / "data/smoke_masks"
    clips = root / "data/clips"
    if stage == "preflight":
        return [cmd("preflight_tcp_runpod.py", "--root", root, "--device", device,
                    "--channels", channels)]
    cache = lambda idx, out: cmd("cache_tcp_masks.py", "--index", idx, "--clips-root", clips,
                                "--checkpoint", root / "models/segformer_best_model.pt", "--out-dir", out, "--device", device)
    if stage == "cache":
        return [cache(index, masks)]
    common = ["--tcp-repo", root / "Bench2DriveZoo", "--tcp-checkpoint", root / "models/tcp_b2d.ckpt",
              "--clips-root", clips, "--device", device, "--channels", channels,
              "--batch-size", config["batch_size"], "--workers", config["workers"],
              "--lr", config["lr"], "--seed", config["seed"]]
    if config["amp"]:
        common.append("--amp")
    if stage == "smoke":
        out = root / f"results/smoke_rgb{channels}"
        commands = [cmd("create_tcp_smoke_index.py", "--index", index, "--out-dir", smoke_index.parent,
                        "--train-samples", config["smoke_train_samples"], "--val-samples", config["smoke_val_samples"])]
        if channels == 4:
            commands.append(cache(smoke_index, smoke_masks))
            common += ["--masks-root", smoke_masks]
        commands.append(cmd("train_tcp_4ch.py", *common, "--index", smoke_index, "--out-dir", out,
                            "--epochs", 1, "--max-train-batches", config["smoke_train_batches"],
                            "--max-val-batches", config["smoke_val_batches"]))
        return commands
    if stage not in ("train", "resume"):
        raise ValueError("Unknown stage")
    out = root / f"results/tcp_rgb{channels}"
    if channels == 4:
        common += ["--masks-root", masks]
    common += ["--index", index, "--out-dir", out, "--epochs", config["epochs"]]
    if stage == "resume":
        common += ["--resume", out / "last.pt"]
    return [cmd("train_tcp_4ch.py", *common)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "smoke", "cache", "train", "resume"))
    p.add_argument("--root", type=Path, default=Path("/workspace/tcp_run"))
    p.add_argument("--config", type=Path, default=REPO / "configs/tcp_runpod.json")
    p.add_argument("--channels", type=int, choices=(3, 4))
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, help="Total epochs, also when resuming")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    for key in ("epochs", "batch_size", "workers"):
        if getattr(a, key) is not None:
            config[key] = getattr(a, key)
    for command in build_commands(a.stage, a.root.resolve(), config, a.channels or config["channels"], a.device):
        print(shlex.join(command), flush=True)
        if not a.dry_run:
            subprocess.run(command, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
