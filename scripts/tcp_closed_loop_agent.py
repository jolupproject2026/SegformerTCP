"""Bench2Drive TCP agent with selectable public or fine-tuned RGB/RGB+mask weights.

Loaded by the official Bench2Drive leaderboard evaluator. Route planning and
vehicle control remain in the pinned upstream TCP agent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
ZOO_ROOT = Path(os.environ["TCP_ZOO_ROOT"]).resolve()
sys.path.insert(0, str(ZOO_ROOT))

from team_code.tcp_b2d_agent import TCPAgent  # noqa: E402
from src.blindspot.segformer_risk import load_checkpoint, model_from_checkpoint  # noqa: E402
from src.tcp_agent.modified_tcp_4ch import convert_tcp_first_conv_to_4ch  # noqa: E402
from src.tcp_integration.bench2drive_runtime import (  # noqa: E402
    TCP_SHA256,
    align_front_mask,
)

SEGFORMER_SHA256 = "23c790ffb73145a04e6858e473d4ca5a32d8bad6fe8fa2ab54a1ab9e453e026f"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_entry_point():
    return "TCPClosedLoopAgent"


class TCPClosedLoopAgent(TCPAgent):
    def setup(self, path_to_conf_file):
        config_path, sep, route_name = path_to_conf_file.partition("+")
        if not sep or not route_name:
            raise ValueError("Bench2Drive must append the route name to agent config")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        variant = config["variant"]
        if variant not in {"public", "rgb3", "rgb4"}:
            raise ValueError(f"Unknown TCP variant: {variant}")
        public = Path(config["public_checkpoint"]).resolve()
        if _sha256(public) != TCP_SHA256:
            raise ValueError("Public TCP checkpoint SHA-256 mismatch")
        self.variant = variant
        self._mask_tensor = None
        self.segformer = None

        # Upstream TCP constructs a ResNet before loading the complete public
        # checkpoint. Prevent an unnecessary ImageNet download on a fresh Pod.
        import TCP.model as tcp_model

        original_resnet34 = tcp_model.resnet34
        with patch.object(tcp_model, "resnet34", lambda **kwargs: original_resnet34(pretrained=False)):
            super().setup(str(public) + "+" + route_name)

        if variant != "public":
            trained = torch.load(config["trained_checkpoint"], map_location="cpu", weights_only=True)
            if trained.get("format") != "tcp_finetune_v1":
                raise ValueError("Unsupported fine-tuned TCP checkpoint")
            expected_channels = 4 if variant == "rgb4" else 3
            if trained["config"]["channels"] != expected_channels:
                raise ValueError("Checkpoint channel count does not match variant")
            if trained["config"].get("public_tcp_sha256") != TCP_SHA256:
                raise ValueError("Fine-tuned checkpoint has a different public TCP source")
            if variant == "rgb4":
                convert_tcp_first_conv_to_4ch(self.net, "perception.conv1")
            self.net.load_state_dict(trained["model_state_dict"], strict=True)
            self.net.cuda().eval()

        if variant == "rgb4":
            segformer_path = Path(config["segformer_checkpoint"]).resolve()
            expected_segformer_sha256 = config.get("segformer_checkpoint_sha256", SEGFORMER_SHA256)
            if _sha256(segformer_path) != expected_segformer_sha256:
                raise ValueError("SegFormer checkpoint SHA-256 mismatch")
            self.segformer, name = model_from_checkpoint(load_checkpoint(segformer_path))
            if name != "segformer":
                raise ValueError("The fourth channel requires the trained SegFormer")
            self.segformer.cuda().eval()
            rgb_transform = self._im_transform

            def rgb_and_mask_transform(rgb):
                if self._mask_tensor is None:
                    raise RuntimeError("No aligned mask for this CARLA frame")
                rgb_tensor = rgb_transform(rgb).cuda()
                return torch.cat((rgb_tensor, self._mask_tensor), dim=0)

            self._im_transform = rgb_and_mask_transform

        # Include the resident models in each route's memory baseline while
        # measuring transient allocations during driving from this point on.
        torch.cuda.reset_peak_memory_stats()

        print(f"TCP evaluation variant={variant} route={route_name}", flush=True)

    @torch.no_grad()
    def tick(self, input_data):
        result = super().tick(input_data)
        if self.variant == "rgb4":
            # Upstream tick supplies the raw front RGB image. Its panorama is
            # already cropped/resized to 256x900 for the TCP image transform.
            front = torch.from_numpy(result["rgb_front"].copy()).permute(2, 0, 1)
            front = front.unsqueeze(0).to(device="cuda", dtype=torch.float32).div_(255.0)
            mask = self.segformer(front).sigmoid()
            self._mask_tensor = align_front_mask(mask).squeeze(0)
        return result

    def run_step(self, input_data, timestamp):
        started = time.perf_counter()
        control = super().run_step(input_data, timestamp)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        gpu_allocated_mib = torch.cuda.memory_allocated() / (1024 * 1024)
        gpu_reserved_mib = torch.cuda.memory_reserved() / (1024 * 1024)
        gpu_peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
        gpu_peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
        if self.save_path is not None:
            path = self.save_path / "controls.csv"
            is_new = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if is_new:
                    writer.writerow(("step", "timestamp", "steer", "throttle", "brake", "agent_ms",
                                     "gpu_allocated_mib", "gpu_reserved_mib",
                                     "gpu_peak_allocated_mib", "gpu_peak_reserved_mib"))
                writer.writerow((self.step, timestamp, float(control.steer),
                                 float(control.throttle), float(control.brake), elapsed_ms,
                                 gpu_allocated_mib, gpu_reserved_mib,
                                 gpu_peak_allocated_mib, gpu_peak_reserved_mib))
        return control

    def save(self, tick_data):
        # The official agent saves three full-resolution images every tick.
        # Keep only its per-tick metric information and our control log.
        if self.save_path is not None:
            with (self.save_path / "metric_info.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": self.step,
                                         "metric_info": self.metric_info[self.step]},
                                        default=str) + "\n")

    def destroy(self):
        self.segformer = None
        super().destroy()
