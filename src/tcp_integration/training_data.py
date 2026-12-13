"""Public TCP route shards with cached, camera-aligned SegFormer predictions."""
from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from src.tcp_integration.bench2drive_runtime import normalize_tcp_rgb


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path):
    with Image.open(path) as image:
        if image.size != (1600, 900) or image.mode != "RGB":
            raise ValueError(f"Expected RGB 1600x900: {path}")
        return np.array(image)


def training_rgb(left, front, right):
    # JPEGs are already stored in the dataset; do not JPEG-compress them again.
    panorama = np.concatenate((left[:, :1400], front[:, 200:1400], right[:, 200:]), axis=1)
    pixels = torch.from_numpy(panorama).permute(2, 0, 1)[None].float()
    pixels = F.interpolate(pixels, size=(256, 900), mode="bilinear", align_corners=False)
    return normalize_tcp_rgb(pixels.to(torch.uint8).float() / 255.)[0]


def local_points(x, y, theta, points):
    angle = float(theta) - np.pi / 2
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return ((np.asarray(points, dtype=np.float64) - [x, y]) @ rotation.T).astype(np.float32)


def read_mask(path, expected_source_sha=None):
    with np.load(path, allow_pickle=False) as saved:
        mask = saved["mask"].astype(np.float32)
        source_sha = str(saved["source_sha256"].item())
    if mask.shape != (256, 900) or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError(f"Invalid predicted mask: {path}")
    if expected_source_sha is not None and source_sha != expected_source_sha:
        raise ValueError(f"Prediction belongs to a different image: {path}")
    return mask


class TCPTrainingDataset(Dataset):
    def __init__(self, index_path, split, clips_root=None, masks_root=None, channels=4):
        if split not in ("train", "val", "test") or channels not in (3, 4):
            raise ValueError("Invalid split/channels")
        self.index_path = Path(index_path)
        metadata = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.clips_root = Path(clips_root or metadata["clips_root"])
        self.masks_root = Path(masks_root) if masks_root else None
        self.channels = channels
        self.shards = [r for r in metadata["shards"] if r["split"] == split]
        if not self.shards or any(r["samples"] <= 0 for r in self.shards):
            raise ValueError(f"Empty/invalid {split} index")
        routes = [r["route"] for r in metadata["shards"]]
        if len(routes) != len(set(routes)):
            raise ValueError("Route repeated across index splits")
        self.ends = np.cumsum([r["samples"] for r in self.shards]).tolist()
        self.cache = OrderedDict()
        if channels == 4:
            if self.masks_root is None:
                raise ValueError("4-channel training requires predicted masks")
            provenance = json.loads((self.masks_root / "metadata.json").read_text())
            if provenance["index_sha256"] != file_sha256(self.index_path):
                raise ValueError("Mask/index provenance mismatch")
            # Fail before a long GPU run if generation did not complete.
            complete = json.loads((self.masks_root / "complete.json").read_text())
            if complete["metadata_sha256"] != file_sha256(self.masks_root / "metadata.json"):
                raise ValueError("Mask completion/provenance mismatch")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_id = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[shard_id - 1] if shard_id else 0)
        entry = self.shards[shard_id]
        if shard_id not in self.cache:
            path = self.index_path.parent / entry["path"]
            if file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Index shard changed: {path}")
            # Our own public-format dictionaries, never arbitrary downloaded pickle.
            self.cache[shard_id] = np.load(path, allow_pickle=True).item()
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard_id)
        d = self.cache[shard_id]
        stem = Path(d["front_img"][offset][0]).stem
        route = self.clips_root / entry["route"]
        paths = {c: route / "camera" / ("rgb_" + c) / (stem + ".jpg")
                 for c in ("front", "front_left", "front_right")}
        rgb = training_rgb(load_rgb(paths["front_left"]), load_rgb(paths["front"]), load_rgb(paths["front_right"]))
        if self.channels == 4:
            mask = read_mask(self.masks_root / entry["route"] / (stem + ".npz"), file_sha256(paths["front"]))
            rgb = torch.cat((rgb, torch.from_numpy(mask)[None]), dim=0)
        x, y, theta = (d[k][offset][0] for k in ("input_x", "input_y", "input_theta"))
        waypoints = local_points(x, y, theta, list(zip(d["future_x"][offset], d["future_y"][offset])))
        target = local_points(x, y, theta, [[d["x_target"][offset], d["y_target"][offset]]])[0]
        command = int(d["target_command"][offset])
        command = 4 if command < 0 else command
        if not 1 <= command <= 6:
            raise ValueError(f"Invalid command: {command}")
        result = {"front_img": rgb, "target_point": torch.from_numpy(target),
                  "waypoints": torch.from_numpy(waypoints),
                  "target_command": F.one_hot(torch.tensor(command - 1), 6).float()}
        for key in ("speed", "value", "feature", "action", "future_feature"):
            result[key] = torch.as_tensor(np.asarray(d[key][offset]), dtype=torch.float32)
        for key in ("action_index", "future_action_index"):
            result[key] = torch.as_tensor(np.asarray(d[key][offset]), dtype=torch.long)
        return result


class RouteBatchSampler(Sampler):
    """Shuffle routes and their samples, keeping batches local for bounded shard I/O."""
    def __init__(self, dataset, batch_size, shuffle=True, seed=42):
        if batch_size < 1:
            raise ValueError("Positive batch size required")
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return sum((r["samples"] + self.batch_size - 1) // self.batch_size for r in self.dataset.shards)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        routes = list(range(len(self.dataset.shards)))
        if self.shuffle:
            rng.shuffle(routes)
        for route in routes:
            start = self.dataset.ends[route - 1] if route else 0
            indices = list(range(start, self.dataset.ends[route]))
            if self.shuffle:
                rng.shuffle(indices)
            for offset in range(0, len(indices), self.batch_size):
                yield indices[offset:offset + self.batch_size]
