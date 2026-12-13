"""Shared SegFormer risk model and self-contained checkpoint loading.

Public input: RGB float tensors in [0, 1], Bx3xHxW.
Public output: unnormalized risk logits, Bx1xHxW at the input resolution.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_PRETRAINED = "nvidia/segformer-b0-finetuned-ade-512-512"
DEFAULT_IMAGE_SIZE = (288, 512)


def resize_rgb(images, size):
    if tuple(images.shape[-2:]) == tuple(size):
        return images
    return F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)


class DummyOcclusionCNN(nn.Module):
    """Legacy backend, retained only for existing dummy checkpoints."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1),
        )

    def forward(self, pixel_values):
        return self.net(pixel_values)


class SegformerRiskModel(nn.Module):
    def __init__(self, network, image_size=DEFAULT_IMAGE_SIZE,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        if network.config.num_labels != 1:
            raise ValueError("Risk model requires exactly one output channel.")
        if len(image_size) != 2 or min(image_size) < 32:
            raise ValueError("image_size must be (height, width), both >= 32.")
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ValueError("Expected three normalization means and positive standard deviations.")
        self.network = network
        self.image_size = tuple(image_size)
        self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, pixel_values):
        output_size = pixel_values.shape[-2:]
        pixels = resize_rgb(pixel_values, self.image_size)
        pixels = (pixels - self.mean) / self.std
        # Do not pass soft risk maps as HF semantic class-index labels.
        logits = self.network(pixel_values=pixels).logits
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)

    def checkpoint_metadata(self):
        return {
            "architecture": self.network.config.to_dict(),
            "preprocessing": {
                "image_size": list(self.image_size),
                "mean": self.mean.flatten().tolist(),
                "std": self.std.flatten().tolist(),
            },
        }


def create_model(model_name="segformer", pretrained=DEFAULT_PRETRAINED,
                 image_size=DEFAULT_IMAGE_SIZE, from_scratch=False):
    if model_name == "dummy":
        return DummyOcclusionCNN()
    if model_name != "segformer":
        raise ValueError(f"Unknown model: {model_name}")
    from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

    if from_scratch:
        return SegformerRiskModel(
            SegformerForSemanticSegmentation(SegformerConfig(num_labels=1)), image_size,
        )
    processor = SegformerImageProcessor.from_pretrained(pretrained)
    network = SegformerForSemanticSegmentation.from_pretrained(
        pretrained, num_labels=1, ignore_mismatched_sizes=True,
        id2label={0: "occlusion_risk"}, label2id={"occlusion_risk": 0},
    )
    return SegformerRiskModel(network, image_size, processor.image_mean, processor.image_std)


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")
    return checkpoint


def model_from_checkpoint(checkpoint):
    name = checkpoint.get("model", checkpoint.get("config", {}).get("model", "dummy"))
    if name == "segformer":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if "architecture" not in checkpoint or "preprocessing" not in checkpoint:
            raise ValueError("SegFormer checkpoint lacks architecture/preprocessing metadata.")
        network = SegformerForSemanticSegmentation(SegformerConfig.from_dict(checkpoint["architecture"]))
        model = SegformerRiskModel(network, **checkpoint["preprocessing"])
    else:
        model = create_model(name)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model, name
