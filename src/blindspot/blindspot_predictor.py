"""SegFormer-based blindspot predictor skeleton."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class BlindspotPredictorConfig:
    model_name: str = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
    hidden_size: int = 256


class BlindspotPredictor(nn.Module):
    """Predict a 1-channel blindspot/risk score map from RGB input.

    TODO: Replace the simple projection head with the final supervised target
    definition after CARLA labels are fixed.
    """

    def __init__(self, config: BlindspotPredictorConfig | None = None):
        super().__init__()
        from transformers import SegformerModel

        self.config = config or BlindspotPredictorConfig()
        self.backbone = SegformerModel.from_pretrained(self.config.model_name)
        self.head = nn.Conv2d(self.config.hidden_size, 1, kernel_size=1)

    def forward(self, rgb: Tensor) -> Tensor:
        outputs = self.backbone(rgb)
        features = outputs.last_hidden_state
        risk = torch.sigmoid(self.head(features))
        return risk
