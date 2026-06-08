"""Wrapper boundary for the original TCP implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TCPRuntimeConfig:
    checkpoint_path: str
    config_path: str | None = None
    device: str = "cuda"


class TCPWrapper:
    """Placeholder boundary around the upstream TCP agent.

    TODO: Import the real TCP model and agent classes once the TCP repository is
    vendored, installed, or added as a submodule.
    """

    def __init__(self, runtime_config: TCPRuntimeConfig):
        self.runtime_config = runtime_config
        self.model: Any | None = None

    def load(self) -> None:
        raise NotImplementedError("Connect this method to the original TCP checkpoint/model loader.")

    def predict_control(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Connect this method to the original TCP control inference API.")
