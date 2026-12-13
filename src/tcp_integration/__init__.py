"""Adapters for connecting occlusion risk maps to TCP inputs."""

from .risk_map_adapter import build_tcp_4ch_input

__all__ = ["build_tcp_4ch_input"]
