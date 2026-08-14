"""Lightweight latency and memory profiling helpers."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch


class CSVLogger:
    """Append profile rows to a CSV file."""

    columns = [
        "timestamp",
        "stage",
        "latency_ms",
        "memory_mb",
        "device",
        "input_shape",
        "note",
    ]

    def __init__(self, csv_path: Union[str, Path]) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def log(
        self,
        stage: str,
        latency_ms: float,
        memory_mb: float,
        device: str,
        input_shape: str = "",
        note: str = "",
    ) -> None:
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "latency_ms": f"{latency_ms:.6f}",
            "memory_mb": f"{memory_mb:.6f}",
            "device": device,
            "input_shape": input_shape,
            "note": note,
        }
        self.log_row(row)

    def log_row(self, row: Dict[str, Any]) -> None:
        csv_row = {column: row.get(column, "") for column in self.columns}
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writerow(csv_row)

    def _ensure_header(self) -> None:
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            return

        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()


class ProfileBlock:
    """Context manager that records elapsed time and optional CUDA memory.

    Use it around SegFormer forward, TCP forward, or a full pipeline block:

    with ProfileBlock("segformer_forward", device=device, logger=logger):
        ...

    The measurement is written in __exit__, so latency is logged even when the
    profiled block raises an exception. The exception is not suppressed.
    """

    def __init__(
        self,
        stage: str,
        device: Optional[Union[str, torch.device]] = None,
        logger: Optional[CSVLogger] = None,
        input_shape: Any = "",
        note: str = "",
    ) -> None:
        self.stage = stage
        self.device = _normalize_device(device)
        self.logger = logger
        self.input_shape = _shape_to_str(input_shape)
        self.note = note
        self.start_time = 0.0
        self.latency_ms = 0.0
        self.memory_mb = 0.0

    def __enter__(self) -> "ProfileBlock":
        if _should_use_cuda(self.device):
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if _should_use_cuda(self.device):
            torch.cuda.synchronize(self.device)

        end_time = time.perf_counter()
        self.latency_ms = (end_time - self.start_time) * 1000.0
        self.memory_mb = _cuda_peak_memory_mb(self.device)

        note = self.note
        if exc_type is not None:
            exc_name = getattr(exc_type, "__name__", str(exc_type))
            note = f"{note}; exception={exc_name}" if note else f"exception={exc_name}"

        if self.logger is not None:
            self.logger.log(
                stage=self.stage,
                latency_ms=self.latency_ms,
                memory_mb=self.memory_mb,
                device=str(self.device),
                input_shape=self.input_shape,
                note=note,
            )

        return False


def _normalize_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _should_use_cuda(device: torch.device) -> bool:
    return torch.cuda.is_available() and device.type == "cuda"


def _cuda_peak_memory_mb(device: torch.device) -> float:
    if not _should_use_cuda(device):
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))


def _shape_to_str(input_shape: Any) -> str:
    if input_shape in (None, ""):
        return ""
    if hasattr(input_shape, "shape"):
        return "x".join(str(dim) for dim in input_shape.shape)
    if isinstance(input_shape, (list, tuple)):
        return "x".join(str(dim) for dim in input_shape)
    return str(input_shape)
