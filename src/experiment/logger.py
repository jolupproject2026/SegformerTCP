"""CSV experiment logger."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """Append frame-level driving metrics to a CSV file."""

    fieldnames = [
        "frame",
        "timestamp",
        "steer",
        "throttle",
        "brake",
        "speed",
        "collision",
        "lane_invasion",
        "blindspot_risk",
    ]

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        self._writer.writeheader()

    def log_frame(
        self,
        frame: int,
        timestamp: float,
        steer: float,
        throttle: float,
        brake: float,
        speed: float,
        collision: bool = False,
        lane_invasion: bool = False,
        blindspot_risk: float | None = None,
        **extra: Any,
    ) -> None:
        row = {
            "frame": frame,
            "timestamp": timestamp,
            "steer": steer,
            "throttle": throttle,
            "brake": brake,
            "speed": speed,
            "collision": int(collision),
            "lane_invasion": int(lane_invasion),
            "blindspot_risk": "" if blindspot_risk is None else blindspot_risk,
        }
        row.update({key: value for key, value in extra.items() if key in self.fieldnames})
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "ExperimentLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
