"""Experiment metric helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DrivingSummary:
    frames: int
    collisions: int
    lane_invasions: int
    average_speed: float
    average_blindspot_risk: float | None = None


def summarize_rows(rows: list[dict[str, str]]) -> DrivingSummary:
    """Summarize rows loaded from `ExperimentLogger` CSV output."""
    frames = len(rows)
    if frames == 0:
        return DrivingSummary(0, 0, 0, 0.0, None)

    collisions = sum(int(row.get("collision") or 0) for row in rows)
    lane_invasions = sum(int(row.get("lane_invasion") or 0) for row in rows)
    speeds = [float(row.get("speed") or 0.0) for row in rows]
    risks = [float(row["blindspot_risk"]) for row in rows if row.get("blindspot_risk") not in ("", None)]

    return DrivingSummary(
        frames=frames,
        collisions=collisions,
        lane_invasions=lane_invasions,
        average_speed=sum(speeds) / frames,
        average_blindspot_risk=(sum(risks) / len(risks)) if risks else None,
    )
