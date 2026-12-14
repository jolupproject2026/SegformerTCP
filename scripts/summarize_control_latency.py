"""Summarize agent run_step times from a closed-loop evaluation backup."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100
    low = math.floor(index)
    high = math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="Directory containing public/rgb3/rgb4")
    args = parser.parse_args()
    print("model,routes,steps,mean_ms,median_ms,p95_ms,max_ms,"
          "mean_gpu_allocated_mib,peak_gpu_allocated_mib,"
          "mean_gpu_reserved_mib,peak_gpu_reserved_mib")
    for model in ("public", "rgb3", "rgb4"):
        files = sorted((args.run_root / model / "agent_logs").glob("*/controls.csv"))
        values = []
        gpu_allocated = []
        gpu_reserved = []
        gpu_peak_allocated = []
        gpu_peak_reserved = []
        for path in files:
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    value = float(row["agent_ms"])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid agent_ms in {path}")
                    values.append(value)
                    if row.get("gpu_allocated_mib"):
                        for key, destination in (
                            ("gpu_allocated_mib", gpu_allocated),
                            ("gpu_reserved_mib", gpu_reserved),
                            ("gpu_peak_allocated_mib", gpu_peak_allocated),
                            ("gpu_peak_reserved_mib", gpu_peak_reserved),
                        ):
                            memory = float(row[key])
                            if not math.isfinite(memory) or memory < 0:
                                raise ValueError(f"Invalid {key} in {path}")
                            destination.append(memory)
        if not values:
            raise ValueError(f"No control timing values for {model}")
        if gpu_allocated and len(gpu_allocated) != len(values):
            raise ValueError(f"Incomplete GPU memory samples for {model}")
        memory_columns = ("", "", "", "") if not gpu_allocated else (
            f"{statistics.fmean(gpu_allocated):.3f}", f"{max(gpu_peak_allocated):.3f}",
            f"{statistics.fmean(gpu_reserved):.3f}", f"{max(gpu_peak_reserved):.3f}",
        )
        print(
            f"{model},{len(files)},{len(values)},{statistics.fmean(values):.3f},"
            f"{statistics.median(values):.3f},{percentile(values, 95):.3f},{max(values):.3f},"
            + ",".join(memory_columns)
        )


if __name__ == "__main__":
    main()
