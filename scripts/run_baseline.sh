#!/usr/bin/env bash
set -euo pipefail

python -m src.experiment.run_baseline --config configs/tcp_baseline.yaml "$@"
