#!/usr/bin/env bash
set -euo pipefail

python -m src.experiment.run_blindspot_4ch --config configs/tcp_4ch.yaml "$@"
