#!/usr/bin/env bash
set -euo pipefail

CARLA_ROOT="${CARLA_ROOT:-$HOME/carla}"
CARLA_BINARY="${CARLA_BINARY:-$CARLA_ROOT/CarlaUE4.sh}"

if [[ ! -x "$CARLA_BINARY" ]]; then
  echo "CARLA binary not found or not executable: $CARLA_BINARY" >&2
  echo "Set CARLA_ROOT or CARLA_BINARY before running this script." >&2
  exit 1
fi

"$CARLA_BINARY" -RenderOffScreen -nosound "$@"
