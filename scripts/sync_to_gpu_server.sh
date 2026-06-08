#!/usr/bin/env bash
set -euo pipefail

GPU_USER="${GPU_USER:-TODO_USER}"
GPU_HOST="${GPU_HOST:-TODO_HOST}"
GPU_PROJECT_DIR="${GPU_PROJECT_DIR:-~/SegformerTCP}"

echo "Syncing code/configs to ${GPU_USER}@${GPU_HOST}:${GPU_PROJECT_DIR}"
echo "Edit GPU_USER, GPU_HOST, and GPU_PROJECT_DIR before real use."

rsync -av \
  --exclude data/ \
  --exclude experiments/ \
  --exclude checkpoints/ \
  --exclude outputs/ \
  --exclude .git/ \
  ./ "${GPU_USER}@${GPU_HOST}:${GPU_PROJECT_DIR}/"
