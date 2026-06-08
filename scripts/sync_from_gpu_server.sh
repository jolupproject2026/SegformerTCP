#!/usr/bin/env bash
set -euo pipefail

GPU_USER="${GPU_USER:-TODO_USER}"
GPU_HOST="${GPU_HOST:-TODO_HOST}"
GPU_PROJECT_DIR="${GPU_PROJECT_DIR:-~/SegformerTCP}"
LOCAL_RESULTS_DIR="${LOCAL_RESULTS_DIR:-experiments/from_gpu}"

mkdir -p "$LOCAL_RESULTS_DIR"

echo "Syncing selected results from ${GPU_USER}@${GPU_HOST}:${GPU_PROJECT_DIR}"
echo "Raw datasets are intentionally excluded. Edit paths before real use."

rsync -av \
  --include '*/' \
  --include 'control_log.csv' \
  --include 'collision_log.csv' \
  --include 'summary.json' \
  --include '*.txt' \
  --include '*.yaml' \
  --include '*.yml' \
  --exclude 'data/***' \
  --exclude '*.mp4' \
  --exclude '*.avi' \
  --exclude '*' \
  "${GPU_USER}@${GPU_HOST}:${GPU_PROJECT_DIR}/experiments/" "$LOCAL_RESULTS_DIR/"
