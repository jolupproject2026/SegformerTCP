#!/usr/bin/env bash
set -Eeuo pipefail
# Run inside the cloned repository. Everything persistent lives under /workspace.
ROOT="${1:-/workspace/tcp_run}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCH_CUDA_WHEEL="${TORCH_CUDA_WHEEL:-cu124}"
case "$TORCH_CUDA_WHEEL" in
  cu124|cu126) ;;
  *) echo 'TORCH_CUDA_WHEEL must be cu124 or cu126' >&2; exit 2 ;;
esac
for command in python3 git curl; do command -v "$command" >/dev/null; done
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use a Python 3.10-3.12 Pod template"'
mkdir -p "$ROOT/models" "$ROOT/data" "$ROOT/results" "$ROOT/logs"
if [[ ! -d "$ROOT/.venv" ]]; then python3 -m venv "$ROOT/.venv"; fi
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.6.0 --index-url "https://download.pytorch.org/whl/$TORCH_CUDA_WHEEL"
"$PY" -m pip install -r "$REPO/requirements-tcp-training.txt"
UPSTREAM="$ROOT/Bench2DriveZoo"
COMMIT=8a08b07883f10b7d83f6bf5dd475bda91a91c50a
if [[ ! -d "$UPSTREAM" ]]; then
  git clone --single-branch --branch tcp/admlp https://github.com/Thinklab-SJTU/Bench2DriveZoo.git "$UPSTREAM"
fi
if [[ -n "$(git -C "$UPSTREAM" status --porcelain)" ]]; then
  echo 'Upstream checkout has local edits; use a clean TCP checkout.' >&2
  exit 1
fi
git -C "$UPSTREAM" checkout --detach "$COMMIT"
TCP="$ROOT/models/tcp_b2d.ckpt"
if [[ ! -f "$TCP" ]]; then
  curl --fail --location --retry 3 -o "$TCP.download" https://huggingface.co/rethinklab/Bench2DriveZoo/resolve/main/tcp_b2d.ckpt
  "$PY" -c 'import hashlib,sys; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()=="e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe", "TCP checksum mismatch"' "$TCP.download"
  mv -- "$TCP.download" "$TCP"
fi
"$PY" -c 'import hashlib,sys,torch; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()=="e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe"; assert torch.cuda.is_available(), "CUDA not available"; print(torch.__version__,torch.cuda.get_device_name(0))' "$TCP"
echo "Setup complete. Python: $PY"
echo 'Provide data/indexes and data/clips before preflight; RGB4 additionally needs models/segformer_best_model.pt.'
