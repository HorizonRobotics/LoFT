#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ $# -eq 0 ]]; then
  echo "Usage: bash scripts/infer.sh {--images /path/to/frames | --video /path/to/video.mp4 [--fps 5]} [--checkpoint /path/to/checkpoint.pt] [options]" >&2
  exit 2
fi

exec python -m loft.infer \
  --checkpoint "${ROOT_DIR}/checkpoint.pt" \
  --output-dir "${ROOT_DIR}/outputs/infer" \
  "$@"
