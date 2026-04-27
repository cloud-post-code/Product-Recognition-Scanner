#!/usr/bin/env bash
# Verify 1K holdout + evaluate Stage 3 checkpoint (per-keyword breakdown).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
python3 scripts/holdout/verify_holdout_1k.py
python3 -m dinov2_finetune.evaluate \
  --checkpoint dinov2_finetune/runs/20260420_052904__stage3/checkpoint.pt \
  --config dinov2_finetune/configs/stage3_lora.yaml \
  --dataset_path etsy_image_pairs_holdout_1k \
  --per_keyword
