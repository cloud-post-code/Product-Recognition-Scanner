#!/usr/bin/env bash
# Verify 1K holdout + evaluate Stage 3 checkpoint (per-keyword breakdown).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
python3 scripts/holdout/verify_holdout_1k.py
python3 -m dinov2_finetune.evaluate \
  --checkpoint models/stage3_lora/checkpoint.pt \
  --config dinov2_finetune/configs/stage3_lora.yaml \
  --dataset_path data/datasets/etsy_image_pairs_holdout_1k \
  --per_keyword
