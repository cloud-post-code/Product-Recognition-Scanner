#!/usr/bin/env bash
# Evaluate a checkpoint on each existing etsy_image_pairs_holdout_1k_batchNN dataset.
# Usage:
#   ./scripts/holdout/eval_holdout_batches.sh
#   ./scripts/holdout/eval_holdout_batches.sh path/to/checkpoint.pt dinov2_finetune/configs/stage4_hardneg.yaml
#
# Logs: logs/holdout_batch_evals/batchNN.log
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CKPT="${1:-models/stage4_hardneg/checkpoint.pt}"
CFG="${2:-dinov2_finetune/configs/stage4_hardneg.yaml}"
OUTDIR="$ROOT/logs/holdout_batch_evals"
mkdir -p "$OUTDIR"

for i in 01 02 03 04 05 06 07 08 09 10; do
  D="data/datasets/etsy_image_pairs_holdout_1k_batch${i}"
  if [ ! -f "$D/dataset_info.json" ]; then
    echo "Skip $D (not found)"
    continue
  fi
  echo "========== $D =========="
  python3 -m dinov2_finetune.evaluate \
    --checkpoint "$CKPT" \
    --config "$CFG" \
    --dataset_path "$D" \
    --per_keyword 2>&1 | tee "$OUTDIR/batch${i}.log"
done

echo "Wrote logs under $OUTDIR"
