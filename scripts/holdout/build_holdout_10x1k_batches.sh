#!/usr/bin/env bash
# Build ten disjoint 1K-pair Etsy datasets (balanced keyword round-robin like build_holdout_1k.sh).
# Each batch excludes: main train set, original holdout, and all previously numbered batches.
#
# Requires: ETSY_KEYSTRING, ETSY_SHARED_SECRET
# Recommends: existing etsy_image_pairs/ and etsy_image_pairs_holdout_1k/ (warns if holdout missing)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MAIN="$ROOT/etsy_image_pairs"
HOLD="$ROOT/etsy_image_pairs_holdout_1k"
if [ ! -d "$MAIN" ]; then
  echo "Missing $MAIN — build the main dataset first." >&2
  exit 1
fi
if [ ! -d "$HOLD" ]; then
  echo "Warning: $HOLD not found — batches are only excluded against the main set; add the holdout later or build it first for strict disjointness." >&2
  EXCLUDE="$MAIN"
else
  EXCLUDE="$MAIN,$HOLD"
fi

export ETSY_TARGET_PAIRS="${ETSY_TARGET_PAIRS:-1000}"
export ETSY_BALANCED_KEYWORDS="${ETSY_BALANCED_KEYWORDS:-1}"
export ETSY_CHECKPOINT_EVERY="${ETSY_CHECKPOINT_EVERY:-100}"
export ETSY_RESUME="${ETSY_RESUME:-1}"

for i in 01 02 03 04 05 06 07 08 09 10; do
  OUT="etsy_image_pairs_holdout_1k_batch${i}"
  export ETSY_OUTPUT_DIR="$ROOT/$OUT"
  export ETSY_EXCLUDE_DATASET_DIR="$EXCLUDE"
  echo "========== Building $OUT (exclude list length: $(echo "$EXCLUDE" | tr ',' '\n' | wc -l | tr -d ' ') roots) =========="
  python3 build_dataset.py
  EXCLUDE="$EXCLUDE,$ROOT/$OUT"
done

echo "Done. Run: python3 scripts/holdout/verify_holdout_batches.py"
echo "Then: ./scripts/holdout/eval_holdout_batches.sh  (optional checkpoint/config args — see script header)"
