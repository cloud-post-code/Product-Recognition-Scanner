#!/usr/bin/env bash
# Build a 5K-pair weak-cue dataset from a diverse subset of 22 keyword seeds.
# Excludes listing_ids from main dataset, original holdout, and all 10 extra holdout batches.
# Requires: ETSY_KEYSTRING, ETSY_SHARED_SECRET
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export ETSY_TARGET_PAIRS="${ETSY_TARGET_PAIRS:-5000}"
export ETSY_OUTPUT_DIR="${ETSY_OUTPUT_DIR:-$ROOT/data/datasets/etsy_image_pairs_weakcats_5k}"
export ETSY_BALANCED_KEYWORDS="${ETSY_BALANCED_KEYWORDS:-1}"
export ETSY_CHECKPOINT_EVERY="${ETSY_CHECKPOINT_EVERY:-100}"
export ETSY_RESUME="${ETSY_RESUME:-1}"
export ETSY_KEYWORD_SUBSET="${ETSY_KEYWORD_SUBSET:-ceramic mug,linen throw,vintage brooch,soy candle,sterling silver ring,handmade pottery,wooden spoon,leather wallet,glass pendant,knit scarf,beaded necklace,clay earrings,silk scarf,terracotta planter,resin coaster,felt ornament,concrete planter,hand carved bowl,pressed flower,vintage postcard lot,artisan soap,brass candlestick}"

EXCLUDE="$ROOT/etsy_image_pairs,$ROOT/etsy_image_pairs_holdout_1k"
for i in 01 02 03 04 05 06 07 08 09 10; do
  EXCLUDE="$EXCLUDE,$ROOT/etsy_image_pairs_holdout_1k_batch${i}"
done
export ETSY_EXCLUDE_DATASET_DIR="${ETSY_EXCLUDE_DATASET_DIR:-$EXCLUDE}"

echo "Building weak-category dataset at: $ETSY_OUTPUT_DIR"
echo "Target pairs: $ETSY_TARGET_PAIRS"
echo "Balanced keywords: $ETSY_BALANCED_KEYWORDS"
python3 build_dataset.py
