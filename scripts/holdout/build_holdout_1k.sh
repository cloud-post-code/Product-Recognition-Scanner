#!/usr/bin/env bash
# Build a 1K-pair holdout disjoint from existing `etsy_image_pairs/` (same schema).
# Requires: ETSY_KEYSTRING, ETSY_SHARED_SECRET
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export ETSY_TARGET_PAIRS="${ETSY_TARGET_PAIRS:-1000}"
export ETSY_OUTPUT_DIR="${ETSY_OUTPUT_DIR:-etsy_image_pairs_holdout_1k}"
export ETSY_EXCLUDE_DATASET_DIR="${ETSY_EXCLUDE_DATASET_DIR:-etsy_image_pairs}"
export ETSY_BALANCED_KEYWORDS="${ETSY_BALANCED_KEYWORDS:-1}"
export ETSY_CHECKPOINT_EVERY="${ETSY_CHECKPOINT_EVERY:-100}"
export ETSY_RESUME="${ETSY_RESUME:-1}"
python3 build_dataset.py
