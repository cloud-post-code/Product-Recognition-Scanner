#!/usr/bin/env bash
set -euo pipefail
# Merge holdout_1k + ten batch dirs into a single HF dataset. See scripts/holdout/merge_all_holdouts.py
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$ROOT/scripts/holdout/merge_all_holdouts.py" "$@"
