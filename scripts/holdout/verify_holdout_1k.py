#!/usr/bin/env python3
"""Verify holdout row count, disjoint listing_ids vs main dataset, keyword_seed spread."""
from __future__ import annotations

import os
import sys
from collections import Counter

from datasets import load_from_disk


def main() -> None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    holdout_dir = os.path.join(root, "etsy_image_pairs_holdout_1k")
    main_dir = os.path.join(root, "etsy_image_pairs")
    target = 1000

    if not os.path.isdir(holdout_dir):
        print(
            f"Missing {holdout_dir}; run scripts/holdout/build_holdout_1k.sh with Etsy credentials.",
            file=sys.stderr,
        )
        sys.exit(1)

    ho = load_from_disk(holdout_dir)
    n = len(ho)
    if n != target:
        print(f"Expected {target} rows, got {n}", file=sys.stderr)
        sys.exit(1)

    main_ds = load_from_disk(main_dir)
    main_ids = {int(x) for x in main_ds["listing_id"]}
    ho_ids = {int(x) for x in ho["listing_id"]}
    overlap = main_ids & ho_ids
    if overlap:
        print(
            f"Overlap with main dataset listing_ids: {len(overlap)} (example: {next(iter(overlap))})",
            file=sys.stderr,
        )
        sys.exit(1)

    if len(ho_ids) != n:
        print("Duplicate listing_id in holdout", file=sys.stderr)
        sys.exit(1)

    if "keyword_seed" in ho.column_names:
        c = Counter(str(x) for x in ho["keyword_seed"])
        print(
            f"OK: {n} pairs, {len(c)} distinct keyword_seed values, min={min(c.values())} max={max(c.values())}"
        )
    else:
        print(f"OK: {n} pairs, disjoint from main ({len(main_ids)} ids)")


if __name__ == "__main__":
    main()
