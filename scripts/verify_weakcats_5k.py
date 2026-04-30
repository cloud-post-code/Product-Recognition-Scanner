#!/usr/bin/env python3
"""Verify weak-cats 5K row count, allowlisted keyword_seed values, and disjoint listing_ids."""
from __future__ import annotations

import os
import sys
from collections import Counter

from datasets import load_from_disk

TARGET = 5000
ALLOWED_KEYWORDS = {
    "ceramic mug",
    "linen throw",
    "vintage brooch",
    "soy candle",
    "sterling silver ring",
    "handmade pottery",
    "wooden spoon",
    "leather wallet",
    "glass pendant",
    "knit scarf",
    "beaded necklace",
    "clay earrings",
    "silk scarf",
    "terracotta planter",
    "resin coaster",
    "felt ornament",
    "concrete planter",
    "hand carved bowl",
    "pressed flower",
    "vintage postcard lot",
    "artisan soap",
    "brass candlestick",
}


def _load_listing_ids(path: str) -> set[int]:
    if not os.path.isdir(path):
        return set()
    ds = load_from_disk(path)
    if "listing_id" not in ds.column_names:
        return set()
    return {int(x) for x in ds["listing_id"]}


def main() -> None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    weak_dir = os.path.join(root, "data", "datasets", "etsy_image_pairs_weakcats_5k")
    if not os.path.isdir(weak_dir):
        print(f"Missing {weak_dir}; run ./scripts/build_weakcats_5k.sh first.", file=sys.stderr)
        sys.exit(1)

    ds = load_from_disk(weak_dir)
    n = len(ds)
    if n != TARGET:
        print(f"Expected {TARGET} rows, got {n}", file=sys.stderr)
        sys.exit(1)

    ids = {int(x) for x in ds["listing_id"]}
    if len(ids) != n:
        print("Duplicate listing_id values found in weak-cats dataset.", file=sys.stderr)
        sys.exit(1)

    if "keyword_seed" not in ds.column_names:
        print("Missing keyword_seed column in weak-cats dataset.", file=sys.stderr)
        sys.exit(1)
    kws = [str(x) for x in ds["keyword_seed"]]
    invalid = sorted({k for k in kws if k not in ALLOWED_KEYWORDS})
    if invalid:
        print(f"Found {len(invalid)} keyword_seed values outside allowlist: {invalid[:10]}", file=sys.stderr)
        sys.exit(1)

    # Disjointness checks against existing datasets
    compare_dirs = [
        os.path.join(root, "etsy_image_pairs"),
        os.path.join(root, "etsy_image_pairs_holdout_1k"),
        *[os.path.join(root, f"etsy_image_pairs_holdout_1k_batch{i:02d}") for i in range(1, 11)],
    ]
    for d in compare_dirs:
        other = _load_listing_ids(d)
        if not other:
            continue
        overlap = ids & other
        if overlap:
            example = next(iter(overlap))
            print(f"Overlap found with {d}: {len(overlap)} listing_ids (example: {example})", file=sys.stderr)
            sys.exit(1)

    c = Counter(kws)
    print(
        "OK: weak-cats dataset verified - "
        f"{n} rows, {len(c)} keyword_seed values, min={min(c.values())}, max={max(c.values())}."
    )


if __name__ == "__main__":
    main()
