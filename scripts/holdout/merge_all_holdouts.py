#!/usr/bin/env python3
"""Merge `etsy_image_pairs_holdout_1k` and batch01–batch10 into one HF dataset on disk."""
from __future__ import annotations

import argparse
import os
import sys

from datasets import concatenate_datasets, load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        default="data/datasets/etsy_image_pairs_holdout_all_11k",
        help="Output directory (relative to repo root unless absolute).",
    )
    args = parser.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = args.output if os.path.isabs(args.output) else os.path.join(root, args.output)

    pieces: list[tuple[str, str]] = [("holdout_1k", "etsy_image_pairs_holdout_1k")]
    pieces += [(f"batch{n:02d}", f"etsy_image_pairs_holdout_1k_batch{n:02d}") for n in range(1, 11)]

    chunks = []
    for split_label, subdir in pieces:
        path = os.path.join(root, subdir)
        if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "dataset_info.json")):
            print(f"ERROR: missing or incomplete dataset: {path}", file=sys.stderr)
            sys.exit(1)
        ds = load_from_disk(path)
        chunks.append(ds.add_column("holdout_split", [split_label] * len(ds)))

    merged = concatenate_datasets(chunks)
    n = len(merged)
    lids = {int(x) for x in merged["listing_id"]}
    if len(lids) != n:
        print("ERROR: duplicate listing_id in merged set", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(out_dir) or ".", exist_ok=True)
    merged.save_to_disk(out_dir)
    print(f"Wrote {n} rows to {out_dir} (holdout_split column: origin of each row)")


if __name__ == "__main__":
    main()
