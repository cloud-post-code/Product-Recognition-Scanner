#!/usr/bin/env python3
"""Verify ten × 1K batch dirs: row count, disjoint listing_ids, keyword_seed spread; optional markdown summary."""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from datasets import load_from_disk


def load_ids(path: str) -> set[int]:
    ds = load_from_disk(path)
    return {int(x) for x in ds["listing_id"]}


def keyword_stats(path: str) -> tuple[int, int, int] | None:
    """Returns (n_distinct_seeds, min_count, max_count) or None if no column."""
    ds = load_from_disk(path)
    if "keyword_seed" not in ds.column_names:
        return None
    c = Counter(str(x) for x in ds["keyword_seed"])
    if not c:
        return 0, 0, 0
    vals = list(c.values())
    return len(c), min(vals), max(vals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-summary",
        action="store_true",
        help="Print a markdown table row for each batch (for EXPERIMENTS.md).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=1000,
        help="Expected rows per batch (default 1000).",
    )
    args = parser.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    main_dir = os.path.join(root, "etsy_image_pairs")
    hold_dir = os.path.join(root, "etsy_image_pairs_holdout_1k")
    batch_names = [f"etsy_image_pairs_holdout_1k_batch{n:02d}" for n in range(1, 11)]

    if not os.path.isdir(main_dir):
        print(f"Missing {main_dir}", file=sys.stderr)
        sys.exit(1)

    main_ids = load_ids(main_dir)
    hold_ids: set[int] = set()
    if os.path.isdir(hold_dir):
        hold_ids = load_ids(hold_dir)

    errors = 0
    batch_infos: list[tuple[str, str, int, str]] = []

    union_extra = set(main_ids) | hold_ids
    for name in batch_names:
        path = os.path.join(root, name)
        if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "dataset_info.json")):
            print(f"SKIP {name}: not built yet")
            batch_infos.append((name, path, -1, "not built"))
            continue
        ds = load_from_disk(path)
        n = len(ds)
        if n != args.target:
            print(f"WARN {name}: expected {args.target} rows, got {n}", file=sys.stderr)
            errors += 1
        ids = {int(x) for x in ds["listing_id"]}
        if len(ids) != n:
            print(f"ERROR {name}: duplicate listing_id", file=sys.stderr)
            errors += 1
        overlap = ids & union_extra
        if overlap:
            print(
                f"ERROR {name}: {len(overlap)} listing_ids overlap prior sets (e.g. {next(iter(overlap))})",
                file=sys.stderr,
            )
            errors += 1
        union_extra |= ids
        ks = keyword_stats(path)
        if ks is None:
            spread = "n/a"
        else:
            nk, lo, hi = ks
            spread = f"{nk} seeds · min {lo} max {hi}"
        batch_infos.append((name, path, n, spread))
        print(f"OK {name}: {n} pairs, disjoint, {spread}")

    if errors:
        sys.exit(1)

    if args.print_summary:
        print()
        print("| Batch | Dataset directory | Rows | Keyword spread |")
        print("|-------|-------------------|------|----------------|")
        for name, path, n, spread in batch_infos:
            rel = name
            if n < 0:
                row_n = "—"
                sp = "—"
            else:
                row_n = str(n)
                sp = spread.replace("|", "\\|")
            print(f"| {name[-2:]} | `{rel}` | {row_n} | {sp} |")

        print()
        print("Overall metrics (fill in from `./scripts/holdout/eval_holdout_batches.sh` logs):")
        print()
        print("| Batch | R@1 | R@5 | R@10 | MRR | ROC-AUC |")
        print("|-------|-----|-----|------|-----|---------|")
        for name, _path, _n, _ in batch_infos:
            lab = name.removeprefix("etsy_image_pairs_holdout_1k_batch")
            print(f"| {lab} | — | — | — | — | — |")


if __name__ == "__main__":
    main()
