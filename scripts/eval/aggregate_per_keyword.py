#!/usr/bin/env python3
"""Aggregate per_keyword metrics across batch eval logs."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


METRICS = ("R@1", "R@5", "R@10", "MRR", "ROC_AUC")


def parse_per_keyword(path: Path) -> dict[str, dict[str, float]]:
    text = path.read_text(encoding="utf-8")
    marker = "per_keyword "
    idx = text.rfind(marker)
    if idx < 0:
        raise ValueError(f"`per_keyword` block not found in {path}")
    payload = text[idx + len(marker) :].strip().splitlines()[0]
    data = ast.literal_eval(payload.replace(" nan", " None").replace(": nan", ": None"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid per_keyword payload in {path}")
    return data


def weighted_aggregate(rows: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    sums: dict[str, dict[str, float]] = {}
    for batch in rows:
        for kw, vals in batch.items():
            n = float(vals.get("n", 0.0))
            if n <= 0:
                continue
            slot = sums.setdefault(kw, {"n": 0.0, **{m: 0.0 for m in METRICS}})
            slot["n"] += n
            for m in METRICS:
                mv = vals.get(m, 0.0)
                if mv is None:
                    mv = 0.0
                slot[m] += n * float(mv)

    out: dict[str, dict[str, float]] = {}
    for kw, vals in sums.items():
        n = vals["n"]
        row = {"n": n}
        for m in METRICS:
            row[m] = vals[m] / max(1.0, n)
        out[kw] = row
    return out


def macro_r1(rows: dict[str, dict[str, float]]) -> float:
    if not rows:
        return 0.0
    return sum(v["R@1"] for v in rows.values()) / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path("results/holdout_batch_evals"),
        help="Directory with batchNN.log files",
    )
    parser.add_argument(
        "--weak-r1-threshold",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--weak-auc-threshold",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/holdout_batch_evals/aggregate_per_keyword.json"),
    )
    args = parser.parse_args()

    logs = sorted(args.logs_dir.glob("batch*.log"))
    if not logs:
        raise SystemExit(f"No logs found in {args.logs_dir}")

    parsed = [parse_per_keyword(p) for p in logs]
    agg = weighted_aggregate(parsed)
    ordered = sorted(agg.items(), key=lambda kv: kv[1]["R@1"])
    weak_keywords = [
        kw
        for kw, vals in ordered
        if vals["R@1"] < args.weak_r1_threshold or vals["ROC_AUC"] < args.weak_auc_threshold
    ]

    print("keyword_seed\tn\tR@1\tR@5\tR@10\tMRR\tROC_AUC")
    for kw, vals in ordered:
        print(
            f"{kw}\t{int(vals['n'])}\t{vals['R@1']:.4f}\t{vals['R@5']:.4f}\t"
            f"{vals['R@10']:.4f}\t{vals['MRR']:.4f}\t{vals['ROC_AUC']:.4f}"
        )
    print()
    print(f"macro_R@1\t{macro_r1(agg):.4f}")
    print(f"weak_keywords({len(weak_keywords)})\t{', '.join(weak_keywords)}")

    payload = {
        "macro_R@1": macro_r1(agg),
        "weak_r1_threshold": args.weak_r1_threshold,
        "weak_auc_threshold": args.weak_auc_threshold,
        "weak_keywords": weak_keywords,
        "per_keyword": agg,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
