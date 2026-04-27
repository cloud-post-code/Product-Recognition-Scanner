"""JSONL run logs and append-only results/EXPERIMENTS.md."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dataset_arrow_hashes(dataset_dir: str) -> dict[str, str]:
    """SHA256 of each data-*.arrow under dataset_dir."""
    out: dict[str, str] = {}
    if not os.path.isdir(dataset_dir):
        return out
    for name in sorted(os.listdir(dataset_dir)):
        if name.startswith("data-") and name.endswith(".arrow"):
            p = os.path.join(dataset_dir, name)
            out[name] = sha256_file(p)
    return out


def dataset_arrow_fingerprint(dataset_dir: str) -> dict[str, dict[str, int]]:
    """Fast fingerprint: file size + mtime per shard (no full read). Use for run logs by default."""
    out: dict[str, dict[str, int]] = {}
    if not os.path.isdir(dataset_dir):
        return out
    for name in sorted(os.listdir(dataset_dir)):
        if name.startswith("data-") and name.endswith(".arrow"):
            p = os.path.join(dataset_dir, name)
            st = os.stat(p)
            mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
            out[name] = {"size": int(st.st_size), "mtime_ns": mtime_ns}
    return out


def git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(project_root()),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def env_snapshot() -> dict[str, Any]:
    return {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }


class RunLogger:
    def __init__(
        self,
        run_dir: Path,
        hypothesis: str,
        config: dict[str, Any],
        dataset_dir: Optional[str] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "run.jsonl"
        self.hypothesis = hypothesis
        self.config = dict(config)
        meta = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "hypothesis": hypothesis,
            "config": config,
            "environment": env_snapshot(),
            "git_hash": git_hash(),
        }
        if dataset_dir and os.path.isdir(dataset_dir):
            # Full SHA256 reads every shard (can be multi‑GB) and blocks startup for minutes.
            if os.environ.get("DINOV2_DATASET_ARROW_SHA256", "").lower() in ("1", "true", "yes"):
                meta["dataset_arrow_sha256"] = dataset_arrow_hashes(dataset_dir)
            else:
                meta["dataset_arrow_fingerprint"] = dataset_arrow_fingerprint(dataset_dir)
        self._append_jsonl({"event": "start", **meta})

    def _append_jsonl(self, obj: dict[str, Any]) -> None:
        obj["ts"] = datetime.now(timezone.utc).isoformat()
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    def log_event(self, event: str, **kwargs: Any) -> None:
        """Ad-hoc JSONL row (e.g. stage0 eval-only)."""
        self._append_jsonl({"event": event, **kwargs})

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_metrics: Optional[dict[str, float]] = None,
        wall_s: Optional[float] = None,
    ) -> None:
        row: dict[str, Any] = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": train_loss,
        }
        if val_metrics:
            row["val_metrics"] = val_metrics
        if wall_s is not None:
            row["wall_seconds"] = wall_s
        self._append_jsonl(row)

    def log_final(self, test_metrics: dict[str, float], checkpoint_path: Optional[str] = None) -> None:
        self._append_jsonl(
            {
                "event": "done",
                "test_metrics": test_metrics,
                "checkpoint": checkpoint_path,
            }
        )


def append_epoch_progress_md(
    run_dir: Path,
    epoch: int,
    train_loss: float,
    val_metrics: dict[str, float],
    wall_s: Optional[float] = None,
) -> None:
    """Append human-readable per-epoch snapshot (used for Stage 2 live log)."""
    path = Path(run_dir) / "PROGRESS.md"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"## Epoch {epoch} — {ts}\n", f"- **train_loss:** {train_loss:.6f}\n"]
    if wall_s is not None:
        lines.append(f"- **epoch_wall_s:** {wall_s:.2f}\n")
    for k in sorted(val_metrics.keys()):
        v = val_metrics[k]
        lines.append(f"- **val {k}:** {v}\n")
    lines.append("\n")
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("# Live training progress\n\n")
        f.write("".join(lines))


def append_experiments_md(
    title: str,
    hypothesis: str,
    config_summary: str,
    result_table: str,
    conclusion: str,
    next_step: str,
) -> None:
    path = project_root() / "results" / "EXPERIMENTS.md"
    block = f"""

## {title}

**Hypothesis:** {hypothesis}

**Config:** {config_summary}

**Results:**

{result_table}

**Conclusion:** {conclusion}

**Next step:** {next_step}

---
"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(block)


def make_run_dir(stage: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    p = project_root() / "results" / "runs" / f"{ts}__{stage}"
    p.mkdir(parents=True, exist_ok=True)
    return p
