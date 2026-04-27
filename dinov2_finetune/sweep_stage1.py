"""2×2×2 grid: LR × batch_size × temperature. Calls `python -m dinov2_finetune.train` per run."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys

def project_root():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent


def main() -> None:
    root = project_root()
    cfg = root / "dinov2_finetune" / "configs" / "stage1_probe.yaml"
    lrs = [3e-4, 1e-3]
    batches = [64, 128]
    temps = [0.05, 0.1]
    # Full paper runs: 10 epochs (YAML). Set SWEEP_EPOCHS=10 for the full grid.
    sweep_epochs = int(os.environ.get("SWEEP_EPOCHS", "3"))
    for lr, bs, tau in itertools.product(lrs, batches, temps):
        cmd = [
            sys.executable,
            "-m",
            "dinov2_finetune.train",
            "--config",
            str(cfg),
            "--override",
            f"learning_rate={lr}",
            f"batch_size={int(bs)}",
            f"temperature={tau}",
            f"epochs={sweep_epochs}",
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(root), check=True)


if __name__ == "__main__":
    main()
