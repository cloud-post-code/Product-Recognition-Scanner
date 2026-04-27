#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(root, "scripts", "holdout", "verify_holdout_batches.py")
    raise SystemExit(subprocess.call([sys.executable, target, *sys.argv[1:]]))


if __name__ == "__main__":
    main()
