#!/usr/bin/env python3
"""Backward-compatible wrapper for topological feature extraction (delegates to run_pipeline)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_pipeline import main as pipeline_main  # noqa: E402


def main() -> int:
    return pipeline_main(["--stage", "extract", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
