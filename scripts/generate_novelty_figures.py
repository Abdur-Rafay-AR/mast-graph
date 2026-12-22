#!/usr/bin/env python3
"""Backward-compatible wrapper for Figures 2, 7, and 8 (delegates to generate_figures_2_7_8)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_figures_2_7_8 import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
