#!/usr/bin/env python3
"""Generate 300-DPI Figures 1, 3, 4, 5, and 6 (delegates to run_pipeline -> mast_graph.plotting).

Outputs in figures/:
- Figure1_Pipeline.{pdf,png,svg}
- Figure2_Topologies.png (initial schematic; superseded by generate_figures_2_7_8.py)
- Figure3_TemporalTertiles.png
- Figure4_RQ1_Distributions.png
- Figure5_RQ2_GLMM.png
- Figure6_RQ3_Benchmarks.png
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_pipeline import main as pipeline_main  # noqa: E402


def main() -> int:
    return pipeline_main(["--stage", "figures", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
