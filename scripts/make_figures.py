"""Redraw every report figure from reports/results/ (no recomputation, no model calls).

    python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amtgraph.figures import make_all  # noqa: E402

if __name__ == "__main__":
    make_all(ROOT / "reports" / "results", ROOT / "reports" / "figures")
    print("figures written to reports/figures/")
