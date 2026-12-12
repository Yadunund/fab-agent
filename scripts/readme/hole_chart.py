"""Draw assets/hole-prediction.png from probes/toolpath_holes.py results for compensation 0 and +0.1 mm.

  python scripts/readme/hole_chart.py PROBE_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ASSETS = Path(__file__).resolve().parents[2] / "assets"
INK, ACCENT = "#22252a", "#c4420f"


def hole_chart(base: dict, comp: dict, out: Path) -> None:
    designed = [h["designed_mm"] for h in base["holes"]]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.axhline(0, color="#626770", lw=1)
    ax.plot(designed, [h["error_mm"] for h in base["holes"]], "o-", color=INK, label="hole compensation 0")
    ax.plot(designed, [h["error_mm"] for h in comp["holes"]], "s-", color=ACCENT,
            label="hole compensation +0.1 mm (radius)")
    ax.set_xlabel("designed hole diameter (mm)")
    ax.set_ylabel("predicted − designed (mm)")
    ax.set_ylim(-0.05, 0.25)
    ax.set_xticks(designed)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="center right")
    ax.set_title("As-sliced hole size from the A1 toolpaths (OrcaSlicer 2.5.3, PLA, 0.20 mm)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    probe = Path(sys.argv[1])
    hole_chart(json.loads((probe / "toolpath_holes.json").read_text()),
               json.loads((probe / "toolpath_holes_comp.json").read_text()), ASSETS / "hole-prediction.png")
