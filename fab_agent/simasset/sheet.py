"""`fab simasset sheet -o FILE.pdf --paper a4|letter`: the printable marker sheet (see markers.py)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fab_agent.simasset import markers


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="fab simasset sheet", description="Write the printable marker sheet for `fab simasset scan`.")
    ap.add_argument("-o", "--output", required=True, help="PDF file to write")
    ap.add_argument("--paper", choices=sorted(markers.PAPERS), default="a4")
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(markers.sheet_pdf(a.paper))
    print(f"{out}: print at 100 % (no fit to page), measure the control bar ({markers.BAR_MM:.0f} mm nominal, the line up the left edge) and give it as scale.bar_mm in capture.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
