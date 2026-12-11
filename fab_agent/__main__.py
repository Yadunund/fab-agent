"""fab-agent command line.

  python -m fab_agent prepare PART.stl [--material PLA|PETG|TPU] [--strength light|standard|strong]
                                       [--fineness draft|standard|fine]
      slice for the A1, run the safety checks, add the job to the job store
  python -m fab_agent serve [--printer mock|NAME] [--host 127.0.0.1] [--port 8800]
      the phone operator page (review, approve and print, printer status)
  python -m fab_agent status [--printer mock|NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from fab_agent.gcode_check import check
from fab_agent.job import JobStore
from fab_agent.printer import Printer, target
from fab_agent.slicer import PrintPreferences, slice_part

ROOT = Path(__file__).resolve().parents[1]
JOBS = Path(os.environ.get("FAB_JOBS", ROOT / "jobs"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fab_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("part", type=Path)
    p.add_argument("--material", default="PLA")
    p.add_argument("--strength", default="standard")
    p.add_argument("--fineness", default="standard")
    s = sub.add_parser("serve")
    s.add_argument("--printer", default="mock")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8800)
    st = sub.add_parser("status")
    st.add_argument("--printer", default="mock")
    a = ap.parse_args(argv)

    if a.cmd == "prepare":
        prefs = PrintPreferences(a.material, a.strength, a.fineness)
        with tempfile.TemporaryDirectory() as tmp:
            sliced = slice_part(a.part, Path(tmp), prefs)
            store = JobStore(JOBS)
            job = store.add(sliced)
        report = check(job, prefs.material)
        store.save_report(job, report)
        print(json.dumps({"sha256": job.sha256, "passed": report["passed"], "failures": report["failures"],
                          **job.estimates()}, indent=2))
        return 0 if report["passed"] else 1
    if a.cmd == "serve":
        import uvicorn
        from fab_agent.ui import create_app
        uvicorn.run(create_app(JOBS, a.printer), host=a.host, port=a.port)
        return 0
    if a.cmd == "status":
        print(json.dumps(Printer(target(a.printer)).status(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
