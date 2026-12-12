"""fab-agent command line.

  python -m fab_agent prepare PART.stl [--material PLA|PETG|TPU] [--strength light|standard|strong]
                                       [--fineness draft|standard|fine]
      slice for the A1, run the safety checks, add the job to the job store
  python -m fab_agent serve [--printer mock|NAME] [--host 127.0.0.1] [--port 8800]
      the operator page (review, approve and print, printer status)
  python -m fab_agent approve JOB [--printer mock|NAME]
      review a job in the terminal and print it; JOB is the start of its sha256
  python -m fab_agent status [--printer mock|NAME]
  python -m fab_agent make "REQUEST" [--photo FILE ...]
      design, slice and check a part from a text request; prints questions or the job awaiting approval
  python -m fab_agent answer SESSION "ANSWER" [...]
      answer a session's questions, or send feedback on a finished part, and continue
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
    ap_ = sub.add_parser("approve")
    ap_.add_argument("job")
    ap_.add_argument("--printer", default="mock")
    st = sub.add_parser("status")
    st.add_argument("--printer", default="mock")
    mk = sub.add_parser("make")
    mk.add_argument("request")
    mk.add_argument("--photo", type=Path, action="append", default=[])
    an = sub.add_parser("answer")
    an.add_argument("session")
    an.add_argument("answers", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd in ("make", "answer"):
        from fab_agent import pipeline
        log = lambda m: print(f"[fab] {m}", flush=True)
        if a.cmd == "make":
            out = pipeline.run(pipeline.new_session(a.request, a.photo), JOBS, log=log)
        else:
            out = pipeline.answer(a.session, a.answers, JOBS, log=log)
        print(json.dumps(out, indent=2, default=str))
        if out["status"] == "questions":
            print(f"\nAnswer with: python -m fab_agent answer {out['session']} \"...\" \"...\"")
        elif out["status"] == "ready":
            print(f"\nReview and approve: python -m fab_agent approve {out['sha256'][:12]}, or the web page at /job/{out['sha256']}")
        return 0 if out["status"] in ("questions", "ready") else 1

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
    if a.cmd == "approve":
        from fab_agent.approve import in_terminal
        try:
            sent = in_terminal(JobStore(JOBS), a.job, Printer(target(a.printer)))
        except (KeyError, PermissionError, RuntimeError) as err:
            print(f"refused: {err.args[0]}")
            return 1
        print(f"started {sent['remote']}" if sent else "cancelled; nothing was approved or sent")
        return 0 if sent else 1
    if a.cmd == "status":
        print(json.dumps(Printer(target(a.printer)).status(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
