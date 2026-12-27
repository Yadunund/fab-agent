"""fab-agent command line.

  python -m fab_agent rules [--printer mock|NAME]
      the rules for designing a part for that printer, as Markdown: what to write, the fits, the allowed settings
      and the JSON schemas of requirements.json and checks.json
  python -m fab_agent check FOLDER [--printer mock|NAME]
      run FOLDER/part.py and check it as `make` does; prints one JSON object with `accepted` and `problems`,
      writes part.step and part.stl into the folder, and exits 0 only when the part is accepted
  python -m fab_agent prepare PART.stl [--material PLA|PETG|TPU] [--strength light|standard|strong]
                                       [--fineness draft|standard|fine] [--printer mock|NAME]
      slice for that printer, run the safety checks, add the job to the job store
  python -m fab_agent prepare FOLDER [--printer mock|NAME]
      the same for a design folder (requirements.json, part.py, checks.json): refuses and lists every reason unless
      the design is complete, accepted and every check passed; prints one JSON object, exits 0 only for ready
  python -m fab_agent serve [--printer mock|NAME] [--view-only] [--host 127.0.0.1] [--port 8800]
      the web page (review, approve and print, printer status); starts the mock printer when that is the target
  python -m fab_agent approve JOB [--printer mock|NAME] [--chat "WORDS"]
      review a job in the terminal and print it; JOB is the start of its sha256. With --chat, an agent passes on the
      approval a person gave it for this job, in the person's own words, and the job starts without a prompt
  python -m fab_agent status [--printer mock|NAME]
  python -m fab_agent machines WORDS
      printer models OrcaSlicer has a profile for, as `machine` in printers.toml wants them
  python -m fab_agent try-printer NAME
      slice and check test parts for a printer in printers.toml, in every material; does not contact the printer
  python -m fab_agent assembly rules | check DIR [--catalog FILE] | query DIR QUERY ...
      multi-part mechanical assemblies: the design rules, the checks of DIR/assembly.py against DIR/brief.json, and
      geometry queries (see fab_agent/assembly/cli.py)
  python -m fab_agent simasset build|check|render|compare FOLDER ...
      a Blender script plus facts becomes a MuJoCo asset drawn with Filament (see fab_agent/simasset/cli.py)
  python -m fab_agent simasset scan CAPTURE_DIR ASSET_DIR | sheet -o FILE.pdf
      a video, photos and one known length become the posed views `check` compares the asset with; the printable marker sheet
  python -m fab_agent make "REQUEST" [--photo FILE ...] [--printer mock|NAME]
      design, slice and check a part from a text request; prints JSON on stdout (status: questions, ready,
      checks_failed or error) and progress on stderr; exits 0 for questions and ready
  python -m fab_agent answer SESSION "ANSWER" [...]
      answer a session's questions, or send feedback on a finished part, and continue
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fab_agent.gcode_check import check
from fab_agent.job import JobStore
from fab_agent import printers
from fab_agent.slicer import PrintPreferences, slice_part

ROOT = Path(__file__).resolve().parents[1]
JOBS = Path(os.environ.get("FAB_JOBS", ROOT / "jobs"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["assembly"]:
        from fab_agent.assembly import cli
        return cli.main(argv[1:])
    if argv[:1] == ["simasset"]:
        from fab_agent.simasset import cli
        return cli.main(argv[1:])
    ap = argparse.ArgumentParser(prog="fab_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("part", type=Path)
    p.add_argument("--material")
    p.add_argument("--strength")
    p.add_argument("--fineness")
    p.add_argument("--printer", default=printers.MOCK)
    ru = sub.add_parser("rules")
    ru.add_argument("--printer", default=printers.MOCK)
    im = sub.add_parser("import")
    im.add_argument("file", type=Path)
    im.add_argument("--name")
    im.add_argument("--solid", type=int)
    im.add_argument("--printer", default=printers.MOCK)
    ck = sub.add_parser("check")
    ck.add_argument("folder", type=Path)
    ck.add_argument("--printer", default=printers.MOCK)
    s = sub.add_parser("serve")
    s.add_argument("--printer", default=printers.MOCK)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8800)
    s.add_argument("--view-only", action="store_true")
    ap_ = sub.add_parser("approve")
    ap_.add_argument("job")
    ap_.add_argument("--printer", default=printers.MOCK)
    ap_.add_argument("--chat", metavar="WORDS")
    st = sub.add_parser("status")
    st.add_argument("--printer", default=printers.MOCK)
    lk = sub.add_parser("look")
    lk.add_argument("--printer", default=printers.MOCK)
    lk.add_argument("--out", type=Path)
    sp = sub.add_parser("stop")
    sp.add_argument("--printer", default=printers.MOCK)
    ms = sub.add_parser("machines")
    ms.add_argument("words", nargs="+")
    tp = sub.add_parser("try-printer")
    tp.add_argument("printer")
    mk = sub.add_parser("make")
    mk.add_argument("request")
    mk.add_argument("--printer", default=printers.MOCK)
    mk.add_argument("--photo", type=Path, action="append", default=[])
    an = sub.add_parser("answer")
    an.add_argument("session")
    an.add_argument("answers", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd in ("make", "answer"):
        from fab_agent import pipeline
        log = lambda m: print(f"[fab] {m}", file=sys.stderr, flush=True)
        session = getattr(a, "session", None)
        try:
            session = session or pipeline.new_session(a.request, a.photo, a.printer).name
            out = pipeline.answer(session, getattr(a, "answers", []), JOBS, log=log)
        except (RuntimeError, OSError, subprocess.SubprocessError) as err:
            out = {"status": "error", "session": session, "error": str(err)}
        print(json.dumps(out, indent=2, default=str))
        if out["status"] == "questions":
            log(f"reply with: pixi run fab answer {out['session']} \"...\"")
        elif out["status"] == "ready":
            log(f"review it with: pixi run fab serve, or: pixi run fab approve {out['sha256'][:12]}")
        return 0 if out["status"] in ("questions", "ready") else 1

    if a.cmd == "import":
        from fab_agent import existing
        try:
            print(json.dumps(existing.start(a.file, a.name, printers.machine(a.printer), a.solid), indent=2))
        except (RuntimeError, ValueError, OSError) as err:
            print(f"error: {err}")
            return 1
        return 0

    if a.cmd in ("rules", "check") or a.cmd == "prepare" and a.part.is_dir():
        from fab_agent import design, folder
        try:
            machine = printers.machine(a.printer)
        except (RuntimeError, ValueError) as err:
            print(f"error: {err}")
            return 1
        if a.cmd == "rules":
            print(design.rules(machine))
            return 0
        if a.cmd == "check":
            out = folder.check(a.folder, machine)
            print(json.dumps(out, indent=2))
            return 0 if out["accepted"] else 1
        if a.material or a.strength or a.fineness:
            why = ("a design folder carries its own print preferences in requirements.json; "
                   "do not pass --material, --strength or --fineness")
            print(json.dumps({"status": "refused", "problems": [why]}, indent=2))
            return 1
        out = folder.prepare(a.part, machine, JOBS, a.printer, log=lambda m: print(f"[fab] {m}", file=sys.stderr, flush=True))
        print(json.dumps(out, indent=2, default=str))
        return 0 if out["status"] == "ready" else 1

    if a.cmd == "prepare":
        if not a.part.exists():
            print(f"error: {a.part} does not exist")
            return 1
        prefs = PrintPreferences(a.material or "PLA", a.strength or "standard", a.fineness or "standard")
        try:
            machine = printers.machine(a.printer)
            prefs.validate(machine)
        except (RuntimeError, ValueError) as err:
            print(f"error: {err}")
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            try:
                notes: list[str] = []
                sliced = slice_part(a.part, Path(tmp), machine, prefs, notes=notes)
            except RuntimeError as err:
                print(f"error: {err}")
                return 1
            store = JobStore(JOBS)
            job = store.add(sliced)
        report = check(job, prefs.material, machine)
        store.save_report(job, report)
        print(json.dumps({"sha256": job.sha256, "passed": report["passed"], "failures": report["failures"],
                          "max_nozzle_c": report["max_nozzle_c"], "max_bed_c": report["max_bed_c"],
                          "warnings": notes, **job.estimates()}, indent=2))
        return 0 if report["passed"] else 1
    if a.cmd == "machines":
        found = printers.orca.find(" ".join(a.words))
        print("\n".join(found) or "no profile matches; try fewer words, or see docs/add-a-printer.md to add a maker")
        return 0 if found else 1
    if a.cmd == "try-printer":
        from fab_agent.printers.trial import try_machine
        try:
            report = try_machine(printers.machine(a.printer))
        except RuntimeError as err:
            print(f"error: {err}")
            return 1
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if a.cmd == "serve":
        import uvicorn
        from fab_agent.ui import create_app
        try:
            if a.view_only:
                uvicorn.run(create_app(JOBS, None, view_only=True), host=a.host, port=a.port)
                return 0
            with printers.connect(a.printer) as printer:
                uvicorn.run(create_app(JOBS, printer), host=a.host, port=a.port)
        except RuntimeError as err:
            print(f"error: {err}")
            return 1
        return 0
    if a.cmd == "approve":
        from fab_agent.approve import in_chat, in_terminal
        try:
            with printers.connect(a.printer) as printer:
                store = JobStore(JOBS)
                sent = in_chat(store, a.job, printer, a.chat) if a.chat is not None else in_terminal(store, a.job, printer)
        except (KeyError, OSError, RuntimeError) as err:
            print(f"refused: {err.args[0] if isinstance(err, KeyError) else err}")
            return 1
        print("cancelled; nothing was approved or sent" if not sent else f"started {sent['remote']}" if sent["started"]
              else f"saved {sent['remote']}; eject the card, put it in the printer and start the print there")
        return 0 if sent else 1
    if a.cmd == "look":
        out = (a.out or ROOT / "out" / "look" / f"{a.printer}-{time.strftime('%Y%m%d-%H%M%S')}.jpg").resolve()
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with printers.connect(a.printer) as printer:
                printer.snapshot(out)
        except (OSError, RuntimeError) as err:
            print(f"error: {err}")
            return 1
        print(out)
        return 0
    if a.cmd == "stop":
        try:
            with printers.connect(a.printer) as printer:
                try:
                    state = printer.status().state
                except RuntimeError:
                    state = None                    # stopping matters more than knowing
                if state in printers.READY:
                    print(f"nothing to stop: the printer is {state.value}")
                    return 1
                printer.stop()
        except RuntimeError as err:
            print(f"error: {err}")
            return 1
        print("stop sent; check with: fab status")
        return 0
    if a.cmd == "status":
        try:
            with printers.connect(a.printer) as printer:
                print(json.dumps(printer.status().to_dict(), indent=2))
        except RuntimeError as err:
            print(f"error: {err}")
            return 1
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
