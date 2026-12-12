"""End to end: request → requirements, with published specs looked up → model → slice → checks → job awaiting approval.

A session keeps the request, photos, answers and the accepted design, so questions can be answered and the part
revised in later calls, by a person or by another agent.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fab_agent import design, printers
from fab_agent.gcode_check import check
from fab_agent.job import JobStore
from fab_agent.slicer import PrintPreferences, slice_part

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "out" / "sessions"
JOINING = ("assembl", "join", "insert", "captive", "screws hold", "through bolt", "snap fit", "glue")   # words of a joining question


def new_session(request: str, photos: list[Path], printer: str = printers.MOCK) -> Path:
    """`printer` is the name the part is designed and sliced for; later answers keep it."""
    printers.machine(printer)
    d = SESSIONS / uuid.uuid4().hex[:10]
    (d / "photos").mkdir(parents=True)
    kept = []
    for p in photos:
        dest = d / "photos" / p.name
        shutil.copy2(p, dest)
        kept.append(dest.name)
    (d / "session.json").write_text(json.dumps({"request": request, "photos": kept, "answers": [], "printer": printer}, indent=2))
    return d


def run(session: Path, jobs_dir: Path, ask=design.ask_agent, log=print) -> dict:
    s = json.loads((session / "session.json").read_text())
    photos = [session / "photos" / n for n in s["photos"]]
    printer = s.get("printer", printers.MOCK)
    machine = printers.machine(printer)
    log("intake: reading the request and looking up published specs")
    req = design.intake(s["request"], machine, s["answers"], photos, ask=ask)
    if req["assembly_method"] is None and not any(w in q.lower() for q in req["questions"] for w in JOINING):
        req["questions"].append("How should this part join the parts around it (heat-set inserts, captive nuts, "
                                "self-tapping screws, through bolts, print-in-place, snap fit, glue, single part)?")
    (session / "requirements.json").write_text(json.dumps(req, indent=2))
    if req["questions"]:
        return {"status": "questions", "session": session.name, "questions": req["questions"], "requirements": req}

    log(f"model: designing {req['part_name']}")
    part = session / "part.py"
    try:
        result = design.model(req, session / "model", machine, previous=part.read_text() if part.exists() else None, ask=ask)
    except design.Conflict as conflict:
        return {"status": "questions", "session": session.name, "questions": conflict.questions, "requirements": req}
    (session / "design.json").write_text(json.dumps(result["finish"], indent=2))
    part.write_text(result["code"])

    prefs = PrintPreferences(**req["print"])
    log(f"slice: {prefs.material}, {prefs.strength}, {prefs.fineness}")
    sliced = slice_part(result["stl"], session / "slice", machine, prefs)
    store = JobStore(jobs_dir)
    job = store.add(sliced)
    report = check(job, prefs.material, machine)
    store.save_report(job, report)
    shutil.copy2(session / "requirements.json", jobs_dir / job.sha256 / "requirements.json")
    shutil.copy2(session / "design.json", jobs_dir / job.sha256 / "design.json")
    shutil.copy2(result["step"], jobs_dir / job.sha256 / "part.step")
    log("checks: " + ("pass" if report["passed"] else "; ".join(report["failures"])))
    return {"status": "ready" if report["passed"] else "checks_failed", "session": session.name, "printer": printer,
            "sha256": job.sha256,
            "failures": report["failures"], "estimates": job.estimates(),
            "max_nozzle_c": report["max_nozzle_c"], "max_bed_c": report["max_bed_c"], "design_checks": result["finish"]["checks"],
            "warnings": result["finish"]["warnings"],
            "model_runs": result["runs"], "step": str(result["step"]), "stl": str(result["stl"])}


def answer(session_id: str, answers: list[str], jobs_dir: Path, ask=design.ask_agent, log=print) -> dict:
    session = SESSIONS / session_id
    s = json.loads((session / "session.json").read_text())
    s["answers"].extend(answers)
    (session / "session.json").write_text(json.dumps(s, indent=2))
    return run(session, jobs_dir, ask=ask, log=log)
