"""End to end: request → requirements, with published specs looked up → model → slice → checks → job awaiting approval.

A session keeps the request, photos, answers and the accepted design, so questions can be answered and the part
revised in later calls, by a person or by another agent.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fab_agent import design, existing, printers
from fab_agent.gcode_check import check
from fab_agent.job import DRAWN, JobStore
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


def store_job(req: dict, finish: dict, stl: Path, step: Path, work: Path, jobs_dir: Path, machine, log=print) -> dict:
    """Slices the part with the requirements' print preferences, checks the print file and adds the job with
    requirements.json, design.json and part.step beside it. `finish` is {summary, checks, warnings}."""
    prefs = PrintPreferences(**req["print"])
    log(f"slice: {prefs.material}, {prefs.strength}, {prefs.fineness}")
    notes: list[str] = []
    sliced = slice_part(stl, work, machine, prefs, notes=notes)
    finish = {**finish, "warnings": [*finish["warnings"], *notes]}
    store = JobStore(jobs_dir)
    job = store.add(sliced)
    report = check(job, prefs.material, machine)
    store.save_report(job, report)
    for name, text in (("requirements.json", json.dumps(req, indent=2, allow_nan=False)),
                       ("design.json", json.dumps(finish, indent=2, allow_nan=False))):
        (jobs_dir / job.sha256 / name).write_text(text)
    shutil.copy2(step, jobs_dir / job.sha256 / "part.step")
    for name in (existing.PLACED, *DRAWN):
        (jobs_dir / job.sha256 / name).unlink(missing_ok=True)
    if (step.parent / existing.PLACED).is_file():
        shutil.copy2(step.parent / existing.PLACED, jobs_dir / job.sha256 / existing.PLACED)
    log("checks: " + ("pass" if report["passed"] else "; ".join(report["failures"])))
    return {"status": "ready" if report["passed"] else "checks_failed", "sha256": job.sha256,
            "failures": report["failures"], "estimates": job.estimates(),
            "max_nozzle_c": report["max_nozzle_c"], "max_bed_c": report["max_bed_c"],
            "design_checks": finish["checks"], "warnings": finish["warnings"]}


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
    out = store_job(req, result["finish"], result["stl"], result["step"], session / "slice", jobs_dir, machine, log)
    return {"status": out.pop("status"), "session": session.name, "printer": printer, **out,
            "model_runs": result["runs"], "step": str(result["step"]), "stl": str(result["stl"])}


def answer(session_id: str, answers: list[str], jobs_dir: Path, ask=design.ask_agent, log=print) -> dict:
    session = SESSIONS / session_id
    s = json.loads((session / "session.json").read_text())
    s["answers"].extend(answers)
    (session / "session.json").write_text(json.dumps(s, indent=2))
    return run(session, jobs_dir, ask=ask, log=log)
