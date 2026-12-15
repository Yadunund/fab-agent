"""A design kept in a folder, made by any coding agent: requirements.json, part.py and checks.json.

`check` runs part.py with the same runner and the same acceptance as `fab make`. `prepare` turns an accepted
folder into a job; it runs the script afresh and never uses a part, STL or result that was not just built.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator

from fab_agent import design, existing, pipeline
from fab_agent.printers.base import Machine
from fab_agent.slicer import SliceError


def _number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a usable number")
    return value


def load(path: Path, schema: dict) -> tuple[dict | None, list[str]]:
    """The file's JSON and every way it differs from the schema, with the path to each."""
    try:
        data = json.loads(path.read_text(), parse_constant=_number, parse_float=_number)
    except OSError as err:
        return None, [f"{path.name} cannot be read: {err.strerror}"]
    except ValueError as err:
        return None, [f"{path.name} is not valid JSON: {err}"]
    errors = sorted(Draft202012Validator(schema).iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))
    return (data, []) if not errors else (None, [
        f"{path.name}, at {'/'.join(map(str, e.absolute_path)) or 'the top'}: {e.message[:200]}" for e in errors])


def build(folder: Path, requirements: dict | None, machine: Machine) -> tuple[dict, list[str]]:
    """Runs part.py and exports the part into the folder. Returns the runner's report and why it is not acceptable."""
    script = folder / "part.py"
    try:
        for name in ("part.step", "part.stl", existing.PLACED):
            (folder / name).unlink(missing_ok=True)
    except OSError as err:
        return {"ok": False}, [f"cannot replace {err.filename}: {err.strerror}"]
    if not script.is_file():
        return {"ok": False}, ["part.py is missing"]
    out = design.run_file(script, folder, machine)
    problems = design.part_problems(out)
    if out.get("ok"):
        out["step"], out["stl"] = str(folder / "part.step"), str(folder / "part.stl")
        if requirements and design.unfastened(requirements, out.get("tool_paths", 0)):
            problems.append("the part is fastened, so `intent` needs a `tool_access` path for every fastener")
    return out, problems


def check(folder: Path, machine: Machine) -> dict:
    folder = folder.resolve()
    if not folder.is_dir():
        return {"ok": False, "accepted": False, "problems": [f"{folder} is not a folder"]}
    requirements, problems = None, []
    if (folder / "requirements.json").exists():
        requirements, problems = load(folder / "requirements.json", design.requirements_schema(machine))
    out, more = build(folder, requirements, machine)
    problems += more
    return {**out, "accepted": not problems, "problems": problems}


def _unfinished(folder: Path, requirements: dict | None, finish: dict | None) -> list[str]:
    """What is still open in the two JSON files."""
    found = []
    if requirements:
        found += [f"open question: {q}" for q in requirements["questions"]]
        if requirements["assembly_method"] is None:
            found.append("assembly_method is null: settle how the part joins the others")
    if finish:
        if not finish["checks"]:
            found.append("checks.json has no checks")
        found += [f"a requirement is marked failed: {f}" for f in design.failed_checks(finish["checks"])]
        measured = (folder / "checks.json").stat().st_mtime_ns
        found += [f"checks.json is older than {n}: measure again and rewrite it" for n in ("part.py", "requirements.json")
                  if (folder / n).exists() and (folder / n).stat().st_mtime_ns > measured]
    return found


def prepare(folder: Path, machine: Machine, jobs_dir: Path, printer: str, log=print) -> dict:
    """Refuses with every reason, or slices, checks and stores the job like `fab make` does."""
    folder = folder.resolve()
    requirements, problems = load(folder / "requirements.json", design.requirements_schema(machine))
    finish, more = load(folder / "checks.json", design.CHECKS_SCHEMA)
    problems += more + _unfinished(folder, requirements, finish)
    out, more = build(folder, requirements, machine)
    problems += more
    if problems:
        return {"status": "refused", "problems": problems}
    finish = {**finish, "warnings": design.warning_lines(out), **({"changes": out["changes"]} if "changes" in out else {})}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = pipeline.store_job(requirements, finish, Path(out["stl"]), Path(out["step"]), Path(tmp),
                                        jobs_dir, machine, log)
        except SliceError as err:
            return {"status": "refused", "problems": [str(err)]}
    return {**result, "printer": printer, "step": out["step"], "stl": out["stl"]}
