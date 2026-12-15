"""A design made in a folder by any agent, through the command line; no agent is called."""

import json
import os
import time
from pathlib import Path

import pytest

from fab_agent import __main__ as cli
from fab_agent import design, pipeline
from fab_agent.job import JobStore
from fab_agent.printers.bambu import A1
from tests.test_pipeline import BRACKET, FINISH, REQUIREMENTS, ScriptedAgent

CHECKS = {"summary": FINISH["summary"], "checks": FINISH["checks"]}


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "JOBS", tmp_path / "jobs")
    return tmp_path / "jobs"


def make_folder(tmp_path, requirements=REQUIREMENTS, code=BRACKET, checks=CHECKS):
    d = tmp_path / "design"
    d.mkdir(exist_ok=True)
    for name, text in (("requirements.json", requirements), ("part.py", code), ("checks.json", checks)):
        if text is not None:
            (d / name).write_text(text if isinstance(text, str) else json.dumps(text))
    return d


def run(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


def prepare(capsys, folder, *more):
    code, out = run(capsys, "prepare", str(folder), *more)
    return code, json.loads(out)


def test_check_accepts_a_good_part_without_requirements_or_checks(tmp_path, capsys):
    d = make_folder(tmp_path, requirements=None, checks=None)
    code, out = run(capsys, "check", str(d))
    out = json.loads(out)
    assert code == 0 and out["accepted"] and out["problems"] == []
    assert Path(out["stl"]).exists() and Path(out["step"]).exists() and "hole_d 3.35" in out["stdout"]


def test_check_lists_every_problem(tmp_path, capsys):
    d = make_folder(tmp_path, code=BRACKET.replace('"tool_access"', '"unused"').replace('"material_at": {"web": (0, 0, 2)}', '"material_at": {"web": (0, 0, 20)}'))
    code, out = run(capsys, "check", str(d))
    out = json.loads(out)
    problems = " | ".join(out["problems"])
    assert code == 1 and not out["accepted"]
    assert "web" in problems and "tool_access" in problems
    d = make_folder(tmp_path, requirements=dict(REQUIREMENTS, family="bogus"))
    assert "requirements.json, at family" in json.loads(run(capsys, "check", str(d))[1])["problems"][0]


def test_check_reports_a_script_that_fails_and_a_missing_folder(tmp_path, capsys):
    d = make_folder(tmp_path, code="raise ValueError('boom')")
    code, out = run(capsys, "check", str(d))
    assert code == 1 and "boom" in json.loads(out)["problems"][0] and not (d / "part.stl").exists()
    code, out = run(capsys, "check", str(tmp_path / "nowhere"))
    assert code == 1 and "not a folder" in json.loads(out)["problems"][0]


def test_a_stale_stl_is_not_kept(tmp_path, capsys):
    d = make_folder(tmp_path)
    run(capsys, "check", str(d))
    (d / "part.py").write_text("raise ValueError('boom')")
    run(capsys, "check", str(d))
    assert not (d / "part.stl").exists() and not (d / "part.step").exists()


def test_a_stale_placed_original_is_not_kept(tmp_path, capsys):
    d = make_folder(tmp_path)
    (d / "original_placed.step").write_text("an earlier original")
    run(capsys, "check", str(d))
    assert not (d / "original_placed.step").exists()


def test_a_ready_folder_becomes_the_same_job_as_make(tmp_path, jobs, capsys, monkeypatch):
    d = make_folder(tmp_path)
    code, out = prepare(capsys, d)
    assert code == 0 and out["status"] == "ready" and out["design_checks"] == FINISH["checks"] and "session" not in out
    held = jobs / out["sha256"]
    assert JobStore(jobs).get(out["sha256"]).settings()["filament_type"] == "PLA"
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    ask = ScriptedAgent(REQUIREMENTS, {"action": "run", "code": BRACKET}, FINISH)
    made = pipeline.run(pipeline.new_session("a bracket", []), tmp_path / "jobs2", ask=ask, log=lambda m: None)
    names = lambda root: sorted(p.name for p in root.iterdir())
    assert names(held) == names(tmp_path / "jobs2" / made["sha256"])
    assert json.loads((held / "requirements.json").read_text()) == REQUIREMENTS
    assert json.loads((held / "design.json").read_text())["checks"] == FINISH["checks"]
    assert set(out) >= {"sha256", "failures", "estimates", "max_nozzle_c", "max_bed_c", "warnings", "step", "stl"}


def refused(capsys, folder, *words):
    code, out = prepare(capsys, folder)
    assert code == 1 and out["status"] == "refused"
    text = " | ".join(out["problems"])
    for w in words:
        assert w in text, text
    return out


def no_job(jobs):
    assert not jobs.exists() or not any(jobs.iterdir())


def test_prepare_refuses_what_is_not_finished(tmp_path, jobs, capsys):
    d = make_folder(tmp_path, requirements=None, checks=None)
    refused(capsys, d, "requirements.json cannot be read: No such file")
    refused(capsys, make_folder(tmp_path, checks=None), "checks.json cannot be read: No such file")
    d = make_folder(tmp_path, requirements=dict(REQUIREMENTS, questions=["which screw?"], assembly_method=None))
    refused(capsys, d, "open question: which screw?", "assembly_method is null")
    no_job(jobs)


def test_prepare_refuses_failed_and_missing_checks(tmp_path, jobs, capsys):
    failed = {"summary": "x", "checks": [dict(FINISH["checks"][0], passed=False)]}
    refused(capsys, make_folder(tmp_path, checks=failed), "marked failed", "length")
    refused(capsys, make_folder(tmp_path, checks={"summary": "x", "checks": []}), "no checks")
    no_job(jobs)


def test_prepare_refuses_json_that_is_not_what_it_says(tmp_path, jobs, capsys):
    nan = '{"summary": "x", "checks": [{"requirement": "length", "target": "40", "measured": NaN, "passed": true}]}'
    refused(capsys, make_folder(tmp_path, checks=nan), "NaN")
    typed = {"summary": "x", "checks": [dict(FINISH["checks"][0], passed="yes")]}
    refused(capsys, make_folder(tmp_path, checks=typed), "checks.json, at checks/0/passed")
    refused(capsys, make_folder(tmp_path, requirements="{not json"), "not valid JSON")
    bad = dict(REQUIREMENTS, print={"material": "WOOD", "strength": "standard", "fineness": "standard"})
    refused(capsys, make_folder(tmp_path, requirements=bad), "requirements.json, at print/material")
    refused(capsys, make_folder(tmp_path, requirements=dict(REQUIREMENTS, dimensions=[{"name": "l", "value_mm": float("nan"), "tolerance_mm": 1}])), "NaN")
    no_job(jobs)


def test_prepare_refuses_checks_older_than_the_part(tmp_path, jobs, capsys):
    d = make_folder(tmp_path)
    past = time.time() - 100
    os.utime(d / "checks.json", (past, past))
    refused(capsys, d, "checks.json is older than part.py", "checks.json is older than requirements.json")
    no_job(jobs)


def test_prepare_runs_the_script_afresh_and_refuses_a_bad_part(tmp_path, jobs, capsys):
    d = make_folder(tmp_path)
    (d / "part.stl").write_text("a stale mesh")
    (d / "part.py").write_text(BRACKET.replace("intent = {", "_unused = {"))
    time.sleep(0.01)
    (d / "checks.json").write_text(json.dumps(CHECKS))
    refused(capsys, d, "no design intent")
    no_job(jobs)


def test_a_folder_takes_no_print_flags(tmp_path, jobs, capsys):
    d = make_folder(tmp_path)
    for flag in ("--material", "--strength", "--fineness"):
        code, out = prepare(capsys, d, flag, "light" if flag == "--strength" else "PLA")
        assert code == 1 and out["status"] == "refused" and "own print preferences" in out["problems"][0]
    no_job(jobs)


def test_a_mesh_file_is_prepared_with_flags(tmp_path, jobs, capsys):
    stl = design.run_script(BRACKET, tmp_path, 1, A1)["run_dir"] + "/part.stl"
    code, out = run(capsys, "prepare", stl, "--material", "PETG", "--strength", "light")
    out = json.loads(out)
    assert code == 0 and out["passed"] and "status" not in out
    assert JobStore(jobs).get(out["sha256"]).settings()["filament_type"] == "PETG"
    code, out = run(capsys, "prepare", str(tmp_path / "missing.stl"))
    assert code == 1 and "does not exist" in out


def test_the_rules_hold_the_fit_table_the_schemas_and_no_turn_taking(capsys):
    code, text = run(capsys, "rules")
    assert code == 0 and text.startswith("# Designing a part for ")
    assert all(row in text for row in design.fit_table().splitlines()) and "clearance_m3" in text
    assert json.dumps(design.requirements_schema(A1), indent=2) in text
    assert json.dumps(design.CHECKS_SCHEMA, indent=2) in text
    assert "PLA, PETG, TPU" in text and "draft, standard, fine" in text
    for turn_taking in ('action "run"', 'action "finish"', "You have no tools", "@MACHINE@"):
        assert turn_taking not in text
    assert design.INTAKE_RULES in design.INTAKE_SYSTEM and design.MODEL_RULES in design.MODEL_SYSTEM


def test_a_relative_folder_works_from_anywhere_and_the_script_runs_beside_its_files(tmp_path, capsys, monkeypatch):
    d = make_folder(tmp_path, code='print(open("note.txt").read())\n' + BRACKET)
    (d / "note.txt").write_text("beside the script")
    monkeypatch.chdir(tmp_path)
    code, out = run(capsys, "check", "design")
    assert code == 0 and "beside the script" in json.loads(out)["stdout"]


def test_what_cannot_be_built_is_a_message(tmp_path, jobs, capsys):
    refused(capsys, make_folder(tmp_path, code=None), "part.py is missing")
    fake = ('import json, os\nos.write(1, json.dumps({"ok": True, "valid": True, "solids": 1, "watertight_mesh": True, '
            '"tool_paths": 2}).encode())\nos._exit(0)')
    refused(capsys, make_folder(tmp_path, code=fake), "before the part was exported")
    refused(capsys, make_folder(tmp_path, code=BRACKET + "\nraise SystemExit"), "SystemExit")
    d = make_folder(tmp_path)
    (d / "part.stl").unlink(missing_ok=True)
    (d / "part.stl").mkdir()
    refused(capsys, d, "cannot replace")
    no_job(jobs)


def test_a_number_too_large_for_json_is_refused(tmp_path, jobs, capsys):
    text = json.dumps(REQUIREMENTS).replace('"value_mm": 40', '"value_mm": 1e999')
    refused(capsys, make_folder(tmp_path, requirements=text), "1e999 is not a usable number")
    no_job(jobs)
