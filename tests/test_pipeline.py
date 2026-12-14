"""The request-to-job pipeline, run with a scripted stand-in for the agent.

Everything after the agent's replies is real: script execution, printability analysis, slicing,
G-code checks and the job store.
"""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from fab_agent import agent, design, pipeline
from fab_agent.job import JobStore
from fab_agent.printers.bambu import A1

BRACKET = """
from build123d import *
with BuildPart() as p:
    Box(40, 20, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((-12, 0, 0), (12, 0, 0)):
        Cylinder(3.35 / 2, 4, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    chamfer(p.edges().group_by(Axis.Z)[0], 0.4)
part = p.part
intent = {"mirror": ["XZ", "YZ"], "material_at": {"web": (0, 0, 2)},
          "empty_at": {"hole -x": (-12, 0, 2), "hole +x": (12, 0, 2)},
          "tool_access": {"driver -x": {"from": (-12, 0, 4), "to": (-12, 0, 64), "d": 6.5},
                          "driver +x": {"from": (12, 0, 4), "to": (12, 0, 64), "d": 6.5}}}
holes = [e for e in part.edges() if e.geom_type == GeomType.CIRCLE and abs(e.center().Z - 2) > 1]
print("hole_d", round(2 * holes[0].radius, 3) if holes else None)
"""

REQUIREMENTS = {
    "part_name": "flat bracket", "summary": "40x20x4 plate with two M3 clearance holes 24 mm apart",
    "family": "bracket", "print": {"material": "PLA", "strength": "standard", "fineness": "standard"},
    "assembly_method": "through bolts", "dimensions": [{"name": "length", "value_mm": 40, "tolerance_mm": 0.2}],
    "mates": [{"fit_case": "clearance_m3", "count": 2, "note": "M3 bolts"}], "features": [], "specs": [], "questions": [],
}


FINISH = {"action": "finish", "summary": "bracket",
          "checks": [{"requirement": "length", "target": "40", "measured": "40.0", "passed": True}]}


class ScriptedAgent:
    """Answers in order and keeps what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, prompt, system, schema, session=None, **kw):
        self.calls.append(NS(prompt=prompt, session=session, **kw))
        return self.replies.pop(0), "s1"


def test_request_becomes_a_checked_job(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    ask = ScriptedAgent(REQUIREMENTS, {"action": "run", "code": BRACKET}, FINISH)
    session = pipeline.new_session("a flat bracket with two M3 holes", [])
    out = pipeline.run(session, tmp_path / "jobs", ask=ask, log=lambda m: None)
    assert out["status"] == "ready", out
    job = JobStore(tmp_path / "jobs").get(out["sha256"])
    assert job.settings()["filament_type"] == "PLA"
    assert (tmp_path / "jobs" / out["sha256"] / "part.step").exists()
    intake, first, second = ask.calls
    assert intake.tools == ("WebSearch", "WebFetch") and first.session is None and second.session == "s1"
    run_result = json.loads(second.prompt.split("\n", 1)[1])
    assert run_result["valid"] and run_result["solids"] == 1 and not run_result["printability_errors"]
    assert run_result["intent_failures"] == []
    assert "hole_d 3.35" in run_result["stdout"]


def test_photos_are_readable_by_intake_only(tmp_path):
    photo = tmp_path / "desk.jpg"
    photo.write_bytes(b"x")
    ask = ScriptedAgent(REQUIREMENTS)
    design.intake("a bracket", A1, photos=[photo], ask=ask)
    assert "Read" in ask.calls[0].tools and ask.calls[0].read_dirs == (tmp_path,) and str(photo) in ask.calls[0].prompt


def test_feedback_revises_the_accepted_design(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    session = pipeline.new_session("a flat bracket with two M3 holes", [])
    quiet = {"log": lambda m: None}
    first = pipeline.run(session, tmp_path / "jobs",
                         ask=ScriptedAgent(REQUIREMENTS, {"action": "run", "code": BRACKET}, FINISH), **quiet)
    assert Path(first["step"]).exists() and Path(first["stl"]).exists()
    ask = ScriptedAgent(REQUIREMENTS, {"action": "run", "code": BRACKET}, FINISH)
    pipeline.answer(session.name, ["it hits the drawer by 6 mm; make it shorter"], tmp_path / "jobs", ask=ask, **quiet)
    assert "by 6 mm" in ask.calls[0].prompt and BRACKET in ask.calls[1].prompt


def test_missing_assembly_method_becomes_a_question(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    req = dict(REQUIREMENTS, assembly_method=None, questions=[])
    out = pipeline.run(pipeline.new_session("a bracket", []), tmp_path / "jobs", ask=ScriptedAgent(req),
                       log=lambda m: None)
    assert out["status"] == "questions"
    assert any("join" in q for q in out["questions"])
    req["questions"] = ["How should the M2.5 screws hold the board? I propose through bolts."]
    out = pipeline.run(pipeline.new_session("a bracket", []), tmp_path / "jobs", ask=ScriptedAgent(req), log=lambda m: None)
    assert len(out["questions"]) == 1


def test_finish_is_refused_until_a_run_is_acceptable_and_every_check_passed(tmp_path):
    failed = dict(FINISH, checks=[dict(FINISH["checks"][0], passed=False)])
    ask = ScriptedAgent(FINISH, {"action": "run", "code": BRACKET}, failed, dict(FINISH, checks=[]), FINISH)
    result = design.model(REQUIREMENTS, tmp_path, A1, ask=ask)
    assert "no acceptable run" in ask.calls[1].prompt
    assert "Refused" in ask.calls[3].prompt and "Refused" in ask.calls[4].prompt
    assert result["stl"].exists()


def test_a_fastened_part_needs_tool_access(tmp_path):
    bare = BRACKET.replace('"tool_access"', '"unused"')
    ask = ScriptedAgent({"action": "run", "code": bare}, FINISH, {"action": "run", "code": BRACKET}, FINISH)
    assert design.model(REQUIREMENTS, tmp_path, A1, ask=ask)["runs"] == 2
    assert "tool_access" in ask.calls[2].prompt


def test_a_requirement_that_cannot_be_met_becomes_a_question(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    failed = dict(FINISH, checks=[{"requirement": "length", "target": "400", "measured": "bed is 256 mm", "passed": False}])
    ask = ScriptedAgent(REQUIREMENTS, {"action": "run", "code": BRACKET}, failed, failed)
    out = pipeline.run(pipeline.new_session("a bracket", []), tmp_path / "jobs", ask=ask, log=lambda m: None)
    assert out["status"] == "questions" and "bed is 256 mm" in out["questions"][0]


def test_a_part_without_intent_is_not_accepted(tmp_path):
    out = design.run_script(BRACKET.replace("intent = {", "_unused = {"), tmp_path, 1, A1)
    assert out["ok"] and out["intent_failures"] and "no design intent" in out["intent_failures"][0]


def test_an_open_mesh_is_retried_then_rescued_or_refused(tmp_path, monkeypatch):
    import build123d as bd
    import trimesh
    from fab_agent import cad_runner, existing
    part, tried, export = bd.Box(5, 5, 5), [], bd.export_stl

    def flaky(p, path, tolerance, **kw):
        tried.append(tolerance)
        export(p if tolerance <= closes_at else p.faces()[0], path, tolerance=tolerance, **kw)

    monkeypatch.setattr(bd, "export_stl", flaky)
    closes_at = 0.005
    assert cad_runner.export_mesh(part, tmp_path / "p.stl") and tried == [0.01, 0.005]
    closes_at = 0                               # never: the part is then meshed without the exporter
    assert cad_runner.export_mesh(part, tmp_path / "p.stl")
    assert trimesh.load(tmp_path / "p.stl").volume == pytest.approx(125)

    def gives_up(solid):
        raise existing.Unusable("no mesh")
    monkeypatch.setattr(existing, "_triangles", gives_up)
    assert not cad_runner.export_mesh(part, tmp_path / "p.stl")


def test_script_errors_come_back_to_the_model(tmp_path):
    out = design.run_script("raise ValueError('boom')", tmp_path, 1, A1)
    assert not out["ok"] and "boom" in out["error"]
    out = design.run_script("x = 1", tmp_path, 2, A1)
    assert not out["ok"] and "part" in out["error"]


SCHEMA = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}


def test_any_command_can_be_the_agent(tmp_path, monkeypatch):
    """Prompt on stdin, answer on stdout: an invalid answer goes back, and the conversation is carried along."""
    exe = tmp_path / "my-agent"
    exe.write_text(f"""#!/bin/sh
n=$(ls {tmp_path}/in* 2>/dev/null | wc -l); cat > {tmp_path}/in$n
if [ $n = 0 ]; then echo 'Sure: {{"a": "one"}}'; else echo 'Here you go:'; echo '```json'; echo '{{"a": '$n'}}'; echo '```'; fi
""")
    exe.chmod(0o755)
    monkeypatch.setenv("FAB_AGENT", f"{exe} --flag")
    answer, session = agent.ask("hello", "sys", SCHEMA)
    assert answer == {"a": 1} and "not valid" in (tmp_path / "in1").read_text()
    assert agent.ask("again", "sys", SCHEMA, session=session)[0] == {"a": 2}
    third = (tmp_path / "in2").read_text()
    assert "hello" in third and "again" in third and third.startswith("sys")


def test_an_agent_that_never_answers_validly_is_an_error(monkeypatch):
    monkeypatch.setenv("FAB_AGENT", "echo nothing useful")
    with pytest.raises(agent.AgentError, match="no valid answer"):
        agent.ask("hello", "sys", SCHEMA)
    monkeypatch.setenv("FAB_AGENT", "no-such-agent-here")
    with pytest.raises(agent.AgentError, match="FAB_AGENT"):
        agent.ask("hello", "sys", SCHEMA)


def test_make_prints_only_json_and_reports_failures_as_json(tmp_path, monkeypatch, capsys):
    from fab_agent import __main__ as cli
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setenv("FAB_AGENT", "false")
    assert cli.main(["make", "a bracket"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error" and out["session"] and "false exited" in out["error"]
    assert cli.main(["make", "a bracket", "--photo", str(tmp_path / "missing.jpg")]) == 1
    assert "missing.jpg" in json.loads(capsys.readouterr().out)["error"]


def test_an_agent_script_beside_the_caller_is_found(tmp_path, monkeypatch):
    (tmp_path / "mine.sh").write_text("#!/bin/sh\necho '{\"a\": 3}'\n")
    (tmp_path / "mine.sh").chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAB_AGENT", "./mine.sh")
    assert agent.ask("hello", "sys", SCHEMA)[0] == {"a": 3}


def test_the_installed_agent_is_found(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("FAB_AGENT", raising=False)
    with pytest.raises(agent.AgentError, match="FAB_AGENT"):
        agent.agent_command()
    (tmp_path / "codex").write_text("#!/bin/sh\n")
    (tmp_path / "codex").chmod(0o755)
    assert agent.agent_command()[:2] == ["codex", "exec"]
    monkeypatch.setenv("FAB_AGENT", "my-agent --flag 'a b'")
    assert agent.agent_command() == ["my-agent", "--flag", "a b"]


def fake_claude(tmp_path, monkeypatch, body):
    monkeypatch.delenv("FAB_AGENT", raising=False)
    exe = tmp_path / "claude"
    exe.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {tmp_path}/args\ncat > {tmp_path}/stdin\n{body}\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_the_agent_starts_clean_with_only_the_named_tools(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, """echo '{"is_error": false, "structured_output": {"a": 1}, "session_id": "x"}'""")
    assert agent.ask("hello", "sys", {"type": "object"}, tools=("WebSearch",)) == ({"a": 1}, "x")
    args = (tmp_path / "args").read_text().split("\n")
    assert {"--safe-mode", "--restricted", "--strict-mcp-config"} <= set(args)
    assert args[args.index("--tools") + 1] == args[args.index("--allowedTools") + 1] == "WebSearch"
    assert (tmp_path / "stdin").read_text() == "hello"
    agent.ask("hello", "sys", {"type": "object"})
    args = (tmp_path / "args").read_text().split("\n")
    assert args[args.index("--tools") + 1] == "" and "--allowedTools" not in args


@pytest.mark.parametrize("body", ["echo not signed in >&2; exit 1",
                                  """echo '{"is_error": true, "subtype": "error", "result": "limit"}'"""])
def test_an_agent_failure_is_an_error(tmp_path, monkeypatch, body):
    fake_claude(tmp_path, monkeypatch, body)
    with pytest.raises(agent.AgentError, match="not signed in|limit"):
        agent.ask("hello", "sys", {"type": "object"})
