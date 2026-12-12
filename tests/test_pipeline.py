"""The request-to-job pipeline, run with a scripted stand-in for the model.

Everything after the model's replies is real: script execution, printability analysis, slicing,
G-code checks and the job store.
"""

import json
from types import SimpleNamespace as NS

from fab_agent import design, pipeline
from fab_agent.job import JobStore

BRACKET = """
from build123d import *
with BuildPart() as p:
    Box(40, 20, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((-12, 0, 0), (12, 0, 0)):
        Cylinder(3.35 / 2, 4, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    chamfer(p.edges().group_by(Axis.Z)[0], 0.4)
part = p.part
intent = {"mirror": ["XZ", "YZ"], "material_at": {"web": (0, 0, 2)},
          "empty_at": {"hole -x": (-12, 0, 2), "hole +x": (12, 0, 2)}}
holes = [e for e in part.edges() if e.geom_type == GeomType.CIRCLE and abs(e.center().Z - 2) > 1]
print("hole_d", round(2 * holes[0].radius, 3) if holes else None)
"""

REQUIREMENTS = {
    "part_name": "flat bracket", "summary": "40x20x4 plate with two M3 clearance holes 24 mm apart",
    "family": "bracket", "print": {"material": "PLA", "strength": "standard", "fineness": "standard"},
    "assembly_method": "through bolts", "dimensions": [{"name": "length", "value_mm": 40, "tolerance_mm": 0.2}],
    "mates": [{"fit_case": "clearance_m3", "count": 2, "note": "M3 bolts"}], "features": [], "specs": [], "questions": [],
}


def text(t):
    return NS(type="text", text=t)


def tool(name, inp, i):
    return NS(type="tool_use", name=name, input=inp, id=f"t{i}")


SPECS = "M3 screw | head diameter | 5.5 mm | https://example.com/iso4762"


class ScriptedClient:
    def __init__(self, requirements):
        self.replies = [
            NS(stop_reason="end_turn", content=[text(SPECS)]),
            NS(stop_reason="end_turn", content=[text(json.dumps(requirements))]),
            NS(stop_reason="tool_use", content=[tool("run_build123d", {"code": BRACKET}, 1)]),
            NS(stop_reason="tool_use", content=[tool("finish", {"summary": "bracket", "checks": [
                {"requirement": "length", "target": "40", "measured": "40.0", "passed": True}]}, 2)]),
        ]
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(dict(kw, messages=list(kw["messages"])))
        return self.replies.pop(0)


def test_request_becomes_a_checked_job(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    client = ScriptedClient(REQUIREMENTS)
    session = pipeline.new_session("a flat bracket with two M3 holes", [])
    out = pipeline.run(session, tmp_path / "jobs", client=client, log=lambda m: None)
    assert out["status"] == "ready", out
    job = JobStore(tmp_path / "jobs").get(out["sha256"])
    assert job.settings()["filament_type"] == "PLA"
    assert (tmp_path / "jobs" / out["sha256"] / "part.step").exists()
    assert client.calls[0]["model"] == "claude-opus-5-5" and client.calls[0]["fallbacks"] == "default"
    run_result = json.loads(client.calls[3]["messages"][-1]["content"][0]["content"])
    assert run_result["valid"] and run_result["solids"] == 1 and not run_result["printability_errors"]
    assert run_result["intent_failures"] == []
    assert "hole_d 3.35" in run_result["stdout"]


def test_missing_assembly_method_becomes_a_question(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    req = dict(REQUIREMENTS, assembly_method=None, questions=[])
    out = pipeline.run(pipeline.new_session("a bracket", []), tmp_path / "jobs", client=ScriptedClient(req),
                       log=lambda m: None)
    assert out["status"] == "questions"
    assert any("join" in q for q in out["questions"])


def test_finish_is_refused_before_an_acceptable_run(tmp_path):
    client = ScriptedClient(REQUIREMENTS)
    client.replies = [
        NS(stop_reason="tool_use", content=[tool("finish", {"summary": "x", "checks": []}, 1)]),
        NS(stop_reason="tool_use", content=[tool("run_build123d", {"code": BRACKET}, 2)]),
        NS(stop_reason="tool_use", content=[tool("finish", {"summary": "x", "checks": []}, 3)]),
    ]
    result = design.model(REQUIREMENTS, tmp_path, client=client)
    refused = client.calls[1]["messages"][-1]["content"][0]
    assert refused["is_error"] and "No acceptable run" in refused["content"]
    assert result["stl"].exists()


def test_a_part_without_intent_is_not_accepted(tmp_path):
    out = design.run_script(BRACKET.replace("intent = {", "_unused = {"), tmp_path, 1)
    assert out["ok"] and out["intent_failures"] and "no design intent" in out["intent_failures"][0]


def test_script_errors_come_back_to_the_model(tmp_path):
    out = design.run_script("raise ValueError('boom')", tmp_path, 1)
    assert not out["ok"] and "boom" in out["error"]
    out = design.run_script("x = 1", tmp_path, 2)
    assert not out["ok"] and "part" in out["error"]


def test_looked_up_specs_reach_intake(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "SESSIONS", tmp_path / "sessions")
    client = ScriptedClient(REQUIREMENTS)
    session = pipeline.new_session("a flat bracket with two M3 holes", [])
    pipeline.run(session, tmp_path / "jobs", client=client, log=lambda m: None)
    lookup, intake = client.calls[:2]
    assert {t["name"] for t in lookup["tools"]} == {"web_search", "web_fetch"} and "format" not in lookup["output_config"]
    assert SPECS in intake["messages"][0]["content"][-1]["text"] and "tools" not in intake
    assert (session / "specs.txt").read_text() == SPECS


def test_a_paused_lookup_resumes_in_its_container():
    client = ScriptedClient(REQUIREMENTS)
    paused = [NS(type="server_tool_use", name="web_search", input={}, id="s1")]
    client.replies = [NS(stop_reason="pause_turn", content=paused, container=NS(id="c1")),
                      NS(stop_reason="end_turn", content=[text("a"), text("b")])]
    assert design.lookup_specs("a D455 mount", client=client) == "ab"
    assert client.calls[1]["messages"][-1] == {"role": "assistant", "content": paused}
    assert client.calls[1]["container"] == "c1"
