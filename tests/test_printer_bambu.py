"""The A1 driver against the simulated A1, and loading printers by name."""

import pytest

from fab_agent import printers
from fab_agent.printers.bambu import A1, CLIENT, STATES, BambuA1, simulated_a1
from fab_agent.printers.base import Printer, State
from fab_agent.printers.contract import PrinterContract
from test_sim_protocol import free_port

built = pytest.mark.skipif(not CLIENT.exists(), reason="printer client not built")


@built
class TestBambuA1(PrinterContract):
    machine = A1

    @pytest.fixture
    def printer(self):
        with simulated_a1(mqtt_port=free_port(), ftps_port=free_port()) as p:
            yield p


def test_an_unknown_state_is_never_ready(monkeypatch):
    a1 = BambuA1("a1", "x", "y", "z")
    monkeypatch.setattr(a1, "_run", lambda *a: '{"gcode_state": "SOMETHING_NEW"}')
    assert a1.status().state is State.UNKNOWN and State.UNKNOWN not in printers.READY
    assert set(STATES.values()) >= {State.IDLE, State.PRINTING, State.PAUSED, State.FINISHED, State.FAILED}


def test_a_driver_cannot_replace_the_guards():
    with pytest.raises(TypeError, match="may not replace"):
        type("Careless", (BambuA1,), {"send": lambda self, job, store: None})


def config(tmp_path, text):
    p = tmp_path / "printers.toml"
    p.write_text(text)
    return p


def test_printers_are_found_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CODE", "secret")
    c = config(tmp_path, '[printer.desk]\ntype = "bambu_a1"\nip = "10.0.0.9"\nserial = "S"\naccess_code_env = "CODE"\n')
    assert printers.machine("desk", c) == A1
    with printers.connect("desk", c) as p:
        assert (p.name, p.ip, p.access_code) == ("desk", "10.0.0.9", "secret")
    for name, text, match in (("none", "", "no \\[printer.none\\]"), ("p", "[printer.p]\n", "needs `type`"),
                              ("p", '[printer.p]\ntype = "nope:Nope"\n', "cannot load"),
                              ("p", '[printer.p]\ntype = "json:JSONDecoder"\n', "not a Printer")):
        with pytest.raises(RuntimeError, match=match):
            printers.driver(name, config(tmp_path, text))
    with pytest.raises(RuntimeError, match="serial"):
        with printers.connect("p", config(tmp_path, '[printer.p]\ntype = "bambu_a1"\nip = "1"\naccess_code = "x"\n')):
            pass


def test_a_driver_can_live_beside_the_config(tmp_path):
    (tmp_path / "my_printer_driver.py").write_text(
        "from fab_agent.printers.bambu import BambuA1\nclass Mine(BambuA1):\n    pass\n")
    c = config(tmp_path, '[printer.mine]\ntype = "my_printer_driver:Mine"\n')
    assert issubclass(printers.driver("mine", c), Printer)


@built
@pytest.mark.parametrize("report,word", [({"filament": {"location": "external", "material": "PETG"}}, "PETG loaded"), ({"nozzle_diameter": "0.6"}, "0.6 mm")])
def test_another_filament_or_nozzle_on_the_printer_is_refused(tmp_path, monkeypatch, report, word):
    import json
    import trimesh
    from fab_agent.job import Job
    from fab_agent.printers.base import SendRefused
    from fab_agent.slicer import slice_part
    trimesh.creation.box((20, 12, 2)).export(tmp_path / "p.stl")
    job = Job.load(slice_part(tmp_path / "p.stl", tmp_path, A1))
    a1 = BambuA1("a1", "x", "y", "z")
    say = lambda d: monkeypatch.setattr(a1, "_run", lambda *a: json.dumps({"gcode_state": "IDLE"} | d))
    for fine in ({}, {"filament": None}, {"filament": {"location": "external", "material": "PLA-CF"}, "nozzle_diameter": "0.4"},
                 {"filament": {"location": "ams", "material": "PETG"}}):
        say(fine)
        a1.require_ready(job)
    say(report)
    with pytest.raises(SendRefused, match=word):
        a1.require_ready(job)


def test_a_picture_is_saved_or_the_lack_of_one_said(tmp_path, monkeypatch):
    from pathlib import Path
    a1 = BambuA1("a1", "x", "y", "z")
    monkeypatch.setattr(a1, "_run", lambda *a: Path(a[-1]).write_bytes(b"jpg"))
    a1.snapshot(tmp_path / "a.jpg")
    assert (tmp_path / "a.jpg").read_bytes() == b"jpg"
    monkeypatch.setattr(a1, "_run", lambda *a: "")
    with pytest.raises(RuntimeError, match="no picture"):
        a1.snapshot(tmp_path / "b.jpg")


def test_stop_and_look_from_the_command_line(tmp_path, monkeypatch, capsys):
    import contextlib
    from fab_agent.__main__ import main
    from fab_agent.printers.base import Status
    a1, stopped = BambuA1("a1", "x", "y", "z"), []
    monkeypatch.setattr(printers, "connect", lambda name: contextlib.nullcontext(a1))
    monkeypatch.setattr(a1, "stop", lambda: stopped.append(1))
    monkeypatch.setattr(a1, "status", lambda: Status(State.FINISHED))
    assert main(["stop"]) == 1 and not stopped and "nothing to stop" in capsys.readouterr().out
    monkeypatch.setattr(a1, "status", lambda: Status(State.PRINTING))
    assert main(["stop"]) == 0 and stopped
    def silent():
        raise RuntimeError("no answer")
    monkeypatch.setattr(a1, "status", silent)
    assert main(["stop"]) == 0 and len(stopped) == 2
    monkeypatch.setattr(a1, "snapshot", lambda out: out.write_bytes(b"jpg"))
    capsys.readouterr()
    assert main(["look", "--out", str(tmp_path / "x" / "l.jpg")]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "x" / "l.jpg") and (tmp_path / "x" / "l.jpg").exists()
