"""The A1 driver against the simulated A1, and loading printers by name."""

import pytest

from fab_agent import printers
from fab_agent.printers.bambu import A1, CLIENT, SIMULATED_A1, SIMULATOR, STATES, BambuA1, simulated_a1
from fab_agent.printers.base import Printer, State
from fab_agent.printers.contract import PrinterContract
from test_sim_protocol import free_port

built = pytest.mark.skipif(not (SIMULATOR.exists() and CLIENT.exists()), reason="simulated printer or client not built")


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
