"""The OctoPrint driver against a simulated OctoPrint."""

import pytest

from fab_agent import printers
from fab_agent.printers import orca
from fab_agent.printers.base import PrinterRefused, SendRefused, StartUnconfirmed, State
from fab_agent.printers.contract import PrinterContract
from fab_agent.printers.octoprint import OctoPrint
from simulated_octoprint import simulated_octoprint
from test_printer_brands import have


@have
class TestOctoPrint(PrinterContract):
    machine = orca.machine("Creality/Creality Ender-3 V3 SE 0.4 nozzle") if have.args[0] is False else None
    verifies_file = True

    @pytest.fixture
    def server(self):
        with simulated_octoprint() as s:
            yield s

    @pytest.fixture
    def printer(self, server):
        return OctoPrint("ender", self.machine, server.url, "sim-key")

    def send(self, printer, store, job):
        store.approve(job, "person", "test", printer.name)
        return printer.send(job, store)

    def test_wrong_key(self, server, store, job):
        printer = OctoPrint("ender", self.machine, server.url, "not-the-key")
        with pytest.raises(PrinterRefused, match="API key") as err:
            printer.status()
        assert "not-the-key" not in str(err.value)
        with pytest.raises(RuntimeError, match="API key"):
            self.send(printer, store, job)
        assert not server.files and not server.prints

    def test_a_malformed_key_is_not_repeated(self, server):
        with pytest.raises(RuntimeError) as err:
            OctoPrint("ender", self.machine, server.url, "abc\ndef")
        assert "abc" not in str(err.value)

    @pytest.mark.parametrize("word, state", [
        ("Starting", State.PRINTING), ("Printing", State.PRINTING), ("Pausing", State.PRINTING), ("Paused", State.PAUSED),
        ("Resuming", State.PRINTING), ("Cancelling", State.PRINTING), ("Finishing", State.PRINTING),
        ("Transferring file to SD", State.UNKNOWN), ("Error", State.UNKNOWN), ("Offline", State.UNKNOWN),
        ("Offline after error", State.UNKNOWN), ("Connecting", State.UNKNOWN), ("Something new", State.UNKNOWN)])
    def test_not_ready(self, printer, server, store, job, word, state):
        server.word = word
        assert printer.status().state is state
        with pytest.raises(SendRefused, match=state.value):
            self.send(printer, store, job)
        assert not server.files and not server.prints

    def test_finished(self, printer, server):
        server.file, server.done = "a.gcode", 100.0
        assert printer.status().state is State.FINISHED

    def test_busy_between_the_check_and_the_start(self, printer, server, store, job):
        upload = printer.upload
        def then_busy(*a):
            upload(*a)
            server.word = "Printing"
        printer.upload = then_busy
        with pytest.raises(SendRefused, match="start refused") as err:
            self.send(printer, store, job)
        assert not isinstance(err.value, StartUnconfirmed) and not server.prints

    @pytest.mark.parametrize("lost", ["hang up", "502", "504"])
    def test_lost_answer_to_start(self, printer, server, store, job, lost):
        server.lose_start = lost
        with pytest.raises(StartUnconfirmed):
            self.send(printer, store, job)
        assert len(server.prints) == 1
        server.word, server.lose_start = "Operational", None
        with pytest.raises(SendRefused, match="approval was used"):
            printer.send(job, store)
        assert len(server.prints) == 1

    def test_exact_bytes(self, printer, server, store, job):
        sent = self.send(printer, store, job)
        assert server.files == {sent["remote"].removesuffix(".3mf"): job.gcode().encode()}

    def test_nobody_home(self):
        with pytest.raises(RuntimeError, match="cannot reach"):
            OctoPrint("ender", self.machine, "http://127.0.0.1:9", "sim-key").status()

    def test_loads_from_config(self, tmp_path, server):
        c = tmp_path / "printers.toml"
        c.write_text(f'[printer.e]\ntype="octoprint"\nurl="{server.url}"\napi_key="sim-key"\n'
                     'machine="Creality/Creality Ender-3 V3 SE 0.4 nozzle"\n')
        with printers.connect("e", c) as p:
            assert p.status().state is State.IDLE
