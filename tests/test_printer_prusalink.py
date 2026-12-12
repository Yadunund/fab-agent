"""The PrusaLink driver against a simulated PrusaLink."""

import pytest
from fab_agent import printers
from fab_agent.printers import orca
from fab_agent.printers.base import SendRefused, State
from fab_agent.printers.contract import PrinterContract
from fab_agent.printers.prusalink import PrusaLink
from simulated_prusalink import simulated_prusalink
from test_printer_brands import have


@have
class TestPrusaLink(PrinterContract):
    machine = orca.machine("Prusa/Prusa MK4S 0.4 nozzle") if have.args[0] is False else None
    verifies_file = False

    @pytest.fixture
    def server(self):
        with simulated_prusalink() as s:
            yield s

    @pytest.fixture
    def printer(self, server):
        return PrusaLink("mk4", self.machine, server.url, "secret")

    @pytest.mark.parametrize("word", ["BUSY", "PRINTING", "PAUSED", "ERROR", "ATTENTION", "SOMETHING_NEW"])
    def test_not_ready(self, printer, server, store, job, word):
        server.state = word
        store.approve(job, "person", "test", printer.name)
        with pytest.raises(SendRefused):
            printer.send(job, store)
        assert not server.files

    def test_wrong_password(self, server):
        with pytest.raises(RuntimeError, match="password"):
            PrusaLink("mk4", self.machine, server.url, "nope").status()

    def test_no_usb(self, printer, server, store, job):
        server.usb = False
        store.approve(job, "person", "test", printer.name)
        with pytest.raises(SendRefused, match="upload failed"):
            printer.send(job, store)

    def test_exact_bytes(self, printer, server, job):
        printer.upload(job, "a b#?é.gcode.3mf")
        assert server.files == {"a b#?é.gcode": job.gcode().encode()}

    def test_loads_from_config(self, tmp_path, server):
        c = tmp_path / "printers.toml"
        c.write_text(f'[printer.mk4]\ntype="prusalink"\nurl="{server.url}"\npassword="secret"\nmachine="Prusa/Prusa MK4S 0.4 nozzle"\n')
        with printers.connect("mk4", c) as p:
            assert p.status().state is State.IDLE
