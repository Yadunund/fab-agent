"""The interface holds for popular brands: each slices on its real profile, and every way of sending a job is covered."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import pytest
import trimesh

from fab_agent import printers
from fab_agent.gcode_check import check
from fab_agent.job import Job
from fab_agent.printers import orca
from fab_agent.printers.contract import PrinterContract
from fab_agent.printers.klipper import Klipper
from fab_agent.printers.sd_card import SdCard
from fab_agent.slicer import slice_part

# one per firmware and geometry family: corner and centre origins, square and round beds, plain and macro start sequences
BRANDS = {
    "Prusa/Prusa MK4S 0.4 nozzle": (125, 105), "Creality/Creality K1 (0.4 nozzle)": (110, 110),
    "Creality/Creality Ender-3 V3 SE 0.4 nozzle": (110, 110), "Elegoo/Elegoo Centauri Carbon 0.4 nozzle": (128, 128),
    "Anycubic/Anycubic Kobra 3 0.4 nozzle": (127.5, 127.5), "Voron/Voron 2.4 350 0.4 nozzle": (175, 175),
    "Qidi/Qidi Q1 Pro 0.4 nozzle": (122.5, 122.5), "Sovol/Sovol SV08 0.4 nozzle": (175, 175),
    "Flashforge/Flashforge Adventurer 5M 0.4 Nozzle": (0, 0), "FLSun/FLSun V400 0.4 nozzle": (0, 0),
    "Artillery/Artillery Sidewinder X4 Pro 0.4 nozzle": (120, 125), "BBL/Bambu Lab H2S 0.4 nozzle": (170, 160),
}
have = pytest.mark.skipif(not (orca.PROFILES / "Voron").exists(), reason="profiles of other makers not downloaded; run setup")


@have
@pytest.mark.parametrize("profile,centre", BRANDS.items())
def test_every_brand_slices_centred_and_is_really_checked(tmp_path, profile, centre):
    m = orca.machine(profile)
    trimesh.creation.box((30, 20, 3)).export(tmp_path / "p.stl")
    job = Job.load(slice_part(tmp_path / "p.stl", tmp_path, m))
    report = check(job, "PLA", m)
    assert report["passed"], report["failures"]
    assert 190 <= report["max_nozzle_c"] <= 240 and 40 <= report["max_bed_c"] <= 70
    x0, y0, _, x1, y1, _ = report["part_box_mm"]
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx(centre, abs=0.1) and m.bed_centre == pytest.approx(centre, abs=0.2)
    another = orca.machine("Voron/Voron 2.4 250 0.4 nozzle")
    assert not another.made_for(job) and not check(job, "PLA", another)["passed"]


@have
@pytest.mark.parametrize("profile", BRANDS)
def test_every_brand_gets_a_brim_when_the_part_needs_one(tmp_path, profile):
    m = orca.machine(profile)
    trimesh.creation.annulus(r_min=22.8, r_max=24.5, height=25).export(tmp_path / "p.stl")
    job = Job.load(slice_part(tmp_path / "p.stl", tmp_path, m))
    report = check(job, "PLA", m)
    assert job.has_brim() and report["passed"], report["failures"]


@have
def test_bed_shapes():
    square, middle, round_ = (orca.machine(n) for n in ("Voron/Voron 2.4 350 0.4 nozzle",
                                                        "Flashforge/Flashforge Adventurer 5M 0.4 Nozzle", "FLSun/FLSun V400 0.4 nozzle"))
    assert square.on_bed(1, 1) and not square.on_bed(-1, 1)
    assert middle.on_bed(-109, -109) and not middle.on_bed(111, 0)
    assert round_.on_bed(0, 149) and not round_.on_bed(120, 120) and "round bed" in round_.describe()


@have
def test_limits_and_travel_can_be_set_for_one_printer(tmp_path):
    c = tmp_path / "printers.toml"
    c.write_text('[printer.p1s]\ntype = "sd_card"\nfolder = "."\nmachine = "BBL/Bambu Lab P1S 0.4 nozzle"\n'
                 'travel = {X = [-50, 270]}\nlimits = {PLA = [255, 60]}\n')
    m = printers.machine("p1s", c)
    assert m.travel["X"] == (-50, 270) and m.materials["PLA"].nozzle_max_c == 255 and m.materials["PETG"].nozzle_max_c == 270
    for bad, why in (("Nobody/X", "add a maker with"), ("Voron/Voron 9", "closest: Voron")):
        with pytest.raises(RuntimeError, match=why):
            orca.machine(bad)


@have
def test_finding_and_trying_a_machine(tmp_path, monkeypatch, capsys):
    from fab_agent.__main__ import main
    assert orca.find("creality ender-3 v3 se 0.4") == ["Creality/Creality Ender-3 V3 SE 0.4 nozzle"] and orca.find("nobody") == []
    c = tmp_path / "printers.toml"
    c.write_text('[printer.good]\ntype = "sd_card"\nfolder = "."\nmachine = "FLSun/FLSun V400 0.4 nozzle"\n'
                 '[printer.hot]\ntype = "sd_card"\nfolder = "."\nmachine = "BBL/Bambu Lab P1S 0.4 nozzle"\n')
    monkeypatch.setattr(printers, "CONFIG", c)
    assert main(["try-printer", "good"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["origin"].startswith("centre") and {r["material"] for r in report["results"]} == {"PLA", "PETG", "TPU"}
    assert main(["try-printer", "hot"]) == 1
    assert any("above PLA limit" in f for r in json.loads(capsys.readouterr().out)["results"] for f in r["failures"])
    assert main(["try-printer", "missing"]) == 1


class FakeMoonraker(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps({"result": body}).encode())

    def do_GET(self):
        s = self.server
        if self.path.startswith("/printer/objects/query"):
            self.reply({"status": {"webhooks": {"state": s.klippy, "state_message": "MCU lost"}, "virtual_sdcard": {"progress": 0.25},
                                   "print_stats": {"state": s.state, "filename": s.file, "print_duration": 60.0, "message": ""}}})
        else:
            name = unquote(self.path.rsplit("/", 1)[1])
            self.reply(s.files[name]) if name in s.files else self.reply("not found", 404)

    def do_POST(self):
        s, url = self.server, urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if url.path == "/server/files/upload":
            head, content = body.split(b"filename=", 1)[1].split(b"\r\n\r\n", 1)
            s.files[head.split(b'"')[1].decode()] = content.split(b"\r\n--" + body.split(b"\r\n", 1)[0][2:], 1)[0]
        elif url.path == "/printer/print/start":
            s.file, s.state = parse_qs(url.query)["filename"][0], "printing"
        elif url.path == "/printer/print/cancel":
            s.state = "cancelled"
        self.reply("ok")


@pytest.fixture
def moonraker():
    s = ThreadingHTTPServer(("127.0.0.1", 0), FakeMoonraker)
    s.klippy, s.state, s.file, s.files = "ready", "standby", "", {}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


@have
class TestKlipper(PrinterContract):
    machine = orca.machine("Voron/Voron 2.4 350 0.4 nozzle") if have.args[0] is False else None

    @pytest.fixture
    def printer(self, moonraker):
        return Klipper("voron", self.machine, f"http://127.0.0.1:{moonraker.server_port}")

    def test_a_printer_that_is_not_ready_gets_nothing(self, printer, moonraker, store, job):
        moonraker.klippy = "shutdown"
        assert printer.status().error == "MCU lost"
        store.approve(job, "person", "test", printer.name)
        with pytest.raises(printers.SendRefused, match="unknown"):
            printer.send(job, store)
        assert not moonraker.files


@have
class TestSdCard(PrinterContract):
    machine = orca.machine("Creality/Creality Ender-3 V3 SE 0.4 nozzle") if have.args[0] is False else None

    @pytest.fixture
    def printer(self, tmp_path):
        (tmp_path / "card").mkdir()
        return SdCard("ender", self.machine, tmp_path / "card")

    def test_the_card_holds_plain_gcode(self, printer, store, job):
        store.approve(job, "person", "test", printer.name)
        printer.send(job, store)
        files = list(printer.folder.iterdir())
        assert len(files) == 1 and files[0].suffix == ".gcode" and files[0].read_text() == job.gcode()

    def test_the_packed_file_for_printers_that_want_it(self, tmp_path, store, job):
        (tmp_path / "c").mkdir()
        p = SdCard("bambu", self.machine, tmp_path / "c", "gcode.3mf")
        store.approve(job, "person", "test", p.name)
        sent = p.send(job, store)
        assert (tmp_path / "c" / sent["remote"]).read_bytes() == job.path.read_bytes()

    def test_a_missing_card_is_an_error(self, printer):
        printer.folder.rmdir()
        with pytest.raises(RuntimeError, match="insert the card"):
            printer.status()


def test_a_job_can_be_rewritten_and_a_bed_setpoint_changed_on_any_machine(tmp_path):
    m = printers.machine(printers.MOCK)
    trimesh.creation.box((30, 20, 3)).export(tmp_path / "p.stl")
    job = Job.load(slice_part(tmp_path / "p.stl", tmp_path, m))
    assert "M140 S90" not in job.gcode()
    edited = job.rewritten(tmp_path / "edited.gcode.3mf", lambda g: m.set_bed_c(g, 90))
    assert edited.gcode() != job.gcode() and "M140 S90" in edited.gcode() and edited.sha256 != job.sha256
    assert not check(edited, "PLA", m)["passed"]


def test_an_isolated_simulated_printer_is_private_and_reports_what_it_received(tmp_path):
    with printers.isolated(printers.MOCK) as (printer, received):
        assert printer.status().state is printers.State.IDLE and list(received.iterdir()) == []
        with printers.isolated(printers.MOCK) as (other, other_received):
            assert other.mqtt_port != printer.mqtt_port and other_received != received
    with pytest.raises(ValueError):
        with printers.isolated("somewhere"):
            pass
