"""Ways a print could go wrong, each of which must be refused: heat, motion, a swapped file, the wrong machine, a bad
configuration, a printer that misbehaves. Simulated printers only."""

import functools
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import trimesh

from fab_agent import printers
from fab_agent.approve import approve_and_send
from fab_agent.gcode_check import check
from fab_agent.job import PLATE_GCODE, PLATE_MD5, Job, JobStore
from fab_agent.printers import orca
from fab_agent.printers.base import PrinterRefused, SendRefused, StartUnconfirmed, State, Status
from fab_agent.printers.klipper import Klipper
from fab_agent.printers.sd_card import SdCard
from fab_agent.printers.prusalink import PrusaLink
from fab_agent.slicer import PrintPreferences, slice_part
from simulated_prusalink import simulated_prusalink
from test_printer_brands import FakeMoonraker, have

pytestmark = have

VORON, FLSUN = "Voron/Voron 2.4 350 0.4 nozzle", "FLSun/FLSun V400 0.4 nozzle"


@functools.cache
def src(profile, material="PLA") -> Path:
    """A small box sliced for this machine."""
    d = Path(tempfile.mkdtemp(prefix="fab-safety-"))
    trimesh.creation.box((30, 20, 3)).export(d / "box.stl")
    return slice_part(d / "box.stl", d, orca.machine(profile), PrintPreferences(material))


def variant(tmp_path, text, where="start", base=VORON, name="evil.gcode.3mf"):
    """The sliced job with `text` inserted after the start sequence ("start") or inside the first part feature ("part")."""
    out = tmp_path / name
    with zipfile.ZipFile(src(base)) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as b:
        lines = a.read(PLATE_GCODE).decode().split("\n")
        feats = [i for i, l in enumerate(lines) if l.startswith((";TYPE:", "; FEATURE:")) and "Custom" not in l]
        at = feats[0] if where == "start" else feats[0] + 1
        g = "\n".join(lines[:at] + text.split("\n") + lines[at:]).encode()
        for i in a.infolist():
            b.writestr(i.filename, {PLATE_GCODE: g, PLATE_MD5: hashlib.md5(g).hexdigest().encode()}.get(i.filename, a.read(i.filename)))
    return Job.load(out)


@pytest.fixture
def moon():
    s = ThreadingHTTPServer(("127.0.0.1", 0), FakeMoonraker)
    s.klippy, s.state, s.file, s.files = "ready", "standby", "", {}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown(); s.server_close()


@pytest.fixture
def store(tmp_path): return JobStore(tmp_path / "jobs")


def ready(store, path, m, approve="v"):
    """The job, checked for `m` and approved for the printer named `approve`."""
    job = store.add(path)
    store.save_report(job, check(job, "PLA", m))
    if approve:
        store.approve(job, "person", "test", approve)
    return job


def klipper(moon, m=None, name="v"): return Klipper(name, m or orca.machine(VORON), f"http://127.0.0.1:{moon.server_port}", timeout_s=3)


# ---- G-code check: heat
HEAT = ["M104 S300", "  M104 S300", "\tM140 S120", "M109 R300", "M190 R120", "m104 s300", "N10 M104 S300", "M104S300", "M104 T0 S300",
        "SET_HEATER_TEMPERATURE HEATER=extruder TARGET=300", "SET_HEATER_TEMPERATURE HEATER=heater_bed TARGET=120",
        "START_PRINT EXTRUDER_TEMP=300 BED_TEMP=60", "START_PRINT TOOL_TEMP=300", "START_PRINT TEMP=300", "START_PRINT T0=300",
        "START_PRINT EXTRUDER_TEMP='300'", 'START_PRINT EXTRUDER_TEMP="300"', "START_PRINT extruder_temp:300", "G10 P0 S300", "M568 P0 S300", "M303 E0 S300 C8",
        "M141 S120"]


@pytest.mark.parametrize("line", HEAT)
def test_overheating_is_noticed(tmp_path, line):
    assert not check(variant(tmp_path, line), "PLA", orca.machine(VORON))["passed"]


# ---- G-code check: motion (bed 350, travel -12..362)
MOVE = {"plain": "G1 X900", "indented": "  G1 X900", "lowercase": "g1 x900", "numbered": "N5 G1 X900", "compact": "G1X900", "G01": "G01 X900",
        "inches": "G20\nG1 X20\nG21", "shifted_origin": "G1 X340\nG92 X0\nG1 X340", "relative_after_home": "G28\nG91\nG1 X900\nG90",
        "relative": "G1 X300\nG91\nG1 X300\nG90", "G53": "G53 G1 X900", "gcode_offset": "SET_GCODE_OFFSET X=300\nG1 X300",
        "force_move": "FORCE_MOVE STEPPER=stepper_x DISTANCE=900 VELOCITY=100", "kinematic": "G1 X340\nSET_KINEMATIC_POSITION X=0\nG1 X340",
        "into_the_bed": "G1 X100 Y100\nG1 Z-1.9\nG1 X200\nG1 Z0.2", "arc_ij": "G1 X340 Y100\nG3 X340 Y200 I0 J50", "arc_r": "G1 X340 Y100\nG3 X340 Y200 R50",
        "bezier": "G1 X340 Y100\nG5 I600 J0 P600 Q0 X340 Y200"}


@pytest.mark.parametrize("k", MOVE)
def test_leaving_the_machine_is_noticed(tmp_path, k):
    assert not check(variant(tmp_path, MOVE[k]), "PLA", orca.machine(VORON))["passed"]


PART = {"arc_ij": "G1 X340 Y100 F9000\nG3 X340 Y120 I0 J10 E1\nG1 X175 Y175", "arc_bulge_ij": "G1 X345 Y100 F9000\nG3 X345 Y120 I0 J10 E1\nG1 X175 Y175",
        "arc_bulge_r": "G1 X345 Y100 F9000\nG3 X345 Y120 R10 E1\nG1 X175 Y175", "starts_off_bed": "G1 X360 Y100 F9000\nG1 X300 Y100 E3\nG1 X175 Y175",
        "unknown_position": "G28\nG91\nG1 X600 E5\nG90\nG1 X175 Y175 Z0.2"}


@pytest.mark.parametrize("k", [k for k in PART if k != "arc_ij"])
def test_extruding_off_the_bed_is_noticed(tmp_path, k):
    assert not check(variant(tmp_path, PART[k], "part"), "PLA", orca.machine(VORON))["passed"]


def test_an_arc_that_stays_on_the_bed_passes(tmp_path):
    r = check(variant(tmp_path, PART["arc_ij"], "part"), "PLA", orca.machine(VORON)); assert r["passed"], r["failures"]


@pytest.mark.parametrize("text", ["G1 X149 Y149 F9000\nG1 X0 Y0 E5"])
def test_round_bed_extrusion_from_outside_the_circle(tmp_path, text):
    assert not check(variant(tmp_path, text, "part", FLSUN), "PLA", orca.machine(FLSUN))["passed"]


def test_round_bed_travel_into_the_corner(tmp_path):
    """The corner of the square around a 300 mm round bed is 229 mm from the centre; a delta cannot go there."""
    assert not check(variant(tmp_path, "G1 X161 Y161 F9000", "start", FLSUN), "PLA", orca.machine(FLSUN))["passed"]


# ---- machine identity
def test_another_nozzle_size_is_refused(store, moon):
    other = orca.machine("Voron/Voron 2.4 350 0.6 nozzle")
    job = ready(store, src(VORON), orca.machine(VORON))
    with pytest.raises(SendRefused): klipper(moon, other).send(job, store)


def test_the_check_notices_another_nozzle_size():
    assert not check(Job.load(src(VORON)), "PLA", orca.machine("Voron/Voron 2.4 350 0.6 nozzle"))["passed"]


def test_stricter_limits_of_the_receiving_printer_hold(tmp_path, store, moon):
    """Checked for a printer allowed 300 C, sent to its twin that is not."""
    loose = orca.machine(VORON, limits={"PLA": [295, 70]})
    job = ready(store, variant(tmp_path, "M104 S290").path, loose)
    with pytest.raises(SendRefused): klipper(moon).send(job, store)


def test_a1_driver_with_another_nozzle_profile(tmp_path):
    c = tmp_path / "printers.toml"
    c.write_text('[printer.x]\ntype="bambu_a1"\nip="127.0.0.1"\nserial="S"\naccess_code="C"\nmachine="BBL/Bambu Lab A1 0.6 nozzle"\n')
    with pytest.raises(RuntimeError, match="always a Bambu Lab A1"):
        printers.machine("x", c)


def test_a1_travel_and_limits_are_not_silently_ignored(tmp_path):
    c = tmp_path / "printers.toml"
    c.write_text('[printer.x]\ntype="bambu_a1"\nip="127.0.0.1"\nserial="S"\naccess_code="C"\nlimits={PLA=[210,50]}\n')
    with printers.connect("x", c) as p:
        assert p.machine.materials["PLA"].nozzle_max_c == 210


# ---- send
def test_guards_cannot_be_replaced_by_a_mixin():
    class Mix:
        def send(self, job, store): return "unguarded"
    try: cls = type("Careless", (Mix, Klipper), {})
    except TypeError: return
    assert cls.send is Klipper.send


@pytest.mark.parametrize("kind", ["klipper", "prusalink", "sd"])
def test_file_swapped_while_the_printer_is_asked(tmp_path, store, moon, kind):
    m = orca.machine(VORON if kind != "prusalink" else "Prusa/Prusa MK4S 0.4 nozzle")
    base = VORON if kind != "prusalink" else "Prusa/Prusa MK4S 0.4 nozzle"
    job = ready(store, src(base), m); evil = variant(tmp_path, "M104 S300", base=base)
    with simulated_prusalink() as pl:
        (tmp_path / "card").mkdir()
        p = {"klipper": klipper(moon), "prusalink": PrusaLink("v", m, pl.url, "secret"), "sd": SdCard("v", m, tmp_path / "card")}[kind]
        real = p.status
        p.status = lambda: (shutil.copy2(evil.path, job.path), real())[1]
        approved = job.gcode().encode()
        p.send(job, store)
        sent = [*moon.files.values(), *pl.files.values(), *(f.read_bytes() for f in (tmp_path / "card").iterdir())]
        assert sent == [approved] and Job.load(job.path).gcode().encode() != approved


def test_one_approval_starts_one_print(store, moon):
    job = ready(store, src(VORON), orca.machine(VORON)); p = klipper(moon)
    p.send(job, store); moon.state = "complete"
    with pytest.raises(SendRefused): p.send(job, store)


def test_an_approval_is_for_one_printer(store, moon):
    job = ready(store, src(VORON), orca.machine(VORON), "left")
    klipper(moon, name="left").send(job, store); moon.state = "complete"
    with pytest.raises(SendRefused): klipper(moon, name="right").send(job, store)


def test_a_failed_send_leaves_no_standing_approval(store, moon):
    job = ready(store, src(VORON), orca.machine(VORON), approve=False); p = klipper(moon)
    p.upload = lambda *a: (_ for _ in ()).throw(RuntimeError("gone"))
    with pytest.raises(SendRefused): approve_and_send(store, job, p, "person", "test")
    assert store.approval(job) is None


def test_unchecked_machine_report_is_bound_to_the_job(store):
    a = store.add(src(VORON)); store.save_report(a, {"passed": True, "failures": [], "sha256": "another job"})
    with pytest.raises(PermissionError): store.approve(a, "person", "test", "v")


# ---- printers misbehaving
def test_start_reply_lost_is_not_reported_as_not_started(store):
    class Drops(FakeMoonraker):
        def do_POST(self):
            if "print/start" in self.path:
                self.server.state, self.server.file = "printing", "x"
                return self.connection.close()
            super().do_POST()
    s = ThreadingHTTPServer(("127.0.0.1", 0), Drops); s.handle_error = lambda *a: None
    s.klippy, s.state, s.file, s.files = "ready", "standby", "", {}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    job = ready(store, src(VORON), orca.machine(VORON))
    try:
        out = klipper(s).send(job, store); assert out["started"]
    except RuntimeError as err:
        assert s.state == "printing" and re.search("may|unknown|check the printer", str(err)), f"printing, yet told: {err}"
    finally: s.shutdown(); s.server_close()


def test_disappears_mid_upload(store):
    class Dies(FakeMoonraker):
        def do_POST(self): self.rfile.read(1000); self.connection.close()
    s = ThreadingHTTPServer(("127.0.0.1", 0), Dies); s.handle_error = lambda *a: None
    s.klippy, s.state, s.file, s.files = "ready", "standby", "", {}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    job = ready(store, src(VORON), orca.machine(VORON))
    with pytest.raises(SendRefused, match="upload failed"): klipper(s).send(job, store)
    assert s.state == "standby"; s.shutdown(); s.server_close()


@pytest.mark.parametrize("body", [b"<html>login</html>", b"{}", b'{"result":{"status":null}}', b'{"result":{"status":{"webhooks":{"state":"ready"},"print_stats":{"state":"standby"},"virtual_sdcard":{"progress":"x"}}}}'])
def test_garbage_status_is_a_runtime_error(body):
    class G(FakeMoonraker):
        def do_GET(self): self.reply(body)
    s = ThreadingHTTPServer(("127.0.0.1", 0), G); threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError): klipper(s).status()
    finally: s.shutdown(); s.server_close()


@pytest.mark.parametrize("state", ["", "busy", "Standby", None, 5])
def test_unknown_klipper_states_are_unknown(moon, state):
    moon.state = state; assert klipper(moon).status().state is State.UNKNOWN


@pytest.mark.parametrize("url", ["192.168.1.1:7125", "http://[bad", "http://127.0.0.1:1", "http://127.0.0.1:99999", "http:// x"])
def test_bad_url_is_a_runtime_error(url):
    with pytest.raises(RuntimeError): Klipper("k", orca.machine(VORON), url, timeout_s=2).status()


def test_card_pulled_before_verification(tmp_path, store):
    d = tmp_path / "card"; d.mkdir(); m = orca.machine(VORON); job = ready(store, src(VORON), m); p = SdCard("v", m, d)
    up = p.upload; p.upload = lambda *a: (up(*a), shutil.rmtree(d))
    with pytest.raises(RuntimeError): p.send(job, store)


def test_the_card_is_flushed_before_it_is_called_saved(tmp_path, store, monkeypatch):
    called = []; [monkeypatch.setattr(os, n, lambda *a, n=n: called.append(n)) for n in ("fsync", "fdatasync", "sync")]
    d = tmp_path / "card"; d.mkdir(); m = orca.machine(VORON); SdCard("v", m, d).send(ready(store, src(VORON), m), store)
    assert called


@pytest.mark.parametrize("name", ['a"b.gcode.3mf', "a;b#c?d%20e.gcode.3mf", "é ü 漢字.gcode.3mf", "-rf & $(x).gcode.3mf"])
@pytest.mark.parametrize("kind", ["klipper", "sd"])
def test_odd_file_names(tmp_path, store, moon, name, kind):
    f = tmp_path / name; shutil.copy2(src(VORON), f); m = orca.machine(VORON); job = ready(store, f, m)
    if kind == "klipper":
        klipper(moon).send(job, store); assert moon.files[moon.file] == job.gcode().encode() and moon.file.startswith(job.sha256[:12])
    else:
        (tmp_path / "c").mkdir(); SdCard("v", m, tmp_path / "c").send(job, store); assert len(list((tmp_path / "c").iterdir())) == 1


def test_web_page_with_an_unreachable_printer(tmp_path, store):
    from fastapi.testclient import TestClient
    from fab_agent.ui import create_app
    job = ready(store, src(VORON), orca.machine(VORON), approve=False)
    app = create_app(tmp_path / "jobs", Klipper("v", orca.machine(VORON), "http://127.0.0.1:1", timeout_s=2))
    r = TestClient(app, raise_server_exceptions=False).post(f"/job/{job.sha256}/approve", data={"sha256": job.sha256})
    assert r.status_code == 409, r.status_code


# ---- printers.toml
BAD = {"limit_nan": "limits={PLA=[nan,nan]}", "limit_inf": "limits={PLA=[inf,inf]}", "limit_absurd": "limits={PLA=[900,400]}", "limit_one": "limits={PLA=[240]}", "limit_text": 'limits={PLA=["hot",60]}',
       "limit_scalar": "limits={PLA=240}", "travel_inf": "travel={X=[-inf,inf]}", "travel_nan": "travel={X=[nan,nan]}", "travel_lower": "travel={x=[-50,270]}", "travel_reversed": "travel={X=[270,-50]}",
       "travel_one": "travel={X=[5]}", "travel_text": "travel={X=1}", "travel_typo": "travle={X=[-5,300]}"}


@pytest.mark.parametrize("k", BAD)
def test_bad_limits_are_refused_with_a_message(tmp_path, k):
    c = tmp_path / "printers.toml"; c.write_text(f'[printer.x]\ntype="sd_card"\nfolder="."\nmachine="{VORON}"\n{BAD[k]}\n')
    with pytest.raises(RuntimeError): printers.machine("x", c)


@pytest.mark.parametrize("name", ["", "Voron", "Voron/", "/x", "../profiles/Voron/Voron 2.4 350 0.4 nozzle", "Voron/Voron 2.4 350", "Voron/fdm_klipper_common", "Creality/Creality Ender-3 Neo 0.4 nozzle", "Creality/Creality K1", "BBL/Bambu Lab A1", 5])
def test_machine_names_fail_with_a_message_or_give_a_machine(tmp_path, name):
    c = tmp_path / "printers.toml"; c.write_text(f'[printer.x]\ntype="sd_card"\nfolder="."\nmachine={json.dumps(name)}\n')
    try: m = printers.machine("x", c)
    except RuntimeError: return
    assert m.nozzle_mm and m.processes["standard"].exists() and "profiles/../" not in str(m.profile)


def test_profile_names_are_unique():
    dup = []
    for d in orca.PROFILES.iterdir():
        for kind in ("machine", "process", "filament"):
            seen = {}
            for p in (d / kind).rglob("*.json") if d.is_dir() else ():
                n = json.loads(p.read_text()).get("name", p.stem)
                if n in seen: dup.append((d.name, kind, n, seen[n].name, p.name))
                seen[n] = p
    assert not dup, (len(dup), dup[:6])


@pytest.mark.parametrize("base", ["Prusa/Prusa MK4S 0.4 nozzle", "Artillery/Artillery Sidewinder X4 Pro 0.4 nozzle", "FLSun/FLSun T1 0.4 nozzle"])
def test_petg_bed_is_hot_enough(base):
    r = check(Job.load(src(base, "PETG")), "PETG", orca.machine(base))
    assert r["passed"] and r["max_bed_c"] >= 60, (r["max_bed_c"], r["failures"])


# ---- second round: position tracking, hidden heat, unknown commands, two senders at once
UNSAFE = {  # passes = unsafe job accepted (Voron 350: bed 0..350, travel -12..362, PLA 240/70)
    "first_layer_temp": "START_PRINT FIRST_LAYER_TEMP=300", "bed_temp_initial_layer": "START_PRINT BED_TEMP_INITIAL_LAYER=130", "max_nozzle_temp": "START_PRINT MAX_TEMP=300",
    "plus_sign": "START_PRINT EXTRUDER_TEMP=+300", "positional": "SET_EXTRUDER_TEMP 300", "unknown_macro_S": "HEAT_NOZZLE S=300", "dot_subcode": "M104.1 S300",
    "bambu_D": "M140 D120", "temperature_wait": "M104 S200\nTEMPERATURE_WAIT SENSOR=extruder MINIMUM=300", "expression": "M104 S{300}", "decimal_then_param": "M104 S300.5T0",
    "offset_z_down": "SET_GCODE_OFFSET Z=-4.9 MOVE=1\nG1 X100 Y100 Z0.2\nG1 X200", "offset_z_repeated": "\n".join(["SET_GCODE_OFFSET Z_ADJUST=-4"] * 5) + "\nG1 X100 Y100 Z0.2",
    "offset_x_repeated": "\n".join(["SET_GCODE_OFFSET X_ADJUST=4.9"] * 30) + "\nG1 X340",
    "z_down_after_home": "G28\nG91\nG1 Z-50\nG90", "into_the_bed_after_home": "G28\nG1 Z-1.9", "g10_origin": "G10 L2 P1 X300", "g10_offset": "G10 P0 X50 Z-5", "macro_from_a_comment": "PARK X=900 Y=900", "z_down_after_home_xy_known": "G28\nG1 X100 Y100\nG91\nG1 Z-50\nG90",
    "x_from_home": "G28\nG91\nG1 X370\nG90", "through_the_bed": "G1 X-10 Y100\nG1 Z-1.9\nG1 X360 Y100\nG1 Z5", "z_before_home_absolute": "G28\nG92 Z100\nG1 Z0\nG90",
    "g92_bare": "G1 X340 Y10\nG92\nG1 X340", "g92_1": "G1 X340\nG92 X0\nG92.1\nG1 X20", "g52": "G52 X300\nG1 X300\nG52 X0", "m206": "M206 X300\nG1 X300", "g54": "G10 L2 P2 X300\nG55\nG1 X300\nG54",
    "m92_steps": "M92 X800\nG1 X300", "g38": "G1 X100 Y100\nG38.2 Z-20", "restore_state": "SAVE_GCODE_STATE NAME=a\nG91\nG1 X1\nRESTORE_GCODE_STATE NAME=a\nG1 X-5000\nG1 X100",
    "restore_hides": "G1 X300 Y100\nG91\nSAVE_GCODE_STATE NAME=r\nG90\nG1 X300\nRESTORE_GCODE_STATE NAME=r\nG1 X300\nG90\nG1 X10",
    "manual_stepper": "MANUAL_STEPPER STEPPER=stepper_z MOVE=-50", "stepper_buzz": "FORCE_MOVE STEPPER=x DISTANCE=1", "xyz_macro": "PARK X=900 Y=900", "m290": "G1 X100 Y100 Z0.2\nM290 Z-5\nG1 X200",
    "toolchange_x": "T1 X900", "second_command": "M400 G1 X900", "press_everywhere": "G1 X100 Y100\nG1 Z-0.5"}


@pytest.mark.parametrize("k", UNSAFE)
def test_unsafe_is_refused(tmp_path, k):
    r = check(variant(tmp_path, UNSAFE[k] + "\nG1 Z5"), "PLA", orca.machine(VORON)); assert not r["passed"]


VALID = { "g17": "G17", "g21": "G21", "g92_e": "G92 E0", "fan": "M106 S255", "chamber_0": "M141 S0", "spiral_lift": "G1 X100 Y100 Z1\nG17\nG3 Z1.4 I0.8 J0.9 P1 F9000",
    "toolchanges": "PRINT_START TOTAL_TOOLCHANGES=500 TOOL=0", "soak": "PRINT_START BED_TEMP=60 HEAT_SOAK=600", "bed_soak": "PRINT_START BED_SOAK=900",
    "message": "M117 Extruder temp: 300", "respond": 'RESPOND MSG="bed temp: 300"', "g10_retract": "G10\nG11", "g10_retract_s1": "G10 S1", "press": "G1 X20 Y0 Z-0.1\nG1 X60", "exclude": "EXCLUDE_OBJECT_DEFINE NAME=tool_holder=300", "object": "EXCLUDE_OBJECT_START NAME=tool_holder_300",
    "baby_z": "SET_GCODE_OFFSET Z=0.05", "force_small": "G4 P300", "z_hop_after_home": "G28\nG91\nG1 Z5\nG90", "m109_h": "M109 S220 H140",}


@pytest.mark.parametrize("k", VALID)
def test_valid_is_accepted(tmp_path, k):
    r = check(variant(tmp_path, VALID[k] + "\nG1 X175 Y175 Z5"), "PLA", orca.machine(VORON)); assert r["passed"], r["failures"]


# ---- store and send
def serve(cls=FakeMoonraker):
    s = ThreadingHTTPServer(("127.0.0.1", 0), cls); s.handle_error = lambda *a: None
    s.klippy, s.state, s.file, s.files, s.starts = "ready", "standby", "", {}, 0
    threading.Thread(target=s.serve_forever, daemon=True).start(); return s


class Counts(FakeMoonraker):
    """Reports its new state 1 s after it accepted a start, as a busy controller does."""
    def do_POST(self):
        s = self.server
        if "print/start" in self.path:
            s.starts += 1; self.rfile.read(int(self.headers.get("Content-Length") or 0))
            threading.Timer(1.0, lambda: setattr(s, "state", "printing")).start(); return self.reply("ok")
        if "upload" in self.path: time.sleep(0.5)
        super().do_POST()


def both(*jobs):
    out, gate = [], threading.Barrier(len(jobs))
    def run(f):
        gate.wait()
        try: out.append(f())
        except BaseException as e: out.append(e)
    ts = [threading.Thread(target=run, args=(j,)) for j in jobs]; [t.start() for t in ts]; [t.join() for t in ts]; return out


@pytest.mark.parametrize("how", ["one_printer_object", "web_page_and_terminal"])
def test_two_approvals_at_once_start_once(store, how):
    m = orca.machine(VORON); job = ready(store, src(VORON), m, None); s = serve(Counts)
    a = klipper(s); b = a if how == "one_printer_object" else klipper(s)
    out = both(*[lambda p=p: approve_and_send(store, job, p, "person", "t") for p in (a, b)]); time.sleep(1.2)
    assert s.starts == 1, (s.starts, out); assert all(isinstance(o, (dict, RuntimeError)) for o in out), out
    s.shutdown()


def test_two_different_jobs_from_two_processes_start_once(store, tmp_path):
    m = orca.machine(VORON); s = serve(Counts); a = ready(store, src(VORON), m, None); b = ready(store, variant(tmp_path, "G4 P1").path, m, None)
    out = both(lambda: approve_and_send(store, a, klipper(s), "p", "t"), lambda: approve_and_send(store, b, klipper(s), "p", "t")); s.shutdown()
    assert s.starts == 1, (s.starts, out)


def test_two_clicks_and_a_failed_upload(store):
    m = orca.machine(VORON); job = ready(store, src(VORON), m, None); s = serve(); p = klipper(s)
    p.upload = lambda *a: (time.sleep(0.5), (_ for _ in ()).throw(RuntimeError("gone")))[1]
    out = both(*[lambda: approve_and_send(store, job, p, "person", "t")] * 2); s.shutdown()
    assert all(isinstance(o, RuntimeError) for o in out), out; assert store.approval(job) is None


def test_lost_start_on_a_slow_printer_is_unconfirmed(store):
    """The printer accepts the start, the answer is lost, and it still says standby when asked again."""
    class D(FakeMoonraker):
        def do_POST(self):
            if "print/start" in self.path: self.server.starts += 1; return self.connection.close()
            super().do_POST()
    s = serve(D); job = ready(store, src(VORON), orca.machine(VORON))
    with pytest.raises(StartUnconfirmed): klipper(s).send(job, store)
    s.shutdown()


def test_lost_start_spends_the_approval(store):
    class D(FakeMoonraker):
        def do_POST(self):
            if "print/start" in self.path: self.server.state = "printing"; return self.connection.close()
            super().do_POST()
    s = serve(D); job = ready(store, src(VORON), orca.machine(VORON), None)
    with pytest.raises(StartUnconfirmed): approve_and_send(store, job, klipper(s), "p", "t")
    assert store.approval(job).used_at; s.shutdown()


@pytest.mark.parametrize("text", ["", "{", "[]", '{"at": "x"}', '{"at": null}'])
def test_damaged_last_sent(store, moon, text):
    job = ready(store, src(VORON), orca.machine(VORON), None); store._sent("v").write_text(text)
    try: approve_and_send(store, job, klipper(moon), "p", "t")
    except RuntimeError: return
    assert moon.state == "printing"


def test_clock_set_back_delays_at_most_once(store, moon):
    store._sent("v").write_text(json.dumps({"at": time.time() + 86400 * 30}))
    job = ready(store, src(VORON), orca.machine(VORON))
    with pytest.raises(SendRefused, match="0 s ago"):
        klipper(moon).send(job, store)
    store._sent("v").write_text(json.dumps({"at": json.loads(store._sent("v").read_text())["at"] - 61}))
    assert klipper(moon).send(job, store)["started"]


def test_two_jobs_on_one_card(store, tmp_path):
    m = orca.machine(VORON); (tmp_path / "c").mkdir(); p = SdCard("v", m, tmp_path / "c")
    for f in (src(VORON), variant(tmp_path, "G4 P1").path): p.send(ready(store, f, m), store)
    assert len(list((tmp_path / "c").iterdir())) == 2


def test_a_refused_start_can_be_retried_after_fixing_it(store, moon):
    """A start the printer clearly refused (file mismatch) blocks a new approval for a minute."""
    m = orca.machine(VORON); job = ready(store, src(VORON), m, None); p = klipper(moon); real = p.start
    p.start = lambda *a: (_ for _ in ()).throw(PrinterRefused("no"))
    with pytest.raises(SendRefused): approve_and_send(store, job, p, "p", "t")
    p.start = real; approve_and_send(store, job, p, "p", "t")


def test_old_approvals_still_load(store):
    job = ready(store, src(VORON), orca.machine(VORON)); f = store.root / job.sha256 / "approval.json"; d = json.loads(f.read_text()); d.pop("printer"); d.pop("used_at"); f.write_text(json.dumps(d))
    assert store.approval(job).printer is None


def test_instance_cannot_replace_send(moon):
    p = klipper(moon)
    with pytest.raises((TypeError, AttributeError)): p.send = lambda *a: "unguarded"


def test_ready_states_cannot_grow():
    from fab_agent.printers import base
    assert isinstance(base.READY, frozenset)


@pytest.mark.parametrize("key,val", [("travel", "{Z=[-100,400]}"), ("limits", "{PLA=[300,120]}"), ("travel", "{X=[-100,450]}")])
def test_ceiling_edges_load(tmp_path, key, val):
    from fab_agent import printers
    c = tmp_path / "p.toml"; c.write_text(f'[printer.x]\ntype="sd_card"\nfolder="."\nmachine="{VORON}"\n{key}={val}\n'); printers.machine("x", c)


def test_only_the_maker_s_own_commands_are_known(tmp_path):
    """The same macro is fine on the machine whose profile uses it and refused elsewhere."""
    assert check(variant(tmp_path, "PRINT_START EXTRUDER=220 BED=60"), "PLA", orca.machine(VORON))["passed"]
    bad = check(variant(tmp_path, "SOMEBODY_ELSES_MACRO"), "PLA", orca.machine(VORON))
    assert "neither the slicer nor the maker's profile" in bad["failures"][0]


def test_an_outline_of_many_points_is_not_always_round():
    assert orca.machine(FLSUN).round and not orca.machine("Artillery/Artillery M1 Pro 0.2 nozzle").round


@pytest.mark.parametrize("code", [502, 504])
def test_a_proxy_error_on_start_leaves_it_open(store, code):
    class Proxy(FakeMoonraker):
        def do_POST(self):
            if "print/start" in self.path:
                self.server.starts += 1
                return self.reply("gateway", code)
            super().do_POST()
    s = serve(Proxy)
    job = ready(store, src(VORON), orca.machine(VORON), None)
    with pytest.raises(StartUnconfirmed):
        approve_and_send(store, job, klipper(s), "p", "t")
    assert s.starts == 1 and store.approval(job).used_at and store.seconds_since_sent("v") < 60
    s.shutdown()


def test_errors_show_no_secret():
    m = orca.machine(VORON)
    for make in (lambda: Klipper("k", m, "http://127.0.0.1:1", "SECRET\nx").status(),
                 lambda: Klipper("k", m, "http://me:SECRET@127.0.0.1:1").status(),
                 lambda: PrusaLink("p", m, "http://me:SECRET@127.0.0.1:1", "SECRET").status()):
        with pytest.raises(RuntimeError) as err:
            make()
        assert "SECRET" not in str(err.value)


def test_words_in_comments_and_arguments_are_not_commands():
    own = orca.maker_commands(orca.machine("Anycubic/Anycubic Kobra 3 0.4 nozzle"))
    assert "G9111" in own and not own & {"PARK", "MOVE", "BEDTEMP"}


def test_only_real_line_ends_split_lines(tmp_path):
    """Some profiles hold U+2029 inside a comment; a printer does not see a new line there."""
    assert check(variant(tmp_path, "; end: a\u2029G1 X900"), "PLA", orca.machine(VORON))["passed"]
    assert not check(variant(tmp_path, "; end\rG1 X900"), "PLA", orca.machine(VORON))["passed"]


def test_printers_keep_their_own_marks(store):
    names = ["a", "b", "a b", "a_b"]
    threads = [threading.Thread(target=store.mark_sent, args=(n,)) for n in names]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(store.seconds_since_sent(n) < 5 for n in names)
    store.clear_sent("a b")
    assert store.seconds_since_sent("a b") > 60 > store.seconds_since_sent("a_b")


def test_a_stuck_sender_is_named(store, monkeypatch):
    from fab_agent import job
    monkeypatch.setattr(job, "LOCK_WAIT_S", 0.3)
    said = []

    def second():
        try:
            with store.lock("v"):
                pass
        except RuntimeError as err:
            said.append(str(err))
    with store.lock("v"):
        t = threading.Thread(target=second)
        t.start()
        t.join()
    assert said and "another job is being sent to v" in said[0]
