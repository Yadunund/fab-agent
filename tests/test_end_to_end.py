"""Checks, the approval guard and the web page, end to end against the mock A1."""

import dataclasses
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fab_agent.gcode_check import check
from fab_agent.job import Job, JobStore
from fab_agent.printer import MOCK, Printer, SendRefused
from fab_agent.ui import create_app
from test_sim_protocol import printer as mock_printer  # noqa: F401  (fixture)


def rewrite(src: Path, dst: Path, edit) -> Path:
    """Copy a .gcode.3mf with its plate G-code edited and the embedded md5 updated to match."""
    import hashlib
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        g = edit(zin.read("Metadata/plate_1.gcode").decode()).encode()
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "Metadata/plate_1.gcode":
                data = g
            elif item.filename == "Metadata/plate_1.gcode.md5":
                data = hashlib.md5(g).hexdigest().upper().encode()
            zout.writestr(item, data)
    return dst


def test_checks_pass_on_a_clean_pla_job(sliced_probe):
    rep = check(Job.load(sliced_probe), "PLA")
    assert rep["passed"], rep["failures"]
    assert rep["max_nozzle_c"] == 220 and rep["max_bed_c"] == 65
    lo_x, lo_y, lo_z, hi_x, hi_y, hi_z = rep["part_box_mm"]
    assert 0 < lo_x < hi_x < 256 and 0 < lo_y < hi_y < 256 and hi_z <= 6.01


def test_checks_fail_on_material_mismatch(sliced_probe):
    rep = check(Job.load(sliced_probe), "PETG")
    assert not rep["passed"] and any("filament_type" in f for f in rep["failures"])


def test_checks_fail_on_hot_nozzle(sliced_probe, tmp_path):
    hot = rewrite(sliced_probe, tmp_path / "hot.gcode.3mf", lambda g: __import__("re").sub(r"(?m)^M104 S220$", "M104 S260", g, count=1))
    rep = check(Job.load(hot), "PLA")
    assert not rep["passed"] and any("nozzle 260" in f for f in rep["failures"])


def test_checks_fail_on_part_outside_volume(sliced_probe, tmp_path):
    def shift(g):
        out, feature = [], ""
        for line in g.splitlines():
            if line.startswith("; FEATURE:"):
                feature = line
            if feature.endswith("Outer wall") and line.startswith("G1 X"):
                line = line.replace("G1 X", "G1 X3", 1)  # X128 -> X3128
            out.append(line)
        return "\n".join(out)
    far = rewrite(sliced_probe, tmp_path / "far.gcode.3mf", shift)
    assert not check(Job.load(far), "PLA")["passed"]


def test_tampered_md5_is_rejected(sliced_probe, tmp_path):
    bad = tmp_path / "bad.gcode.3mf"
    with zipfile.ZipFile(sliced_probe) as zin, zipfile.ZipFile(bad, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "Metadata/plate_1.gcode.md5":
                data = b"0" * 32
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="md5"):
        Job.load(bad)


def test_no_send_without_approval_and_no_approval_before_checks(sliced_probe, tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.add(sliced_probe)
    with pytest.raises(PermissionError):
        store.approve(job, "person", "test")
    with pytest.raises(SendRefused, match="no approval"):
        Printer(MOCK).send(job, store)


def test_web_page_approve_sends_to_mock(sliced_probe, tmp_path, mock_printer):
    conn, _ = mock_printer
    port = lambda flag: int(conn[conn.index(flag) + 1])
    tgt = dataclasses.replace(MOCK, serial=conn[conn.index("--serial") + 1], access_code=conn[conn.index("--access-code") + 1],
                              mqtt_port=port("--mqtt-port"), ftps_port=port("--ftps-port"))
    store = JobStore(tmp_path / "jobs")
    job = store.add(sliced_probe)
    store.save_report(job, check(job, "PLA"))
    client = TestClient(create_app(tmp_path / "jobs", tgt))

    assert client.get("/api/status").json()["gcode_state"] == "IDLE"
    page = client.get(f"/job/{job.sha256}").text
    assert f"Approve and print {job.sha256[:8]}" in page
    assert client.get(f"/job/{job.sha256}/preview.png").headers["content-type"] == "image/png"

    assert client.post(f"/job/{job.sha256}/approve", data={"sha256": "0" * 64}).status_code == 409
    r = client.post(f"/job/{job.sha256}/approve", data={"sha256": job.sha256}, follow_redirects=False)
    assert r.status_code == 303, r.text
    status = client.get("/api/status").json()
    assert status["gcode_state"] == "RUNNING" and status["gcode_file"].endswith(job.name)
    assert "approved" in client.get(f"/job/{job.sha256}").text

    other = store.add(rewrite(sliced_probe, tmp_path / "other.gcode.3mf", lambda g: g + "\n; second job\n"))
    store.save_report(other, check(other, "PLA"))
    busy = client.post(f"/job/{other.sha256}/approve", data={"sha256": other.sha256}, follow_redirects=False)
    assert busy.status_code == 409 and "RUNNING" in busy.text
    assert store.approval(other) is None
    assert client.get("/api/status").json()["gcode_file"].endswith(job.name)


def test_terminal_approval_needs_a_person_and_the_hash(sliced_probe, tmp_path, mock_printer):
    from fab_agent.approve import in_terminal
    conn, _ = mock_printer
    port = lambda flag: int(conn[conn.index(flag) + 1])
    printer = Printer(dataclasses.replace(
        MOCK, serial=conn[conn.index("--serial") + 1], access_code=conn[conn.index("--access-code") + 1],
        mqtt_port=port("--mqtt-port"), ftps_port=port("--ftps-port")))
    store = JobStore(tmp_path / "jobs")
    job = store.add(sliced_probe)
    yes, person = (lambda _: job.sha256[:8]), (lambda: True)

    with pytest.raises(PermissionError, match="not checked"):
        in_terminal(store, job.sha256[:8], printer, ask=yes, is_terminal=person)
    store.save_report(job, check(job, "PLA"))
    with pytest.raises(PermissionError, match="interactive terminal"):
        in_terminal(store, job.sha256[:8], printer, ask=yes, is_terminal=lambda: False)
    with pytest.raises(KeyError):
        in_terminal(store, job.sha256[:3], printer, ask=yes, is_terminal=person)
    assert in_terminal(store, job.sha256[:8], printer, ask=lambda _: "y", is_terminal=person) is None
    assert store.approval(job) is None

    sent = in_terminal(store, job.sha256[:8], printer, ask=yes, is_terminal=person)
    assert sent["sha256"] == job.sha256 and store.approval(job).via == "terminal"
    assert printer.status()["gcode_state"] == "RUNNING"
    with pytest.raises(SendRefused, match="RUNNING"):
        in_terminal(store, job.sha256[:8], printer, ask=yes, is_terminal=person)


@pytest.mark.parametrize("material,strength,fineness",
                         [("PETG", "strong", "fine"), ("TPU", "light", "draft")])
def test_every_material_slices_within_its_limits(tmp_path, material, strength, fineness):
    import hole_plate
    from fab_agent.slicer import PrintPreferences, slice_part
    hole_plate.main(str(tmp_path))
    job = Job.load(slice_part(tmp_path / "hole_plate.stl", tmp_path / "sliced",
                              PrintPreferences(material, strength, fineness)))
    rep = check(job, material)
    assert rep["passed"], rep["failures"]
    assert job.settings()["filament_type"] == material


def test_approval_given_in_chat_keeps_the_words_and_the_guards(tmp_path, sliced_probe, mock_printer):
    from fab_agent.approve import in_chat
    args, _ = mock_printer
    a = dict(zip(args[::2], args[1::2]))
    printer = Printer(dataclasses.replace(MOCK, serial=a["--serial"], access_code=a["--access-code"],
                                          mqtt_port=int(a["--mqtt-port"]), ftps_port=int(a["--ftps-port"])))
    store = JobStore(tmp_path / "jobs")
    job = store.add(sliced_probe)
    with pytest.raises(PermissionError, match="not checked"):
        in_chat(store, job.sha256[:8], printer, "go")
    store.save_report(job, check(job, "PLA"))
    with pytest.raises(PermissionError, match="own words"):
        in_chat(store, job.sha256[:8], printer, " ")
    assert store.approval(job) is None
    assert in_chat(store, job.sha256[:8], printer, "go, bed clear")["sha256"] == job.sha256
    assert store.approval(job).via == "chat: go, bed clear"
