"""Tests every printer driver must pass, against a simulated printer, never a real one.

Subclass `PrinterContract` in a pytest file, set `machine`, and provide one fixture, `printer`: a connected driver
whose simulated printer is idle. See tests/test_printer_bambu.py.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
import zipfile
from pathlib import Path

import pytest

from fab_agent.gcode_check import check
from fab_agent.job import PLATE_GCODE, PLATE_MD5, Job, JobStore
from fab_agent.printers.base import Machine, SendRefused, State, Status
from fab_agent.slicer import PrintPreferences, slice_part


def edited(job: Job, out: Path, old: str, new: str) -> Path:
    """A copy of the job with its G-code changed and a matching checksum."""
    with zipfile.ZipFile(job.path) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as b:
        gcode = a.read(PLATE_GCODE).decode()
        assert old in gcode
        gcode = gcode.replace(old, new).encode()
        for item in a.infolist():
            data = {PLATE_GCODE: gcode, PLATE_MD5: hashlib.md5(gcode).hexdigest().encode()}.get(item.filename, a.read(item.filename))
            b.writestr(item.filename, data)
    return out


def wait_for(printer, *states: State, timeout_s: float = 20) -> Status:
    end = time.time() + timeout_s
    while (s := printer.status()).state not in states and time.time() < end:
        time.sleep(0.3)
    assert s.state in states, s
    return s


class PrinterContract:
    machine: Machine
    material = "PLA"
    verifies_file = True        # False when the printer gives no way to compare the uploaded file before starting

    @pytest.fixture(scope="class")
    @classmethod
    def sliced(cls, tmp_path_factory) -> Path:
        """A small plate sliced for this machine."""
        import trimesh
        tmp = tmp_path_factory.mktemp("contract")
        trimesh.creation.box((20, 12, 2)).export(tmp / "plate.stl")
        return slice_part(tmp / "plate.stl", tmp, cls.machine, PrintPreferences(cls.material))

    @pytest.fixture
    def store(self, tmp_path) -> JobStore:
        return JobStore(tmp_path / "jobs")

    @pytest.fixture
    def job(self, store, sliced) -> Job:
        job = store.add(sliced)
        store.save_report(job, check(job, self.material, self.machine))
        return job

    def test_the_machine_slices_and_passes_its_own_checks(self, store, job):
        assert store.report(job)["passed"], store.report(job)["failures"]
        assert self.machine.made_for(job)

    def test_status_is_idle_and_typed(self, printer):
        s = printer.status()
        assert isinstance(s, Status) and s.state in (State.IDLE, State.FINISHED) and s.error is None
        assert s.to_dict()["state"] == s.state.value

    def test_nothing_is_sent_without_approval(self, printer, store, job):
        with pytest.raises(SendRefused, match="no approval"):
            printer.send(job, store)
        assert printer.status().state is not State.PRINTING

    def test_a_job_for_another_printer_is_refused(self, printer, store, job, tmp_path):
        name = self.machine.name
        other = store.add(edited(job, tmp_path / "other.gcode.3mf", f"; printer_model = {name}", "; printer_model = Another Printer"))
        store.save_report(other, {"passed": True, "failures": [], "sha256": other.sha256})
        store.approve(other, "person", "test", printer.name)
        with pytest.raises(SendRefused, match="Another Printer"):
            printer.send(other, store)
        assert printer.status().state is not State.PRINTING

    def test_uploading_does_not_start(self, printer, job):
        printer.upload(job, "upload-only.gcode.3mf")
        time.sleep(1)
        assert printer.status().state is not State.PRINTING

    def test_a_different_file_is_not_started(self, printer, store, job):
        if not self.verifies_file:
            pytest.skip("this printer cannot compare the file")
        approval = dataclasses.replace(store.approve(job, "person", "test", printer.name), md5="0" * 32)
        printer.upload(job, "wrong.gcode.3mf")
        with pytest.raises(RuntimeError):
            printer.start("wrong.gcode.3mf", approval)
        assert printer.status().state is not State.PRINTING

    def test_an_approved_job_prints_once_and_stops(self, printer, store, job):
        store.approve(job, "person", "test", printer.name)
        sent = printer.send(job, store)
        assert sent["sha256"] == job.sha256 and sent["printer"] == printer.name and sent["started"] == printer.starts_jobs
        if not printer.starts_jobs:
            return
        s = wait_for(printer, State.PRINTING)
        assert job.sha256[:12] in (s.file or "")
        with pytest.raises(SendRefused, match="printing"):
            printer.send(job, store)
        printer.stop()
        wait_for(printer, State.IDLE, State.FAILED, State.FINISHED)
