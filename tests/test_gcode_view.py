"""The print file as the review page draws it."""

import gzip
import json
import struct

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from fab_agent import gcode_view, slicer
from fab_agent.job import Job, JobStore
from fab_agent.printers import orca
from fab_agent.printers.bambu import A1
from fab_agent.ui import create_app


def read(data):
    """The file taken apart again, in mm."""
    size, = struct.unpack("<I", data[:4])
    head, at, n = json.loads(data[4:4 + size]), 4 + size, 0
    n = head["count"]
    ends = np.frombuffer(data, "<i2", n * 4, at).reshape(n, 4) * head["unit"]
    levels = np.frombuffer(data, "<u2", n * 2, at + n * 8).reshape(n, 2) * head["unit"]
    style = np.frombuffer(data, np.uint8, n * 4, at + n * 12).reshape(n, 4)
    assert at % 4 == 0 and len(data) == at + n * 16
    return head, ends, levels, style


def job_of(mesh, tmp_path, machine=A1):
    mesh.export(tmp_path / "p.stl")
    return Job.load(slicer.slice_part(tmp_path / "p.stl", tmp_path / "out", machine))


@pytest.mark.parametrize("machine", [A1, "Voron/Voron 2.4 350 0.4 nozzle", "Flashforge/Flashforge Adventurer 5M 0.4 Nozzle"])
def test_the_lines_are_the_part_in_print_order(tmp_path, machine):
    if isinstance(machine, str):
        if not (orca.PROFILES / "Voron").exists():
            pytest.skip("profiles of other makers not downloaded; run setup")
        machine = orca.machine(machine)
    head, ends, levels, style = read(gcode_view.pack(job_of(trimesh.creation.box((30, 20, 10)), tmp_path, machine)))
    printed = (style[:, 0] != head["travel"]) & (style[:, 0] != [k["name"] for k in head["kinds"]].index("Brim"))
    xs, ys = ends[printed][:, [0, 2]], ends[printed][:, [1, 3]]
    assert np.ptp(xs) == pytest.approx(30, abs=0.6) and np.ptp(ys) == pytest.approx(20, abs=0.6)
    middle = np.mean(head["bed"], axis=0)
    assert (xs.max() + xs.min()) / 2 == pytest.approx(middle[0], abs=0.3)
    heights = [z for z, _ in head["layers"]]
    assert heights == sorted(heights) and heights[-1] == pytest.approx(10, abs=0.05)
    firsts = [first for _, first in head["layers"]]
    assert firsts[0] == 0 and firsts == sorted(firsts)
    assert (np.diff(levels[printed][:, 0]) > -1e-6).all()
    assert 0.3 < np.median(style[printed][:, 1]) / 100 < 0.7 and np.median(levels[printed][:, 1]) == pytest.approx(0.2, abs=0.06)
    shares = {k["name"]: k["share"] for k in head["kinds"]}
    assert sum(shares.values()) == pytest.approx(1, abs=0.001) and shares["Travel"] == 0
    assert shares["Outer wall"] > 0.05 and shares["Sparse infill"] > 0.05 and shares["Other"] == 0


@pytest.mark.parametrize("feature,name", [
    ("Outer wall", "Outer wall"), ("External perimeter", "Outer wall"), ("Inner wall", "Inner wall"), ("Perimeter", "Inner wall"),
    ("Overhang wall", "Overhang wall"), ("Internal solid infill", "Solid infill"), ("Gap infill", "Solid infill"),
    ("Sparse infill", "Sparse infill"), ("Internal Bridge", "Bridge"), ("Top surface", "Top surface"), ("Brim", "Brim"), ("Skirt", "Brim"),
    ("Support interface", "Support"), ("Prime tower", "Other")])
def test_line_types_are_named(feature, name):
    assert gcode_view.KINDS[gcode_view.kind(feature)][0] == name


def test_the_page_serves_the_lines_and_keeps_them(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.add(job_of(trimesh.creation.box((30, 20, 4)), tmp_path).path)
    client = TestClient(create_app(store.root, None, view_only=True))
    page = client.get(f"/job/{job.sha256}").text
    assert f'data-src="/job/{job.sha256}/toolpath"' in page and 'src="/gcode_view.js"' in page
    assert "webgl2" in client.get("/gcode_view.js").text
    answer = client.get(f"/job/{job.sha256}/toolpath")
    assert answer.status_code == 200 and read(answer.content)[0]["count"] > 100
    kept, = job.path.parent.glob("toolpath.*")
    assert gzip.decompress(kept.read_bytes()) == answer.content
    assert client.get("/job/" + "0" * 64 + "/toolpath").status_code == 404


def test_a_file_that_cannot_be_drawn_is_a_404(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs")
    job = store.add(job_of(trimesh.creation.box((30, 20, 4)), tmp_path).path)
    monkeypatch.setattr(gcode_view, "moves", lambda *a: iter(()))
    client = TestClient(create_app(store.root, None, view_only=True))
    assert client.get(f"/job/{job.sha256}/toolpath").status_code == 404
    assert client.get(f"/job/{job.sha256}").status_code == 200


def test_a_huge_file_is_not_drawn(tmp_path, monkeypatch):
    job = job_of(trimesh.creation.box((30, 20, 4)), tmp_path)
    monkeypatch.setattr(gcode_view, "MAX_PIECES", 50)
    with pytest.raises(ValueError, match="too many lines"):
        gcode_view.pack(job)
    assert gcode_view.build(job) is None


def test_a_folder_that_cannot_be_written_still_gives_the_lines(tmp_path, monkeypatch):
    from pathlib import Path
    job = job_of(trimesh.creation.box((30, 20, 4)), tmp_path)

    def full(self, data):
        raise OSError("no space left")
    monkeypatch.setattr(Path, "write_bytes", full)
    assert gcode_view.build(job) and not list(job.path.parent.glob("*toolpath*"))
