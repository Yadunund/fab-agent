"""Parts that would come loose, sag, snap or vanish on the printer are noticed on the mesh and the sliced file."""

import re

import numpy as np
import pytest
import trimesh

from fab_agent import shape, slicer
from fab_agent.gcode_check import check
from fab_agent.job import Job
from fab_agent.printers.bambu import A1


def box(size, at=(0, 0, 0)):
    """A box standing on z = at[2]."""
    m = trimesh.creation.box(size)
    m.apply_translation((at[0], at[1], at[2] + size[2] / 2))
    return m


def ring(height, thickness=1.7):
    return trimesh.creation.annulus(r_min=24.5 - thickness, r_max=24.5, height=height)


def tower(*profile):
    """A closed solid from stacked polygons pulled along y: (x, z) points in order."""
    from build123d import Plane, Polyline, export_stl, extrude, make_face
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        export_stl(extrude(Plane.XZ * make_face(Polyline(*profile, close=True)), 10, both=True), str(Path(d) / "p.stl"))
        return trimesh.load(Path(d) / "p.stl")


def sliced(mesh, tmp_path, notes=None):
    mesh.export(tmp_path / "p.stl")
    return Job.load(slicer.slice_part(tmp_path / "p.stl", tmp_path / "out", A1, notes=notes))


@pytest.mark.parametrize("mesh,brim", [(ring(29.5), True), (ring(6), False), (box((30, 20, 10)), False),
                                       (trimesh.creation.icosphere(radius=15), True)])
def test_the_flat_area_is_weighed_against_the_height(mesh, brim):
    assert shape.needs_brim(mesh) is brim


def test_a_small_separate_foot_needs_a_brim():
    arch = lambda foot: tower((0, 0), (30, 0), (30, 10), (50, 10), (50, 0), (50 + foot, 0), (50 + foot, 14), (0, 14))
    assert shape.needs_brim(arch(1.5)) and not shape.needs_brim(arch(10))


def test_a_thin_ring_is_sliced_with_a_brim_and_the_person_is_told(tmp_path):
    notes = []
    job = sliced(ring(29.5), tmp_path, notes)
    report = check(job, "PLA", A1)
    assert job.has_brim() and report["passed"], report["failures"]
    assert len(notes) == 1 and notes[0].startswith("brim: ")
    x0, _, _, x1, _, _ = report["part_box_mm"]
    assert x1 - x0 == pytest.approx(2 * (24.5 + 5), abs=1.5)        # measured at the middle of the outer line


def test_a_broad_part_is_sliced_without_remarks(tmp_path):
    notes = []
    assert not sliced(box((30, 20, 10)), tmp_path, notes).has_brim() and notes == []


def test_a_missing_brim_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(slicer, "BRIM", ["--brim-type", "no_brim"])
    with pytest.raises(slicer.SliceError, match="too little of the bed"):
        sliced(ring(29.5), tmp_path)


def test_a_feature_too_thin_to_print_is_refused(tmp_path):
    on_top = tower((-20, 0), (20, 0), (20, 4), (0.15, 4), (0.15, 24), (-0.15, 24), (-0.15, 4), (-20, 4))
    with pytest.raises(slicer.SliceError, match="outline is not printed"):
        sliced(on_top, tmp_path)


def test_a_thin_feature_below_the_top_is_refused(tmp_path):
    beside = tower((-20, 0), (20, 0), (20, 20), (12, 20), (12, 4), (0.15, 4), (0.15, 14), (-0.15, 14), (-0.15, 4), (-20, 4))
    with pytest.raises(slicer.SliceError, match="outline is not printed"):
        sliced(beside, tmp_path)


def bridge(gap):
    return tower((0, 0), (12, 0), (12, 20), (12 + gap, 20), (12 + gap, 0), (24 + gap, 0), (24 + gap, 23), (0, 23))


def test_bridges_are_judged_by_length(tmp_path):
    with pytest.raises(slicer.SliceError, match="bridge: lines up to"):
        sliced(bridge(60), tmp_path)
    notes = []
    sliced(bridge(18), tmp_path, notes)
    assert [n.split(":")[0] for n in notes] == ["bridge"]
    sliced(bridge(6), tmp_path, notes := [])
    assert notes == []


def test_a_piece_in_mid_air_is_refused_in_plain_words(tmp_path):
    table = tower((-5, 0), (5, 0), (5, 30), (30, 30), (30, 33), (-30, 33), (-30, 30), (-5, 30))
    with pytest.raises(slicer.SliceError, match="cantilever"):
        sliced(table, tmp_path)


@pytest.mark.parametrize("height,ratio", [(30, 10), (80, 27)])
def test_posts_are_measured(height, ratio):
    assert shape.slender(trimesh.creation.cylinder(radius=1.5, height=height))[0] == pytest.approx(ratio, rel=0.1)


def test_a_pointed_tip_is_not_a_missing_feature(tmp_path):
    cone = trimesh.creation.cone(radius=10, height=40)
    job = sliced(cone, tmp_path)
    assert check(job, "PLA", A1)["passed"]


def test_a_long_wall_is_only_warned_about(tmp_path):
    ratio, _, wall = shape.slender(box((2, 150, 80)))
    assert ratio == pytest.approx(40, rel=0.05) and wall
    sliced(box((2, 150, 80)), tmp_path, notes := [])
    assert [n.split(":")[0] for n in notes] == ["brim", "slender"]


def test_a_needle_is_refused_and_a_tube_is_not(tmp_path):
    with pytest.raises(slicer.SliceError, match="slender"):
        sliced(trimesh.creation.cylinder(radius=1.5, height=80), tmp_path)
    assert shape.slender(trimesh.creation.annulus(r_min=16, r_max=17.5, height=70))[0] < 3


def test_holes_are_taken_off_an_island():
    found = shape.islands(ring(10), 0.0)
    assert len(found) == 1
    assert found[0].area == pytest.approx(np.pi * (24.5 ** 2 - 22.8 ** 2), rel=0.02)
    assert found[0].thickness == pytest.approx(49, rel=0.01)


def test_the_toolpath_covers_the_part(tmp_path):
    job = sliced(box((30, 20, 10)), tmp_path)
    lines = np.array([(x0, y0, x1, y1, z) for z, f, x0, y0, x1, y1 in shape.toolpath(job)])
    assert lines[:, 4].max() == pytest.approx(10, abs=0.05)
    assert np.ptp(lines[:, [0, 2]]) == pytest.approx(30, abs=0.6) and np.ptp(lines[:, [1, 3]]) == pytest.approx(20, abs=0.6)
    assert not re.search("brim", " ".join({f for _, f, *_ in shape.toolpath(job)}), re.I)


def test_a_long_flat_part_gets_no_brim_of_the_slicers_own(tmp_path):
    notes = []
    assert not sliced(box((200, 60, 12)), tmp_path, notes).has_brim() and notes == []
