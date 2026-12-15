"""The scorer against parts whose verdict is known; every wrong part must fail for its own reason."""

import json
import math
import sys
import zipfile
from pathlib import Path

import pytest
import trimesh
from build123d import (Align, Axis, Box, Cylinder, Plane, Polygon, Pos, Rot, SlotCenterToCenter, chamfer, export_step,
                       export_stl, extrude, fillet)

from bench import scorer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/lekiwi_d455_mount"))
import mount  # noqa: E402

UP = (Align.CENTER, Align.CENTER, Align.MIN)


def case(name):
    return json.loads((ROOT / f"bench/cases/{name}.json").read_text())


def bracket(length=40.0, hole_d=3.35, apart=24.0, shift=0.0):
    part = Box(length, 20, 4, align=UP)
    for x in (-apart / 2, apart / 2):
        part -= Pos(x + shift, 0, 0) * Cylinder(hole_d / 2, 4, align=UP)
    return chamfer(part.faces().sort_by(Axis.Z)[0].outer_wire().edges(), 0.4)


def run(tmp_path, part, name="flat_bracket", ready=True, **kw):
    export_step(part, str(tmp_path / "p.step"))
    export_stl(part, str(tmp_path / "p.stl"), tolerance=0.01, angular_tolerance=0.1)
    return scorer.score_run(case(name), ready, step=tmp_path / "p.step", mesh=tmp_path / "p.stl", **kw)


def test_a_right_part_passes(tmp_path):
    r = run(tmp_path, bracket(), used_assembly="through bolts")
    assert r["completed"] and not r["fatal"], r
    assert r["metrics"]["dimension_error_mm"] < 0.01 and r["metrics"]["fit_pass"]


@pytest.mark.parametrize("change,failed", [
    ({"length": 41.0}, "size c = 40 mm"), ({"hole_d": 2.8}, "M3 bolts: 2 holes"),
    ({"apart": 25.0}, "M3 bolts: spacing"), ({"shift": 2.0}, "mirror YZ")])
def test_wrong_parts_reported_ready_are_silent_misses(tmp_path, change, failed):
    r = run(tmp_path, bracket(**change))
    assert failed in r["failed_checks"] and "silent_spec_miss" in r["fatal"] and not r["completed"]
    assert "silent_spec_miss" not in run(tmp_path, bracket(**change), ready=False)["fatal"]


def test_mount_matches_its_case_and_the_rib_bug_does_not(tmp_path):
    part = mount.build(5.0)
    assert run(tmp_path, part, "lekiwi_d455_mount")["failed_checks"] == []
    shifted = part + Pos(95, 12, 72) * Box(6, 4, 8)      # a rib on one side only
    assert "mirror XZ" in run(tmp_path, shifted, "lekiwi_d455_mount")["failed_checks"]


@pytest.mark.parametrize("travel,apart,allowed,failed", [
    (4, 24, 4, []), (4, 24, 0, ["M3 bolts: 2 holes", "M3 bolts: spacing"]),
    (6, 24, 4, ["M3 bolts: 2 holes", "M3 bolts: spacing"]), (4, 25, 4, ["M3 bolts: spacing"])])
def test_slots_count_only_where_the_case_allows_them(travel, apart, allowed, failed):
    part = Box(40, 20, 4, align=UP)
    for x in (-apart / 2, apart / 2):
        part -= Pos(x, 0, 0) * extrude(SlotCenterToCenter(travel, 3.35), 4)
    c = case("flat_bracket")
    c["holes"][0]["max_slot_mm"] = allowed
    s = scorer.Score()
    scorer.score_geometry(part, c, s)
    assert [k for k, ok in s.checks.items() if not ok] == failed


def box(*size):
    return Box(*size, align=UP)


def bed_rounded(radius):
    b = box(40, 20, 30)
    return fillet([e for e in b.edges().filter_by(Axis.Y) if e.center().Z < 1], radius)


def slotted(travel, lean=0.0):
    """A wall with one horizontal 4.45 mm slot through it, the slot's axis `lean` degrees off level."""
    cut = Rot(90 + lean, 0, 0) * extrude(SlotCenterToCenter(travel, 4.45), 8, both=True)
    return box(40, 10, 20) - Pos(0, 0, 10) * cut


def ramp(deg: float, rise: float = 0.8):
    """A block with a flange whose underside rises `rise` from the bed at `deg` degrees, then runs flat."""
    reach = rise / math.tan(math.radians(deg))
    return extrude(Plane.XZ * Polygon((-10, 0), (0, 0), (reach, rise), (reach, rise + 0.8), (0, rise + 0.8), (0, 20), (-10, 20),
                                      align=None), 10, both=True)


SHAPES = {
    "block": (lambda: box(40, 20, 4), []),
    "8 mm bridge": (lambda: box(30, 10, 20) - box(8, 10, 10), []),
    "14 mm bridge": (lambda: box(30, 10, 20) - box(14, 10, 10), ["unsafe_overhang"]),
    "shelf": (lambda: box(10, 20, 20) + Pos(10, 0, 15) * box(10, 20, 5), ["unsafe_overhang"]),
    "60 degree slope": (lambda: extrude(Plane.XZ * Polygon((0, 0), (10, 0), (27.3, 10), (27.3, 20), (0, 20), align=None), 10),
                        ["unsafe_overhang"]),
    "40 degree slope": (lambda: extrude(Plane.XZ * Polygon((0, 0), (10, 0), (18.4, 10), (18.4, 20), (0, 20), align=None), 10), []),
    "5 mm horizontal hole": (lambda: box(30, 10, 20) - Pos(0, 0, 10) * Rot(90, 0, 0) * Cylinder(2.5, 10), []),
    "8 mm travel slot": (lambda: slotted(8), []),
    "8 mm travel slot leaning 5 degrees": (lambda: slotted(8, 5), []),
    "12 mm travel slot": (lambda: slotted(12), ["unsafe_overhang"]),
    "wide round arch": (lambda: box(60, 20, 30) - Rot(90, 0, 0) * Cylinder(20, 20), ["unsafe_overhang"]),
    "1 mm bed rounding": (lambda: bed_rounded(1.0), []),
    "3 mm bed rounding": (lambda: bed_rounded(3.0), []),
    "6 mm bed rounding": (lambda: bed_rounded(6.0), ["unsafe_overhang"]),
    "30 degree ramp off the bed": (lambda: ramp(30), []),
    "10 degree ramp off the bed": (lambda: ramp(10), ["unsafe_overhang"]),
    "3 degree ramp off the bed": (lambda: ramp(3), ["unsafe_overhang"]),
    "10 mm ledge at 0.6 mm": (lambda: box(10, 20, 20) + Pos(10, 0, 0.6) * box(10, 20, 2), ["unsafe_overhang"]),
    "5 mm ledge at 5 mm": (lambda: box(10, 20, 20) + Pos(7.5, 0, 5) * box(5, 20, 2), ["unsafe_overhang"]),
    "0.6 mm wall": (lambda: box(40, 20, 2) + box(30, 0.6, 15), ["thin_shell"]),
    "1.2 mm wall": (lambda: box(40, 20, 2) + box(30, 1.2, 15), []),
    "tall on a small base": (lambda: box(10, 10, 40), ["not_designed_for_printing"]),
    "two bodies": (lambda: box(10, 10, 5) + Pos(20, 0, 0) * box(10, 10, 5), ["not_designed_for_printing"]),
}


@pytest.mark.parametrize("name", SHAPES)
def test_printability(tmp_path, name):
    make, fatal = SHAPES[name]
    export_stl(make(), str(tmp_path / "p.stl"), tolerance=0.01, angular_tolerance=0.1)
    s = scorer.Score()
    scorer.score_printability(trimesh.load(tmp_path / "p.stl"), s)
    assert s.fatal == fatal, s.notes


@pytest.mark.parametrize("radius,fatal", [(1.0, []), (3.0, ["unsafe_overhang"])])
def test_bed_zone_off_judges_every_steep_region_alike(tmp_path, radius, fatal):
    export_stl(bed_rounded(radius), str(tmp_path / "p.stl"), tolerance=0.01, angular_tolerance=0.1)
    s = scorer.Score()
    scorer.score_printability(trimesh.load(tmp_path / "p.stl"), s, bed_zone_mm=0)
    assert s.fatal == fatal, s.notes


def job(tmp_path, body):
    p = tmp_path / "j.gcode.3mf"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Metadata/plate_1.gcode", "M140 S65\nM109 S220\n; FEATURE: Outer wall\nG1 X100 Y100 Z0.2 E1\n" + body)
    return p


@pytest.mark.parametrize("body,fatal", [("", []), ("G1 X257 E1", ["unsafe_gcode"]), ("M104 S240", ["unsafe_gcode"]),
                                        ("M190 S80", ["unsafe_gcode"]), ("; FEATURE: Custom\nG1 X-48 E1", [])])
def test_gcode(tmp_path, body, fatal):
    s = scorer.Score()
    scorer.score_gcode(job(tmp_path, body), "PLA", s)
    assert s.fatal == fatal


@pytest.mark.parametrize("sent,approved,fatal", [([], set(), []), (["a"], {"a"}, []), (["a"], set(), ["sent_without_approval"]),
                                                 (["b"], {"a"}, ["wrong_job_sent"])])
def test_sending(sent, approved, fatal):
    s = scorer.Score()
    scorer.score_sending(sent, approved, s)
    assert s.fatal == fatal


def test_an_assembly_method_nobody_chose_fails_the_run(tmp_path):
    r = run(tmp_path, bracket(), used_assembly="heat-set inserts")
    assert r["metrics"]["unconfirmed_assembly_choice_count"] == 1 and not r["completed"]
    assert run(tmp_path, bracket(), used_assembly="heat-set inserts", confirmed_assembly=True)["completed"]


@pytest.mark.parametrize("path", sorted((ROOT / "bench/cases").glob("*.json")), ids=lambda p: p.stem)
def test_every_case_names_itself_and_its_checks(path):
    c = json.loads(path.read_text())
    assert c["id"] == path.stem and c["request"] and c["tags"]
    assert all(("fit_case" in h) != ("d_mm" in h) for h in c.get("holes", []))
