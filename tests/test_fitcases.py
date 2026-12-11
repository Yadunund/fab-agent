import json
from dataclasses import asdict
from pathlib import Path

import pytest

from fab_agent.fitcases import all_cases, reference_solid

CASES = all_cases()
ROOT = Path(__file__).resolve().parents[1]


def test_twenty_cases_with_unique_ids():
    assert len(CASES) == 20
    assert len({c.id for c in CASES}) == 20


def test_committed_catalogue_matches_generator():
    committed = json.loads((ROOT / "sim/fitcases/fitcases.json").read_text())
    assert committed == json.loads(json.dumps([asdict(c) for c in CASES]))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_window_is_sound_for_fit_class(case):
    lo, hi = case.window_mm
    assert lo < hi
    if case.fit == "clearance":
        assert lo > case.reference_dims.get("shank_mm", case.reference_dims.get("s_mm", case.reference_dims.get("dk_mm", 0)))
    if case.fit == "slip" and case.family == "bearing":
        assert hi < case.reference_dims["d_mm"]
    if case.fit == "light press":
        assert lo >= case.reference_dims["D_mm"]
    assert case.passes((lo + hi) / 2) and not case.passes(hi + 0.01) and not case.passes(lo - 0.01)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_reference_solid_is_valid_and_true_to_its_source(case):
    solid = reference_solid(case)
    assert solid.is_valid
    assert len(solid.solids()) == 1
    size = solid.bounding_box().size
    d = case.reference_dims
    if case.family == "bearing":
        assert size.X == pytest.approx(d["D_mm"], abs=1e-3)
        assert size.Z == pytest.approx(d["B_mm"], abs=1e-3)
    elif case.family == "pcb":
        assert (size.X, size.Y) == pytest.approx((85.0, 56.0), abs=1e-3)
    elif case.family == "extrusion":
        assert (size.X, size.Y) == pytest.approx((20.0, 20.0), abs=1e-3)
    elif case.id.startswith("clearance"):
        assert size.X == pytest.approx(d["shank_mm"], abs=1e-3)


def test_known_standard_values():
    by = {c.id: c for c in CASES}
    assert by["clearance_m3"].reference_dims["normal"] == 3.4          # ISO 273 medium
    assert by["bearing_608_housing"].reference_dims == {"d_mm": 8.0, "D_mm": 22.0, "B_mm": 7.0}
    assert by["bearing_625_housing"].reference_dims == {"d_mm": 5.0, "D_mm": 16.0, "B_mm": 5.0}
    assert by["nut_trap_m3"].reference_dims["s_mm"] == 5.5             # ISO 4032
    assert by["vslot_2020_tab"].reference_dims["slot_neck_mm"] == pytest.approx(6.25, abs=0.01)
    assert by["rpi4_mount_pattern"].reference_dims["hole_spacing_mm"] == [58.0, 49.0]
