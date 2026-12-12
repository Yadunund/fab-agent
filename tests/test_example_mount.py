"""The LeKiwi D455 mount example: symmetric about the centreline, under the plate, clear of the camera."""

import sys
from pathlib import Path

import pytest
from build123d import Plane, mirror

from fab_agent.intent import check as check_intent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/lekiwi_d455_mount"))
import mount  # noqa: E402


def volume(shape) -> float:
    return 0.0 if shape is None else shape.volume


@pytest.mark.parametrize("tilt", [0.0, 5.0, 10.0])
def test_mount(tilt):
    part = mount.build(tilt)
    assert part.is_valid and len(part.solids()) == 1
    assert part.bounding_box().max.Z <= mount.PLATE_UNDERSIDE_Z + 1e-6
    assert volume(part & mount.camera_box(tilt)) < 1e-3
    mirrored = mirror(part, about=Plane.XZ)
    asym = volume(part - mirrored)
    assert asym < 0.5, f"{asym:.2f} mm3 of the part has no mirror image across y = 0"
    assert check_intent(part, mount.intent(tilt)) == []
