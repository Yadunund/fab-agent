"""Hole-size probe part: a plate with vertical through-holes of known diameters and one
horizontal hole, used to compare designed, sliced and printed hole sizes."""

import json
import sys
from pathlib import Path

from build123d import Align, Box, BuildPart, Cylinder, Locations, Mode, export_step, export_stl

DIAMETERS_MM = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
PLATE = (80.0, 24.0, 6.0)
HORIZONTAL_HOLE_MM = 5.0


def build():
    with BuildPart() as part:
        Box(*PLATE, align=(Align.CENTER, Align.CENTER, Align.MIN))
        pitch = PLATE[0] / len(DIAMETERS_MM)
        for i, d in enumerate(DIAMETERS_MM):
            x = -PLATE[0] / 2 + pitch * (i + 0.5)
            with Locations((x, -3.0, 0)):
                Cylinder(d / 2, PLATE[2], align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with Locations((0, 7.5, PLATE[2] / 2)):
            Cylinder(HORIZONTAL_HOLE_MM / 2, PLATE[0], rotation=(0, 90, 0), mode=Mode.SUBTRACT)
    return part.part


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    solid = build()
    export_step(solid, str(out / "hole_plate.step"))
    export_stl(solid, str(out / "hole_plate.stl"))
    bb = solid.bounding_box()
    meta = {"diameters_mm": DIAMETERS_MM, "plate_mm": PLATE, "horizontal_hole_mm": HORIZONTAL_HOLE_MM,
            "volume_mm3": round(solid.volume, 2), "bbox_mm": [round(bb.size.X, 3), round(bb.size.Y, 3), round(bb.size.Z, 3)],
            "solids": len(solid.solids()), "valid": bool(solid.is_valid)}
    (out / "hole_plate.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/probe")
