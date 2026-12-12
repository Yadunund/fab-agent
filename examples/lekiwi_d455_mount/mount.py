"""Intel RealSense D455 under-plate mount for the LeKiwi base (build123d).

Frame: mm, LeKiwi base frame (origin on the floor below the base centre, x forward, y left, z up).
The mount hangs below the top plate (underside z 82.1) from the plate's front M3 hole row
(x 100, y 0 and +-20) through heat-set inserts, and holds the D455 by its two rear M4 holes.
Nothing rises above z 82.1. The depth origin (left IR imager) sits at x 129, y 47.5, as high as
the plate allows for the chosen tilt (pitch down, positive).

  python mount.py OUT_DIR [--tilts 5 0 10]

writes, per tilt: d455_mount_tiltNN_base.stl/.step (installed pose, base frame),
d455_mount_tiltNN_print.stl (flipped onto the plate face for printing) and a pose JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fab_agent.intent import check as check_intent  # noqa: E402
from build123d import (Align, Axis, Box, BuildPart, BuildSketch, Cylinder, Location, Locations, Mode, Plane, Polygon,
                       Pos, Rot, chamfer, export_step, export_stl, extrude)

# ---- LeKiwi (base frame, mm) ----
PLATE_UNDERSIDE_Z = 82.1
HOLE_X = 100.0
HOLE_Y = (-20.0, 0.0, 20.0)

# ---- D455 (Intel D400 datasheet 337029-017): housing 124 x 29 x 26 mm ----
CAM_W, CAM_H, CAM_D = 124.0, 29.0, 26.0
ORIGIN_BEHIND_FRONT = 4.65            # depth origin behind the front glass
BACK_FROM_ORIGIN = CAM_D - ORIGIN_BEHIND_FRONT   # 21.35
LEFT_IR_Y = 47.5                      # left imager left of the housing centre
M4_SPACING = 95.0                     # rear M4 holes, centred on the housing, on the origin's height

# ---- target ----
ORIGIN_X, ORIGIN_Y = 129.0, LEFT_IR_Y
TOP_CLEAR = 0.5                       # gap between the housing and the plate underside

# ---- mount ----
FLANGE_X = (91.0, 112.0)                # front end trimmed by the camera's back face
FLANGE_HALF_W = 28.0
FLANGE_T = 9.0
INSERT_HOLE_D = 4.0                   # M3 heat-set insert (fit case insert_m3, design value)
INSERT_DEPTH = 6.5
BACK_T = 6.0
BACK_HALF_W = 55.0
M4_CLEAR_D = 4.5                      # ISO 273 normal
M4_CB_D = 7.6                         # ISO 4762 M4 head 7.0 + clearance
M4_CB_DEPTH = 2.0                     # leaves 4 mm under the head: M4 x 8 reaches 4 mm into the camera
RIB_T = 4.0
BACK_UP = 12.0                        # back plate extension above the housing, trimmed at the plate face
RIB_Y = 24.0


def origin_z(tilt: float) -> float:
    """Highest depth-origin height that keeps the tilted housing below the plate underside."""
    t = math.radians(tilt)
    top = max(-x * math.sin(t) + (CAM_H / 2) * math.cos(t) for x in (-BACK_FROM_ORIGIN, ORIGIN_BEHIND_FRONT))
    return round(PLATE_UNDERSIDE_Z - TOP_CLEAR - top, 2)


def cam_location(tilt: float) -> Location:
    """Camera frame K (x along the optical axis, y left, z up in the housing) in the base frame."""
    return Location((ORIGIN_X, ORIGIN_Y, origin_z(tilt))) * Rot(0, tilt, 0)


def k_point(tilt: float, x: float, z: float) -> tuple[float, float]:
    t = math.radians(tilt)
    return (ORIGIN_X + x * math.cos(t) + z * math.sin(t), origin_z(tilt) - x * math.sin(t) + z * math.cos(t))


def build(tilt: float):
    K = cam_location(tilt)
    yc = -LEFT_IR_Y                       # housing centre line in K
    back_x0, back_x1 = -BACK_FROM_ORIGIN - BACK_T, -BACK_FROM_ORIGIN
    with BuildPart() as p:
        # flange against the plate underside
        with Locations(Pos((FLANGE_X[0] + FLANGE_X[1]) / 2, 0, PLATE_UNDERSIDE_Z - FLANGE_T / 2)):
            Box(FLANGE_X[1] - FLANGE_X[0], 2 * FLANGE_HALF_W, FLANGE_T)
        # back plate, in the camera frame; it runs up to the plate face (trimmed below) so the whole
        # part starts on the bed when printed upside down
        with Locations(K * Pos((back_x0 + back_x1) / 2, yc, BACK_UP / 2)):
            Box(BACK_T, 2 * BACK_HALF_W, CAM_H + BACK_UP)
        # side ribs tying the flange to the back plate
        bx, bz = k_point(tilt, back_x0, -CAM_H / 2 + 2)
        tx, tz = k_point(tilt, back_x0, CAM_H / 2)
        rib = [(FLANGE_X[0], PLATE_UNDERSIDE_Z - FLANGE_T), (bx + 0.5, bz), (tx + 0.5, min(tz, PLATE_UNDERSIDE_Z)),
               (FLANGE_X[0], PLATE_UNDERSIDE_Z)]
        for y in (-RIB_Y, RIB_Y):
            # Plane.XZ's normal is -Y, so offset(-y) places the sketch at +y; extrude both ways to centre the rib
            with BuildSketch(Plane.XZ.offset(-y)):
                Polygon(*rib, align=None)
            extrude(amount=RIB_T / 2, both=True)
        # nothing above the plate underside, nothing inside the camera
        with Locations(Pos(0, 0, PLATE_UNDERSIDE_Z + 50)):
            Box(1000, 1000, 100, mode=Mode.SUBTRACT)
        with Locations(K * Pos((ORIGIN_BEHIND_FRONT - BACK_FROM_ORIGIN) / 2, yc, 0)):
            Box(CAM_D, CAM_W, CAM_H + 2 * BACK_UP, mode=Mode.SUBTRACT)
        # heat-set insert holes from the plate face
        with Locations(*[Pos(HOLE_X, y, PLATE_UNDERSIDE_Z - INSERT_DEPTH / 2) for y in HOLE_Y]):
            Cylinder(INSERT_HOLE_D / 2, INSERT_DEPTH, mode=Mode.SUBTRACT)
        # M4 clearance and counterbores through the back plate
        for sy in (-1, 1):
            ky = yc + sy * M4_SPACING / 2
            with Locations(K * Pos((back_x0 + back_x1) / 2, ky, 0) * Rot(0, 90, 0)):
                Cylinder(M4_CLEAR_D / 2, BACK_T + 1, mode=Mode.SUBTRACT)
            with Locations(K * Pos(back_x0 + M4_CB_DEPTH / 2 - 0.05, ky, 0) * Rot(0, 90, 0)):
                Cylinder(M4_CB_D / 2, M4_CB_DEPTH + 0.1, mode=Mode.SUBTRACT)
    part = p.part
    # first-layer (plate face) outline chamfered for elephant's foot; the slicer's own compensation covers
    # any edge too short to chamfer
    face = part.faces().filter_by(Axis.Z).sort_by(Axis.Z)[-1]
    edges = [e for e in face.outer_wire().edges() if e.length > 1.0]
    for size in (0.4, 0.3):
        try:
            return part.chamfer(size, None, edges)
        except ValueError:
            continue
    return part


def intent(tilt: float) -> dict:
    """What the part must be, checked against every build (fab_agent.intent)."""
    rib_x = FLANGE_X[0] + 7.0                 # well inside the rib triangle below the flange
    rib_z = PLATE_UNDERSIDE_Z - FLANGE_T - 4.0
    return {
        "mirror": ["XZ"],
        "material_at": {"rib +y": (rib_x, RIB_Y, rib_z), "rib -y": (rib_x, -RIB_Y, rib_z),
                        "flange centre": (HOLE_X - 6, 0, PLATE_UNDERSIDE_Z - FLANGE_T / 2)},
        "empty_at": {**{f"insert hole y{y:+.0f}": (HOLE_X, y, PLATE_UNDERSIDE_Z - 1.0) for y in HOLE_Y},
                     **{f"M4 hole y{s * M4_SPACING / 2:+.1f}": _k_xyz(tilt, -BACK_FROM_ORIGIN - BACK_T / 2,
                                                                   -LEFT_IR_Y + s * M4_SPACING / 2, 0.0)
                        for s in (-1, 1)}},
    }


def _k_xyz(tilt: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    bx, bz = k_point(tilt, x, z)
    return (bx, ORIGIN_Y + y, bz)


def camera_box(tilt: float):
    with BuildPart() as c:
        with Locations(cam_location(tilt) * Pos((ORIGIN_BEHIND_FRONT - BACK_FROM_ORIGIN) / 2, -LEFT_IR_Y, 0)):
            Box(CAM_D, CAM_W, CAM_H)
    return c.part


def pose(tilt: float) -> dict:
    cam = camera_box(tilt).bounding_box()
    return {"tilt_deg_down": tilt, "depth_origin_m": [ORIGIN_X / 1000, ORIGIN_Y / 1000, origin_z(tilt) / 1000],
            "frame": "LeKiwi base frame: floor below base centre, x forward, y left, z up",
            "housing_bbox_mm": {"min": [round(v, 2) for v in (cam.min.X, cam.min.Y, cam.min.Z)],
                                "max": [round(v, 2) for v in (cam.max.X, cam.max.Y, cam.max.Z)]}}


def main(out: Path, tilts: list[float]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for tilt in tilts:
        name = f"d455_mount_tilt{int(round(tilt)):02d}"
        part = build(tilt)
        failures = check_intent(part, intent(tilt))
        if failures:
            raise SystemExit(f"{name} does not match its design intent: " + "; ".join(failures))
        export_step(part, str(out / f"{name}_base.step"))
        export_stl(part, str(out / f"{name}_base.stl"), tolerance=0.01, angular_tolerance=0.1)
        printed = part.rotate(Axis.X, 180)
        bb = printed.bounding_box()
        printed = printed.translate((-bb.center().X, -bb.center().Y, -bb.min.Z))
        export_stl(printed, str(out / f"{name}_print.stl"), tolerance=0.01, angular_tolerance=0.1)
        export_step(printed, str(out / f"{name}_print.step"))
        info = pose(tilt) | {"volume_cm3": round(part.volume / 1000, 1), "valid": bool(part.is_valid),
                             "solids": len(part.solids())}
        (out / f"{name}_pose.json").write_text(json.dumps(info, indent=2))
        print(name, json.dumps(info))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--tilts", type=float, nargs="+", default=[5.0, 0.0, 10.0])
    a = ap.parse_args()
    main(a.out, a.tilts)
