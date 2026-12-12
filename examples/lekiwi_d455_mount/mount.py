"""Intel RealSense D455 under-plate mount for the LeKiwi base (build123d).

Frame: mm, LeKiwi base frame (origin on the floor below the base centre, x forward, y left, z up).
The mount hangs below the top plate (underside z 82.1) from the plate's front M3 hole row
(x 100, y 0 and +-20) with M3 x 16 screws from the plate top into hex nuts held in traps on the
flange underside, and holds the D455 by its two rear M4 holes.
Nothing rises above z 82.1. The depth origin (left IR imager) sits at x 129, y 47.5, as high as
the plate allows for the chosen tilt (pitch down, positive).

  python mount.py OUT_DIR [--tilt 5] [--with-pose]

writes d455_mount.step (installed pose, base frame) and d455_mount_print.stl (flipped onto the plate
face for printing); --with-pose adds d455_mount_base.stl and d455_mount_pose.json, the part and the
camera pose in the base frame.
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
                       Pos, RectangleRounded, RegularPolygon, Rot, chamfer, export_step, export_stl, extrude, fillet, insert)

# ---- LeKiwi (base frame, mm) ----
PLATE_UNDERSIDE_Z = 82.1
PLATE_T = 7.0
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
M3_CLEAR_D = 3.4                      # ISO 273 normal (fit case clearance_m3)
NUT_AF = 5.75                         # ISO 4032 M3 nut trap across flats (fit case nut_trap_m3, design value)
NUT_M = 2.4                           # ISO 4032 M3 nut height
TRAP_DEPTH = 3.0                      # nut sits 0.6 mm below the flange underside
SCREW_L = 16.0                        # M3: 7 plate + 6 flange + 2.4 nut = 15.4, tip flush with the flange underside
RELIEF_H = 4.0                        # full-depth height of the nut entry path below the flange, then a 45 deg run-out
BACK_T = 6.0
BACK_HALF_W = 55.0
M4_CLEAR_D = 4.5                      # ISO 273 normal
M4_CB_D = 7.6                         # ISO 4762 M4 head 7.0 + clearance
M4_UNDER_HEAD = 4.5                   # M4 x 8 reaches 3.5 mm into the camera; the datasheet allows 4 mm at most
M4_CB_DEPTH = BACK_T - M4_UNDER_HEAD
RIB_T = 4.0
FLANGE_R = 5.0                        # rear corners of the flange
BACK_R = 6.0                          # lower corners of the back plate
BACK_R_BED = 3.0                      # its corners at the plate face, small because they print as an overhang
BACK_UP = 12.0                        # back plate extension above the housing, trimmed at the plate face
RIB_Y = 26.0                          # outer face flush with the flange side, inner face clear of the nut traps
RELIEF_HALF_W = 4.0                   # nut across corners 6.64 / 2 + clearance; reaches the rib's inner face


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
    above = Pos(0, 0, PLATE_UNDERSIDE_Z + 50) * Box(1000, 1000, 100)
    # back plate, in the camera frame; it runs up to the plate face so the whole part starts on the bed
    # when printed upside down
    back = K * Pos((back_x0 + back_x1) / 2, yc, BACK_UP / 2) * Box(BACK_T, 2 * BACK_HALF_W, CAM_H + BACK_UP) - above
    ends = sorted((e for e in back.edges() if abs(e.length - BACK_T) < 0.2 and abs(abs(e.center().Y) - BACK_HALF_W) < 0.01
                   and e.bounding_box().size.X > BACK_T / 2), key=lambda e: e.center().Z)
    back = fillet(ends[:2], BACK_R)
    ends = [e for e in back.edges() if abs(abs(e.center().Y) - BACK_HALF_W) < 0.01
            and e.bounding_box().min.Z > PLATE_UNDERSIDE_Z - 0.01]
    back = fillet(ends, BACK_R_BED)
    with BuildPart() as p:
        # flange against the plate underside
        with Locations(Pos((FLANGE_X[0] + FLANGE_X[1]) / 2, 0, PLATE_UNDERSIDE_Z - FLANGE_T / 2)):
            Box(FLANGE_X[1] - FLANGE_X[0], 2 * FLANGE_HALF_W, FLANGE_T)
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
        # round the flange's rear corners, the ribs' ends with them
        with BuildSketch(Plane.XY) as outline:
            with Locations(((FLANGE_X[0] + 200) / 2, 0)):
                RectangleRounded(200 - FLANGE_X[0], 2 * FLANGE_HALF_W, FLANGE_R)
        extrude(amount=PLATE_UNDERSIDE_Z, mode=Mode.INTERSECT)
        insert(back)
        # nothing above the plate underside, nothing inside the camera
        with Locations(Pos(0, 0, PLATE_UNDERSIDE_Z + 50)):
            Box(1000, 1000, 100, mode=Mode.SUBTRACT)
        with Locations(K * Pos((ORIGIN_BEHIND_FRONT - BACK_FROM_ORIGIN) / 2, yc, 0)):
            Box(CAM_D, CAM_W, CAM_H + 2 * BACK_UP, mode=Mode.SUBTRACT)
        # M3 through-holes, hex nut traps in the flange underside (flats facing the back plate)
        under = PLATE_UNDERSIDE_Z - FLANGE_T
        with Locations(*[Pos(HOLE_X, y, PLATE_UNDERSIDE_Z - FLANGE_T / 2) for y in HOLE_Y]):
            Cylinder(M3_CLEAR_D / 2, FLANGE_T + 1, mode=Mode.SUBTRACT)
        with BuildSketch(Plane.XY.offset(under)):
            with Locations(*[(HOLE_X, y) for y in HOLE_Y]):
                RegularPolygon(NUT_AF / 2, 6, major_radius=False, rotation=30)
        extrude(amount=TRAP_DEPTH, mode=Mode.SUBTRACT)
        # nut entry path: the back plate's rear face overhangs the traps, so it is relieved below them
        rx = HOLE_X + NUT_AF / 2
        run = rx - FLANGE_X[0]
        relief = [(FLANGE_X[0], under), (rx, under), (rx, under - RELIEF_H), (FLANGE_X[0], under - RELIEF_H - run)]
        for y in HOLE_Y:
            with BuildSketch(Plane.XZ.offset(-y)):
                Polygon(*relief, align=None)
            extrude(amount=RELIEF_HALF_W, both=True, mode=Mode.SUBTRACT)
        # M4 clearance and counterbores through the back plate
        for sy in (-1, 1):
            ky = yc + sy * M4_SPACING / 2
            with Locations(K * Pos((back_x0 + back_x1) / 2, ky, 0) * Rot(0, 90, 0)):
                Cylinder(M4_CLEAR_D / 2, BACK_T + 1, mode=Mode.SUBTRACT)
            if M4_CB_DEPTH > 0:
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
    under = PLATE_UNDERSIDE_Z - FLANGE_T
    rib_z = under - 4.0
    return {
        "mirror": ["XZ"],
        "material_at": {"rib +y": (rib_x, RIB_Y, rib_z), "rib -y": (rib_x, -RIB_Y, rib_z),
                        "flange centre": (HOLE_X - 6, 0, PLATE_UNDERSIDE_Z - FLANGE_T / 2),
                        **{f"trap floor y{y:+.0f}": (HOLE_X + 2.3, y, under + TRAP_DEPTH + 0.2) for y in HOLE_Y}},
        "empty_at": {**{f"flange corner {s:+d}": (FLANGE_X[0] + 0.5, s * (FLANGE_HALF_W - 0.5), under + 1.0)
                        for s in (-1, 1)},
                     **{f"back plate corner {s:+d}": _k_xyz(tilt, -BACK_FROM_ORIGIN - BACK_T / 2,
                                                            -LEFT_IR_Y + s * (BACK_HALF_W - 0.5), -CAM_H / 2 + 0.5)
                        for s in (-1, 1)},
                     **{f"M3 hole y{y:+.0f}": (HOLE_X, y, PLATE_UNDERSIDE_Z - 1.0) for y in HOLE_Y},
                     **{f"nut trap y{y:+.0f}": (HOLE_X + 2.7, y, under + TRAP_DEPTH - 0.2) for y in HOLE_Y},
                     **{f"nut entry y{y:+.0f}": (HOLE_X + 2.7, y, under - RELIEF_H + 0.2) for y in HOLE_Y},
                     **{f"M4 hole y{s * M4_SPACING / 2:+.1f}": _k_xyz(tilt, -BACK_FROM_ORIGIN - BACK_T / 2,
                                                                   -LEFT_IR_Y + s * M4_SPACING / 2, 0.0)
                        for s in (-1, 1)}},
        # M4 screws and their driver come from behind the back plate; M3 nuts slide in from behind under the flange, then up
        "tool_access": {**{f"M4 driver y{s * M4_SPACING / 2:+.1f}": {
                               "from": _k_xyz(tilt, -BACK_FROM_ORIGIN - M4_UNDER_HEAD - 0.01, -LEFT_IR_Y + s * M4_SPACING / 2, 0.0),
                               "to": _k_xyz(tilt, -BACK_FROM_ORIGIN - 80.0, -LEFT_IR_Y + s * M4_SPACING / 2, 0.0), "d": 7.5}
                           for s in (-1, 1)},
                        **{f"M3 nut y{y:+.0f}": {"from": (HOLE_X, y, under + TRAP_DEPTH - 0.05), "to": (HOLE_X, y, under - 3.5),
                                                 "d": 5.5} for y in HOLE_Y},
                        **{f"M3 nut y{y:+.0f} from behind": {"from": (HOLE_X, y, under - 1.75), "to": (HOLE_X - 60.0, y, under - 1.75),
                                                             "d": 3.4} for y in HOLE_Y}},
    }


def _k_xyz(tilt: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    bx, bz = k_point(tilt, x, z)
    return (bx, ORIGIN_Y + y, bz)


def camera_box(tilt: float):
    with BuildPart() as c:
        with Locations(cam_location(tilt) * Pos((ORIGIN_BEHIND_FRONT - BACK_FROM_ORIGIN) / 2, -LEFT_IR_Y, 0)):
            Box(CAM_D, CAM_W, CAM_H)
    return c.part


def nut_path(y: float):
    """The volume an M3 nut sweeps from below the flange up to its seat (nominal nut, ISO 4032)."""
    under = PLATE_UNDERSIDE_Z - FLANGE_T
    with BuildPart() as n:
        with BuildSketch(Plane.XY.offset(under - NUT_M - 1.0)):
            with Locations((HOLE_X, y)):
                RegularPolygon(5.5 / 2, 6, major_radius=False, rotation=30)
        extrude(amount=NUT_M + 1.0 + TRAP_DEPTH)
    return n.part


def pose(tilt: float) -> dict:
    cam = camera_box(tilt).bounding_box()
    return {"tilt_deg_down": tilt, "depth_origin_m": [ORIGIN_X / 1000, ORIGIN_Y / 1000, origin_z(tilt) / 1000],
            "frame": "LeKiwi base frame: floor below base centre, x forward, y left, z up",
            "housing_bbox_mm": {"min": [round(v, 2) for v in (cam.min.X, cam.min.Y, cam.min.Z)],
                                "max": [round(v, 2) for v in (cam.max.X, cam.max.Y, cam.max.Z)]}}


def main(out: Path, tilt: float, with_pose: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    part = build(tilt)
    failures = check_intent(part, intent(tilt))
    if failures:
        raise SystemExit("the mount does not match its design intent: " + "; ".join(failures))
    export_step(part, str(out / "d455_mount.step"))
    printed = part.rotate(Axis.X, 180)
    bb = printed.bounding_box()
    printed = printed.translate((-bb.center().X, -bb.center().Y, -bb.min.Z))
    export_stl(printed, str(out / "d455_mount_print.stl"), tolerance=0.01, angular_tolerance=0.1)
    info = pose(tilt) | {"volume_cm3": round(part.volume / 1000, 1), "valid": bool(part.is_valid),
                         "solids": len(part.solids())}
    if with_pose:
        export_stl(part, str(out / "d455_mount_base.stl"), tolerance=0.01, angular_tolerance=0.1)
        (out / "d455_mount_pose.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--tilt", type=float, default=5.0)
    ap.add_argument("--with-pose", action="store_true")
    a = ap.parse_args()
    main(a.out, a.tilt, a.with_pose)
