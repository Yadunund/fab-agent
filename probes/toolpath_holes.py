"""Predict as-sliced vertical hole diameters from the toolpaths in a Bambu .gcode.3mf.

For each designed hole, the extrusion paths of the wall that touches the hole are collected over
the mid-height layers, a circle is fitted to their centrelines, and the printed hole diameter is
taken as the fitted diameter minus one outer-wall line width. This captures what slicing does to
a hole (polygonisation, compensation, wall placement); material shrinkage and squish are not
modelled here and come from the printed calibration coupon.
"""

import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

MOVE = re.compile(r"^(G[0-3])\s")
PARAM = re.compile(r"([XYZEIJF])(-?\d*\.?\d+)")


def read_gcode(path: Path) -> str:
    if path.suffix == ".3mf":
        with zipfile.ZipFile(path) as z:
            return z.read("Metadata/plate_1.gcode").decode()
    return path.read_text()


def setting(gcode: str, key: str) -> str | None:
    m = re.search(rf"^; {re.escape(key)} = (.*)$", gcode, re.M)
    return m.group(1).strip() if m else None


WALLS = ("Outer wall", "Inner wall")


def extrusion_points(gcode: str, z_min: float, z_max: float, features=WALLS, step_mm: float = 0.2):
    """Sampled centreline points of extruding wall moves on layers whose height lies in [z_min, z_max].

    Layer height comes from the slicer's `; Z_HEIGHT:` markers and the move's feature from
    `; FEATURE:`, so purge lines, wipes and travel at other heights are excluded."""
    x = y = z = 0.0
    layer_z = 0.0
    feature = ""
    relative_e = False
    pts = []
    for raw in gcode.splitlines():
        if raw.startswith("; Z_HEIGHT:"):
            layer_z = float(raw.split(":", 1)[1])
            continue
        if raw.startswith("; FEATURE:"):
            feature = raw.split(":", 1)[1].strip()
            continue
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("M83"):
            relative_e = True
        elif line.startswith("M82"):
            relative_e = False
        m = MOVE.match(line)
        if not m:
            continue
        p = {k: float(v) for k, v in PARAM.findall(line)}
        nx, ny, nz = p.get("X", x), p.get("Y", y), p.get("Z", z)
        extruding = p.get("E", 0.0) > 0 if relative_e else "E" in p
        if extruding and feature in features and z_min <= layer_z <= z_max and m.group(1) != "G0":
            if m.group(1) in ("G2", "G3"):
                cx, cy = x + p.get("I", 0.0), y + p.get("J", 0.0)
                r = math.hypot(x - cx, y - cy)
                a0, a1 = math.atan2(y - cy, x - cx), math.atan2(ny - cy, nx - cx)
                if m.group(1) == "G3" and a1 <= a0:
                    a1 += 2 * math.pi
                if m.group(1) == "G2" and a1 >= a0:
                    a1 -= 2 * math.pi
                n = max(2, int(abs(a1 - a0) * r / step_mm))
                for t in np.linspace(a0, a1, n):
                    pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
            else:
                n = max(2, int(math.hypot(nx - x, ny - y) / step_mm))
                for t in np.linspace(0, 1, n):
                    pts.append((x + (nx - x) * t, y + (ny - y) * t))
        x, y, z = nx, ny, nz
    return np.array(pts)


def fit_circle(pts: np.ndarray):
    a = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(axis=1)
    cx, cy, c = np.linalg.lstsq(a, b, rcond=None)[0]
    return cx, cy, math.sqrt(c + cx ** 2 + cy ** 2)


def main(gcode_path: str, meta_path: str) -> None:
    gcode = read_gcode(Path(gcode_path))
    meta = json.loads(Path(meta_path).read_text())
    plate_x, plate_y, plate_z = meta["plate_mm"]
    w_outer = float(setting(gcode, "outer_wall_line_width") or 0.42)
    layer_h = float(setting(gcode, "layer_height") or 0.2)
    pts = extrusion_points(gcode, 2 * layer_h + 0.01, plate_z - 2 * layer_h - 0.01)
    # outer-wall centreline sits w/2 inside the part outline: its bbox centre is the part centre
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    pitch = plate_x / len(meta["diameters_mm"])
    rows = []
    for i, d in enumerate(meta["diameters_mm"]):
        hc = centre + np.array([-plate_x / 2 + pitch * (i + 0.5), -3.0])
        dist = np.hypot(*(pts - hc).T)
        ring = pts[(dist > d / 2 - 0.2) & (dist < d / 2 + w_outer / 2 + 0.2)]
        _, _, r = fit_circle(ring)
        predicted = 2 * r - w_outer
        rows.append({"designed_mm": d, "predicted_mm": round(predicted, 3),
                     "error_mm": round(predicted - d, 3), "points": int(len(ring))})
    out = {"line_width_outer_mm": w_outer, "layer_height_mm": layer_h,
           "xy_hole_compensation": setting(gcode, "xy_hole_compensation"), "holes": rows}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
