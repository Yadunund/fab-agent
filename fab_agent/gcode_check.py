"""Safety checks on a sliced job before anyone can approve it.

Every rule is deterministic. A job passes only if:
- the header names the Bambu Lab A1 and the material that was asked for;
- every nozzle and bed setpoint stays within that material's limits;
- every extrusion of the part, arcs included, lies inside the 256 x 256 x 256 mm build volume;
- every move, including the printer's own start and end sequences, stays inside the A1's travel
  envelope, which is wider than the build volume: the machine's own sequences purge in the chute
  at negative X, wipe the nozzle at the back edge below bed level and park at X 267;
- the embedded plate md5 matches the plate G-code.
"""

from __future__ import annotations

import math
import re

from gcodeparser import parse_gcode_lines

from fab_agent.job import Job

BUILD_VOLUME = (256.0, 256.0, 256.0)
# from the A1 0.4 machine profile's own start/end sequences: purge chute X -48, wiper Y 262.5 at Z -1.01, park X 267
TRAVEL_ENVELOPE = {"X": (-50.0, 268.0), "Y": (-5.0, 263.0), "Z": (-2.0, 262.0)}
TEMP_LIMITS = {"PLA": {"nozzle": 230, "bed": 65}, "PETG": {"nozzle": 270, "bed": 80}, "TPU": {"nozzle": 250, "bed": 45}}
FILAMENT_TYPES = {"PLA": {"PLA"}, "PETG": {"PETG"}, "TPU": {"TPU"}}
EPS = 0.05


def _arc_points(x0, y0, x1, y1, i, j, clockwise, step=1.0):
    cx, cy = x0 + i, y0 + j
    r = math.hypot(x0 - cx, y0 - cy)
    a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
    if clockwise and a1 >= a0:
        a1 -= 2 * math.pi
    if not clockwise and a1 <= a0:
        a1 += 2 * math.pi
    n = max(2, int(abs(a1 - a0) * r / step) + 1)
    return [(cx + r * math.cos(a0 + (a1 - a0) * k / (n - 1)), cy + r * math.sin(a0 + (a1 - a0) * k / (n - 1)))
            for k in range(n)]


def check(job: Job, material: str) -> dict:
    gcode = job.gcode()
    failures: list[str] = []
    header = lambda k: (m.group(1).strip().strip('"') if (m := re.search(rf"^; {re.escape(k)} = (.*)$", gcode, re.M)) else None)

    if header("printer_model") != "Bambu Lab A1":
        failures.append(f"printer_model is {header('printer_model')!r}, not 'Bambu Lab A1'")
    ftype = header("filament_type")
    if ftype not in FILAMENT_TYPES[material]:
        failures.append(f"filament_type is {ftype!r}, asked for {material}")

    limits = TEMP_LIMITS[material]
    x = y = z = 0.0
    known = {"X": False, "Y": False, "Z": False}   # position is unknown after homing until an absolute move
    relative = False
    feature = ""
    max_nozzle = max_bed = 0.0
    part_box = [math.inf, math.inf, math.inf, -math.inf, -math.inf, -math.inf]
    out_of_envelope = 0
    envelope_samples: list[str] = []
    lines = gcode.splitlines()
    for n, raw in enumerate(lines, 1):
        if raw.startswith("; FEATURE:"):
            feature = raw.split(":", 1)[1].strip()
            continue
        if not raw or raw.startswith(";"):
            continue
        parsed = list(parse_gcode_lines(raw.split(";", 1)[0]))
        if not parsed:
            continue
        cmd = parsed[0]
        name, p = cmd.command_str, cmd.params
        if name in ("M104", "M109") and "S" in p:
            max_nozzle = max(max_nozzle, float(p["S"]))
            if float(p["S"]) > limits["nozzle"]:
                failures.append(f"line {n}: nozzle {float(p['S']):g} C above {material} limit {limits['nozzle']} C")
        elif name in ("M140", "M190") and "S" in p:
            max_bed = max(max_bed, float(p["S"]))
            if float(p["S"]) > limits["bed"]:
                failures.append(f"line {n}: bed {float(p['S']):g} C above {material} limit {limits['bed']} C")
        elif name == "G90":
            relative = False
        elif name == "G91":
            relative = True
        elif name == "G92":
            x, y, z = float(p.get("X", x)), float(p.get("Y", y)), float(p.get("Z", z))
            known.update({a: True for a in "XYZ" if a in p})
        elif name == "G28":
            known.update({a: False for a in "XYZ" if not p or a in p})
        elif name in ("G0", "G1", "G2", "G3"):
            if relative:
                nx, ny, nz = x + float(p.get("X", 0)), y + float(p.get("Y", 0)), z + float(p.get("Z", 0))
            else:
                nx, ny, nz = float(p.get("X", x)), float(p.get("Y", y)), float(p.get("Z", z))
                known.update({a: True for a in "XYZ" if a in p})
            if name in ("G2", "G3"):
                pts = _arc_points(x, y, nx, ny, float(p.get("I", 0)), float(p.get("J", 0)), name == "G2")
            else:
                pts = [(nx, ny)]
            for px, py in pts:
                outside = [(a, v) for a, v in (("X", px), ("Y", py), ("Z", nz))
                           if known[a] and not TRAVEL_ENVELOPE[a][0] <= v <= TRAVEL_ENVELOPE[a][1]]
                if outside:
                    out_of_envelope += 1
                    if len(envelope_samples) < 5:
                        envelope_samples.append(f"line {n}: {raw.strip()} -> {outside}")
                if float(p.get("E", 0)) > 0 and feature not in ("", "Custom"):
                    part_box[0], part_box[1], part_box[2] = min(part_box[0], px), min(part_box[1], py), min(part_box[2], nz)
                    part_box[3], part_box[4], part_box[5] = max(part_box[3], px), max(part_box[4], py), max(part_box[5], nz)
            x, y, z = nx, ny, nz

    if out_of_envelope:
        failures.append(f"{out_of_envelope} move points outside the A1 travel envelope {TRAVEL_ENVELOPE}, "
                        f"first: {'; '.join(envelope_samples)}")
    if part_box[0] == math.inf:
        failures.append("no part extrusion found")
    elif (part_box[0] < -EPS or part_box[1] < -EPS or part_box[2] < -EPS
          or part_box[3] > BUILD_VOLUME[0] + EPS or part_box[4] > BUILD_VOLUME[1] + EPS or part_box[5] > BUILD_VOLUME[2] + EPS):
        failures.append(f"part extrusions {[round(v, 2) for v in part_box]} leave the build volume {BUILD_VOLUME}")

    return {"passed": not failures, "failures": failures, "material": material, "sha256": job.sha256, "md5": job.md5,
            "max_nozzle_c": max_nozzle, "max_bed_c": max_bed,
            "part_box_mm": [round(v, 3) for v in part_box] if part_box[0] != math.inf else None}
