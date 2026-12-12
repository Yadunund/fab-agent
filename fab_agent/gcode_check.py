"""Safety checks on a sliced job before anyone can approve it, against the limits of the machine it was sliced for.

Every rule is deterministic. A job passes only if:
- every command is one the slicer writes itself or the maker's own profile uses; anything else is refused, and so is any
  way of moving or heating that cannot be followed here;
- it was sliced for this machine (model, nozzle and bed) and for the material that was asked for;
- it sets a nozzle and a bed temperature, and every setpoint, start macros included, stays within the material's limits;
- every extrusion of the part, arcs included, starts and ends on the printable area;
- every move, the printer's own start and end sequences included, stays inside the machine's travel range, which can be
  wider than the bed, and never goes below the bed's surface over the bed;
- the embedded plate md5 matches the plate G-code (`Job.load`).
"""

from __future__ import annotations

import math
import re

from fab_agent.job import Job
from fab_agent.printers.base import Machine
from fab_agent.printers.orca import maker_commands

EPS = 0.05
HEATING_C = 30.0            # below this a value is a heater turned off, not a temperature
CHAMBER_MAX_C = 60.0
OFFSET_MAX_MM = 5.0         # a nozzle offset larger than this is not fine adjustment
BLIND_DROP_MM = 0.15        # how far the nozzle may go down while its height is unknown

COMMAND = re.compile(r"([GMT])\s*(\d+)(?:\.(\d+))?(?![\w=:])|([GMT])(\d+)(?=[A-Z])", re.I)
PARAM = re.compile(r"([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))(?![\w=:])|([A-Z])([-+]?(?:\d+\.?\d*|\.\d+))(?=[A-Z])", re.I)
SETTING = re.compile(r"""(\w+)\s*[=:]\s*["']?\s*([-+]?\d+(?:\.\d+)?)""")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")
TEMPERATURE = re.compile(r"target|heat|extruder|hotend|nozzle|tool|bed|chamber|^t\d*$", re.I)
NOT_TEMPERATURE = re.compile(r"mesh|size|diameter|dist|length|speed|time|layer|count|index|area|_[xyz]$|^[xyz]_|min|max|flow|fan|id$|soak|change", re.I)
TEXT = {"M117", "M118", "M73", "RESPOND", "SET_DISPLAY_TEXT", "M1002",        # words for the screen, progress, names
        "EXCLUDE_OBJECT_DEFINE", "EXCLUDE_OBJECT_START", "EXCLUDE_OBJECT_END"}
SLICER = {*"G0 G1 G2 G3 G4 G10 G11 G17 G21 G28 G90 G91 G92 M82 M83 M84 M104 M106 M107 M109 M140 M141 M190 M191 M201 M203 M204 M205 M220 "
          "M221 M400 M486 M572 M573 M593 M624 M625 M900 M981 SET_VELOCITY_LIMIT SET_PRESSURE_ADVANCE SET_HEATER_TEMPERATURE SET_GCODE_OFFSET".split()} | TEXT
REFUSED = {"G5": "a curve", "G18": "an XZ arc plane", "G19": "a YZ arc plane", "G20": "inches", "G53": "machine coordinates",
           "FORCE_MOVE": "a move without limits", "MANUAL_STEPPER": "a move without limits", "G52": "a shifted origin",
           "M206": "a shifted origin", "RESTORE_GCODE_STATE": "an earlier position"}
HEAT = {"M104": "nozzle", "M109": "nozzle", "M568": "nozzle", "M140": "bed", "M190": "bed", "M141": "chamber", "M191": "chamber"}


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


class Axis:
    """Where one axis is. After homing, or when a command redefines it, only how far it has moved since is known."""

    def __init__(self, span: float):
        self.span = span                    # the whole travel: no sequence of moves can be longer
        self.value = 0.0                    # as the G-code counts
        self.shift = 0.0                    # machine position minus value
        self.offset = 0.0                   # fine adjustment on top, which homing does not undo
        self.known = False
        self.counting = False               # absolute values count from a point the G-code chose, not the machine's
        self.low = self.high = self.moved = 0.0

    @property
    def at(self) -> float:
        return self.value + self.shift + self.offset

    def home(self) -> None:
        offset = self.offset
        self.__init__(self.span)
        self.offset = offset

    def redefine(self, value: float) -> None:
        if self.known:
            self.shift = self.at - self.offset - value
        else:
            self.counting = True
        self.value = value

    def move(self, value: float, relative: bool) -> bool:
        """Returns False when an axis at an unknown position moves further than the machine is long."""
        target = self.value + value if relative else value
        if not self.known and not self.counting and not relative:
            self.known = True
        elif not self.known:
            self.moved += target - self.value
            self.low, self.high = min(self.low, self.moved), max(self.high, self.moved)
        self.value = target
        return self.known or self.high - self.low <= self.span + EPS


def check(job: Job, material: str, machine: Machine) -> dict:
    gcode = job.gcode()
    failures: list[str] = []
    limits = machine.materials[material]
    failures += machine.mismatches(job)
    ftype = (job.settings()["filament_type"] or "").split(";")[0]
    if ftype != limits.slicer_type:
        failures.append(f"filament_type is {ftype!r}, asked for {material}")

    axes = {a: Axis(hi - lo) for a, (lo, hi) in machine.travel.items()}
    x, y, z = axes["X"], axes["Y"], axes["Z"]
    relative = False
    feature = ""
    top = {"nozzle": limits.nozzle_max_c, "bed": limits.bed_max_c, "chamber": CHAMBER_MAX_C}
    hottest = {"nozzle": 0.0, "bed": 0.0, "chamber": 0.0}
    part_box = [math.inf, math.inf, math.inf, -math.inf, -math.inf, -math.inf]
    outside = off_bed = refused = 0
    samples: list[str] = []

    def heat(heater: str, value: float, n: int, line: str) -> None:
        hottest[heater] = max(hottest[heater], value)
        if value > top[heater]:
            failures.append(f"line {n}: {heater} {value:g} C above {material} limit {top[heater]:g} C ({line[:60]})")

    def out(n: int, line: str, why: str) -> None:
        nonlocal outside
        outside += 1
        if len(samples) < 5:
            samples.append(f"line {n}: {line} -> {why}")

    own = maker_commands(machine)

    def refuse(n: int, why: str) -> None:
        nonlocal refused
        refused += 1
        if refused <= 5:
            failures.append(f"line {n}: {why}")

    for n, raw in enumerate(re.split(r"\r\n|\r|\n", gcode), 1):       # what a printer takes for a line end, and nothing else
        if raw.startswith(("; FEATURE:", ";TYPE:")):        # what is being printed: the slicer writes one or the other
            feature = raw.split(":", 1)[1].strip()
            continue
        line = re.sub(r"^N\d+\s*", "", raw.split(";", 1)[0].strip(), flags=re.I)
        if not line:
            continue
        m = COMMAND.match(line)
        name = f"{(m[1] or m[4]).upper()}{int(m[2] or m[5])}" if m else line.split()[0].upper()
        if m and m[3]:
            name += f".{m[3]}"
        rest = line[m.end():] if m else line[len(name):]
        if name not in SLICER and name not in own and not re.fullmatch(r"T\d+|\W*", name):
            refuse(n, f"{line[:60]}: neither the slicer nor the maker's profile uses {name[:30]}")
            continue
        if name in TEXT:
            continue
        settings = SETTING.findall(rest)
        if name in REFUSED and (rest.strip() or name in ("G18", "G19", "G20")):
            refuse(n, f"{name} uses {REFUSED[name]}, which is not checked")
            continue
        if name == "G10" and re.search(r"[XYZ]\s*[-+]?[\d.]", rest, re.I):
            refuse(n, f"{line[:60]}: a shifted origin, which is not checked")
            continue
        if (name == "M400" or re.fullmatch(r"T\d+", name)) and re.search(r"[XYZ]\s*[-+]?[\d.]", rest, re.I):
            refuse(n, f"{line[:60]}: a move hidden behind {name}")
            continue
        if name == "SET_HEATER_TEMPERATURE":
            which = rest.lower()
            heater = "bed" if "bed" in which else "chamber" if "chamber" in which else "nozzle"
            for key, value in settings:
                if key.lower() == "target":
                    heat(heater, float(value), n, line)
            continue
        if name == "SET_GCODE_OFFSET":
            for key, value in settings:
                a, adjust = key[0].upper(), key.upper().endswith("_ADJUST")
                if a in axes and (adjust or len(key) == 1):
                    axes[a].offset = float(value) + (axes[a].offset if adjust else 0.0)
                    if not -(BLIND_DROP_MM * 2 if a == "Z" else OFFSET_MAX_MM) <= axes[a].offset <= OFFSET_MAX_MM:
                        refuse(n, f"{line[:60]} moves the origin too far")
            continue
        if name == "SET_KINEMATIC_POSITION":
            for key, value in settings:
                if key.upper() in axes:
                    axes[key.upper()].redefine(float(value))
            continue
        heats = not m and re.search("heat|temp", name, re.I)        # HEAT_NOZZLE S=220, SET_EXTRUDER_TEMP 220
        for key, value in settings + ([("temp", v) for v in NUMBER.findall(rest)] if heats and not settings else []):
            hot = re.search("temp", key, re.I) or (TEMPERATURE.search(key) and not NOT_TEMPERATURE.search(key)) or (heats and len(key) == 1)
            if hot and float(value) >= HEATING_C:                   # START_PRINT EXTRUDER_TEMP=220 BED_TEMP=60
                what = f"{key} {name}".lower() if heats else key.lower()
                heat("bed" if "bed" in what else "chamber" if "chamber" in what else "nozzle", float(value), n, line)
        if not m:
            continue

        p = {(a or c).upper(): float(b or d) for a, b, c, d in PARAM.findall(rest)}
        if name.split(".")[0] in HEAT:
            # beside a setpoint, H is how hot the nozzle may still be; a negative O lowers the present setpoint
            found = [p[k] for k in "SRDC" if k in p] or [p[k] for k in "H" if k in p]
            for value in found:
                heat(HEAT[name.split(".")[0]], value, n, line)
            if rest.strip() and not found and not p.get("O", 1) <= 0:
                refuse(n, f"{line[:60]}: a temperature that cannot be read")
        elif name in ("M303", "G10") and "S" in p:
            heat("bed" if name == "M303" and p.get("E", 0) < 0 else "nozzle", p["S"], n, line)
        elif name in ("G90", "G91"):
            relative = name == "G91"
        elif name == "G92":
            for a in axes:
                if a in p or not rest.strip():
                    axes[a].redefine(p.get(a, 0.0))
        elif name == "G28":
            words = set(re.findall(r"[XYZ]", rest.upper()))
            for a in axes:
                if not words or a in words:
                    axes[a].home()
        elif name in ("G0", "G1", "G2", "G3"):
            start, low = (x.at, y.at) if x.known and y.known else None, z.at
            for a in axes:
                if a in p and not axes[a].move(p[a], relative):
                    out(n, line, f"{a} moves further than the machine is long")
            if not z.known and z.moved < -BLIND_DROP_MM:
                out(n, line, f"the nozzle goes down {-z.moved:g} mm from an unknown height")
            placed = x.known and y.known
            if name in ("G2", "G3"):
                if "R" in p or not ("I" in p or "J" in p):
                    refuse(n, f"{line[:60]}: an arc without a centre, which is not checked")
                    continue
                if start is None or not placed:
                    out(n, line, "an arc from an unknown position")
                    continue
                points = [start, *_arc_points(*start, x.at, y.at, p.get("I", 0.0), p.get("J", 0.0), name == "G2")]
            else:
                points = [(x.at, y.at)]
                if z.known and min(low, z.at) < 0 and start and placed:     # low: look along the way, not only at the end
                    steps = int(math.dist(start, points[0])) + 1
                    points = [(start[0] + (x.at - start[0]) * k / steps, start[1] + (y.at - start[1]) * k / steps)
                              for k in range(steps + 1)]
            for px, py in points:
                why = machine.out_of_reach(px if x.known else None, py if y.known else None, (min(low, z.at) if len(points) > 1 else z.at) if z.known else None, EPS)
                if why:
                    out(n, line, why)
            if p.get("E", 0) > 0 and feature not in ("", "Custom"):
                if not (placed and z.known and start):
                    out(n, line, "extrusion at an unknown position")
                    continue
                for px, py in (points if len(points) > 1 else [start, *points]):
                    off_bed += not machine.on_bed(px + machine.nozzle_offset[0], py + machine.nozzle_offset[1], EPS)
                for px, py in points:
                    part_box[:3] = min(part_box[0], px), min(part_box[1], py), min(part_box[2], z.at)
                    part_box[3:] = max(part_box[3], px), max(part_box[4], py), max(part_box[5], z.at)

    if outside:
        failures.append(f"{outside} moves outside the travel range of {machine.name} {machine.travel}, first: {'; '.join(samples)}. "
                        "If the maker's own sequences need this, set `travel` for the printer")
    if not hottest["nozzle"] or not hottest["bed"]:
        failures.append("no nozzle or bed temperature found in the G-code, so it cannot be checked")
    if part_box[0] == math.inf:
        failures.append("no part extrusion found")
    elif off_bed or part_box[2] < -EPS or part_box[5] > machine.height + EPS:
        failures.append(f"part extrusions {[round(v, 2) for v in part_box]} leave the printable area: {machine.describe()}")

    return {"passed": not failures, "failures": failures, "material": material, "sha256": job.sha256, "md5": job.md5,
            "max_nozzle_c": hottest["nozzle"], "max_bed_c": hottest["bed"],
            "part_box_mm": [round(v, 3) for v in part_box] if part_box[0] != math.inf else None}
