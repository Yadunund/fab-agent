"""Describe any printer OrcaSlicer has a profile for: bed shape and origin, height, nozzle, materials and processes."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import re
from pathlib import Path

from fab_agent.printers.base import Machine, Material

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "external/orca-profiles/resources/profiles"
LIBRARY = "OrcaFilamentLibrary"
# Highest setpoints allowed, whatever a profile says: nozzle and bed, C.
LIMITS = {"PLA": (240.0, 70.0), "PETG": (270.0, 90.0), "TPU": (250.0, 60.0)}
CEILING_C = (300.0, 120.0)  # what `limits` in printers.toml may allow at most
LAYERS = {"draft": (0.7, 0.56, 0.83), "standard": (0.5, 0.42, 0.555), "fine": (0.3, 0.17, 0.41)}  # of the nozzle: wanted, least, most
PLATES = {"Textured PEI Plate": "textured_plate_temp", "High Temp Plate": "hot_plate_temp",      # in order of preference;
          "Engineering Plate": "eng_plate_temp"}                        # the slicer's own default is a cold plate
MARGIN_MM = 12.0            # how far start and end sequences may go beyond the bed, unless `travel` says otherwise
TRAVEL_MAX_MM = 100.0       # what `travel` in printers.toml may allow beyond the bed at most


@functools.lru_cache(maxsize=None)
def _files(maker: str, kind: str) -> dict[str, Path]:
    """Profile files by the name inside them, which is what other profiles refer to."""
    return {json.loads(p.read_text()).get("name", p.stem): p for p in sorted((PROFILES / maker / kind).rglob("*.json"))}


@functools.lru_cache(maxsize=None)
def _resolved(maker: str, kind: str, name: str) -> dict:
    """A profile with everything it inherits; filaments may inherit from the shared library."""
    for home in (maker, LIBRARY):
        if name in _files(home, kind):
            own = json.loads(_files(home, kind)[name].read_text())
            parent = own.get("inherits")
            whole = _resolved(home, kind, parent) if parent else {}
            for part in own.get("include") or []:           # Bambu Lab keeps its start and end sequences in separate files
                whole = whole | _resolved(home, kind, part)
            return whole | own
    raise RuntimeError(f"no {kind} profile {name!r} for {maker}")


def _list(value) -> list:
    """Profiles write lists as JSON lists, as one comma-separated string, or as a list holding such a string."""
    return [part for v in ([value] if isinstance(value, str) else value) for part in str(v).split(",")]


def _first(value):
    return value[0] if isinstance(value, list) else value


def _plate(filament: dict) -> str | None:
    """A plate this filament has a bed temperature for."""
    return next((plate for plate, key in PLATES.items() if float(_first(filament.get(key)) or 0) > 0), None)


def _meets(condition: str, config: dict) -> bool:
    """Whether a machine meets a `compatible_printers_condition`. Anything not understood counts as no."""
    for any_of in condition.split(" or "):
        for term in any_of.split(" and "):
            m = re.fullmatch(r"\s*(\w+)(?:\[0\])?\s*(=~|!~|==|!=)\s*(?:/(.*)/|\"([^\"]*)\"|([\d.]+))\s*", term)
            if not m:
                break
            key, op, pattern, text, number = m.groups()
            value = str(_first(config.get(key, "")))
            hit = (bool(re.search(pattern, value, re.S)) if pattern is not None
                   else value == text if text is not None else value != "" and float(value) == float(number))
            if hit == op.startswith("!"):
                break
        else:
            return True
    return False


def _usable(maker: str, kind: str, machine: str, config: dict) -> list[tuple[str, dict]]:
    """Profiles meant for this machine, by name."""
    found = []
    for name in _files(maker, kind):
        d = _resolved(maker, kind, name)
        fits = machine in d["compatible_printers"] if d.get("compatible_printers") else _meets(d.get("compatible_printers_condition") or "", config)
        if str(d.get("instantiation", "true")).lower() == "true" and fits:
            found.append((name, d))
    return found


def _materials(maker: str, profile: str, config: dict) -> dict[str, Material]:
    default = _first(config.get("default_filament_profile") or "")
    options = _usable(maker, "filament", profile, config)
    library = [(n, _resolved(LIBRARY, "filament", n)) for n in _files(LIBRARY, "filament") if n.startswith("Generic ")]
    out = {}
    for material, (nozzle, bed) in LIMITS.items():
        same = [n for n, d in options if _first(d.get("filament_type")) == material]
        pick = (default if default in same else None) or next((n for n in same if "generic" in n.lower()), None) or next(iter(same), None)
        home = maker
        if pick is None:
            pick = next((n for n, d in library if n == f"Generic {material} @System"), None)
            home = LIBRARY
        plate = _plate(_resolved(home, "filament", pick)) if pick else None
        if plate:
            out[material] = Material(_files(home, "filament")[pick], material, nozzle, bed, plate)
    return out


def _processes(maker: str, profile: str, config: dict, nozzle: float) -> dict[str, Path]:
    default = config.get("default_print_profile")
    options = _usable(maker, "process", profile, config)
    out = {}
    for fineness, part in LAYERS.items():
        want, least, most = (nozzle * p for p in part)
        near = [(abs(float(d["layer_height"]) - want), n != default, "standard" not in n.lower(), n)
                for n, d in options if d.get("layer_height") and least <= float(d["layer_height"]) <= most]
        if near:
            out[fineness] = _files(maker, "process")[min(near)[-1]]
    return out


@functools.lru_cache(maxsize=256)
def _words(profile: Path) -> frozenset[str]:
    maker, kind = profile.relative_to(PROFILES).parts[:2]
    d = _resolved(maker, kind, json.loads(profile.read_text()).get("name", profile.stem))
    text = "\n".join(part for k, v in d.items() if "gcode" in k for part in (v if isinstance(v, list) else [str(v)]))
    lines = (re.sub(r"\{[^{}]*\}", " ", line.split(";")[0]).strip() for line in re.split(r"\r\n|\r|\n|\\n", text))
    first = (re.match(r"([GMT])\s*0*(\d+(?:\.\d+)?)|(@?[A-Za-z_]\w*)", line, re.I) for line in lines)
    return frozenset((m[1] + m[2] if m[1] else m[3]).upper() for m in first if m)      # not comments, not arguments


def maker_commands(machine: Machine) -> frozenset[str]:
    """Commands the maker's own start, end and layer sequences use, for this machine and its materials."""
    files = [machine.profile, *machine.processes.values(), *(m.profile for m in machine.materials.values())]
    return frozenset().union(*(_words(f) for f in files if f.is_relative_to(PROFILES)))


def find(words: str) -> list[str]:
    """"Maker/profile" names that hold every word, whole machines only."""
    wanted = re.findall(r"[\w.]+", words.lower())
    found = []
    for maker in sorted(p.name for p in PROFILES.iterdir() if p.is_dir() and p.name != LIBRARY):
        for name in _files(maker, "machine"):
            text = re.findall(r"[\w.]+", f"{maker} {name}".lower())
            if all(any(t.startswith(w) for t in text) for w in wanted) and _whole(maker, name):
                found.append(f"{maker}/{name}")
    return found


def _whole(maker: str, name: str) -> bool:
    """Whether a profile is a machine to use, not a part other profiles share."""
    d = _resolved(maker, "machine", name)
    return bool(d.get("printable_area")) and str(d.get("instantiation", "true")).lower() == "true"


def adjusted(machine: Machine, travel: dict | None = None, limits: dict | None = None) -> Machine:
    """The machine with its own safety limits: `travel` {"X": [-50, 268]} in mm, `limits` {"PLA": [260, 65]} nozzle and bed, C."""
    def pair(value, what: str) -> tuple[float, float]:
        try:
            a, b = map(float, value)
        except (TypeError, ValueError):
            raise RuntimeError(f"{what} needs two numbers, like [-5, 225]") from None
        if not (math.isfinite(a) and math.isfinite(b)):
            raise RuntimeError(f"{what} needs two finite numbers")
        return a, b

    x0, y0, x1, y1 = machine.bounds
    size, reach, materials = {"X": (x0, x1), "Y": (y0, y1), "Z": (0.0, machine.height)}, dict(machine.travel), dict(machine.materials)
    for table in (travel, limits):
        if table is not None and not isinstance(table, dict):
            raise RuntimeError("`travel` and `limits` are tables, like travel = {X = [-5, 225]}")
    for axis, value in (travel or {}).items():
        if axis not in size:
            raise RuntimeError(f"travel is for X, Y and Z, not {axis!r}")
        low, high = pair(value, f"travel {axis}")
        if not (size[axis][0] - TRAVEL_MAX_MM <= low < high <= size[axis][1] + TRAVEL_MAX_MM):
            raise RuntimeError(f"travel {axis} = [{low:g}, {high:g}] does not fit a machine of {size[axis][1] - size[axis][0]:g} mm")
        reach[axis] = low, high
    for material, value in (limits or {}).items():
        if material not in materials:
            raise RuntimeError(f"limits for {material!r}, but {machine.name} has {', '.join(materials)}")
        nozzle, bed = pair(value, f"limits {material}")
        if not (0 < nozzle <= CEILING_C[0] and 0 < bed <= CEILING_C[1]):
            raise RuntimeError(f"limits {material} may be at most {CEILING_C[0]:g} C nozzle and {CEILING_C[1]:g} C bed")
        materials[material] = dataclasses.replace(materials[material], nozzle_max_c=nozzle, bed_max_c=bed)
    return dataclasses.replace(machine, travel=reach, materials=materials)


def machine(name: str, travel: dict | None = None, limits: dict | None = None) -> Machine:
    """`name` is "Maker/machine profile", for instance "Creality/Creality K1 (0.4 nozzle)"."""
    maker, _, profile = str(name).partition("/")
    if not re.fullmatch(r"[\w .+-]+", maker) or maker.startswith(".") or not (PROFILES / maker).is_dir():
        raise RuntimeError(f"no slicer profiles for {maker!r} (`machine` is \"Maker/profile name\"); add a maker with: "
                           "git -C external/orca-profiles sparse-checkout add resources/profiles/MAKER")
    whole = [n for n in _files(maker, "machine") if _whole(maker, n)]
    if profile not in whole:
        words = set(re.findall(r"\w+", profile.lower()))
        near = sorted(whole, key=lambda n: -len(words & set(re.findall(r"\w+", n.lower()))))[:5]
        raise RuntimeError(f"no machine profile {profile!r} for {maker}; closest: {'; '.join(near)}")
    d = _resolved(maker, "machine", profile)
    bed = tuple(tuple(float(v) for v in p.split("x")) for p in _list(d["printable_area"]))
    height, nozzle = float(_first(d["printable_height"])), float(_list(d["nozzle_diameter"])[0])
    offset = (*map(float, _first(_list(d.get("extruder_offset") or "0x0")).lower().split("x")), 0.0)[:2]
    xs, ys = zip(*bed)
    reach = {"X": (min(xs) - MARGIN_MM, max(xs) + MARGIN_MM), "Y": (min(ys) - MARGIN_MM, max(ys) + MARGIN_MM),
             "Z": (-2.0, height + MARGIN_MM)}                   # below the bed's surface only beside the bed, see out_of_reach
    processes, materials = _processes(maker, profile, d, nozzle), _materials(maker, profile, d)
    if not materials:
        raise RuntimeError(f"OrcaSlicer has no PLA, PETG or TPU profile for {name}")
    if "standard" not in processes:
        raise RuntimeError(f"OrcaSlicer has no print settings for {name} with a layer near {nozzle * LAYERS['standard'][0]:g} mm")
    return adjusted(Machine(d["printer_model"], bed, height, reach, nozzle, materials, _files(maker, "machine")[profile],
                            processes, offset), travel, limits)
