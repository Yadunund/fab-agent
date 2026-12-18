"""The assembly brief: `brief.json`, written by the designing agent from the person's written brief.

It declares what the assembly must contain and do, so the checks have something to measure against.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

_VEC = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_POS = {"type": "string", "pattern": r"^\d+(\.\d+)?$"}

BRIEF_SCHEMA = {
    "type": "object",
    "required": ["parts"],
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "parts": {
            "description": "The parts list: one entry per position. Bodies are named `<pos> <Name> [<designation>]`; "
                           "with quantity n > 1 the bodies are `<pos>.1` ... `<pos>.n`.",
            "type": "array", "minItems": 1,
            "items": {
                "type": "object", "required": ["pos", "name"], "additionalProperties": False,
                "properties": {
                    "pos": {"type": "string", "pattern": r"^\d+$"},
                    "name": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1, "default": 1},
                    "designation": {"type": "string", "description": "standard part: looked up in the catalogue"},
                    "custom": {"type": "boolean", "description": "a made-to-order part whose family is a standard-part "
                               "family (a custom shaft seal, a special screw): it needs no designation"},
                    "material": {"type": "string", "description": "steel, cast iron or aluminium: the thread engagement "
                                 "a screw needs in this part follows from it (other materials are not judged)"},
                    "role": {"type": "string", "description": "what the part does where its name does not say: `jam nut` or "
                             "`lock nut` for a nut that only locks another (it needs no 0.8 d height)"},
                    "locking": {"type": "boolean", "description": "a nut: something other than a lock washer or a lock nut "
                                "locks it (a locking pin, a set screw, a locking compound). On a locking element: it locks the "
                                "nut it touches"},
                    "family": {"type": "string", "description": "bearing, seal, screw, nut, washer, key, "
                               "retaining_ring, o_ring, dowel, gear, power_screw or any other word; overrides the "
                               "catalogue's family and the family read from the name"},
                },
            },
        },
        "housings": {"type": "array", "items": {"type": "string"}, "description": "positions of housing parts"},
        "axes": {
            "description": "Rotation axes: the line (point, direction) and the positions that turn about it.",
            "type": "array",
            "items": {"type": "object", "required": ["name", "point", "direction", "members"], "additionalProperties": False,
                      "properties": {"name": {"type": "string"}, "point": _VEC, "direction": _VEC,
                                     "members": {"type": "array", "items": {"type": "string"}, "minItems": 1}}},
        },
        "motions": {
            "description": "Required motions. `rotate` turns the axis's members through a full turn; `translate` slides "
                           "`members` along `direction` by `stroke` mm from the drawn position.",
            "type": "array",
            "items": {"type": "object", "required": ["type"], "additionalProperties": False,
                      "properties": {"name": {"type": "string"},
                                     "type": {"enum": ["rotate", "translate"]},
                                     "axis": {"type": "string", "description": "name of an entry of `axes` (rotate)"},
                                     "direction": _VEC, "stroke": {"type": "number", "exclusiveMinimum": 0},
                                     "members": {"type": "array", "items": {"type": "string"}}}},
        },
        "gears": {
            "description": "Meshing pairs. z, m_n and beta default to the gear data in the body names.",
            "type": "array",
            "items": {"type": "object", "required": ["pinion", "wheel"], "additionalProperties": False,
                      "properties": {"pinion": {"type": "string"}, "wheel": {"type": "string"},
                                     "kind": {"enum": ["cylindrical", "bevel"], "default": "cylindrical"},
                                     "z1": {"type": "number"}, "z2": {"type": "number"},
                                     "m_n": {"type": "number"}, "beta": {"type": "number"},
                                     "x1": {"type": "number", "description": "profile shift coefficient of the pinion"},
                                     "x2": {"type": "number", "description": "profile shift coefficient of the wheel"},
                                     "delta1": {"type": "number", "description": "bevel: pitch-cone half angle of the pinion"},
                                     "delta2": {"type": "number"},
                                     "centre_distance": {"type": "number", "description": "overrides the computed one"}}},
        },
        "arrangements": {
            "description": "Bearing arrangement intent per rotating member (an entry of `axes`). locating_floating: one "
                           "bearing holds both axial directions, the others float. cross_located: two bearings, each "
                           "holds one direction. adjusted_O / adjusted_X: a pair that holds one direction each and is "
                           "adjusted by shims, a shaft nut or an adjusting ring, acting on the inner rings (O) or on the "
                           "outer rings (X). thrust: one bearing holds the axial direction `direction`, another may hold "
                           "the opposite one.",
            "type": "array",
            "items": {"type": "object", "required": ["axis", "type"], "additionalProperties": False,
                      "properties": {"axis": {"type": "string", "description": "name of an entry of `axes`"},
                                     "type": {"enum": ["locating_floating", "adjusted_O", "adjusted_X", "cross_located",
                                                       "thrust"]},
                                     "direction": {**_VEC, "description": "thrust: the axial direction the thrust "
                                                   "bearing holds"}}},
        },
        "options": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "contact_tolerance": {"type": "number", "default": 0.01, "description": "mm; bodies closer than this touch, through a face contact"},
                "dimension_tolerance": {"type": "number", "default": 0.1, "description": "mm; catalogue and gear dimensions"},
                "rotation_steps": {"type": "integer", "default": 36, "description": "least number of steps of a full turn; more are used until the arc step at the body's largest radius is at most `step`"},
                "step": {"type": "number", "default": 1.0, "exclusiveMinimum": 0, "description": "mm per step of straight moves, and arc length per step of turns"},
                "tool_length": {"type": "number", "default": 40.0, "description": "mm of free room above each screw head"},
            },
        },
    },
}


class BriefError(ValueError):
    pass


def load_brief(path: str | Path) -> dict:
    """Read and validate brief.json; raises BriefError with every problem found."""
    try:
        brief = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise BriefError(f"{path}: {err}") from err
    problems = sorted(f"{'/'.join(map(str, e.absolute_path)) or 'brief'}: {e.message}"
                      for e in jsonschema.Draft202012Validator(BRIEF_SCHEMA).iter_errors(brief))
    axes = {a["name"] for a in brief.get("axes", [])} if isinstance(brief, dict) else set()
    for a in brief.get("arrangements", []) if isinstance(brief, dict) else []:
        if a.get("axis") not in axes:
            problems.append(f"arrangement of axis {a.get('axis')!r}: `axis` must name an entry of `axes`")
        if a.get("type") == "thrust" and "direction" not in a:
            problems.append("a thrust arrangement needs `direction`")
    for m in brief.get("motions", []) if isinstance(brief, dict) else []:
        if m.get("type") == "rotate" and m.get("axis") not in axes:
            problems.append(f"motion {m.get('name', '')!r}: `axis` must name an entry of `axes`")
        if m.get("type") == "translate" and not ("direction" in m and "stroke" in m and m.get("members")):
            problems.append(f"motion {m.get('name', '')!r}: a translation needs `direction`, `stroke` and `members`")
    for where, vec in _directions(brief):
        if isinstance(vec, list) and len(vec) == 3 and all(isinstance(c, (int, float)) for c in vec) \
                and not any(vec):
            problems.append(f"{where}: a direction needs a non-zero vector")
    if problems:
        raise BriefError("; ".join(problems))
    return brief


def _directions(brief):
    if not isinstance(brief, dict):
        return
    for i, a in enumerate(brief.get("axes", [])):
        if isinstance(a, dict) and "direction" in a:
            yield f"axes/{i}/direction", a["direction"]
    for i, a in enumerate(brief.get("arrangements", [])):
        if isinstance(a, dict) and "direction" in a:
            yield f"arrangements/{i}/direction", a["direction"]
    for i, m in enumerate(brief.get("motions", [])):
        if isinstance(m, dict) and "direction" in m:
            yield f"motions/{i}/direction", m["direction"]
