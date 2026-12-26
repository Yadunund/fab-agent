"""The rules for `asset.json`: a JSON schema plus the checks a schema cannot express. Needs jsonschema only.

`problems(asset)` returns one message per violation, each starting with the dotted path of the field.
"""

from __future__ import annotations

import re

import jsonschema

NAME_PATTERN = r"\A[A-Za-z0-9_.-]+\Z"
NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")

_POSITIVE = {"type": "number", "exclusiveMinimum": 0}
_SOURCE = {"type": "string"}

SCHEMA = {
    "type": "object",
    "required": ["name", "size_m", "mass_kg", "friction"],
    "properties": {
        "name": {"type": "string", "pattern": NAME_PATTERN},
        "summary": {"type": "string"},
        "size_m": {
            "type": "object",
            "required": ["x", "y", "z"],
            "properties": {"x": _POSITIVE, "y": _POSITIVE, "z": _POSITIVE, "source": _SOURCE},
        },
        "mass_kg": {"type": "object", "required": ["value"], "properties": {"value": _POSITIVE, "source": _SOURCE}},
        "com_m": {
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
                           "source": _SOURCE},
        },
        "friction": {
            "type": "object",
            "required": ["slide"],
            "properties": {"slide": {"type": "array", "minItems": 3, "maxItems": 3, "items": _POSITIVE}, "source": _SOURCE},
        },
        "photos": {
            "type": "array",
            "items": {"type": "object", "required": ["file"],
                      "properties": {"file": {"type": "string", "minLength": 1}, "held_out": {"type": "boolean"},
                                     "shows": {"type": "string"}}},
        },
        "assumed": {"type": "array", "items": {"type": "string"}},
        "unseen": {"type": "array", "items": {"type": "string"}},
        "parts": {
            "type": "array",
            "items": {"type": "object", "required": ["name"],
                      "properties": {"name": {"type": "string", "pattern": NAME_PATTERN}, "material": {"type": "string"},
                                     "density_kg_m3": _POSITIVE, "source": _SOURCE}},
        },
    },
}

_VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def _path(error) -> str:
    out = ""
    for part in error.absolute_path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "asset.json"


def problems(asset) -> list[str]:
    """Every way `asset` breaks the rules, each naming its field; empty when the file is acceptable."""
    if not isinstance(asset, dict):
        return ["asset.json: must be a JSON object"]
    out = []
    for err in sorted(_VALIDATOR.iter_errors(asset), key=lambda e: list(map(str, e.absolute_path))):
        if err.validator == "required":
            missing = re.search(r"'([^']+)'", err.message)
            where = _path(err)
            out.append(f"{where + '.' if where != 'asset.json' else ''}{missing.group(1) if missing else '?'}: is required")
        elif err.validator == "pattern":
            out.append(f"{_path(err)}: {err.instance!r} must use only letters, digits, '_', '.' and '-'")
        elif err.validator == "exclusiveMinimum":
            out.append(f"{_path(err)}: {err.instance!r} must be greater than 0")
        else:
            out.append(f"{_path(err)}: {err.message}")
    if not out:
        low, nominal, high = asset["friction"]["slide"]
        if not low <= nominal <= high:
            out.append(f"friction.slide: [low, nominal, high] = {[low, nominal, high]} must satisfy 0 < low <= nominal <= high")
        names = [p["name"] for p in asset.get("parts", [])]
        if len(set(names)) != len(names):
            out.append("parts: names must be unique")
    return out


# views/views.json: posed pictures of the real object (see docs/sim-assets.md, Views)
_NUMBER = {"type": "number"}
_VEC3 = {"type": "array", "minItems": 3, "maxItems": 3, "items": _NUMBER}
_MAT3 = {"type": "array", "minItems": 3, "maxItems": 3, "items": _VEC3}

MAX_CLEAR_MM = 5.0  # the thickest see-through material a views.json may declare
VIEWS_SCHEMA = {
    "type": "object",
    "required": ["scale", "views"],
    "properties": {
        "scale": {"type": "object", "required": ["m_per_unit", "relative_uncertainty", "source"],
                  "properties": {"m_per_unit": _POSITIVE, "relative_uncertainty": {"type": "number", "minimum": 0, "maximum": 0.5},
                                 "source": {"type": "string", "minLength": 1}}},
        "asset_pose": {"type": "object", "required": ["rotation", "translation_m"],
                       "properties": {"rotation": _MAT3, "translation_m": _VEC3}},
        "floor": {"type": "object", "required": ["normal", "offset"], "properties": {"normal": _VEC3, "offset": _NUMBER}},
        "scans": {"type": "array", "maxItems": 2,
                  "items": {"type": "object", "required": ["file", "views"],
                            "properties": {"file": {"type": "string", "minLength": 1}, "key": {"type": "string"}, "normals": {"type": "string"},
                                           "views": {"type": "array", "minItems": 1, "items": {"type": "string"}}}}},
        "views": {
            "type": "array", "minItems": 1,
            "items": {"type": "object", "required": ["id", "image", "K", "R", "t", "source"],
                      "properties": {"id": {"type": "string", "pattern": NAME_PATTERN}, "image": {"type": "string", "minLength": 1},
                                     "K": _MAT3, "radial": {"type": "array", "minItems": 1, "maxItems": 2, "items": _NUMBER},
                                     "R": _MAT3, "t": _VEC3, "source": {"type": "string", "minLength": 1}}},
        },
        "clear": {"type": "object", "required": ["thickness_mm", "source"],
                  "properties": {"thickness_mm": {"type": "number", "minimum": 0, "maximum": MAX_CLEAR_MM}, "source": {"type": "string", "minLength": 1}}},
        "see_through": {"type": "array",
                        "items": {"type": "object", "required": ["part", "reason"],
                                  "properties": {"part": {"type": "string", "minLength": 1}, "reason": {"type": "string", "minLength": 3}}}},
        "exceptions": {"type": "array",
                       "items": {"type": "object", "required": ["box_m", "reason"],
                                 "properties": {"reason": {"type": "string", "minLength": 3},
                                                "box_m": {"type": "array", "minItems": 6, "maxItems": 6, "items": _NUMBER}}}},
        "ignore": {"type": "array",
                   "items": {"type": "object", "required": ["view", "box", "reason"],
                             "properties": {"view": {"type": "string"}, "reason": {"type": "string", "minLength": 3},
                                            "box": {"type": "array", "minItems": 4, "maxItems": 4, "items": _NUMBER}}}},
    },
}
_VIEWS_VALIDATOR = jsonschema.Draft202012Validator(VIEWS_SCHEMA)


def _rotation_problem(r) -> bool:
    import numpy as np
    m = np.asarray(r, float)
    return not (np.allclose(m @ m.T, np.eye(3), atol=1e-3) and np.linalg.det(m) > 0)


def _non_finite(node, path: str) -> list[str]:
    """Every NaN or infinite number in a parsed JSON value, with the path of its field."""
    import math
    if isinstance(node, float):
        return [] if math.isfinite(node) else [f"{path}: {node} is not a finite number"]
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in _non_finite(v, f"{path}.{k}" if path != "views.json" else str(k))]
    if isinstance(node, list):
        return [p for i, v in enumerate(node) for p in _non_finite(v, f"{path}[{i}]")]
    return []


def views_problems(views) -> list[str]:
    """Every way a views.json breaks the rules, each naming its field; empty when it is acceptable."""
    if not isinstance(views, dict):
        return ["views.json: must be a JSON object"]
    out = _non_finite(views, "views.json")
    if out:
        return out
    for err in sorted(_VIEWS_VALIDATOR.iter_errors(views), key=lambda e: list(map(str, e.absolute_path))):
        where = _path(err).replace("asset.json", "views.json")
        if err.validator == "required":
            missing = re.search(r"'([^']+)'", err.message)
            out.append(f"{where + '.' if where != 'views.json' else ''}{missing.group(1) if missing else '?'}: is required")
        else:
            out.append(f"{where}: {err.message}")
    if out:
        return out
    ids = [v["id"] for v in views["views"]]
    if len(set(ids)) != len(ids):
        out.append("views: ids must be unique")
    for v in views["views"]:
        if _rotation_problem(v["R"]):
            out.append(f"views[{v['id']}].R: must be a rotation matrix (orthonormal, determinant 1)")
        if v["K"][0][0] <= 0 or v["K"][1][1] <= 0:
            out.append(f"views[{v['id']}].K: focal lengths must be greater than 0")
    if "asset_pose" in views and _rotation_problem(views["asset_pose"]["rotation"]):
        out.append("asset_pose.rotation: must be a rotation matrix (orthonormal, determinant 1)")
    for i, g in enumerate(views.get("exceptions", [])):
        b = g["box_m"]
        if not (b[0] < b[3] and b[1] < b[4] and b[2] < b[5]):
            out.append(f"exceptions[{i}].box_m: must be [x0, y0, z0, x1, y1, z1] in the asset frame with each low corner below the high one")
    parts = [g["part"] for g in views.get("see_through", [])]
    if len(set(parts)) != len(parts):
        out.append("see_through: a part may be declared once")
    for i, g in enumerate(views.get("ignore", [])):
        if g["view"] not in ids:
            out.append(f"ignore[{i}].view: {g['view']!r} is not a view id")
        b = g["box"]
        if not (b[0] < b[2] and b[1] < b[3]):
            out.append(f"ignore[{i}].box: must be [u0, v0, u1, v1] with u0 < u1 and v0 < v1")
    return out
