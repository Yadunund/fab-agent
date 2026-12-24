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
