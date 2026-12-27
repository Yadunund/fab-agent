"""`capture.json`: what a person hands to `fab simasset scan`: videos and photos of one object and one known length.

```json
{"videos": ["orbit.mp4"], "photos": ["front.jpg"],
 "scale": {"type": "markers", "bar_mm": 238.6},
 "notes": "free text"}
```

The scale is one source, or a list of them (each type at most once; the scan compares them and fails when they disagree). A source is one of
- `{"type": "markers", "bar_mm": MM}`: the printed marker sheet (`fab simasset sheet`) lies flat beside or under the object and
  `bar_mm` is the length the person measured on its control bar (printers rescale, by a few percent: a length more than
  `BAR_TOLERANCE` from the bar's nominal length is refused as mistyped or taken from another line);
- `{"type": "marks", "marks": [{"photo": "front.jpg", "a": [x, y], "b": [x, y], "mm": MM, "width_px": W}, ...]}`: tape marks of
  a known distance on the object, each in a photo. `a` and `b` are pixels of that photo as displayed (after its EXIF turn);
  `width_px` is the width of the picture they were read in when it is not the photo's own width;
- `{"type": "height", "mm": MM, "reading_mm": MM}`: the height of the object's highest point above the floor, measured with a ruler and a
  book laid flat on top; `reading_mm` (default 1) is how far the reading may be off.

Paths are relative to the folder of `capture.json` and stay inside it. Unknown fields are refused. Every message starts with the
dotted path of the field.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema

from fab_agent.simasset import markers

FILE = "capture.json"
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
DEFAULT_HEIGHT_READING_MM = 1.0  # one standard deviation: the ruler is read at the floor and at the book's underside (half a millimetre each, 0.7 mm together) and a book on a domed or knobbed top is not quite level
BAR_TOLERANCE = 0.2  # a sheet fitted to the page comes out a few percent smaller; anything beyond this is a mistyped number, inches or another line of the sheet
MIN_PHOTOS_WITHOUT_VIDEO = 20  # a reconstruction from stills alone needs overlapping pictures all round the object

MIN_LENGTH_MM = 1.0  # a stated length (a mark, the height) is between a ring's width and a wardrobe's height; outside, a unit was probably slipped (metres, inches, centimetres typed as millimetres)
MAX_LENGTH_MM = 5000.0
MAX_PIXEL = 100000.0

_POSITIVE = {"type": "number", "exclusiveMinimum": 0}
_LENGTH = {"type": "number", "minimum": MIN_LENGTH_MM, "maximum": MAX_LENGTH_MM}
_PIXEL = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number", "minimum": 0, "maximum": MAX_PIXEL}}
_PATH = {"type": "string", "minLength": 1}
SOURCE_TYPES = ("markers", "marks", "height")
SOURCES = {
    "markers": {"type": "object", "required": ["type", "bar_mm"], "additionalProperties": False,
                "properties": {"type": {"const": "markers"}, "bar_mm": _POSITIVE}},
    "marks": {"type": "object", "required": ["type", "marks"], "additionalProperties": False,
              "properties": {"type": {"const": "marks"},
                             "marks": {"type": "array", "minItems": 1,
                                       "items": {"type": "object", "required": ["photo", "a", "b", "mm"], "additionalProperties": False,
                                                 "properties": {"photo": _PATH, "a": _PIXEL, "b": _PIXEL, "mm": _LENGTH,
                                                                "width_px": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_PIXEL}}}}}},
    "height": {"type": "object", "required": ["type", "mm"], "additionalProperties": False,
               "properties": {"type": {"const": "height"}, "mm": _LENGTH, "reading_mm": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_LENGTH_MM}}},
}
SCHEMA = {
    "type": "object",
    "required": ["scale"],
    "additionalProperties": False,
    "properties": {
        "videos": {"type": "array", "items": _PATH},
        "photos": {"type": "array", "items": _PATH},
        "notes": {"type": "string"},
        "scale": {"type": ["object", "array"]},  # a source or a list of sources: checked per source, see `_source_problems`
    },
}
_VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
_SOURCE_VALIDATORS = {k: jsonschema.Draft202012Validator(v) for k, v in SOURCES.items()}


@dataclass
class Mark:
    photo: str
    a: tuple[float, float]
    b: tuple[float, float]
    mm: float
    width_px: float | None = None


@dataclass
class Capture:
    folder: Path
    videos: list[Path]
    photos: list[Path]
    scale_types: list[str]  # in the order markers, marks, height
    bar_mm: float | None = None
    marks: list[Mark] = field(default_factory=list)
    height_mm: float | None = None
    height_reading_mm: float = DEFAULT_HEIGHT_READING_MM
    notes: str = ""


class CaptureError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _path(error) -> str:
    out = ""
    for part in error.absolute_path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or FILE


def _length_problem(where: str, value) -> str:
    return (f"{where}: {value!r} mm is not a length between {MIN_LENGTH_MM:g} mm and {MAX_LENGTH_MM:g} mm: probably a unit slip "
            f"(metres, centimetres or inches typed as millimetres); give the length in millimetres")


def _reject_constant(name: str):
    raise ValueError(f"{name} is not a number")


def _same_file(name: str) -> str:
    """The name of a file in the capture without './', doubled slashes or '..' steps, so that 'a.jpg' and './a.jpg' are one file."""
    return os.path.normpath(name)


def _schema_problems(raw) -> list[str]:
    out = []
    for err in sorted(_VALIDATOR.iter_errors(raw), key=lambda e: list(map(str, e.absolute_path))):
        where = _path(err)
        if err.validator == "required":
            missing = re.search(r"'([^']+)'", err.message)
            out.append(f"{where + '.' if where != FILE else ''}{missing.group(1) if missing else '?'}: is required")
        elif err.validator == "additionalProperties":
            extra = re.findall(r"'([^']+)'", err.message)
            out.append(f"{where + '.' if where != FILE else ''}{', '.join(extra)}: unknown field")
        elif err.validator == "exclusiveMinimum":
            out.append(f"{where}: {err.instance!r} must be greater than 0")
        elif err.validator in ("minimum", "maximum") and err.schema.get("maximum") == MAX_LENGTH_MM:
            out.append(_length_problem(where, err.instance))
        else:
            out.append(f"{where}: {err.message}")
    return out


def _source_problems(instance, base: str) -> list[str]:
    """What is wrong inside one scale source, named by field; `base` is its path ('scale' or 'scale[1]')."""
    if not isinstance(instance, dict):
        return [f"{base}: must be an object with a type"]
    kind = instance.get("type")
    if kind not in SOURCE_TYPES:
        return [f"{base}.type: must be 'markers', 'marks' or 'height', not {kind!r}"] if "type" in instance else [f"{base}.type: is required"]
    out = []
    for sub in sorted(_SOURCE_VALIDATORS[kind].iter_errors(instance), key=lambda e: list(map(str, e.absolute_path))):
        where = base + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in sub.absolute_path)
        if sub.validator == "required":
            missing = re.search(r"'([^']+)'", sub.message)
            out.append(f"{where}.{missing.group(1) if missing else '?'}: is required")
        elif sub.validator == "additionalProperties":
            extra = ", ".join(re.findall(r"'([^']+)'", sub.message))
            out.append(f"{where}.{extra}: unknown field")
        elif sub.validator == "exclusiveMinimum":
            out.append(f"{where}: {sub.instance!r} must be greater than 0")
        elif sub.validator in ("minimum", "maximum") and sub.schema.get("maximum") == MAX_LENGTH_MM:
            out.append(_length_problem(where, sub.instance))
        else:
            out.append(f"{where}: {sub.message}")
    return out


def _scale_problems(scale) -> list[str]:
    if isinstance(scale, dict):
        return _source_problems(scale, "scale")
    if not isinstance(scale, list) or not scale:
        return ["scale: must be a source or a non-empty list of sources"]
    out, seen = [], set()
    for i, item in enumerate(scale):
        out.extend(_source_problems(item, f"scale[{i}]"))
        kind = item.get("type") if isinstance(item, dict) else None
        if kind in seen:
            out.append(f"scale[{i}].type: '{kind}' is given twice; one source of each type")
        seen.add(kind)
    return out


def _inside(folder: Path, name: str, where: str, suffixes: tuple[str, ...], problems: list[str]) -> Path | None:
    path = Path(os.path.normpath(folder.absolute() / name))
    if not path.is_relative_to(folder.absolute()):
        problems.append(f"{where}: {name} is outside the capture folder")
    elif not path.is_file():
        problems.append(f"{where}: {name} is missing")
    elif path.suffix.lower() not in suffixes:
        problems.append(f"{where}: {name} is not one of {', '.join(suffixes)}")
    else:
        return path
    return None


def load(folder: Path) -> Capture:
    """The validated capture in `folder`; raises CaptureError with every problem named by its field."""
    folder = Path(folder)
    path = folder / FILE
    if not path.is_file():
        raise CaptureError([f"{FILE}: not found in {folder}"])
    try:
        raw = json.loads(path.read_text(), parse_constant=_reject_constant)
    except ValueError as err:  # a JSONDecodeError, or NaN / Infinity
        raise CaptureError([f"{FILE}: not valid JSON ({err})"])
    if not isinstance(raw, dict):
        raise CaptureError([f"{FILE}: must be a JSON object"])
    problems = _schema_problems(raw)
    if "scale" in raw:
        problems += _scale_problems(raw["scale"])
    if problems:
        raise CaptureError(problems)
    videos, photos = [], []
    for i, name in enumerate(raw.get("videos", [])):
        p = _inside(folder, name, f"videos[{i}]", VIDEO_SUFFIXES, problems)
        if p is not None:
            videos.append(p)
    for i, name in enumerate(raw.get("photos", [])):
        p = _inside(folder, name, f"photos[{i}]", PHOTO_SUFFIXES, problems)
        if p is not None:
            photos.append(p)
    for key in ("videos", "photos"):
        names = [_same_file(n) for n in raw.get(key, [])]
        if len(set(names)) != len(names):
            problems.append(f"{key}: a file is listed once")
    if not raw.get("videos") and len(raw.get("photos", [])) < MIN_PHOTOS_WITHOUT_VIDEO:
        problems.append(f"videos: give a video, or at least {MIN_PHOTOS_WITHOUT_VIDEO} photos taken all round the object")
    sources = raw["scale"] if isinstance(raw["scale"], list) else [raw["scale"]]
    by_type = {src["type"]: src for src in sources}
    cap = Capture(folder, videos, photos, [k for k in SOURCE_TYPES if k in by_type], notes=raw.get("notes", ""))
    if "markers" in by_type:
        cap.bar_mm = float(by_type["markers"]["bar_mm"])
        if abs(cap.bar_mm / markers.BAR_MM - 1) > BAR_TOLERANCE:
            at = "scale" if isinstance(raw["scale"], dict) else f"scale[{sources.index(by_type['markers'])}]"
            problems.append(f"{at}.bar_mm: {cap.bar_mm:g} mm, but the control bar is {markers.BAR_MM:g} mm long on a sheet printed at 100 % and printers rescale "
                            f"by a few percent only. Measure the line up the left edge of the sheet, end tick to end tick, in millimetres; a sheet printed much smaller has to be printed again")
    if "height" in by_type:
        cap.height_mm = float(by_type["height"]["mm"])
        cap.height_reading_mm = float(by_type["height"].get("reading_mm", DEFAULT_HEIGHT_READING_MM))
    if "marks" in by_type:
        names = [_same_file(n) for n in raw.get("photos", [])]
        at = "scale" if isinstance(raw["scale"], dict) else f"scale[{sources.index(by_type['marks'])}]"
        for i, m in enumerate(by_type["marks"]["marks"]):
            if _same_file(m["photo"]) not in names:
                problems.append(f"{at}.marks[{i}].photo: {m['photo']} is not in photos")
            if tuple(m["a"]) == tuple(m["b"]):
                problems.append(f"{at}.marks[{i}]: a and b are the same pixel")
            cap.marks.append(Mark(_same_file(m["photo"]), tuple(map(float, m["a"])), tuple(map(float, m["b"])), float(m["mm"]),
                                  float(m["width_px"]) if "width_px" in m else None))
    if problems:
        raise CaptureError(problems)
    return cap
