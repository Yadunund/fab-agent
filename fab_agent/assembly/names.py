"""Body names: `<pos> <Name> [<designation>]`, with gear and thread data.

    1 Input shaft
    7.1 Deep groove ball bearing [6204]            instance 1 of position 7, designation 6204
    7.2 Deep groove ball bearing 6204              the designation may follow the name without brackets
    4 Helical pinion [z = 23, m_n = 2, beta = 15]  gear data
    9 Lead screw [Tr 20x4]                         thread data

The position is a number, optionally followed by `.` and an instance index. A name starts with a letter.
Bracketed text is always the designation. Without brackets, the text after the name is a designation only when all of
it follows a known grammar: a standard prefix (ISO, DIN, EN, ASME, ANSI, JIS, BS, SAE, NF) followed by anything, a
thread (`M6`, `M6x20`, `Tr 20x4`), or gear data (`z = 23, m_n = 2`); or when the caller's `known` function says the text
is a designation (the catalogue has it or the brief lists it), which is what lets a bare bearing number of four or five
digits (`6204`, `6204-2RS`) or a size of three numbers (`20x47x14`) be one. Anything else (`30x10`, `2024 alloy`,
`M6 pattern`) stays part of the name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_POS = re.compile(r"^(?P<pos>\d+)(?:\.(?P<inst>\d+))?\s+(?P<rest>\S.*)$")
_BRACKET = re.compile(r"^(?P<name>[^\[\]]*?)\s*\[(?P<des>[^\[\]]*)\]\s*$")
_NUM = r"\d+(?:\.\d+)?"
_BEARING_SUFFIX = r"(?:[\s\-/]?(?:2RSH?\d?|2Z|ZZ?|RS|C[0-5]|ZNR|NR|N|K|E|J|M|P\d))*"
_GRAMMAR = re.compile(
    r"^(?:"
    r"(?:ISO|DIN|EN|ASME|ANSI|JIS|BS|SAE|NF)\b.*"
    r"|M" + _NUM + r"(?:\s*[xX×]\s*" + _NUM + r")?"
    r"|(?:Tr|S|Rd)\s*" + _NUM + r"\s*[xX×]\s*" + _NUM + r""
    r")$"
)
_BARE = re.compile(
    r"^(?:\d{4,5}" + _BEARING_SUFFIX + r"|" + _NUM + r"\s*[xX×]\s*" + _NUM + r"\s*[xX×]\s*" + _NUM + r")$"
)
_GEAR_KEYS = {"z": "z", "m_n": "m_n", "mn": "m_n", "m": "m_n", "beta": "beta", "β": "beta", "x": "x"}
_THREAD = re.compile(
    r"^(?P<kind>M|Tr|S|Rd|G)\s*(?P<d>\d+(?:\.\d+)?)\s*(?:[xX×]\s*(?P<second>\d+(?:\.\d+)?))?\s*$")


@dataclass(frozen=True)
class Thread:
    """A thread designation. `second` is the pitch for Tr, S and Rd threads, and the length for `M6x20`."""
    kind: str
    diameter: float
    second: float | None = None

    @property
    def pitch(self) -> float | None:
        return self.second if self.kind in ("Tr", "S", "Rd") else None


@dataclass(frozen=True)
class BodyName:
    raw: str
    pos: str                       # "7" for both 7 and 7.1
    instance: int | None
    name: str
    designation: str | None = None
    gear: dict[str, float] | None = None
    thread: Thread | None = None
    warnings: tuple[str, ...] = ()

    @property
    def pos_instance(self) -> str:
        return self.pos if self.instance is None else f"{self.pos}.{self.instance}"


_GEAR_ITEM = re.compile(r"^\s*([A-Za-z_βΒ]+)\s*=\s*(-?\d+(?:\.\d+)?)\s*(?:°|deg)?\s*$")


def parse_gear_checked(text: str) -> tuple[dict[str, float] | None, list[str]]:
    """`z = 23, m_n = 2, beta = 15` -> ({"z": 23, "m_n": 2, "beta": 15}, []). Keys other than z, m_n (mn, m), beta (β)
    and x are left out and named in the warnings. (None, []) when the text is not gear data."""
    found: dict[str, float] = {}
    unknown: list[str] = []
    for part in re.split(r"[,;]", text):
        m = _GEAR_ITEM.match(part)
        if not m:
            return None, []
        key = m.group(1).lower() if m.group(1) != "β" else "β"
        if key in _GEAR_KEYS:
            found[_GEAR_KEYS[key]] = float(m.group(2))
        else:
            unknown.append(m.group(1))
    if "z" not in found:
        return None, []
    return found, [f"unknown gear key {k!r}: use z, m_n, beta (or β), x; the helix angle is `beta`" for k in unknown]


def parse_gear(text: str) -> dict[str, float] | None:
    """The gear data of `z = 23, m_n = 2, beta = 15`; None when the text is not gear data."""
    return parse_gear_checked(text)[0]


def parse_thread(text: str) -> Thread | None:
    """`Tr 20x4` -> Thread("Tr", 20, 4); `M6` and `M6x20` are accepted; None when the text is not a thread."""
    m = _THREAD.match(text.strip())
    if not m:
        return None
    return Thread(m.group("kind"), float(m.group("d")), float(m.group("second")) if m.group("second") else None)


def split_designation(rest: str, known=None) -> tuple[str, str | None]:
    """Split the text after the position into (name, designation); see the module docstring for what counts as one.
    `known(text)` says whether a bare number or size is a designation."""
    m = _BRACKET.match(rest)
    if m:
        return m.group("name").strip(), m.group("des").strip() or None
    for found in re.finditer(r"(?<=\s)\S", rest):
        tail = rest[found.start():].strip()
        if _GRAMMAR.match(tail) or parse_gear(tail) is not None or (_BARE.match(tail) and known and known(tail)):
            return rest[:found.start()].strip(), tail
    return rest.strip(), None


def parse_name(raw: str, known=None) -> BodyName:
    """Parse a body name; raises ValueError with the reason when it does not follow the format. `known(text)` says
    whether an unbracketed bare number or size after the name is a designation."""
    m = _POS.match(raw.strip())
    if not m:
        raise ValueError(f"{raw!r}: a name starts with a position number: `<pos> <Name> [<designation>]`, e.g. `3 Cover`")
    name, des = split_designation(m.group("rest"), known)
    if not name or not name[0].isalpha():
        raise ValueError(f"{raw!r}: the name after the position must start with a letter")
    gear, warnings = parse_gear_checked(des) if des else (None, [])
    thread = parse_thread(des) if des and gear is None else None
    return BodyName(raw, m.group("pos"), int(m.group("inst")) if m.group("inst") else None, name,
                    des, gear, thread, tuple(f"{raw!r}: {w}" for w in warnings))


def pos_matches(selector: str, name: BodyName) -> bool:
    """A selector `7` matches position 7 and all its instances; `7.2` only that instance."""
    return selector == name.pos_instance or (name.instance is not None and selector == name.pos)


def normalise_designation(text: str) -> str:
    """Case, spaces, dashes and `×` do not matter when designations are compared."""
    return re.sub(r"[\s\-_]+", "", text.replace("×", "x")).upper()
