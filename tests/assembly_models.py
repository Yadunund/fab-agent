"""A small hand-built assembly for the assembly tests: a shaft in two bearings in a housing, closed by a cover."""

from build123d import Box, Cylinder, Align, Pos

from fab_agent.assembly import parts

MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def shaft_in_housing(cover_screws: bool = True, extra: list | None = None) -> list:
    shaft = Pos(0, 0, -10) * Cylinder(10, 80, align=MIN) + Pos(0, 0, 14) * Cylinder(13, 32, align=MIN)
    shaft = shaft.solids()[0]
    shaft.label = "1 Shaft"
    housing = Pos(0, 0, 0) * Box(80, 80, 60, align=MIN)
    housing = housing - Pos(0, 0, -1) * Cylinder(23.5, 62, align=MIN)
    ring = (Pos(0, 0, 14) * Cylinder(30, 32, align=MIN)).solids()[0]
    housing = housing + ring - Pos(0, 0, 13) * Cylinder(20, 34, align=MIN)
    for x in (-30, 30):
        for y in (-30, 30):
            housing = housing - Pos(x, y, 46) * Cylinder(3, 14.01, align=MIN)
    housing = housing.solids()[0]
    housing.label = "2 Housing"
    b1 = parts.bearing(20, 47, 14, name="3.1 Ball bearing [6204]")
    b2 = parts.place(parts.bearing(20, 47, 14, name="3.2 Ball bearing [6204]"), (0, 0, 46))
    cover = Pos(0, 0, 60) * Box(80, 80, 8, align=MIN)
    cover = cover - Pos(0, 0, 59) * Cylinder(12, 10, align=MIN)
    for x in (-30, 30):
        for y in (-30, 30):
            cover = cover - Pos(x, y, 59) * Cylinder(3.3, 10, align=MIN)
    cover = cover.solids()[0]
    cover.label = "4 Cover"
    out = [shaft, housing, b1, b2, cover]
    if cover_screws:
        for i, (x, y) in enumerate([(-30, -30), (30, -30), (-30, 30), (30, 30)], 1):
            out.append(parts.place(parts.screw(6, 20, 10, 6, 5, name=f"5.{i} Socket head screw [ISO 4762 M6x20]"),
                                   (x, y, 68), (0, 0, -1)))
    return out + (extra or [])


BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft"},
        {"pos": "2", "name": "Housing"},
        {"pos": "3", "name": "Ball bearing", "quantity": 2, "designation": "6204"},
        {"pos": "4", "name": "Cover"},
        {"pos": "5", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
}


# A textbook gear-shaft unit: a stepped shaft in two ball bearings, a housing with a closed and an open end cover, a radial
# shaft seal in the open cover, a hub on a parallel key held by an external retaining ring, and eight screws.

CORNERS = [(-30, -30), (30, -30), (-30, 30), (30, 30)]

# Rows for the parts that are not in tests/fixtures/standard_parts.json. The dimensions are those of the model, not
# published data: the rows only give the checks something to compare the bodies against.
TEXTBOOK_ROWS = [
    {"designation": "SEAL 20x35x7", "family": "seal", "d": 20, "outer": 35, "width": 7},
    {"designation": "KEY 6x6x16", "family": "key", "b": 6, "h": 6, "length": 16},
    {"designation": "RING 20x1.2", "family": "retaining_ring", "d": 20, "s": 1.2, "d2": 18.5, "outer": 27},
]


def _cyl(r, z0, z1, x=0.0, y=0.0):
    return Pos(x, y, z0) * Cylinder(r, z1 - z0, align=MIN)


def _label(shape, name):
    solid = shape.solids()[0]
    solid.label = name
    return solid


def textbook_unit(ring: bool = True) -> list:
    shaft = _cyl(10, 0.5, 14) + _cyl(12.5, 14, 30) + _cyl(10, 30, 80)
    shaft = shaft - (_cyl(10.1, 78, 79.2) - _cyl(9.25, 78, 79.2))
    shaft = _label(shaft - Pos(8.75, 0, 60) * Box(4.5, 6, 16, align=MIN), "1 Shaft")
    housing = Box(80, 80, 44, align=MIN) - _cyl(23.5, -1, 45)
    closed = Pos(0, 0, -10) * Box(80, 80, 10, align=MIN)
    open_cover = Pos(0, 0, 44) * Box(80, 80, 10, align=MIN) - _cyl(17.5, 43, 55)
    for x, y in CORNERS:
        housing = housing - _cyl(2.5, 34, 44.01, x, y) - _cyl(2.5, -0.01, 10, x, y)
        closed = closed - _cyl(3.3, -10.1, 0.1, x, y)
        open_cover = open_cover - _cyl(3.3, 43.9, 54.1, x, y)
    hub = _cyl(20, 58, 78) - _cyl(10, 57, 79) - Pos(10.9, 0, 57) * Box(3.8, 6, 22, align=MIN)
    out = [shaft, _label(housing, "2 Housing"), _label(closed, "3 Closed cover"), _label(open_cover, "4 Open cover"),
           parts.bearing(20, 47, 14, name="5.1 Deep groove ball bearing [6204]"),
           parts.place(parts.bearing(20, 47, 14, name="5.2 Deep groove ball bearing [6204]"), (0, 0, 30)),
           parts.place(parts.seal(20, 35, 7, name="6 Radial shaft seal [SEAL 20x35x7]"), (0, 0, 47)),
           _label(hub, "7 Hub"),
           _label(Pos(9.5, 0, 60) * Box(6, 6, 16, align=MIN), "8 Parallel key [KEY 6x6x16]")]
    if ring:
        out.append(parts.place(parts.retaining_ring(18.5, 27, 1.2, name="9 Retaining ring [RING 20x1.2]"), (0, 0, 78)))
    for pos, z, axis in ((10, -10, (0, 0, 1)), (11, 54, (0, 0, -1))):
        for i, (x, y) in enumerate(CORNERS, 1):
            out.append(parts.place(parts.screw(6, 20, 10, 6, 5, name=f"{pos}.{i} Socket head screw [ISO 4762 M6x20]"),
                                   (x, y, z), axis))
    return out


TEXTBOOK_BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Housing"}, {"pos": "3", "name": "Closed cover"},
        {"pos": "4", "name": "Open cover"},
        {"pos": "5", "name": "Deep groove ball bearing", "quantity": 2, "designation": "6204"},
        {"pos": "6", "name": "Radial shaft seal", "designation": "SEAL 20x35x7"},
        {"pos": "7", "name": "Hub"},
        {"pos": "8", "name": "Parallel key", "designation": "KEY 6x6x16"},
        {"pos": "9", "name": "Retaining ring", "designation": "RING 20x1.2"},
        {"pos": "10", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "11", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "7", "8", "9"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
}
