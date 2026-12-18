"""A small hand-built assembly for the assembly tests: a shaft in two bearings in a housing, closed by a cover."""

from build123d import Box, Cylinder, Align, Pos

from fab_agent.assembly import parts

MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def shaft_in_housing(cover_screws: bool = True, extra: list | None = None) -> list:
    """A shaft on two ball bearings: each bearing holds one axial direction (the shaft's thick middle part is between their
    inner rings, a housing rib between their outer rings), closed by a bottom and a top cover that stand 0.5 mm clear of the
    housing faces."""
    shaft = Pos(0, 0, -10) * Cylinder(10, 80, align=MIN) + Pos(0, 0, 14) * Cylinder(13, 32, align=MIN)
    shaft = shaft.solids()[0]
    shaft.label = "1 Shaft"
    housing = Pos(0, 0, 0.5) * Box(80, 80, 59, align=MIN)
    housing = housing - Pos(0, 0, -1) * Cylinder(23.5, 62, align=MIN)
    ring = (Pos(0, 0, 14) * Cylinder(30, 32, align=MIN)).solids()[0]
    housing = housing + ring - Pos(0, 0, 13) * Cylinder(20, 34, align=MIN)
    for x in (-30, 30):
        for y in (-30, 30):
            housing = housing - Pos(x, y, 46) * Cylinder(3, 14.01, align=MIN) - Pos(x, y, 0.4) * Cylinder(3, 11.6, align=MIN)
    housing = housing.solids()[0]
    housing.label = "2 Housing"
    b1 = parts.bearing(20, 47, 14, name="3.1 Ball bearing [6204]")
    b2 = parts.place(parts.bearing(20, 47, 14, name="3.2 Ball bearing [6204]"), (0, 0, 46))
    cover = Pos(0, 0, 60) * Box(80, 80, 8, align=MIN)
    cover = cover - Pos(0, 0, 59) * Cylinder(17.5, 10, align=MIN)
    bottom = Pos(0, 0, -8.5) * Box(80, 80, 8.5, align=MIN) - Pos(0, 0, -9.5) * Cylinder(17.5, 10.5, align=MIN)
    for x in (-30, 30):
        for y in (-30, 30):
            cover = cover - Pos(x, y, 59) * Cylinder(3.3, 10, align=MIN)
            bottom = bottom - Pos(x, y, -9.5) * Cylinder(3.3, 10.5, align=MIN)
    cover = cover.solids()[0]
    cover.label = "4 Cover"
    bottom = bottom.solids()[0]
    bottom.label = "6 Bottom cover"
    out = [shaft, housing, b1, b2, cover, bottom]
    if cover_screws:
        for i, (x, y) in enumerate([(-30, -30), (30, -30), (-30, 30), (30, 30)], 1):
            out.append(parts.place(parts.screw(6, 20, 10, 6, 5, name=f"5.{i} Socket head screw [ISO 4762 M6x20]"),
                                   (x, y, 68), (0, 0, -1)))
            out.append(parts.place(parts.screw(6, 20, 10, 6, 5, name=f"7.{i} Socket head screw [ISO 4762 M6x20]"),
                                   (x, y, -8.5), (0, 0, 1)))
    return out + (extra or [])


BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft", "material": "steel"},
        {"pos": "2", "name": "Housing", "material": "cast iron"},
        {"pos": "3", "name": "Ball bearing", "quantity": 2, "designation": "6204"},
        {"pos": "4", "name": "Cover"},
        {"pos": "5", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "6", "name": "Bottom cover"},
        {"pos": "7", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
    "arrangements": [{"axis": "shaft", "type": "cross_located"}],
}


# A textbook gear-shaft unit: a stepped shaft in two ball bearings (cross-located: each bearing holds one axial direction),
# a housing with a closed and an open end cover, a radial shaft seal in the open cover, a hub on a parallel key between a
# shaft shoulder and a retaining ring, and eight screws. The covers press the bearing outer rings with a spigot and stand
# 0.5 mm clear of the housing face, so each is located once.

CORNERS = [(-30, -30), (30, -30), (-30, 30), (30, 30)]

# Rows for the parts that are not in tests/fixtures/standard_parts.json. The dimensions are those of the model, not
# published data: the rows only give the checks something to compare the bodies against.
TEXTBOOK_ROWS = [
    {"designation": "SEAL 20x35x7", "family": "seal", "d": 20, "outer": 35, "width": 7},
    {"designation": "KEY 6x6x16", "family": "key", "b": 6, "h": 6, "length": 16, "t1": 3.5, "t2": 2.8},
    {"designation": "RING 18x1.2", "family": "retaining_ring", "d": 18, "s": 1.2, "d2": 17, "outer": 25, "groove_width": 1.2},
    {"designation": "RING 20x1.2", "family": "retaining_ring", "d": 20, "s": 1.2, "d2": 18.5, "outer": 26, "groove_width": 1.2},
    {"designation": "30204", "family": "bearing", "d": 20, "outer": 47, "width": 15.25},
    {"designation": "ORING 20x2", "family": "o_ring", "d1": 20, "cs": 2, "squeeze_min": 15, "squeeze_max": 30},
]


def _cyl(r, z0, z1, x=0.0, y=0.0):
    return Pos(x, y, z0) * Cylinder(r, z1 - z0, align=MIN)


def _label(shape, name):
    solid = shape.solids()[0]
    solid.label = name
    return solid


def _spigot_cover(z_plate, z_boss0, z_boss1, bore, boss_in=17.5, holes_z=None, thick=10.0):
    """A cover plate at z_plate (thick `thick`) with a bore, and a tube-shaped spigot from z_boss0 to z_boss1 that presses
    a bearing outer ring."""
    plate = Pos(0, 0, z_plate) * Box(80, 80, thick, align=MIN)
    if bore:
        plate = plate - _cyl(bore, z_plate - 1, z_plate + thick + 1)
    boss = _cyl(23, z_boss0, z_boss1) - _cyl(boss_in, z_boss0 - 1, z_boss1 + 1)
    cover = plate + boss
    for x, y in CORNERS:
        cover = cover - _cyl(3.3, z_plate - 0.1, z_plate + thick + 0.1, x, y)
    return cover


def textbook_unit(ring: bool = True) -> list:
    shaft = _cyl(10, 0.5, 14) + _cyl(12.5, 14, 30) + _cyl(10, 30, 58) + _cyl(9, 58, 80)
    shaft = shaft - (_cyl(9.1, 78, 79.2) - _cyl(8.5, 78, 79.2))
    shaft = _label(shaft - Pos(8, 0, 60) * Box(5, 6, 16, align=MIN), "1 Shaft")
    housing = Box(80, 80, 44, align=MIN) - _cyl(23.5, -1, 45)
    closed = _spigot_cover(-10, -0.6, 0, None, 18, thick=9.5)
    open_cover = _spigot_cover(44.5, 44, 44.6, 17.5, 17.5)
    for x, y in CORNERS:
        housing = housing - _cyl(2.5, 34, 44.01, x, y) - _cyl(2.5, -0.01, 10, x, y)
    hub = _cyl(20, 58, 78) - _cyl(9, 57, 79) - Pos(10.15, 0, 57) * Box(3.3, 6, 22, align=MIN)
    out = [shaft, _label(housing, "2 Housing"), _label(closed, "3 Closed cover"), _label(open_cover, "4 Open cover"),
           parts.bearing(20, 47, 14, name="5.1 Deep groove ball bearing [6204]"),
           parts.place(parts.bearing(20, 47, 14, name="5.2 Deep groove ball bearing [6204]"), (0, 0, 30)),
           parts.place(parts.seal(20, 35, 7, name="6 Radial shaft seal [SEAL 20x35x7]"), (0, 0, 47)),
           _label(hub, "7 Hub"),
           _label(Pos(8.5, 0, 60) * Box(6, 6, 16, align=MIN), "8 Parallel key [KEY 6x6x16]")]
    if ring:
        out.append(parts.place(parts.retaining_ring(17, 25, 1.2, name="9 Retaining ring [RING 18x1.2]"), (0, 0, 78)))
    for pos, z, axis in ((10, -10, (0, 0, 1)), (11, 54.5, (0, 0, -1))):
        for i, (x, y) in enumerate(CORNERS, 1):
            out.append(parts.place(parts.screw(6, 20, 10, 6, 5, name=f"{pos}.{i} Socket head screw [ISO 4762 M6x20]"),
                                   (x, y, z), axis))
    return out


TEXTBOOK_BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft", "material": "steel"},
        {"pos": "2", "name": "Housing", "material": "cast iron"},
        {"pos": "3", "name": "Closed cover"}, {"pos": "4", "name": "Open cover"},
        {"pos": "5", "name": "Deep groove ball bearing", "quantity": 2, "designation": "6204"},
        {"pos": "6", "name": "Radial shaft seal", "designation": "SEAL 20x35x7"},
        {"pos": "7", "name": "Hub"},
        {"pos": "8", "name": "Parallel key", "designation": "KEY 6x6x16"},
        {"pos": "9", "name": "Retaining ring", "designation": "RING 18x1.2"},
        {"pos": "10", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "11", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "7", "8", "9"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
    "arrangements": [{"axis": "shaft", "type": "cross_located"}],
}


# Reference shaft arrangements. Every cover has a spigot that presses a bearing outer ring and stands 0.5 mm clear of the
# housing face.

def _housing_with_holes(box_h, cuts, bottom_depth=10.0, top_from=None):
    housing = Box(80, 80, box_h, align=MIN)
    for r, z0, z1 in cuts:
        housing = housing - _cyl(r, z0, z1)
    for x, y in CORNERS:
        housing = housing - _cyl(2.5, -0.01, bottom_depth, x, y)
        if top_from is not None:
            housing = housing - _cyl(2.5, top_from, box_h + 0.01, x, y)
    return housing


def _screws(pos, z, axis):
    return [parts.place(parts.screw(6, 20, 10, 6, 5, name=f"{pos}.{i} Socket head screw [ISO 4762 M6x20]"), (x, y, z), axis)
            for i, (x, y) in enumerate(CORNERS, 1)]


def locating_floating(clamped: bool = False) -> list:
    """A vertical shaft on two ball bearings: the upper one locates it (inner ring between a shoulder and a retaining ring,
    outer ring between a housing rib and the top cover), the lower one floats (inner ring against a shoulder, outer ring
    sliding in the bore with 0.5 mm to the bottom cover's spigot). `clamped` lets the spigot touch the floating outer ring."""
    shaft = _cyl(10, 1, 20) + _cyl(12.5, 20, 36) + _cyl(10, 36, 75)
    shaft = _label(shaft - (_cyl(10.1, 50, 51.2) - _cyl(9.25, 50, 51.2)), "1 Shaft")
    housing = _housing_with_holes(60, [(23.5, -1, 32), (17.5, 31, 37), (23.5, 36, 61)], 10.0, 50.0)
    bottom = _spigot_cover(-10, -0.6, 6.0 if clamped else 5.5, None, 18, thick=9.5)
    top = _spigot_cover(60.5, 50, 60.6, 17.5, 17.5)
    return ([shaft, _label(housing, "2 Housing"), _label(bottom, "3 Closed cover"), _label(top, "4 Open cover"),
             parts.place(parts.bearing(20, 47, 14, name="5.1 Deep groove ball bearing [6204]"), (0, 0, 6)),
             parts.place(parts.bearing(20, 47, 14, name="5.2 Deep groove ball bearing [6204]"), (0, 0, 36)),
             parts.place(parts.retaining_ring(18.5, 26, 1.2, name="6 Retaining ring [RING 20x1.2]"), (0, 0, 50))]
            + _screws(7, -10, (0, 0, 1)) + _screws(8, 70.5, (0, 0, -1)))


LOCATING_FLOATING_BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft", "material": "steel"}, {"pos": "2", "name": "Housing", "material": "cast iron"},
        {"pos": "3", "name": "Closed cover"}, {"pos": "4", "name": "Open cover"},
        {"pos": "5", "name": "Deep groove ball bearing", "quantity": 2, "designation": "6204"},
        {"pos": "6", "name": "Retaining ring", "designation": "RING 20x1.2"},
        {"pos": "7", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "8", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "6"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
    "arrangements": [{"axis": "shaft", "type": "locating_floating"}],
}


def adjusted_pair(lock_washer: bool = True, lock: str | None = None) -> list:
    """A vertical shaft on a pair of tapered roller bearings whose outer rings sit against a housing rib between them and
    whose inner rings are pressed from outside: a shoulder below, and shims, a lock washer and a shaft nut above. `lock`
    replaces the lock washer by a `plain` washer, a `jam` nut on the shaft nut, or `none`."""
    shaft = _cyl(10, 0.5, 5) + _cyl(12.5, 5, 10) + _cyl(10, 10, 60)
    housing = _housing_with_holes(46, [(23.5, -1, 25.25), (17.5, 24, 30.5), (23.5, 29.25, 47)], 10.0, 36.0)
    bottom = _spigot_cover(-10, -0.6, 9.5, None, 18, thick=9.5)
    top = _spigot_cover(46.5, 45, 46.6, 19, 19)
    out = [_label(shaft, "1 Shaft"), _label(housing, "2 Housing"), _label(bottom, "3 Closed cover"),
           _label(top, "4 Open cover"),
           parts.place(parts.bearing(20, 47, 15.25, name="5.1 Tapered roller bearing [30204]"), (0, 0, 10)),
           parts.place(parts.bearing(20, 47, 15.25, name="5.2 Tapered roller bearing [30204]"), (0, 0, 29.25)),
           parts.place(parts.washer(20, 26, 1.0, name="6 Shim"), (0, 0, 44.5)),
           parts.place(parts.nut(20, 8, 30, name="8 Shaft nut [NUT M20]"), (0, 0, 47))]
    lock = lock or ("washer" if lock_washer else "none")
    if lock == "washer":
        out.append(parts.place(parts.washer(20, 28, 1.5, name="7 Lock washer [MB WASHER 20]"), (0, 0, 45.5)))
    elif lock == "plain":
        out.append(parts.place(parts.washer(20, 28, 1.5, name="7 Washer"), (0, 0, 45.5)))
    elif lock == "jam":
        out.append(parts.place(parts.nut(20, 4, 30, name="7 Jam nut"), (0, 0, 55)))
    return out + _screws(9, -10, (0, 0, 1)) + _screws(10, 56.5, (0, 0, -1))


ADJUSTED_BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft", "material": "steel"}, {"pos": "2", "name": "Housing", "material": "cast iron"},
        {"pos": "3", "name": "Closed cover"}, {"pos": "4", "name": "Open cover"},
        {"pos": "5", "name": "Tapered roller bearing", "quantity": 2, "designation": "30204"},
        {"pos": "6", "name": "Shim"},
        {"pos": "7", "name": "Lock washer", "designation": "MB WASHER 20"},
        {"pos": "8", "name": "Shaft nut", "designation": "NUT M20"},
        {"pos": "9", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "10", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "6", "7", "8"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
    "arrangements": [{"axis": "shaft", "type": "adjusted_O"}],
}
ADJUSTED_ROWS = [
    {"designation": "MB WASHER 20", "family": "washer", "d1": 20, "d2": 28, "h": 1.5},
    {"designation": "NUT M20", "family": "nut", "d": 20, "m": 8, "s": 30},
]


def adjusted_pair_outer(adjuster: bool = True) -> list:
    """The pair of `adjusted_pair` with its adjustment on the housing side: a shoulder below and a retaining ring above hold
    the inner rings, and an adjusting ring between the outer rings (the housing has no rib) passes each outer ring's push to
    the other and to the cover spigots. Without `adjuster` the ring is a plain `Distance tube`."""
    shaft = _cyl(10, 0.5, 5) + _cyl(12.5, 5, 10) + _cyl(10, 10, 60)
    shaft = shaft - (_cyl(10.1, 44.5, 45.7) - _cyl(9.25, 44.5, 45.7))
    housing = _housing_with_holes(46, [(23.5, -1, 47)], 10.0, 36.0)
    bottom = _spigot_cover(-10, -0.6, 10.0, None, 18, thick=9.5)
    top = _spigot_cover(46.5, 44.5, 46.6, 19, 19)
    ring = _cyl(23.5, 25.25, 29.25) - _cyl(17.5, 24, 30)
    return ([_label(shaft, "1 Shaft"), _label(housing, "2 Housing"), _label(bottom, "3 Closed cover"),
             _label(top, "4 Open cover"),
             parts.place(parts.bearing(20, 47, 15.25, name="5.1 Tapered roller bearing [30204]"), (0, 0, 10)),
             parts.place(parts.bearing(20, 47, 15.25, name="5.2 Tapered roller bearing [30204]"), (0, 0, 29.25)),
             _label(ring, "6 Adjusting ring" if adjuster else "6 Distance tube"),
             parts.place(parts.retaining_ring(18.5, 26, 1.2, name="7 Retaining ring [RING 20x1.2]"), (0, 0, 44.5))]
            + _screws(8, -10, (0, 0, 1)) + _screws(9, 56.5, (0, 0, -1)))


ADJUSTED_OUTER_BRIEF = {
    "parts": [
        {"pos": "1", "name": "Shaft", "material": "steel"}, {"pos": "2", "name": "Housing", "material": "cast iron"},
        {"pos": "3", "name": "Closed cover"}, {"pos": "4", "name": "Open cover"},
        {"pos": "5", "name": "Tapered roller bearing", "quantity": 2, "designation": "30204"},
        {"pos": "6", "name": "Adjusting ring"},
        {"pos": "7", "name": "Retaining ring", "designation": "RING 20x1.2"},
        {"pos": "8", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
        {"pos": "9", "name": "Socket head screw", "quantity": 4, "designation": "ISO 4762 M6x20"},
    ],
    "housings": ["2"],
    "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "7"]}],
    "motions": [{"name": "shaft", "type": "rotate", "axis": "shaft"}],
    "arrangements": [{"axis": "shaft", "type": "adjusted_X"}],
}


def lead_screw_frame(thread: bool = True, collars: bool = True) -> list:
    """A lead screw in the end walls of a square frame, with a nut carriage that fits the frame's cavity (it cannot turn) and
    runs on the screw. `thread=False` makes the screw a plain rod."""
    frame = Pos(0, 0, 0) * Box(60, 60, 100, align=MIN) - Pos(0, 0, 15) * Box(30, 30, 70, align=MIN) - _cyl(10, -1, 101)
    screw = _cyl(10, -5, 105)
    if collars:
        screw = screw + _cyl(13, 15, 20) + _cyl(13, 80, 85)
    carriage = Pos(0, 0, 40) * Box(30, 30, 20, align=MIN) - _cyl(10, 39, 61)
    return [_label(frame, "1 Frame"), _label(screw, "2 Lead screw [Tr 20x4]" if thread else "2 Rod"),
            _label(carriage, "3 Lead nut" if thread else "3 Carriage")]


def lead_screw_brief(thread: bool = True, translate: bool = False) -> dict:
    motions = [{"name": "turn", "type": "rotate", "axis": "screw"}]
    if translate:
        motions = [{"name": "travel", "type": "translate", "direction": [0, 0, 1], "stroke": 10, "members": ["3"]}]
    return {"parts": [{"pos": "1", "name": "Frame"}, {"pos": "2", "name": "Lead screw" if thread else "Rod"},
                      {"pos": "3", "name": "Lead nut", "custom": True} if thread
                      else {"pos": "3", "name": "Carriage"}],
            "housings": ["1"],
            "axes": [{"name": "screw", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["2"]}],
            "motions": motions}


def key_unit(key_len: float = 16, hub_z: tuple = (8, 28), key_b: float = 6, key_h: float = 6, t1: float = 3.5,
             t2: float = 2.8) -> tuple[list, dict]:
    """A 18 mm shaft with a keyway, a parallel key and a hub; the standard key for it is 6 x 6 with keyway depths 3.5 and 2.8."""
    r = 9
    shaft = _cyl(r, 0, 60) - Pos(r - t1 + 2.5, 0, 10) * Box(5, key_b, key_len, align=MIN)
    key = Pos(r - t1 + key_h / 2, 0, 10) * Box(key_h, key_b, key_len, align=MIN)
    hub = _cyl(20, *hub_z) - _cyl(r, hub_z[0] - 1, hub_z[1] + 1) \
        - Pos(r + (t2 - 1.5) / 2, 0, hub_z[0] - 1) * Box(t2 + 1.5, key_b, hub_z[1] - hub_z[0] + 2, align=MIN)
    bodies = [_label(shaft, "1 Shaft"), _label(hub, "2 Hub"), _label(key, "3 Parallel key [KEY 6x6x16]")]
    brief = {"parts": [{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Hub"},
                       {"pos": "3", "name": "Parallel key", "designation": "KEY 6x6x16"}],
             "housings": [],
             "axes": [{"name": "shaft", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1", "2", "3"]}]}
    return bodies, brief
