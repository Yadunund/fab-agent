"""Geometry queries on assembly bodies. They measure; they never judge. Lengths in mm, volumes in mm^3, angles in degrees.

Bodies are build123d shapes in a {name: shape} dict. Moves are tested at discrete steps. A translation is sampled
every `step` mm (default 1): two features whose thicknesses along the motion add up to less than `step` can be passed
without being seen, so lower `step` for thin walls and shims. A turn is sampled so that the arc between two samples at
the largest radius of the moving bodies is at most `step`; a feature thinner than that arc, seen at that radius, can be
missed in the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from build123d import Axis, Cylinder, GeomType, Location, Plane, Pos, Shape, Vector
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.collections import List_TopoDS_Shape
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_OBB

Vec = tuple[float, float, float]
AXES: tuple[Vec, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
MIN_VOLUME = 0.5          # overlaps below this are boolean noise on touching surfaces
MIN_CONTACT_AREA = 0.1    # mm^2; surfaces touching over less than this (an edge, a point) are not in contact
DEFAULT_STEP = 1.0        # mm
MAX_ROTATION_STEPS = 720  # samples of a full turn added for a large radius; `least` can still ask for more


@dataclass(frozen=True)
class Hit:
    """A collision found by a sweep: `at` is the angle (rotation) or distance (translation) where it first happens."""
    moving: str
    other: str
    volume: float
    at: float

    def to_dict(self) -> dict:
        return {"moving": self.moving, "other": self.other, "volume": round(self.volume, 2), "at": round(self.at, 3)}


@dataclass(frozen=True)
class Cyl:
    point: Vec
    direction: Vec
    radius: float
    t0: float
    t1: float
    internal: bool

    @property
    def length(self) -> float:
        return self.t1 - self.t0


def unit(v) -> Vec:
    n = math.sqrt(sum(c * c for c in v))
    if n == 0:
        raise ValueError("a direction needs a non-zero length")
    return (v[0] / n, v[1] / n, v[2] / n)


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _bb(shape: Shape) -> tuple[float, ...]:
    b = shape.bounding_box()
    return (b.min.X, b.min.Y, b.min.Z, b.max.X, b.max.Y, b.max.Z)


def _bb_overlap(a, b, tol: float = 0.0) -> bool:
    return all(a[i] <= b[i + 3] + tol and b[i] <= a[i + 3] + tol for i in range(3))


def overlap(a: Shape, b: Shape) -> tuple[float, list[Shape]]:
    """(volume, pieces) of the common part of two shapes; (0, []) when they only touch or are apart."""
    if not _bb_overlap(_bb(a), _bb(b)):
        return 0.0, []
    try:
        common = a.intersect(b)
    except Exception:
        return 0.0, []
    if common is None:
        return 0.0, []
    pieces = list(common) if isinstance(common, (list, tuple)) else [common]
    return float(sum(p.volume for p in pieces)), pieces


def overlap_volume(a: Shape, b: Shape) -> float:
    """Volume of the common part of two shapes (0 when they only touch or are apart)."""
    return overlap(a, b)[0]


def axial_extent(pieces: list[Shape], direction: Vec) -> float:
    """Length of the pieces along `direction`."""
    ts = [_dot((v.X, v.Y, v.Z), direction) for p in pieces for v in p.vertices()]
    return max(ts) - min(ts) if ts else 0.0


def interference(bodies: dict[str, Shape], names: list[str] | None = None, min_volume: float = MIN_VOLUME
                 ) -> list[tuple[str, str, float]]:
    """Pairs of bodies that share volume: [(a, b, volume)], largest first. `names` limits it to pairs among them."""
    keys = list(names if names is not None else bodies)
    boxes = {k: _bb(bodies[k]) for k in keys}
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if _bb_overlap(boxes[a], boxes[b]):
                v = overlap_volume(bodies[a], bodies[b])
                if v > min_volume:
                    out.append((a, b, v))
    return sorted(out, key=lambda t: -t[2])


def contact_area(a: Shape, b: Shape, tol: float = 0.01) -> float:
    """Area of the faces of `a` and `b` that lie against each other within `tol` mm (0 for an edge or a point)."""
    total = 0.0
    boxes_b = [(fb, _bb(fb)) for fb in b.faces()]
    for fa in a.faces():
        ba = _bb(fa)
        for fb, bb in boxes_b:
            if not _bb_overlap(ba, bb, tol):
                continue
            op = BRepAlgoAPI_Common()
            l1, l2 = List_TopoDS_Shape(), List_TopoDS_Shape()
            l1.Append(fa.wrapped)
            l2.Append(fb.wrapped)
            op.SetArguments(l1)
            op.SetTools(l2)
            op.SetFuzzyValue(tol)
            op.Build()
            if op.IsDone():
                total += sum(f.area for f in Shape(op.Shape()).faces())
    return total


def contacts(bodies: dict[str, Shape], tol: float = 0.01, min_area: float = MIN_CONTACT_AREA
             ) -> list[tuple[str, str, float]]:
    """Pairs of bodies that touch: [(a, b, distance)]. Two bodies touch when they are closer than `tol` mm and either
    share volume or lie against each other over a face area of at least `min_area` mm^2; meeting along an edge or at a
    point is not a contact."""
    keys = list(bodies)
    boxes = {k: _bb(bodies[k]) for k in keys}
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if _bb_overlap(boxes[a], boxes[b], tol):
                d = bodies[a].distance_to(bodies[b])
                if d <= tol and (overlap_volume(bodies[a], bodies[b]) > MIN_VOLUME
                                 or contact_area(bodies[a], bodies[b], tol) >= min_area):
                    out.append((a, b, float(d)))
    return out


def components(names: list[str], edges: list[tuple[str, str, float]]) -> list[list[str]]:
    """Connected groups of bodies in the contact graph."""
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, *_ in edges:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return sorted(groups.values(), key=len, reverse=True)


def _first_hit(moved: dict[str, Shape], static: dict[str, Shape], at: float, ignore) -> Hit | None:
    for m, ms in moved.items():
        mb = _bb(ms)
        for o, os_ in static.items():
            if _bb_overlap(mb, _bb(os_)):
                v, common = overlap(ms, os_)
                if v > MIN_VOLUME and not (ignore and ignore(m, o, v, common)):
                    return Hit(m, o, v, at)
    return None


def max_radius(shapes: list[Shape], point: Vec, axis: Vec) -> float:
    """Largest distance of any part of the shapes from the line through `point` along `axis`."""
    d = unit(axis)
    best = 0.0
    for sh in shapes:
        bb = sh.bounding_box()
        corners = [(x, y, z) for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for z in (bb.min.Z, bb.max.Z)]
        best = max([best] + [_off_axis(c, point, d) for c in corners])
    return best


def rotation_steps(radius: float, step: float = DEFAULT_STEP, least: int = 36) -> int:
    """Samples of a full turn: at least `least`, and enough that the arc between two samples at `radius` is at most
    `step`, but not more than MAX_ROTATION_STEPS for that reason (`least` above it is kept)."""
    if radius <= 0:
        return int(least)
    return max(int(least), min(MAX_ROTATION_STEPS, math.ceil(2 * math.pi * radius / step)))


def rotation_plan(bodies: dict[str, Shape], moving: list[str], point: Vec, axis: Vec, steps: int = 36,
                  step: float = DEFAULT_STEP) -> tuple[int, float, float]:
    """(samples of a full turn, arc between two samples in mm, largest radius in mm) that `sweep_rotate` uses. The arc
    exceeds `step` when the number of samples is capped."""
    radius = max_radius([bodies[n] for n in moving], point, axis)
    n = rotation_steps(radius, step, steps)
    return n, 2 * math.pi * radius / n, radius


def sweep_rotate(bodies: dict[str, Shape], moving: list[str], point: Vec, axis: Vec, steps: int = 36,
                 ignore=None, step: float = DEFAULT_STEP) -> Hit | None:
    """Turn the `moving` bodies about the line through `point` along `axis` through a full turn. The turn is sampled
    in at least `steps` equal steps, and in as many more (up to MAX_ROTATION_STEPS) as keep the arc step at the largest
    radius of the moving bodies within `step` mm; `rotation_plan` gives the arc step actually used. Returns the first collision with a body that does not move, or None.
    `ignore(a, b, volume, pieces)` may waive a pair."""
    ax = Axis(Vector(*point), Vector(*unit(axis)))
    moved = {n: bodies[n] for n in moving}
    static = {n: s for n, s in bodies.items() if n not in moving}
    steps = rotation_plan(bodies, moving, point, axis, steps, step)[0]
    for k in range(1, steps + 1):
        angle = 360.0 * k / steps
        hit = _first_hit({n: s.rotate(ax, angle) for n, s in moved.items()}, static, angle, ignore)
        if hit:
            return hit
    return None


def _interval(box, d: Vec, other, lo: float, hi: float) -> tuple[float, float] | None:
    """Range of t in [lo, hi] where `box` moved by t*d overlaps the box `other`; None when never."""
    for i in range(3):
        b0, b1, o0, o1 = box[i], box[i + 3], other[i], other[i + 3]
        if abs(d[i]) < 1e-12:
            if b0 > o1 or b1 < o0:
                return None
            continue
        t_a, t_b = (o0 - b1) / d[i], (o1 - b0) / d[i]
        if t_a > t_b:
            t_a, t_b = t_b, t_a
        lo, hi = max(lo, t_a), min(hi, t_b)
        if lo > hi:
            return None
    return lo, hi


def sweep_translate(bodies: dict[str, Shape], moving: list[str], direction: Vec, distance: float, step: float = DEFAULT_STEP,
                    ignore=None) -> Hit | None:
    """Slide the `moving` bodies along `direction` by `distance` in steps of at most `step`. Returns the first
    collision with a body that does not move, or None."""
    d = unit(direction)
    n_steps = max(1, math.ceil(abs(distance) / step))
    ts = [distance * k / n_steps for k in range(1, n_steps + 1)]
    static = {n: (s, _bb(s)) for n, s in bodies.items() if n not in moving}
    pairs = []
    for m in moving:
        mb = _bb(bodies[m])
        for o, (os_, ob) in static.items():
            iv = _interval(mb, d, ob, 0.0, distance)
            if iv:
                pairs.append((m, o, iv))
    for t in ts:
        loc = Location(Vector(d[0] * t, d[1] * t, d[2] * t))
        for m, o, (lo, hi) in pairs:
            if lo - 1e-9 <= t <= hi + 1e-9:
                v, common = overlap(bodies[m].moved(loc), static[o][0])
                if v > MIN_VOLUME and not (ignore and ignore(m, o, v, common)):
                    return Hit(m, o, v, t)
    return None


def free_distance(shape: Shape, others: dict[str, Shape], direction: Vec, limit: float, step: float = DEFAULT_STEP,
                  ignore=None, label: str = "_") -> float:
    """How far `shape` slides along `direction` before it hits one of `others`, up to `limit`. `label` is the name the
    moving body has in the assembly, which `ignore` sees."""
    d = unit(direction)
    hit = sweep_translate({label: shape, **others}, [label], d, limit, step, ignore)
    return limit if hit is None else max(0.0, hit.at - step)


def span(bodies: dict[str, Shape]) -> float:
    """Diagonal of the box around all bodies: a distance that takes any part out of the assembly."""
    boxes = [_bb(s) for s in bodies.values()]
    lo = [min(b[i] for b in boxes) for i in range(3)]
    hi = [max(b[i + 3] for b in boxes) for i in range(3)]
    return math.dist(lo, hi)


def cylinders(shape: Shape) -> list[Cyl]:
    """The cylindrical surfaces of a body, merged where a surface is split in halves. `point` is the point of the
    axis nearest the world origin; `t0`, `t1` are the extent along `direction` from that point."""
    found: dict[tuple, Cyl] = {}
    for f in shape.faces():
        if f.geom_type != GeomType.CYLINDER:
            continue
        cyl = BRepAdaptor_Surface(f.wrapped).Cylinder()
        loc, dr = cyl.Axis().Location(), cyl.Axis().Direction()
        direction = unit((dr.X(), dr.Y(), dr.Z()))
        if direction[max(range(3), key=lambda i: abs(direction[i]))] < 0:
            direction = (-direction[0], -direction[1], -direction[2])
        raw = (loc.X(), loc.Y(), loc.Z())
        along = _dot(raw, direction)
        origin = tuple(raw[i] - along * direction[i] for i in range(3))
        verts = f.vertices()
        if not verts:
            continue
        ts = [_dot((v.X - origin[0], v.Y - origin[1], v.Z - origin[2]), direction) for v in verts]
        v0 = verts[0]
        radial = Vector(v0.X - origin[0], v0.Y - origin[1], v0.Z - origin[2])
        radial = radial - Vector(*direction) * radial.dot(Vector(*direction))
        internal = f.normal_at(Vector(v0.X, v0.Y, v0.Z)).dot(radial) < 0
        key = (tuple(round(c, 3) for c in origin), tuple(round(c, 4) for c in direction), round(cyl.Radius(), 3), internal)
        old = found.get(key)
        found[key] = Cyl(origin, direction, cyl.Radius(), min(ts + ([old.t0] if old else [])),
                         max(ts + ([old.t1] if old else [])), internal)
    return list(found.values())


def main_axis(shape: Shape) -> tuple[Vec, Vec]:
    """(point, direction) of the body's own axis: that of its biggest cylindrical surface; for a body without one,
    the world axis along its longest side."""
    cyls = cylinders(shape)
    if cyls:
        c = max(cyls, key=lambda c: c.radius * max(c.length, 1e-6))
        return c.point, c.direction
    for f in shape.faces():
        if f.geom_type == GeomType.CONE:
            ax = BRepAdaptor_Surface(f.wrapped).Cone().Axis()
            loc, dr = ax.Location(), ax.Direction()
            direction = unit((dr.X(), dr.Y(), dr.Z()))
            if direction[max(range(3), key=lambda i: abs(direction[i]))] < 0:
                direction = (-direction[0], -direction[1], -direction[2])
            raw = (loc.X(), loc.Y(), loc.Z())
            along = _dot(raw, direction)
            return tuple(raw[i] - along * direction[i] for i in range(3)), direction
    b = shape.bounding_box()
    sizes = (b.size.X, b.size.Y, b.size.Z)
    i = max(range(3), key=lambda k: sizes[k])
    c = b.center()
    return (c.X, c.Y, c.Z), tuple(1.0 if k == i else 0.0 for k in range(3))


def _radial_axial(shape: Shape, point: Vec, direction: Vec) -> tuple[list[float], list[float]]:
    rs, ts = [], []
    for v in shape.vertices():
        rel = (v.X - point[0], v.Y - point[1], v.Z - point[2])
        t = _dot(rel, direction)
        ts.append(t)
        rs.append(math.sqrt(max(sum(c * c for c in rel) - t * t, 0.0)))
    return rs, ts


def obb_sizes(shape: Shape) -> tuple[float, float, float]:
    """Side lengths of the smallest box around the body, in any orientation, sorted small to large."""
    obb = Bnd_OBB()
    BRepBndLib.AddOBB_s(shape.wrapped, obb, True, True, False)
    return tuple(sorted((2 * obb.XHSize(), 2 * obb.YHSize(), 2 * obb.ZHSize())))


def measure(shape: Shape) -> dict:
    """Dimensions of a body about its own axis: axis, length, outside diameter, bore, and the cylinders as
    (diameter, length, internal)."""
    point, direction = main_axis(shape)
    rs, ts = _radial_axial(shape, point, direction)
    cyls = cylinders(shape)
    same = [c for c in cyls if _dot(c.direction, direction) > 0.999 and _off_axis(c.point, point, direction) < 0.01]
    bores = [c for c in same if c.internal]
    return {
        "axis_point": point, "axis_direction": direction,
        "length": max(ts) - min(ts) if ts else 0.0,
        "outer_diameter": 2 * max(rs) if rs else 0.0,
        "bore_diameter": 2 * max(bores, key=lambda c: c.length).radius if bores else 0.0,
        "cylinders": [{"diameter": 2 * c.radius, "length": c.length, "internal": c.internal} for c in same],
    }


def _off_axis(p: Vec, point: Vec, direction: Vec) -> float:
    rel = (p[0] - point[0], p[1] - point[1], p[2] - point[2])
    t = _dot(rel, direction)
    return math.sqrt(max(sum(c * c for c in rel) - t * t, 0.0))


def axis_distance(p1: Vec, d1: Vec, p2: Vec, d2: Vec) -> float:
    """Distance between two lines; for parallel lines the centre distance."""
    n = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2], d1[0] * d2[1] - d1[1] * d2[0])
    w = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    if math.sqrt(_dot(n, n)) < 1e-6:
        return _off_axis(p2, p1, d1)
    return abs(_dot(w, unit(n)))


def head_end(shape: Shape, point: Vec, direction: Vec) -> tuple[float, float]:
    """(sign, radius) of the end of the body along `direction` that is wider: sign +1 for the +direction end.
    A screw's head end."""
    rs, ts = _radial_axial(shape, point, direction)
    lo, hi = min(ts), max(ts)
    cut = 0.25 * (hi - lo)
    r_lo = max([r for r, t in zip(rs, ts) if t <= lo + cut], default=0.0)
    r_hi = max([r for r, t in zip(rs, ts) if t >= hi - cut], default=0.0)
    return (1.0, r_hi) if r_hi >= r_lo else (-1.0, r_lo)


def tool_access(shape: Shape, others: dict[str, Shape], tool_length: float = 40.0, tool_diameter: float | None = None
                ) -> dict:
    """Is the room above a screw head free for a driver? A cylinder of `tool_diameter` (default: the head
    diameter) and `tool_length` stands on the head, along the screw's axis. Returns the blocking bodies."""
    point, direction = main_axis(shape)
    sign, radius = head_end(shape, point, direction)
    _, ts = _radial_axial(shape, point, direction)
    out_dir = tuple(sign * c for c in direction)
    top = (max(ts) if sign > 0 else min(ts))
    base = tuple(point[i] + direction[i] * top for i in range(3))
    dia = tool_diameter or 2 * radius
    z = Vector(*out_dir)
    ref = Vector(1, 0, 0) if abs(z.X) < 0.9 else Vector(0, 1, 0)
    x = (ref - z * ref.dot(z)).normalized()
    from build123d import Align
    tool = Location(Plane(origin=Vector(*base), x_dir=x, z_dir=z)) * Cylinder(
        dia / 2, tool_length, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tool = tool.solids()[0]
    blockers = []
    for n, s in others.items():
        v = overlap_volume(tool, s)
        if v > MIN_VOLUME:
            blockers.append({"body": n, "volume": round(v, 2)})
    return {"free": not blockers, "direction": out_dir, "tool_diameter": dia, "tool_length": tool_length,
            "blockers": blockers}


def removal_directions(name: str, bodies: dict[str, Shape], limit: float | None = None, step: float = DEFAULT_STEP,
                       ignore=None) -> list[Vec]:
    """Straight directions, among +-X, +-Y, +-Z and the body's own axis, in which the body slides clear out of the
    assembly (to `limit`, default the assembly span) without hitting any other body."""
    shape = bodies[name]
    others = {n: s for n, s in bodies.items() if n != name}
    limit = limit or span(bodies)
    _, own = main_axis(shape)
    cands = list(AXES)
    for c in (own, tuple(-x for x in own)):
        if all(_dot(c, a) < 0.999 for a in cands):
            cands.append(c)
    return [c for c in cands if free_distance(shape, others, c, limit, step, ignore=ignore, label=name) >= limit]


def spread_access(shape: Shape, others: dict[str, Shape], reach: float, carrier_tol: float | None = None
                  ) -> tuple[list[Vec], list[str]]:
    """Where pliers can reach an elastic ring (retaining ring, O-ring) that is taken off by spreading it over its
    carrier. Returns (directions along the ring's axis whose side is free, the carrier bodies).

    The carrier is a body with a cylinder coaxial to the ring that fits the ring's inside (a groove bottom, for an
    external ring) or outside (a groove in a bore, for an internal ring) within `carrier_tol` (default 0.05 mm; 40 % of
    the cross-section for an O-ring). The side of the ring along
    +-axis is free when the ring's footprint (the annulus between its inside and outside radius), extended `reach` mm
    from the ring's face, shares no volume with a body other than the carrier."""
    point, direction, r_in, r_out, t_lo, t_hi = ring_frame(shape)
    if carrier_tol is None:
        torus = any(f.geom_type == GeomType.TORUS for f in shape.faces())
        carrier_tol = 0.4 * (r_out - r_in) if torus else 0.05     # an O-ring is squeezed into its groove
    carriers = []
    for n, o in others.items():
        for c in cylinders(o):
            if abs(_dot(c.direction, direction)) < 0.999 or _off_axis(c.point, point, direction) > 0.1:
                continue
            if (not c.internal and abs(c.radius - r_in) <= carrier_tol) or (c.internal and abs(c.radius - r_out) <= carrier_tol):
                carriers.append(n)
                break
    rest = {n: o for n, o in others.items() if n not in carriers}
    free = []
    for sign, face in ((1.0, t_hi), (-1.0, t_lo)):
        out_dir = tuple(sign * c for c in direction)
        base = tuple(point[i] + direction[i] * face for i in range(3))
        z = Vector(*out_dir)
        ref = Vector(1, 0, 0) if abs(z.X) < 0.9 else Vector(0, 1, 0)
        x = (ref - z * ref.dot(z)).normalized()
        from build123d import Align
        frame = Location(Plane(origin=Vector(*base), x_dir=x, z_dir=z))
        region = frame * (Cylinder(r_out, reach, align=(Align.CENTER, Align.CENTER, Align.MIN))
                          - Pos(0, 0, -1) * Cylinder(r_in, reach + 2, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        if all(overlap_volume(region, o) <= MIN_VOLUME for o in rest.values()):
            free.append(out_dir)
    return free, carriers


def ring_frame(shape: Shape) -> tuple[Vec, Vec, float, float, float, float]:
    """(axis point, axis direction, inside radius, outside radius, lowest and highest position along the axis) of a ring
    body: a tube, or a torus (an O-ring)."""
    for f in shape.faces():
        if f.geom_type == GeomType.TORUS:
            tor = BRepAdaptor_Surface(f.wrapped).Torus()
            ax = tor.Axis()
            direction = unit((ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()))
            if direction[max(range(3), key=lambda i: abs(direction[i]))] < 0:
                direction = (-direction[0], -direction[1], -direction[2])
            raw = (ax.Location().X(), ax.Location().Y(), ax.Location().Z())
            along = _dot(raw, direction)
            point = tuple(raw[i] - along * direction[i] for i in range(3))
            big, small = tor.MajorRadius(), tor.MinorRadius()
            return point, direction, big - small, big + small, along - small, along + small
    m = measure(shape)
    point, direction = m["axis_point"], m["axis_direction"]
    rs, ts = _radial_axial(shape, point, direction)
    r_in = m["bore_diameter"] / 2 if m["bore_diameter"] else min(rs)
    return point, direction, r_in, m["outer_diameter"] / 2, min(ts), max(ts)
