"""Contact mechanics of an assembly: the contacts between bodies, the joints, and the questions the design-rule checks
ask of them (which body pushes which along a direction, which motions the contacts leave free).

Model, in the assembly's own frame, lengths in mm:

- A *node* is a body, except a rolling bearing, which is two nodes: its inner ring (`NAME|i`) and its outer ring (`NAME|o`).
  A contact on a bearing's end face belongs to the inner ring where it lies inside the pitch circle (radius (d + D) / 4) and
  to the outer ring outside it; a coaxial fit on the bore is the inner ring's, one on the outside the outer ring's.
- A *plane contact* is a pair of planar faces lying against each other within the contact tolerance (a retaining ring also
  reaches a face within the slack of its groove). It has an outward normal n on the first body, and sample points on its
  boundary. Frictionless: body a can push body b along n, and b can push a along -n.
- A *cylinder fit* is an external and an internal cylinder of the same radius on one axis, over a common length. It pushes
  only radially; it never locates axially.
- A *rigid join* is a thread (screw or nut in a tapped hole or on a thread) or a press fit (dowel, shaft seal in its bore).
  Joined bodies form one rigid group. The housing parts and what is joined to them form the ground.
- A bearing joins its two rings in every motion except the turn about its axis. A ring fitted on a shaft or in a bore is
  held against turning relative to it (the fit is tight).
- A power screw and its nut are coupled by the lead: axial travel = lead / (2 pi) x relative turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from build123d import GeomType, Location, Shape, Vector
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.collections import List_TopoDS_Shape

from fab_agent.assembly import geometry as g

RING_SLACK = 0.05            # mm; how far past its groove play a retaining ring still holds a face
FIT_RADIUS_TOL = 0.02        # mm; two cylinders of this radius difference or less are a fit
FIT_AXIS_TOL = 0.05          # mm; and their axes this close
FIT_MIN_LENGTH = 0.1         # mm; common length of a fit
FIT_ANGLES = 12              # sample points around a fit
FIT_INSET = 0.02             # share of the common length the sample rings sit in from its ends
MATERIAL_PROBE = 0.05        # mm; a fit sample counts where there is material this far either side of the surface
MAX_PATCH_POINTS = 16
NEVER_LOCATE = ("screw", "nut", "washer", "shim", "spacer", "adjusting_ring", "seal", "o_ring", "key")
SYMMETRIC_FREE = ("retaining_ring", "washer", "shim", "spacer", "adjusting_ring")   # may turn about their own axis
JOINERS = ("screw", "nut", "dowel")


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


@dataclass
class Patch:
    a: str                    # body names
    b: str
    n: g.Vec                  # outward normal of a's face (points from a into b)
    area: float
    pts: list[g.Vec]
    gap: float = 0.0          # distance between the faces (slack contacts only)


@dataclass
class Fit:
    ext: str                  # body with the external cylinder
    int: str                  # body with the internal cylinder
    point: g.Vec
    direction: g.Vec
    radius: float
    t0: float
    t1: float
    pts: list[tuple[g.Vec, g.Vec]] = field(default_factory=list)    # (point, normal from ext into int)


@dataclass
class Join:
    fastener: str
    receiver: str
    length: float             # engaged length along the axis
    hole_radius: float
    radius: float             # nominal radius of the external thread
    kind: str                 # thread or press
    direction: g.Vec = (0.0, 0.0, 1.0)


def _planar(shape: Shape):
    out = []
    for f in shape.faces():
        if f.geom_type != GeomType.PLANE:
            continue
        c = f.center()
        n = f.normal_at(c)
        out.append((f, (n.X, n.Y, n.Z), (c.X, c.Y, c.Z), g._bb(f)))
    return out


def _common_faces(fa: Shape, fb: Shape) -> list[Shape]:
    op = BRepAlgoAPI_Common()
    l1, l2 = List_TopoDS_Shape(), List_TopoDS_Shape()
    l1.Append(fa.wrapped)
    l2.Append(fb.wrapped)
    op.SetArguments(l1)
    op.SetTools(l2)
    op.SetFuzzyValue(0.005)
    op.Build()
    return list(Shape(op.Shape()).faces()) if op.IsDone() else []


def _boundary_points(face: Shape) -> list[g.Vec]:
    pts: list[g.Vec] = []
    for e in face.edges():
        ts = (0.0, 1.0) if e.geom_type == GeomType.LINE else [k / 8 for k in range(8)]
        for t in ts:
            p = e.position_at(t)
            pts.append((p.X, p.Y, p.Z))
    uniq: list[g.Vec] = []
    for p in pts:
        if not any(math.dist(p, q) < 1e-6 for q in uniq):
            uniq.append(p)
    if len(uniq) > MAX_PATCH_POINTS:
        step = len(uniq) / MAX_PATCH_POINTS
        uniq = [uniq[int(i * step)] for i in range(MAX_PATCH_POINTS)]
    return uniq


def plane_patches(sa: Shape, sb: Shape, tol: float, min_gap: float = 0.0, max_gap: float | None = None,
                  faces_a=None, faces_b=None) -> list[Patch]:
    """Planar contacts of two bodies. Faces whose planes are `max_gap` apart or less (default `tol`) and more than
    `min_gap` away from each other, with normals opposed, are lined up and intersected."""
    max_gap = tol if max_gap is None else max_gap
    out = []
    for fa, na, ca, ba in faces_a or _planar(sa):
        for fb, nb, cb, bb in faces_b or _planar(sb):
            if g._dot(na, nb) > -0.999 or not g._bb_overlap(ba, bb, max_gap + 0.01):
                continue
            s = g._dot(_sub(cb, ca), na)
            if s < -tol or s > max_gap or (min_gap > 0 and s <= min_gap):
                continue
            moved = fb.moved(Location(Vector(*_mul(na, -s)))) if abs(s) > 1e-9 else fb
            for piece in _common_faces(fa, moved):
                if piece.area >= g.MIN_CONTACT_AREA:
                    out.append(Patch("", "", na, piece.area, _boundary_points(piece), s if s > tol else 0.0))
    return out


def _frame(direction: g.Vec) -> tuple[g.Vec, g.Vec]:
    z = Vector(*direction)
    ref = Vector(1, 0, 0) if abs(z.X) < 0.9 else Vector(0, 1, 0)
    x = (ref - z * ref.dot(z)).normalized()
    y = z.cross(x)
    return (x.X, x.Y, x.Z), (y.X, y.Y, y.Z)


def cylinder_fits(name_a: str, sa: Shape, ca: list[g.Cyl], name_b: str, sb: Shape, cb: list[g.Cyl]) -> list[Fit]:
    out = []
    for x in ca:
        for y in cb:
            if x.internal == y.internal or abs(g._dot(x.direction, y.direction)) < 0.999 \
                    or g._off_axis(y.point, x.point, x.direction) > FIT_AXIS_TOL \
                    or abs(x.radius - y.radius) > FIT_RADIUS_TOL:
                continue
            lo, hi = max(x.t0, y.t0), min(x.t1, y.t1)
            if hi - lo < FIT_MIN_LENGTH:
                continue
            ext, intr = (name_a, name_b) if not x.internal else (name_b, name_a)
            s_ext, s_int = (sa, sb) if not x.internal else (sb, sa)
            fit = Fit(ext, intr, x.point, x.direction, x.radius, lo, hi)
            u, v = _frame(x.direction)
            eps, inset = MATERIAL_PROBE, FIT_INSET * (hi - lo)
            for t in (lo + inset, hi - inset):
                for k in range(FIT_ANGLES):
                    th = 2 * math.pi * k / FIT_ANGLES
                    rad = _add(_mul(u, math.cos(th)), _mul(v, math.sin(th)))
                    base = _add(x.point, _mul(x.direction, t))
                    p = _add(base, _mul(rad, x.radius))
                    if s_ext.is_inside(Vector(*_add(base, _mul(rad, x.radius - eps)))) \
                            and s_int.is_inside(Vector(*_add(base, _mul(rad, x.radius + eps)))):
                        fit.pts.append((p, rad))
            if fit.pts:
                out.append(fit)
    return out


class Mechanics:
    """Everything the design-rule checks need to know about how the bodies touch and what holds what."""

    def __init__(self, ctx):
        from fab_agent.assembly import checks as c
        self.ctx = ctx
        self.bodies = ctx.bodies
        self.names = list(ctx.bodies)
        self.family = ctx.family
        tol = ctx.opts["contact_tolerance"]
        self.tol = tol
        self.cyl = {n: g.cylinders(s) for n, s in ctx.bodies.items()}
        self.bearing = {}
        for n in self.names:
            if self.family.get(n) == "bearing":
                m = g.measure(ctx.bodies[n])
                self.bearing[n] = {"point": m["axis_point"], "dir": m["axis_direction"], "d": m["bore_diameter"],
                                   "D": m["outer_diameter"], "B": m["length"],
                                   "r_mid": (m["bore_diameter"] + m["outer_diameter"]) / 4}
        self.groove = self._ring_carriers()
        faces = {n: _planar(s) for n, s in ctx.bodies.items()}
        boxes = {n: g._bb(s) for n, s in ctx.bodies.items()}
        self.patches: list[Patch] = []
        self.fits: list[Fit] = []
        slack_all = max([v[1] for v in self.groove.values()] + [0.0])
        for i, a in enumerate(self.names):
            for b in self.names[i + 1:]:
                ring = [x for x in (a, b) if self.family.get(x) == "retaining_ring"]
                reach = tol + (slack_all if ring else 0.0)
                if not g._bb_overlap(boxes[a], boxes[b], reach + 0.01):
                    continue
                if g.overlap_volume(ctx.bodies[a], ctx.bodies[b]) > g.MIN_VOLUME:
                    continue
                for p in plane_patches(ctx.bodies[a], ctx.bodies[b], tol, faces_a=faces[a], faces_b=faces[b]):
                    p.a, p.b = a, b
                    self.patches.append(p)
                if ring:
                    r = ring[0]
                    carrier, slack = self.groove.get(r, (None, 0.0))[:2]
                    other = b if r == a else a
                    if other != carrier and slack > 0:
                        for p in plane_patches(ctx.bodies[a], ctx.bodies[b], tol, min_gap=tol, max_gap=slack,
                                               faces_a=faces[a], faces_b=faces[b]):
                            p.a, p.b = a, b
                            self.patches.append(p)
                self.fits += cylinder_fits(a, ctx.bodies[a], self.cyl[a], b, ctx.bodies[b], self.cyl[b])
        self._drop_unseated_slack()
        self.joins = self._thread_joins(c)
        self._rigid()

    # -- retaining rings ---------------------------------------------------------------------------------------------

    def _ring_carriers(self) -> dict[str, tuple[str | None, float, float, float]]:
        """For each retaining ring: (the body whose groove holds it, the slack it has in that groove, the groove radius,
        the groove width). The groove is a cylinder of that body, on the ring's axis, with the radius of the ring's seat;
        its length is the groove width."""
        out = {}
        for n in self.names:
            if self.family.get(n) != "retaining_ring":
                continue
            point, direction, r_in, r_out, lo, hi = g.ring_frame(self.bodies[n])
            thick = hi - lo
            best = (None, 0.0, 0.0, 0.0)
            for o in self.names:
                if o == n:
                    continue
                for c in self.cyl[o]:
                    if abs(g._dot(c.direction, direction)) < 0.999 or g._off_axis(c.point, point, direction) > 0.1:
                        continue
                    seat = r_out if c.internal else r_in
                    if abs(c.radius - seat) > 0.05:
                        continue
                    centre_t = g._dot(_sub(point, c.point), direction) + (lo + hi) / 2
                    if c.t0 - 0.05 <= centre_t <= c.t1 + 0.05 and c.length >= thick - 0.05:
                        best = (o, max(0.0, c.length - thick) + RING_SLACK, c.radius, c.length)
            out[n] = best
        return out

    def _drop_unseated_slack(self) -> None:
        """A retaining ring holds a face across its groove play only when it rests against the far groove wall."""
        keep = []
        for p in self.patches:
            if p.gap <= 0:
                keep.append(p)
                continue
            ring, n_out = (p.a, p.n) if self.family.get(p.a) == "retaining_ring" else (p.b, _mul(p.n, -1))
            carrier = self.groove.get(ring, (None,))[0]
            seated = any(q.gap <= 0 and {q.a, q.b} == {ring, carrier}
                         and g._dot(q.n if q.a == ring else _mul(q.n, -1), n_out) < -0.999 for q in self.patches)
            if seated:
                keep.append(p)
        self.patches = keep

    # -- joins -------------------------------------------------------------------------------------------------------

    def _thread_joins(self, c) -> list[Join]:
        """Threads and press fits: a fastener cylinder inside a coaxial hole, or a nut bore on a coaxial thread, whose radii
        differ by at most a thread depth, over a common length. Shaft seals are pressed in their bore."""
        out = []
        for n in self.names:
            fam = self.family.get(n)
            if fam not in JOINERS or not self.cyl[n]:
                continue
            own = [x for x in self.cyl[n] if x.internal == (fam == "nut")]
            if not own:
                continue
            mine = max(own, key=lambda x: x.length)
            for o in self.names:
                if o == n:
                    continue
                if self.family.get(o) == "power_screw":
                    continue
                for y in self.cyl[o]:
                    if y.internal == mine.internal or abs(g._dot(y.direction, mine.direction)) < 0.999 \
                            or g._off_axis(y.point, mine.point, mine.direction) > c.COAXIAL:
                        continue
                    ext, hole = (y, mine) if mine.internal else (mine, y)
                    reach = c.PRESS_FIT if fam == "dowel" else c.THREAD_DEPTH * c.coarse_pitch(2 * ext.radius) + c.PRESS_FIT
                    if not ext.radius - reach <= hole.radius <= ext.radius + c.PRESS_FIT:
                        continue
                    length = min(mine.t1, y.t1) - max(mine.t0, y.t0)
                    if length > 0.5:
                        out.append(Join(n, o, length, hole.radius, ext.radius, "press" if fam == "dowel" else "thread",
                                        mine.direction))
        for f in self.fits:
            if self.family.get(f.ext) == "seal" and self._seal_outer(f.ext, f.radius):
                out.append(Join(f.ext, f.int, f.t1 - f.t0, f.radius, f.radius, "press", f.direction))
        return out

    def _seal_outer(self, seal: str, radius: float) -> bool:
        return abs(2 * radius - g.measure(self.bodies[seal])["outer_diameter"]) < 0.1

    def _rigid(self) -> None:
        parent = {n: n for n in self.names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for j in self.joins:
            parent[find(j.fastener)] = find(j.receiver)
        # an O-ring is held in its groove: it is one rigid piece with the part that carries it
        for n in self.names:
            if self.family.get(n) == "o_ring":
                carrier = self._o_ring_carrier(n)
                if carrier:
                    parent[find(n)] = find(carrier)
        self.rigid_root = {n: find(n) for n in self.names}
        housings = self.ctx.brief.get("housings", [])
        ground_roots = {self.rigid_root[n] for n, p in self.ctx.parsed.items() if p.pos in housings}
        self.ground = {n for n in self.names if self.rigid_root[n] in ground_roots}

    def _o_ring_carrier(self, n: str) -> str | None:
        free, carriers = g.spread_access(self.bodies[n], {k: v for k, v in self.bodies.items() if k != n}, 0.0)
        return carriers[0] if carriers else None

    # -- nodes -------------------------------------------------------------------------------------------------------

    def nodes_of(self, name: str) -> list[str]:
        return [f"{name}|i", f"{name}|o"] if name in self.bearing else [name]

    def body_of(self, node: str) -> str:
        return node.split("|")[0]

    def node_for_point(self, name: str, p: g.Vec) -> str:
        if name not in self.bearing:
            return name
        b = self.bearing[name]
        rel = _sub(p, b["point"])
        t = g._dot(rel, b["dir"])
        r = math.sqrt(max(sum(x * x for x in rel) - t * t, 0.0))
        return f"{name}|i" if r < b["r_mid"] else f"{name}|o"

    def patch_nodes(self, p: Patch) -> list[tuple[str, str]]:
        """(node of a, node of b) pairs a patch connects: a patch on a bearing face touches the rings it reaches."""
        sa = {self.node_for_point(p.a, q) for q in p.pts}
        sb = {self.node_for_point(p.b, q) for q in p.pts}
        return [(x, y) for x in sorted(sa) for y in sorted(sb)]

    def fit_nodes(self, f: Fit) -> tuple[str, str]:
        e = f"{f.ext}|o" if f.ext in self.bearing else f.ext
        i = f"{f.int}|i" if f.int in self.bearing else f.int
        return e, i

    # -- the push graph ----------------------------------------------------------------------------------------------

    def edges(self):
        """Directed push edges (src, dst, direction): src moving along `direction` pushes dst."""
        if not hasattr(self, "_edges"):
            es = []
            for p in self.patches:
                for x, y in self.patch_nodes(p):
                    es.append((x, y, p.n))
                    es.append((y, x, _mul(p.n, -1)))
            self._edges = es
        return self._edges

    def edges_with_plane(self):
        """The push edges with the position of the contact plane along the push direction: (src, dst, direction, offset)."""
        if not hasattr(self, "_edges4"):
            es = []
            for p in self.patches:
                off = g._dot(p.n, p.pts[0])
                for x, y in self.patch_nodes(p):
                    es.append((x, y, p.n, off))
                    es.append((y, x, _mul(p.n, -1), -off))
            self._edges4 = es
        return self._edges4

    def neighbours(self, node: str, d: g.Vec, cut: frozenset = frozenset()):
        if not hasattr(self, "_adj"):
            self._adj: dict = {}
        key = (node, tuple(round(c, 3) for c in d), cut)
        if key in self._adj:
            return self._adj[key]
        out = set()
        for s, t, n in self.edges():
            if s == node and g._dot(n, d) > 0.999:
                out.add(t)
        root = self.rigid_root.get(self.body_of(node))
        for other, r in self.rigid_root.items():
            if r == root and other != self.body_of(node):
                out.update(self.nodes_of(other))
        if self.body_of(node) in self.bearing:
            mate = node[:-1] + ("o" if node.endswith("i") else "i")
            if frozenset((node, mate)) not in cut:
                out.add(mate)
        self._adj[key] = out
        return out

    def reach(self, starts, d: g.Vec, cut: frozenset = frozenset(), exclude=frozenset()) -> set[str]:
        seen = set(starts)
        todo = list(starts)
        while todo:
            x = todo.pop()
            for y in self.neighbours(x, d, cut):
                if y not in seen and y not in exclude:
                    seen.add(y)
                    todo.append(y)
        return seen

    def is_ground(self, node: str) -> bool:
        return self.body_of(node) in self.ground

    def directions(self) -> list[g.Vec]:
        out: list[g.Vec] = []
        for p in self.patches:
            for n in (p.n, _mul(p.n, -1)):
                if not any(g._dot(n, d) > 0.999 for d in out):
                    out.append(n)
        return out

    # -- motion ------------------------------------------------------------------------------------------------------

    def groups(self) -> dict[str, list[str]]:
        """Rigid groups of bodies, by root; o-rings and the ground are included."""
        out: dict[str, list[str]] = {}
        for n in self.names:
            out.setdefault(self.rigid_root[n], []).append(n)
        return out

    def helical(self) -> list[tuple[Fit, float]]:
        """(fit, lead) of every power screw in its nut: the fit of the screw's cylinder in the bore of a body of family
        nut (a `Lead nut`, or `family: nut` in the brief). Other bodies on the screw are plain bearings."""
        out = []
        for f in self.fits:
            for sc, other in ((f.ext, f.int), (f.int, f.ext)):
                if self.family.get(sc) == "power_screw" and self.family.get(other) == "nut":
                    p = self.ctx.parsed.get(sc)
                    if p and p.thread and p.thread.pitch:
                        out.append((f, p.thread.pitch))
                        break
        return out


def mechanics(ctx) -> Mechanics:
    if not hasattr(ctx, "_mechanics"):
        ctx._mechanics = Mechanics(ctx)
    return ctx._mechanics
