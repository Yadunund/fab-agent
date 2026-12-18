"""Simplified standard parts built from catalogue dimensions.

Every builder returns a build123d Solid in its own frame, with the part's axis along +Z, and takes an optional
`name` that becomes the solid's label. `place(solid, at, axis, roll)` moves a part into the assembly: its origin
goes to `at` and its +Z to `axis`; `roll` turns it about that axis, in degrees.

Frames (z is along the axis; all lengths in mm):

    bearing(d, D, B)                z from 0 to B, bore d, outside D. rings=True gives (inner ring, outer ring)
    screw(d, L, dk, k, s)           head from z = -k to 0 (underside at z = 0), shank from 0 to L, to be driven in
                                    along +Z; thread as a plain cylinder of the nominal diameter d
    nut(d, m, s)                    z from 0 to m, hex across flats s, bore at the nominal diameter d
    washer(d1, d2, h)               z from 0 to h
    key(b, h, L)                    parallel key: width b along x (centred), height h along y from 0 to h, length L
                                    along z from 0 to L
    retaining_ring(d_in, d_out, s, internal=False)
                                    z from 0 to s; external ring: d_in is the groove diameter it sits on; internal ring:
                                    d_out is the groove diameter in the bore and d_in the free inside diameter
    seal(d, D, B)                   radial shaft seal: bore d, outside D, z from 0 to B
    o_ring(d1, cs)                  torus centred on the origin: inside diameter d1, cross-section cs
    dowel(d, L)                     z from 0 to L
    gear(z, m_n, beta, width, bore, x=0) tip cylinder without teeth, z from 0 to width; helix angle beta in degrees,
                                    profile shift coefficient x
    bevel_gear(z, m, delta, width, bore)
                                    tip cone without teeth: pitch-cone half angle delta in degrees, z from 0 (large end)
                                    to width, narrowing toward +Z

Screws and nuts are modelled at the nominal diameter, so a screw and the bore it sits in touch without overlapping.
"""

from __future__ import annotations

import math

from build123d import (Align, Axis, Circle, Cone, Cylinder, Location, Plane, Pos, RegularPolygon, Solid, Torus,
                       Vector, extrude)

from fab_agent.assembly.catalogue import CatalogPart

_MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def _solid(shape, name: str | None) -> Solid:
    s = shape.solids()[0]
    if name:
        s.label = name
    return s


def _tube(d_in: float, d_out: float, h: float, z0: float = 0.0):
    t = Pos(0, 0, z0) * Cylinder(d_out / 2, h, align=_MIN)
    return t - Pos(0, 0, z0 - 1) * Cylinder(d_in / 2, h + 2, align=_MIN) if d_in > 0 else t


def _hex_prism(s: float, h: float, z0: float):
    # RegularPolygon radius is the circumradius; across flats s -> circumradius s / sqrt(3)
    return Pos(0, 0, z0) * extrude(RegularPolygon(s / math.sqrt(3), 6), h)


def bearing(d: float, D: float, B: float, rings: bool = False, name: str | None = None):
    """Rolling bearing without rolling elements: one ring-shaped body, or (inner ring, outer ring)."""
    if not rings:
        return _solid(_tube(d, D, B), name)
    gap = 0.45 * (D - d)
    inner, outer = _tube(d, d + gap, B), _tube(D - gap, D, B)
    return _solid(inner, f"{name} inner" if name else None), _solid(outer, f"{name} outer" if name else None)


def screw(d: float, L: float, dk: float, k: float, s: float, head: str = "socket", name: str | None = None) -> Solid:
    """Screw with a round socket head (`head="socket"`, hex socket across flats s, head diameter dk) or a hex head
    (`head="hex"`, across flats s, dk ignored)."""
    shank = Cylinder(d / 2, L, align=_MIN)
    if head == "hex":
        body = shank + _hex_prism(s, k, -k)
    elif head == "socket":
        body = shank + Pos(0, 0, -k) * Cylinder(dk / 2, k, align=_MIN)
        body = body - _hex_prism(s, k / 2 + 0.01, -k - 0.01)
    else:
        raise ValueError("head is 'socket' or 'hex'")
    return _solid(body, name)


def nut(d: float, m: float, s: float, name: str | None = None) -> Solid:
    return _solid(_hex_prism(s, m, 0) - Pos(0, 0, -1) * Cylinder(d / 2, m + 2, align=_MIN), name)


def washer(d1: float, d2: float, h: float, name: str | None = None) -> Solid:
    return _solid(_tube(d1, d2, h), name)


def key(b: float, h: float, L: float, name: str | None = None) -> Solid:
    from build123d import Box
    return _solid(Pos(0, h / 2, L / 2) * Box(b, h, L), name)


def retaining_ring(d_in: float, d_out: float, s: float, name: str | None = None, internal: bool = False) -> Solid:
    """Retaining ring as a flat tube of thickness s. External ring (on a shaft): `d_in` is the groove diameter it sits
    on and `d_out` its outside diameter. Internal ring (in a bore, `internal=True`): `d_out` is the groove diameter in
    the bore and `d_in` its free inside diameter."""
    if not 0 < d_in < d_out:
        raise ValueError("a retaining ring needs 0 < d_in < d_out")
    return _solid(_tube(d_in, d_out, s), name)


def seal(d: float, D: float, B: float, name: str | None = None) -> Solid:
    return _solid(_tube(d, D, B), name)


def o_ring(d1: float, cs: float, name: str | None = None) -> Solid:
    return _solid(Torus(d1 / 2 + cs / 2, cs / 2), name)


def dowel(d: float, L: float, name: str | None = None) -> Solid:
    return _solid(Cylinder(d / 2, L, align=_MIN), name)


def gear_diameters(z: float, m_n: float, beta: float = 0.0, x: float = 0.0) -> dict[str, float]:
    """Pitch and tip diameter of a helical gear with profile shift coefficient x and no addendum modification for
    centre distance (k = 0): d = z m_n / cos(beta), da = d + 2 m_n (1 + x)."""
    d = z * m_n / math.cos(math.radians(beta))
    return {"d": d, "da": d + 2 * m_n * (1 + x)}


def _inv(angle: float) -> float:
    return math.tan(angle) - angle


def working_centre_distance(z1: float, z2: float, m_n: float, beta: float = 0.0, x1: float = 0.0, x2: float = 0.0,
                            alpha_n: float = 20.0) -> float:
    """Centre distance of an external helical pair with profile shifts x1, x2 running without backlash:
    a = a0 cos(alpha_t) / cos(alpha_wt), with inv(alpha_wt) = 2 tan(alpha_n) (x1 + x2) / (z1 + z2) + inv(alpha_t),
    a0 = m_n (z1 + z2) / (2 cos(beta)) and tan(alpha_t) = tan(alpha_n) / cos(beta)."""
    an, b = math.radians(alpha_n), math.radians(beta)
    at = math.atan(math.tan(an) / math.cos(b))
    a0 = m_n * (z1 + z2) / (2 * math.cos(b))
    target = 2 * math.tan(an) * (x1 + x2) / (z1 + z2) + _inv(at)
    lo, hi = 0.0, math.pi / 2 - 1e-9
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _inv(mid) < target else (lo, mid)
    return a0 * math.cos(at) / math.cos((lo + hi) / 2)


def gear(z: float, m_n: float, beta: float, width: float, bore: float = 0.0, name: str | None = None,
         x: float = 0.0) -> Solid:
    return _solid(_tube(bore, gear_diameters(z, m_n, beta, x)["da"], width), name)


def bevel_gear(z: float, m: float, delta: float, width: float, bore: float = 0.0, name: str | None = None) -> Solid:
    """Tip cone of a straight bevel gear: pitch diameter z m, tip diameter z m + 2 m cos(delta) at the large end."""
    da = z * m + 2 * m * math.cos(math.radians(delta))
    slope = math.tan(math.radians(delta))
    r_small = max(da / 2 - width * slope, 0.01)
    body = Cone(da / 2, r_small, width, align=_MIN)
    if bore:
        body = body - Pos(0, 0, -1) * Cylinder(bore / 2, width + 2, align=_MIN)
    return _solid(body, name)


def place(shape: Solid, at=(0, 0, 0), axis=(0, 0, 1), roll: float = 0.0) -> Solid:
    """Move a part built in its own frame: origin to `at`, +Z to `axis`, then turned by `roll` degrees about it."""
    z = Vector(*axis).normalized()
    ref = Vector(1, 0, 0) if abs(z.X) < 0.9 else Vector(0, 1, 0)
    x = (ref - z * ref.dot(z)).normalized()
    moved = shape.moved(Location(Plane(origin=Vector(*at), x_dir=x, z_dir=z)))
    if roll:
        moved = moved.rotate(Axis(Vector(*at), z), roll)
    moved.label = shape.label
    return moved


def from_catalogue(part: CatalogPart, name: str | None = None, **kw):
    """Build the simplified part for a catalogue row. Extra keywords complete what the catalogue does not hold
    (`head="hex"` for a screw, `d_out` for an external retaining ring, `internal=True` and `d_in` for an internal one,
    `rings=True` for a bearing)."""
    d, f = part.dims, part.family
    need = {"bearing": ("d", "outer", "width"), "seal": ("d", "outer", "width"), "screw": ("d", "length", "dk", "k", "s"),
            "nut": ("d", "m", "s"), "washer": ("d1", "d2", "h"), "key": ("b", "h", "length"),
            "retaining_ring": ("d2", "s"), "o_ring": ("d1", "cs"), "dowel": ("d", "length")}
    if f not in need:
        raise ValueError(f"no builder for family {f!r}")
    missing = [k for k in need[f] if k not in d]
    if missing:
        raise ValueError(f"{part.designation}: the catalogue lacks {', '.join(missing)} for a {f}")
    if f == "bearing":
        return bearing(d["d"], d["outer"], d["width"], name=name, **kw)
    if f == "seal":
        return seal(d["d"], d["outer"], d["width"], name)
    if f == "screw":
        return screw(d["d"], d["length"], d["dk"], d["k"], d["s"], name=name, **kw)
    if f == "nut":
        return nut(d["d"], d["m"], d["s"], name)
    if f == "washer":
        return washer(d["d1"], d["d2"], d["h"], name)
    if f == "key":
        return key(d["b"], d["h"], d["length"], name)
    if f == "retaining_ring":
        inner = kw.get("d_in", d.get("inner"))
        if kw.get("internal") or "inner" in d:
            if inner is None:
                raise ValueError(f"{part.designation}: an internal ring needs `inner` in the catalogue or d_in=")
            return retaining_ring(inner, d["d2"], d["s"], name, internal=True)
        return retaining_ring(d["d2"], kw.get("d_out", d.get("outer", d["d2"] + 4)), d["s"], name)
    if f == "o_ring":
        return o_ring(d["d1"], d["cs"], name)
    return dowel(d["d"], d["length"], name)
