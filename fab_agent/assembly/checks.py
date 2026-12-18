"""Checks of an assembly against its brief. Every check returns results with a status (pass, fail or skip), the bodies
involved and, on failure, a hint on what to change. `check(bodies, brief, catalogue)` runs them all."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from build123d import Location, Shape, Vector

from fab_agent.assembly import geometry as g
from fab_agent.assembly.catalogue import FAMILIES, CatalogPart, Catalogue
from fab_agent.assembly.names import BodyName, normalise_designation, parse_name, pos_matches
from fab_agent.assembly.parts import gear_diameters, working_centre_distance

FASTENERS = ("screw", "nut", "washer", "dowel")
ELASTIC = ("retaining_ring", "o_ring", "seal")
SPREAD = ("retaining_ring", "o_ring")      # elastic parts that come off by spreading them over their carrier
# Family words, matched against the last words of a body's name (the head noun): `Socket head screw` is a screw,
# `Screw cover` is not. Longer phrases are tried first.
PHRASES = (("lead", "screw"), ("power", "screw"), ("ball", "screw"), ("lead", "spindle"), ("gear", "wheel"),
           ("retaining", "ring"), ("snap", "ring"), ("o", "ring"), ("dowel", "pin"), ("circlip",), ("seal",),
           ("adjusting", "ring"), ("bearing",), ("screw",), ("bolt",), ("nut",), ("washer",), ("dowel",), ("key",), ("gear",),
           ("pinion",), ("shim",), ("spacer",))
PHRASE_FAMILY = {("lead", "screw"): "power_screw", ("power", "screw"): "power_screw", ("ball", "screw"): "power_screw",
                 ("lead", "spindle"): "power_screw", ("gear", "wheel"): "gear", ("retaining", "ring"): "retaining_ring",
                 ("snap", "ring"): "retaining_ring", ("o", "ring"): "o_ring", ("dowel", "pin"): "dowel",
                 ("circlip",): "retaining_ring", ("seal",): "seal", ("bearing",): "bearing", ("screw",): "screw",
                 ("bolt",): "screw", ("nut",): "nut", ("washer",): "washer", ("dowel",): "dowel", ("key",): "key",
                 ("gear",): "gear", ("pinion",): "gear", ("adjusting", "ring"): "adjusting_ring", ("shim",): "shim",
                 ("spacer",): "spacer"}
NOT_CATALOGUE = ("gear", "power_screw")          # families whose designation is data, not a catalogue row
SQUEEZE_FRACTION = 0.35      # overlap an O-ring may share with its groove and bore: its compression
THREAD_DEPTH = 0.6           # radial depth of a thread, in pitches: the overlap a fastener may have with its tapped hole
PRESS_FIT = 0.05             # mm radial interference a dowel may have with its hole
COAXIAL = 0.1                # mm; a fastener and the hole it is threaded or pressed into share their axis this closely
GEAR_DEPTH = 2.25            # whole tooth depth in normal modules (addendum 1.0 + dedendum 1.25): the most two tip cylinders may overlap
THREAD_SLACK = 1.05          # share of the annulus volume a thread or press fit may exceed, for modelling noise
AXIAL_TOL = 0.05             # mm; how far an engaged length may stick out of its hole
ANGLE_TOL = 0.25             # degrees; gear axes
FACE_OVERLAP = 0.5           # share of the narrower face width two meshing gears must overlap axially
COARSE_PITCH = {1: .25, 1.2: .25, 1.6: .35, 2: .4, 2.5: .45, 3: .5, 4: .7, 5: .8, 6: 1, 8: 1.25, 10: 1.5, 12: 1.75,
                14: 2, 16: 2, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3, 27: 3, 30: 3.5, 36: 4, 42: 4.5, 48: 5}   # ISO 261 coarse series


def family_from_name(name: str) -> str:
    """The family a body's name gives: its last one or two words as a known phrase, else ''."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    for ph in PHRASES:
        if len(words) >= len(ph) and tuple(words[-len(ph):]) == ph:
            return PHRASE_FAMILY[ph]
    return ""


def coarse_pitch(d: float) -> float:
    near = min(COARSE_PITCH, key=lambda k: abs(k - d))
    return COARSE_PITCH[near] if abs(near - d) < 0.3 else 0.15 * d


def result(id: str, status: str, message: str, bodies=(), hint: str = "", **extra) -> dict:
    return {"id": id, "status": status, "bodies": list(bodies), "message": message, **({"hint": hint} if hint else {}), **extra}


@dataclass
class Context:
    bodies: dict[str, Shape]
    brief: dict
    catalogue: Catalogue | None = None
    parsed: dict[str, BodyName] = field(default_factory=dict)
    family: dict[str, str] = field(default_factory=dict)
    opts: dict = field(default_factory=dict)

    def __post_init__(self):
        defaults = {"contact_tolerance": 0.01, "dimension_tolerance": 0.1, "rotation_steps": 36, "step": 1.0,
                    "tool_length": 40.0}
        self.opts = {**defaults, **self.brief.get("options", {})}
        self._listed = {normalise_designation(p["designation"]) for p in self.brief.get("parts", []) if p.get("designation")}
        for n in self.bodies:
            try:
                self.parsed[n] = self.parse(n)
            except ValueError:
                pass
        by_pos = {p["pos"]: p for p in self.brief.get("parts", [])}
        for n, p in self.parsed.items():
            entry = by_pos.get(p.pos, {})
            des = entry.get("designation") or p.designation
            cat = self.catalogue.lookup(des) if (self.catalogue and des) else None
            fam = entry.get("family") or (cat.family if cat else None)
            if not fam:
                fam = "gear" if p.gear else family_from_name(p.name)
                if not fam and p.thread and p.thread.kind in ("Tr", "S", "Rd"):
                    fam = "power_screw"
            self.family[n] = fam

    def known_designation(self, text: str) -> bool:
        """Is the text a designation the brief lists or the catalogue knows?"""
        return normalise_designation(text) in self._listed or bool(self.catalogue and self.catalogue.lookup(text))

    def parse(self, raw: str) -> BodyName:
        return parse_name(raw, self.known_designation)

    def is_standard(self, name: str) -> bool:
        """A body the brief lists with a designation, or whose family is a catalogue family."""
        p = self.parsed.get(name)
        if not p or self.family.get(name) in NOT_CATALOGUE:
            return False
        entry = next((e for e in self.brief.get("parts", []) if e["pos"] == p.pos), {})
        return bool(entry.get("designation")) or self.family.get(name) in FAMILIES

    def designation(self, name: str) -> str | None:
        p = self.parsed.get(name)
        if not p:
            return None
        entry = next((e for e in self.brief.get("parts", []) if e["pos"] == p.pos), {})
        return entry.get("designation") or p.designation

    def _listed_standard(self, name: str) -> bool:
        p = self.parsed[name]
        entry = next((e for e in self.brief.get("parts", []) if e["pos"] == p.pos), {})
        return bool(entry.get("designation"))

    def select(self, selectors) -> list[str]:
        return [n for n, p in self.parsed.items() if any(pos_matches(s, p) for s in selectors)]

    def gear_data(self, name: str) -> dict:
        p = self.parsed.get(name)
        return dict(p.gear or {}) if p else {}


def check_solids(ctx: Context) -> list[dict]:
    bad, why = [], []
    for n, s in ctx.bodies.items():
        if len(s.solids()) > 1:
            bad.append(n)
            why.append(f"{n!r} is {len(s.solids())} solids")
        elif not s.solids() or not s.is_valid or s.volume <= 0:
            bad.append(n)
            why.append(f"{n!r} is not a valid closed solid with positive volume")
    if bad:
        return [result("solids_valid", "fail", "; ".join(why), bad,
                       "rebuild them: no open shells, no self-intersections, exactly one solid per body (fuse pieces or "
                       "make each piece its own body)")]
    return [result("solids_valid", "pass", f"{len(ctx.bodies)} bodies are valid closed solids, one solid each")]


def check_names(ctx: Context) -> list[dict]:
    bad, why = [], []
    for n in ctx.bodies:
        try:
            warnings = ctx.parse(n).warnings
            why += warnings
            if warnings:
                bad.append(n)
        except ValueError as err:
            bad.append(n)
            why.append(str(err))
    if bad:
        return [result("names_format", "fail", "; ".join(why), bad,
                       "name bodies `<pos> <Name> [<designation>]`, e.g. `2 Housing` or `7.1 Bearing [6204]`")]
    return [result("names_format", "pass", "all names follow `<pos> <Name> [<designation>]`")]


def check_parts_list(ctx: Context) -> list[dict]:
    problems, bodies = [], []
    listed = {p["pos"] for p in ctx.brief["parts"]}
    for entry in ctx.brief["parts"]:
        qty = entry.get("quantity", 1)
        found = [p for p in ctx.parsed.values() if p.pos == entry["pos"]]
        bodies += [p.raw for p in found]
        if len(found) != qty:
            problems.append(f"position {entry['pos']} {entry['name']}: {len(found)} bodies, the brief lists {qty}")
            continue
        if qty > 1 and sorted(p.instance or 0 for p in found) != list(range(1, qty + 1)):
            problems.append(f"position {entry['pos']}: with quantity {qty} the bodies are {entry['pos']}.1 ... {entry['pos']}.{qty}")
        for p in found:
            if p.name.lower() != entry["name"].lower():
                problems.append(f"{p.raw!r}: the brief calls position {entry['pos']} {entry['name']!r}")
            want = entry.get("designation")
            if want and (not p.designation or normalise_designation(p.designation) != normalise_designation(want)):
                problems.append(f"{p.raw!r}: the designation should be {want!r}")
    extra = [p.raw for p in ctx.parsed.values() if p.pos not in listed]
    if extra:
        problems.append("bodies at positions the brief does not list: " + ", ".join(extra))
    if problems:
        return [result("parts_complete", "fail", "; ".join(problems), bodies + extra,
                       "make the bodies and the brief's parts list agree: positions, names, quantities, designations")]
    return [result("parts_complete", "pass", f"all {len(listed)} listed positions are present")]


def _angle(d1: g.Vec, d2: g.Vec) -> float:
    """Angle in degrees between two lines (0 to 90)."""
    return math.degrees(math.asin(min(1.0, math.sqrt(max(0.0, 1 - g._dot(d1, d2) ** 2)))))


def _bevel_apex(shape: Shape, z: float, mn: float, delta: float) -> tuple[g.Vec, g.Vec]:
    """(apex of the pitch cone, unit vector from the apex to the large end) of a bevel gear body. The apex is on the axis,
    (z m / 2) / tan(delta) beyond the large end face."""
    m = g.measure(shape)
    point, direction = m["axis_point"], m["axis_direction"]
    sign, _ = g.head_end(shape, point, direction)
    _, ts = g._radial_axial(shape, point, direction)
    t_big = max(ts) if sign > 0 else min(ts)
    toward_big = tuple(sign * c for c in direction)
    dist = z * mn / 2 / math.tan(math.radians(delta))
    apex = tuple(point[i] + direction[i] * t_big - toward_big[i] * dist for i in range(3))
    return apex, toward_big


def gear_pair_status(ctx: Context, gr: dict) -> dict:
    """Measure one declared gear pair against its data. Returns {"a", "b", "problems", "meshes"}: `meshes` is True when
    the geometry is that of a meshing pair, so that the overlap of the two tip bodies is the tooth engagement."""
    a, b = ctx.select([gr["pinion"]]), ctx.select([gr["wheel"]])
    out = {"a": a, "b": b, "problems": [], "warnings": [], "meshes": False}
    if len(a) != 1 or len(b) != 1:
        out["problems"].append("each side of a gear pair must be exactly one body")
        out["fatal"] = "check the positions"
        return out
    tol = ctx.opts["dimension_tolerance"]
    da, db = ctx.gear_data(a[0]), ctx.gear_data(b[0])
    z1, z2 = gr.get("z1", da.get("z")), gr.get("z2", db.get("z"))
    mn = gr.get("m_n", da.get("m_n", db.get("m_n")))
    beta = gr.get("beta", da.get("beta", db.get("beta", 0.0)))
    x1, x2 = gr.get("x1", da.get("x", 0.0)), gr.get("x2", db.get("x", 0.0))
    if None in (z1, z2, mn):
        out["problems"].append("gear data missing: z of both gears and m_n")
        out["fatal"] = "put `z = .., m_n = .., beta = ..` in the body names or the brief"
        return out
    problems = out["problems"]
    if "m_n" in da and "m_n" in db and abs(da["m_n"] - db["m_n"]) > 1e-9:
        problems.append("the two gears have different modules")
    if "beta" in da and "beta" in db and abs(abs(da["beta"]) - abs(db["beta"])) > 1e-9:
        problems.append("the two gears have different helix angles")
    if "beta" in da and "beta" in db and da["beta"] and db["beta"] and gr.get("kind", "cylindrical") == "cylindrical":
        if da["beta"] < 0 and db["beta"] < 0:
            problems.append("both gears are left-handed (beta < 0): an external helical pair needs opposite hands")
        elif da["beta"] * db["beta"] > 0:
            out["warnings"].append("both helix angles are positive: an external helical pair needs opposite hands; give "
                                   "the left-hand gear a negative beta (right-hand positive)")
    ma, mb = g.measure(ctx.bodies[a[0]]), g.measure(ctx.bodies[b[0]])
    if gr.get("kind", "cylindrical") == "cylindrical":
        for n, z, x, m in ((a[0], z1, x1, ma), (b[0], z2, x2, mb)):
            want = gear_diameters(z, mn, abs(beta), x)["da"]
            if abs(m["outer_diameter"] - want) > tol:
                problems.append(f"{n!r}: tip diameter is {m['outer_diameter']:.3f}, z = {z:g}, m_n = {mn:g}, beta = {beta:g}, "
                                f"x = {x:g} give {want:.3f}")
        want_a = gr.get("centre_distance") or working_centre_distance(z1, z2, mn, abs(beta), x1, x2)
        got_a = g.axis_distance(ma["axis_point"], ma["axis_direction"], mb["axis_point"], mb["axis_direction"])
        if abs(got_a - want_a) > tol:
            problems.append(f"centre distance is {got_a:.3f}, the gear data give {want_a:.3f}")
        angle = _angle(ma["axis_direction"], mb["axis_direction"])
        parallel = angle <= ANGLE_TOL
        if not parallel:
            problems.append(f"the axes of a cylindrical pair must be parallel; they differ by {angle:.2f} degrees")
        else:
            d = ma["axis_direction"]
            ts_a = g._radial_axial(ctx.bodies[a[0]], ma["axis_point"], d)[1]
            ts_b = g._radial_axial(ctx.bodies[b[0]], ma["axis_point"], d)[1]
            common = min(max(ts_a), max(ts_b)) - max(min(ts_a), min(ts_b))
            narrow = min(max(ts_a) - min(ts_a), max(ts_b) - min(ts_b))
            if common < FACE_OVERLAP * narrow:
                problems.append(f"the face widths overlap by {max(common, 0):.2f} mm along the axis, less than half "
                                f"of the narrower face ({narrow:.2f} mm): the teeth do not mesh")
        depth = (ma["outer_diameter"] + mb["outer_diameter"]) / 2 - got_a
        out["meshes"] = parallel and depth <= GEAR_DEPTH * mn + tol
        if parallel and not out["meshes"]:
            problems.append(f"the tip cylinders overlap radially by {depth:.2f} mm, more than the tooth depth of "
                            f"{GEAR_DEPTH * mn:.2f} mm ({GEAR_DEPTH:g} m_n)")
    else:
        if "delta1" not in gr or "delta2" not in gr:
            problems.append("a bevel pair needs delta1 and delta2 (pitch-cone half angles) in the brief")
            return out
        for n, z, m, dk in ((a[0], z1, ma, "delta1"), (b[0], z2, mb, "delta2")):
            want = z * mn + 2 * mn * math.cos(math.radians(gr[dk]))
            if abs(m["outer_diameter"] - want) > tol:
                problems.append(f"{n!r}: tip diameter is {m['outer_diameter']:.3f}, the gear data give {want:.3f}")
        apex1, u1 = _bevel_apex(ctx.bodies[a[0]], z1, mn, gr["delta1"])
        apex2, u2 = _bevel_apex(ctx.bodies[b[0]], z2, mn, gr["delta2"])
        gap = math.dist(apex1, apex2)
        shaft = math.degrees(math.acos(max(-1.0, min(1.0, g._dot(u1, u2)))))
        ok_apex = gap <= max(tol, 0.1)
        ok_angle = abs(shaft - (gr["delta1"] + gr["delta2"])) <= ANGLE_TOL
        if not ok_apex:
            problems.append(f"the axes meet no closer than {gap:.2f} mm between the pitch-cone apexes: the axes must "
                            "intersect at the common apex")
        if not ok_angle:
            problems.append(f"the shaft angle is {shaft:.2f} degrees, delta1 + delta2 give "
                            f"{gr['delta1'] + gr['delta2']:.2f}: the pitch cones do not touch along a line")
        out["meshes"] = ok_apex and ok_angle
    return out


def overlap_allowed(ctx: Context):
    """The `ignore` callback: overlaps that are part of the design.

    - Gear mesh: the tip bodies of a declared pair with parallel axes (or bevel cones with a common apex) overlap by at
      most the whole tooth depth, 2.25 normal modules radially (addendum 1.0 plus dedendum 1.25).
    - Thread engagement: a screw or nut overlaps only a part with a coaxial hole (within 0.1 mm), only in the annulus
      between the hole's radius and the nominal radius (at most 0.6 pitch deep, plus 0.05 mm), over a length inside the
      hole's axial extent, and by no more volume than that annulus holds.
    - Press fit: a dowel overlaps its coaxial hole by at most 0.05 mm radially, under the same length and volume limits.
    - O-ring squeeze: at most 35 % of the ring's volume per pair."""
    meshing = set()
    for gr in ctx.brief.get("gears", []):
        st = gear_pair_status(ctx, gr)
        if st["meshes"]:
            meshing.add(frozenset((st["a"][0], st["b"][0])))
    squeeze: dict[str, float] = {}
    fasteners: dict[str, g.Cyl] = {}
    for n, fam in ctx.family.items():
        s = ctx.bodies[n]
        if fam in ("screw", "dowel", "nut"):
            cyls = [c for c in g.cylinders(s) if c.internal == (fam == "nut")]
            if cyls:
                fasteners[n] = max(cyls, key=lambda c: c.length)
        elif fam == "o_ring":
            squeeze[n] = SQUEEZE_FRACTION * s.volume
    cache: dict[str, list[g.Cyl]] = {}

    def cyls_of(n: str) -> list[g.Cyl]:
        if n not in cache:
            cache[n] = g.cylinders(ctx.bodies[n])
        return cache[n]

    def accepts(c: g.Cyl, fam: str, o: g.Cyl, piece) -> bool:
        """Is this piece of overlap the engagement of fastener cylinder `c` with cylinder `o` of the other body?"""
        if o.internal == c.internal or abs(g._dot(o.direction, c.direction)) < 0.999 \
                or g._off_axis(o.point, c.point, c.direction) > COAXIAL:
            return False
        ext, hole = (o, c) if c.internal else (c, o)
        reach = PRESS_FIT if fam == "dowel" else THREAD_DEPTH * coarse_pitch(2 * ext.radius) + PRESS_FIT
        if not ext.radius - reach <= hole.radius <= ext.radius + PRESS_FIT:
            return False
        radii = g._radial_axial(piece, ext.point, ext.direction)[0]
        if not radii or min(radii) < hole.radius - PRESS_FIT or max(radii) > ext.radius + PRESS_FIT:
            return False
        ts = g._radial_axial(piece, hole.point, hole.direction)[1]
        if min(ts) < hole.t0 - AXIAL_TOL or max(ts) > hole.t1 + AXIAL_TOL:
            return False
        annulus = math.pi * (ext.radius ** 2 - hole.radius ** 2) * (max(ts) - min(ts))
        return piece.volume <= THREAD_SLACK * annulus + g.MIN_VOLUME

    def engaged(fastener: str, other: str, pieces) -> bool:
        c = fasteners[fastener]
        fam = ctx.family[fastener]
        solids = [p for p in pieces if p.volume > g.MIN_VOLUME]
        return bool(solids) and all(any(accepts(c, fam, o, p) for o in cyls_of(other)) for p in solids)

    def ignore(a: str, b: str, volume: float, pieces=()) -> bool:
        if frozenset((a, b)) in meshing:
            return True
        for n, other in ((a, b), (b, a)):
            if n in squeeze and volume <= squeeze[n]:
                return True
            if n in fasteners and pieces and engaged(n, other, pieces):
                return True
        return False
    return ignore


def check_interference(ctx: Context) -> list[dict]:
    ignore = overlap_allowed(ctx)
    hits = [(a, b, v) for a, b, v in g.interference(ctx.bodies)
            if not ignore(a, b, v, g.overlap(ctx.bodies[a], ctx.bodies[b])[1])]
    if hits:
        return [result("interference", "fail", f"{len(hits)} pairs of bodies share volume", sorted({n for h in hits for n in h[:2]}),
                       "separate them, or give the hole its clearance or thread diameter",
                       pairs=[{"a": a, "b": b, "volume": round(v, 2)} for a, b, v in hits])]
    return [result("interference", "pass", "no body shares volume with another, apart from gear meshes, thread engagement, "
                   "press fits and O-ring squeeze within their geometric limits")]


def _expected_vs_measured(part: CatalogPart, shape: Shape) -> dict[str, tuple[float, float]]:
    d, m = part.dims, g.measure(shape)
    out: dict[str, tuple[float, float]] = {}

    def add(key: str, got: float) -> None:
        if key in d:
            out[key] = (d[key], got)
    f = part.family
    if f in ("bearing", "seal"):
        add("d", m["bore_diameter"]); add("outer", m["outer_diameter"]); add("width", m["length"])
    elif f == "washer":
        add("d1", m["bore_diameter"]); add("d2", m["outer_diameter"]); add("h", m["length"])
    elif f == "nut":
        add("d", m["bore_diameter"]); add("m", m["length"])
    elif f == "retaining_ring":
        if "inner" in d:
            add("d2", m["outer_diameter"]); add("inner", m["bore_diameter"])
        else:
            add("d2", m["bore_diameter"])
        add("s", m["length"])
    elif f == "dowel":
        add("d", m["outer_diameter"]); add("length", m["length"])
    elif f == "screw":
        ext = [c for c in m["cylinders"] if not c["internal"]]
        shank = max(ext, key=lambda c: c["length"]) if ext else {"diameter": 0.0, "length": 0.0}
        add("d", shank["diameter"]); add("length", shank["length"]); add("dk", m["outer_diameter"])
        add("k", m["length"] - shank["length"])
    elif f == "key":
        pairs = sorted((d[k], k) for k in ("b", "h", "length") if k in d)
        if len(pairs) == 3:
            for (want, k), got in zip(pairs, g.obb_sizes(shape)):
                out[k] = (want, got)
    elif f == "o_ring":
        sizes = g.obb_sizes(shape)
        add("cs", sizes[0])
        add("d1", sizes[2] - 2 * sizes[0])
    return out


def check_designations(ctx: Context) -> list[dict]:
    """A body of a catalogue family needs a designation, in its name or in the brief, unless the brief marks its
    position `custom`."""
    custom = {e["pos"] for e in ctx.brief["parts"] if e.get("custom")}
    bare = [n for n, p in ctx.parsed.items()
            if ctx.family.get(n) in FAMILIES and not ctx.designation(n) and p.pos not in custom]
    if bare:
        return [result("designations", "fail", "no designation for a standard part: " + ", ".join(bare), bare,
                       "give the part its catalogue designation in the name or in the brief's parts list, or set "
                       "`custom: true` on its entry in the brief if it is made to order")]
    return [result("designations", "pass", "every body of a standard-part family has a designation or is marked custom")]


def check_catalogue(ctx: Context) -> list[dict]:
    designated = {n: ctx.designation(n) for n in ctx.bodies if ctx.designation(n) and ctx.is_standard(n)}
    if ctx.catalogue is not None:
        # a free-text designation (`[rev A]`) on a part the brief does not call standard is not a catalogue lookup
        designated = {n: d for n, d in designated.items() if ctx.catalogue.lookup(d) or ctx._listed_standard(n)}
    if not designated:
        return [result("catalogue_dims", "pass", "no standard parts are designated")]
    if ctx.catalogue is None:
        return [result("catalogue_dims", "skip", "no catalogue given (--catalog FILE or FAB_CATALOG): designated parts "
                       "were not checked", list(designated), "give the catalogue file to check their dimensions")]
    problems, missing, unchecked, tol = [], [], [], ctx.opts["dimension_tolerance"]
    for n, des in designated.items():
        part = ctx.catalogue.lookup(des)
        if part is None:
            missing.append(n)
            continue
        compared = _expected_vs_measured(part, ctx.bodies[n])
        if not compared:
            unchecked.append(n)
        for key, (want, got) in compared.items():
            if abs(want - got) > tol:
                problems.append((n, f"{n!r}: {part.designation} {key} is {want:g}, the body measures {got:.3f}"))
    if missing or problems or unchecked:
        msg = "; ".join(([f"not a catalogue part (no row for the designation): {', '.join(missing)}"] if missing else [])
                        + ([f"could not compare {', '.join(unchecked)}: the catalogue row gives no dimension that "
                            "can be measured on the body"] if unchecked else [])
                        + [p[1] for p in problems])
        return [result("catalogue_dims", "fail", msg, missing + unchecked + sorted({p[0] for p in problems}),
                       "build the part from the catalogue row (fab_agent.assembly.parts.from_catalogue), fix the "
                       "designation, or complete the catalogue row")]
    return [result("catalogue_dims", "pass", f"{len(designated)} designated parts match the catalogue")]


def check_connected(ctx: Context) -> list[dict]:
    """Every solid piece of every body must touch the rest through a face contact within the contact tolerance."""
    pieces: dict[str, Shape] = {}
    owner: dict[str, str] = {}
    for n, sh in ctx.bodies.items():
        solids = sh.solids()
        if len(solids) > 1:
            for i, so in enumerate(solids, 1):
                pieces[f"{n}#{i}"], owner[f"{n}#{i}"] = so, n
        else:
            pieces[n], owner[n] = sh, n
    edges = g.contacts(pieces, ctx.opts["contact_tolerance"])
    groups = g.components(list(pieces), edges)
    if len(groups) > 1:
        loose = list(dict.fromkeys(owner[p] for grp in groups[1:] for p in grp))
        return [result("connected", "fail", f"{len(groups)} separate groups of bodies; {len(loose)} bodies float free of the main group",
                       loose, "give each body a face that touches its neighbour (shoulder, bore, cover or screw); "
                       "a contact needs a face area, not just an edge, and a gap of at most "
                       f"{ctx.opts['contact_tolerance']:g} mm",
                       groups=groups)]
    return [result("connected", "pass", "every body touches the rest through contacts")]


def check_motions(ctx: Context) -> list[dict]:
    out = []
    ignore = overlap_allowed(ctx)
    axes = {a["name"]: a for a in ctx.brief.get("axes", [])}
    for i, mo in enumerate(ctx.brief.get("motions", [])):
        name = mo.get("name") or f"{mo['type']} {i + 1}"
        if mo["type"] == "rotate":
            ax = axes[mo["axis"]]
            members = ctx.select(mo.get("members") or ax["members"])
            cid = f"rotation:{name}"
            if not members:
                out.append(result(cid, "fail", f"no body matches the members of axis {mo['axis']!r}", [], "check the positions"))
                continue
            hit = g.sweep_rotate(ctx.bodies, members, tuple(ax["point"]), tuple(ax["direction"]),
                                 ctx.opts["rotation_steps"], ignore, ctx.opts["step"])
            n_steps, arc, radius = g.rotation_plan(ctx.bodies, members, tuple(ax["point"]), tuple(ax["direction"]),
                                                   ctx.opts["rotation_steps"], ctx.opts["step"])
            sampling = {"steps": n_steps, "arc_step": round(arc, 3), "radius": round(radius, 2)}
            capped = arc > ctx.opts["step"] * 1.001
        else:
            members = ctx.select(mo["members"])
            sampling, capped = {}, False
            cid = f"translation:{name}"
            if not members:
                out.append(result(cid, "fail", "no body matches the members", [], "check the positions"))
                continue
            hit = g.sweep_translate(ctx.bodies, members, tuple(mo["direction"]), mo["stroke"], ctx.opts["step"], ignore)
        what = "a full turn" if mo["type"] == "rotate" else f"a stroke of {mo.get('stroke')} mm"
        if hit:
            unit_ = "deg" if mo["type"] == "rotate" else "mm"
            out.append(result(cid, "fail", f"{hit.moving!r} hits {hit.other!r} after {hit.at:.1f} {unit_}", [hit.moving, hit.other],
                              "open a clearance between them, or move the stop",
                              hit=hit.to_dict(), **({"sampling": sampling} if sampling else {})))
        else:
            note = (f"; sampled every {arc:.2f} mm of arc at r = {radius:.0f} mm ({n_steps} steps, the most allowed "
                    f"without raising rotation_steps), coarser than the {ctx.opts['step']:g} mm step: a feature "
                    "thinner than that arc can be missed") if capped else ""
            out.append(result(cid, "pass", f"{', '.join(members)} complete {what} without collision{note}", members,
                              **({"sampling": sampling} if sampling else {})))
    return out


def check_gears(ctx: Context) -> list[dict]:
    out = []
    for gr in ctx.brief.get("gears", []):
        cid = f"gears:{gr['pinion']}-{gr['wheel']}"
        st = gear_pair_status(ctx, gr)
        bodies = st["a"] + st["b"]
        if st.get("fatal"):
            out.append(result(cid, "fail", "; ".join(st["problems"]), bodies, st["fatal"]))
        elif st["problems"]:
            out.append(result(cid, "fail", "; ".join(st["problems"]), bodies, "rebuild the gears from z, m_n and beta with "
                              "fab_agent.assembly.parts.gear (bevel_gear) and set the shafts to the centre distance, "
                              "parallel (cylindrical) or meeting at the apex (bevel)"))
        else:
            msg = "tip diameters, axes, face overlap and centre distance match the gear data"
            if st["warnings"]:
                msg += "; warning: " + "; ".join(st["warnings"])
            out.append(result(cid, "pass", msg, bodies, warnings=st["warnings"]))
    return out


def _priority(ctx: Context, n: str) -> int:
    fam = ctx.family.get(n, "")
    if p := ctx.parsed.get(n):
        if p.pos in ctx.brief.get("housings", []):
            return 3
    return 0 if fam in ELASTIC + FASTENERS else 1 if fam != "key" else 2


def find_path(shape: Shape, others: dict[str, Shape], axis_dirs: list[g.Vec], limit: float, step: float,
              ignore, label: str = "_") -> list[tuple[g.Vec, float]] | None:
    """A way to take the body (named `label` in the assembly) out of `others` in at most two straight segments:
    [(direction, distance)]."""
    cands = list(g.AXES) + [d for d in axis_dirs if all(g._dot(d, a) < 0.999 for a in g.AXES)]
    free = {d: g.free_distance(shape, others, d, limit, step, ignore=ignore, label=label) for d in cands}
    for d, dist in free.items():
        if dist >= limit:
            return [(d, limit)]
    for d1, f1 in free.items():
        if f1 < step:
            continue
        for frac in (1.0, 0.5):
            t = f1 * frac
            moved = shape.moved(Location(Vector(d1[0] * t, d1[1] * t, d1[2] * t)))
            for d2 in cands:
                if abs(g._dot(d1, d2)) > 0.999:
                    continue
                if g.free_distance(moved, others, d2, limit, step, ignore=ignore, label=label) >= limit:
                    return [(d1, t), (d2, limit)]
    return None


def disassembly_order(ctx: Context) -> tuple[list[dict], list[str]]:
    """Greedy removal: repeatedly take out a body that slides free; elastic parts and fasteners first, housings last.
    A retaining ring or O-ring also leaves by spreading when `tool_length` mm of room is free on one side of it along
    its axis, without a straight-path test against the part that carries its groove. Returns (steps, stuck bodies)."""
    remaining = dict(ctx.bodies)
    ignore = overlap_allowed(ctx)
    limit, step = g.span(ctx.bodies), ctx.opts["step"]
    steps: list[dict] = []
    while remaining:
        for n in sorted(remaining, key=lambda n: (_priority(ctx, n), n)):
            others = {k: v for k, v in remaining.items() if k != n}
            if ctx.family.get(n) in SPREAD:
                free, _ = g.spread_access(remaining[n], others, ctx.opts["tool_length"])
                if free:
                    steps.append({"body": n, "spread": True,
                                  "moves": [{"direction": [round(c, 4) for c in free[0]], "distance": round(limit, 2)}]})
                    del remaining[n]
                    break
            _, own = g.main_axis(remaining[n])
            path = find_path(remaining[n], others, [own, tuple(-c for c in own)], limit, step, ignore, n)
            if path is not None:
                steps.append({"body": n, "moves": [{"direction": [round(c, 4) for c in d], "distance": round(t, 2)}
                                                   for d, t in path]})
                del remaining[n]
                break
        else:
            return steps, sorted(remaining)
    return steps, []


def check_disassembly(ctx: Context) -> list[dict]:
    if len(ctx.bodies) < 2:
        return [result("disassembly", "pass", "a single body")]
    steps, stuck = disassembly_order(ctx)
    if stuck:
        return [result("disassembly", "fail", f"no body of {', '.join(stuck)} can leave by straight moves "
                       "(at most two segments) once the earlier ones are out", stuck,
                       "add a path: a split housing, a removable cover or ring, or a larger bore; check the order of assembly",
                       removed=[s["body"] for s in steps])]
    return [result("disassembly", "pass", "every body can be taken out by straight moves; the assembly order is the reverse",
                   order=steps)]


def check_tool_access(ctx: Context) -> list[dict]:
    screws = [n for n, f in ctx.family.items() if f == "screw"]
    if not screws:
        return [result("tool_access", "pass", "no screws")]
    out = []
    for n in screws:
        others = {k: v for k, v in ctx.bodies.items() if k != n}
        r = g.tool_access(ctx.bodies[n], others, ctx.opts["tool_length"])
        if r["free"]:
            out.append(result(f"tool_access:{n}", "pass", f"room for a {r['tool_diameter']:.0f} mm tool "
                              f"{r['tool_length']:.0f} mm above the head", [n]))
        else:
            out.append(result(f"tool_access:{n}", "fail", f"{r['tool_length']:.0f} mm of room above the head is blocked by "
                              + ", ".join(b["body"] for b in r["blockers"]), [n] + [b["body"] for b in r["blockers"]],
                              "move the screw, open the wall, or use a counterbore or a lower head"))
    return out


def check(bodies: dict[str, Shape], brief: dict, catalogue: Catalogue | None = None) -> dict:
    """Run every check. Returns {"clean": bool, "counts": {...}, "results": [...]}."""
    from fab_agent.assembly import rules
    ctx = Context(bodies, brief, catalogue)
    results: list[dict] = []
    for fn in (check_solids, check_names, check_parts_list, check_interference, check_designations, check_catalogue, check_connected,
               check_motions, check_gears, check_tool_access, check_disassembly, *rules.CHECKS):
        results += fn(ctx)
    counts = {s: sum(r["status"] == s for r in results) for s in ("pass", "fail", "skip")}
    return {"clean": counts["fail"] == 0, "counts": counts, "results": results}
