"""Machine-design rule checks: double fits, unintended motion, bearing support, seats, abutments, screw joints.

They read the contacts and joints of `mechanics`, the motions of `motion`, the brief (`arrangements`, `housings`, `axes`,
`motions`, material per part) and the catalogue. Every result has a status (pass, fail, skip), the bodies involved and,
on failure, a fix hint."""

from __future__ import annotations

import re

from build123d import Edge, Plane, Vector

from fab_agent.assembly import checks as c
from fab_agent.assembly import geometry as g
from fab_agent.assembly import mechanics as mech
from fab_agent.assembly import motion as mot
from fab_agent.assembly.checks import Context, result
from fab_agent.assembly.mechanics import NEVER_LOCATE, mechanics

# Thread engagement of a screw in a tapped hole, in screw diameters, by the material of the receiving part: steel 1.0 d, cast
# iron 1.3 d, aluminium 2.0 d. Bossard, "The Manual of Fastening Technology" (8th ed.), Table 2.3 "Minimum screw-in depths in
# blind hole threads" (source: Roloff/Matek), gives le by screw strength class: steel 0.8 to 1.2 d, cast iron 1.3 to 1.5 d,
# aluminium cast alloys 1.6 to 2.2 d and wrought alloys 0.8 to 1.6 d. The same manual's worked example takes 2 x d for an
# M8 10.9 screw in aluminium "according to VDI 2230". Fine-pitch threads need about 25 % more.
THREAD_ENGAGEMENT = {"steel": 1.0, "cast_iron": 1.3, "aluminium": 2.0}
MATERIAL_WORDS = {
    "steel": "steel", "stainless": "steel", "stainless steel": "steel", "carbon steel": "steel", "alloy steel": "steel",
    "cast iron": "cast_iron", "grey iron": "cast_iron", "gray iron": "cast_iron", "ductile iron": "cast_iron",
    "aluminium": "aluminium", "aluminum": "aluminium", "aluminium alloy": "aluminium", "aluminum alloy": "aluminium",
    "alu": "aluminium", "al": "aluminium",
}
NUT_MIN_HEIGHT = 0.8         # x d: ISO 4032 style 1 nuts, m max / d from 0.93 (M16, 14.8) to 0.80 (M64, 51.0); M30 is 25.6 max,
                             # 24.3 min (wermac.org and torqbolt.com tables of ISO 4032). A nut that carries the load needs it.
THIN_NUT_WORDS = ("jam", "thin", "lock nut", "locknut", "counter nut")      # nuts that only lock, in a name or a brief `role`
THIN_NUT_DESIGNATION = re.compile(r"\b(ISO 4035|DIN 439|DIN 936)\b")           # thin nuts, 0.5 d high
LOCK_WASHER_WORDS = ("lock washer", "tab washer", "locking washer", "lock plate")
LOCK_WASHER_DESIGNATIONS = ("MB", "MBL", "DIN 5406", "DIN 462", "DIN 463")  # bearing lock washers (tab washers)
# Clearance hole diameters of ISO 273 by thread diameter: (fine H12, medium H13, coarse H14). The values are those of the ISO
# 273 chart of Albany County Fasteners (clearance-hole-chart.pdf, "Metric Series Clearance Holes (ISO 273)"); Machinery's
# Handbook, "Metric clearance holes", agrees with the medium series.
ISO273 = {1.6: (1.7, 1.8, 2.0), 2: (2.2, 2.4, 2.6), 2.5: (2.7, 2.9, 3.1), 3: (3.2, 3.4, 3.6), 4: (4.3, 4.5, 4.8),
          5: (5.3, 5.5, 5.8), 6: (6.4, 6.6, 7.0), 8: (8.4, 9.0, 10.0), 10: (10.5, 11.0, 12.0), 12: (13.0, 13.5, 14.5),
          14: (15.0, 15.5, 16.5), 16: (17.0, 17.5, 18.5), 20: (21.0, 22.0, 24.0), 24: (25.0, 26.0, 28.0),
          30: (31.0, 33.0, 35.0)}
HOLE_TOL = 0.05              # mm on the diameter of a clearance hole
# Parallel keys and keyways, DIN 6885-1 (table of https://fasten.it/en/norms/norm/din_6885-1; the page lists t1 and t2 as the
# groove depths of shaft and hub): (shaft diameter over, up to and including, b, h, t1 shaft, t2 hub).
KEY_TABLE = ((6, 8, 2, 2, 1.2, 1.0), (8, 10, 3, 3, 1.8, 1.4), (10, 12, 4, 4, 2.5, 1.8), (12, 17, 5, 5, 3.0, 2.3),
             (17, 22, 6, 6, 3.5, 2.8), (22, 30, 8, 7, 4.0, 3.3), (30, 38, 10, 8, 5.0, 3.3), (38, 44, 12, 8, 5.0, 3.3),
             (44, 50, 14, 9, 5.5, 3.8), (50, 58, 16, 10, 6.0, 4.3), (58, 65, 18, 11, 7.0, 4.4), (65, 75, 20, 12, 7.5, 4.9),
             (75, 85, 22, 14, 9.0, 5.4), (85, 95, 25, 14, 9.0, 5.4), (95, 110, 28, 16, 10.0, 6.4))
ADJUSTERS = ("shim", "spacer", "nut", "adjusting_ring")
MAX_PROBES = 12


def _material(ctx: Context, body: str) -> str | None:
    p = ctx.parsed.get(body)
    entry = next((e for e in ctx.brief.get("parts", []) if p and e["pos"] == p.pos), {})
    word = entry.get("material")
    return MATERIAL_WORDS.get(word.lower().strip()) if word else None


def _material_word(ctx: Context, body: str) -> str | None:
    p = ctx.parsed.get(body)
    return next((e.get("material") for e in ctx.brief.get("parts", []) if p and e["pos"] == p.pos), None)


def _axis_of(ctx: Context, name: str):
    """The brief's axis whose members include the body."""
    p = ctx.parsed.get(name)
    for a in ctx.brief.get("axes", []):
        if p and any(mech_sel == p.pos or mech_sel == p.pos_instance for mech_sel in a["members"]):
            return a
    return None


def _centre(ctx: Context, n: str) -> g.Vec:
    c0 = ctx.bodies[n].center()
    return (c0.X, c0.Y, c0.Z)


def _dir_name(d) -> str:
    return "+" if d > 0 else "-"


# 1. double fits ------------------------------------------------------------------------------------------------------

def check_double_fits(ctx: Context) -> list[dict]:
    m = mechanics(ctx)
    found: list[tuple[str, str, list[str]]] = []
    skip_p = NEVER_LOCATE + ("retaining_ring",)
    units = [(b, {u}) for b in m.names for u in m.nodes_of(b)
             if not m.is_ground(b) and ctx.family.get(b) not in skip_p]
    for body, own in units:
        for d in m.directions():
            stops: set[tuple[str, float]] = set()
            for s, t, n, off in m.edges_with_plane():
                if s in own and g._dot(n, d) > 0.999 and m.body_of(t) != body:
                    q = m.body_of(t)
                    fam = ctx.family.get(q)
                    if fam in NEVER_LOCATE:
                        continue
                    if fam == "retaining_ring":      # the ring passes the stop to the part it pushes
                        for s2, t2, n2, off2 in m.edges_with_plane():
                            if s2 == t and g._dot(n2, d) > 0.999 and m.body_of(t2) != body \
                                    and ctx.family.get(m.body_of(t2)) not in NEVER_LOCATE:
                                stops.add((t2, round(off2, 1)))
                        continue
                    stops.add((t, round(off, 1)))
            stops_l = sorted(stops)
            closures = {q: m.reach([q[0]], d, exclude=frozenset(own)) for q in stops_l}
            for i, q1 in enumerate(stops_l):
                for q2 in stops_l[i + 1:]:
                    b1, b2 = m.body_of(q1[0]), m.body_of(q2[0])
                    if b1 == b2:
                        if abs(q1[1] - q2[1]) > 0.05:      # two different planes of one counterpart
                            found.append((body, f"{_axis_text(d)}", sorted({b1, b2}), [b1]))
                        continue
                    common = closures[q1] & closures[q2]
                    g1 = {x for x in closures[q1] if m.is_ground(x)}
                    g2 = {x for x in closures[q2] if m.is_ground(x)}
                    if g1 and g2:           # two pushes that end on the ground meet there, however the ground is divided
                        common = common | g1 | g2
                    if common:
                        found.append((body, f"{_axis_text(d)}", sorted({b1, b2}), sorted({m.body_of(x) for x in common})))
    radial = _radial_double_fits(ctx, m)
    out = []
    seen = set()
    for body, dtext, stops, common in found:
        key = (body, dtext, tuple(stops))
        if key in seen:
            continue
        seen.add(key)
        both = (f"two planes of {stops[0]!r}" if len(stops) == 1 else f"both {stops[0]!r} and {stops[1]!r}, and the "
                f"pushes on them reach the same body ({common[0]!r})")
        out.append(result(f"double_fits:{body}", "fail",
                          f"{body!r} is stopped in the {dtext} direction by {both}", [body] + stops,
                          "leave one of the two stops clear by 0.5 mm or more, or make one of them an adjusting element "
                          "(shims) so that the part is located once in that direction"))
    out += radial
    if not out:
        return [result("double_fits", "pass", "no part is located twice in one direction, and no part is centred twice")]
    return out


def _axis_text(d) -> str:
    names = {(1, 0, 0): "+x", (-1, 0, 0): "-x", (0, 1, 0): "+y", (0, -1, 0): "-y", (0, 0, 1): "+z", (0, 0, -1): "-z"}
    return names.get(tuple(round(x) for x in d), str(tuple(round(x, 2) for x in d)))


def _radial_double_fits(ctx: Context, m) -> list[dict]:
    """Two coaxial centring fits of one part, of different radii, whose counterparts are joined without the part."""
    out = []
    skip = NEVER_LOCATE + ("retaining_ring", "bearing", "dowel", "gear", "power_screw")
    for body in m.names:
        if m.is_ground(body) or ctx.family.get(body) in skip:
            continue
        fits = []
        for f in m.fits:
            if body in (f.ext, f.int):
                other = f.int if f.ext == body else f.ext
                if ctx.family.get(other) in skip + ("seal",):
                    continue
                fits.append((f, other))
        for i, (f1, q1) in enumerate(fits):
            for f2, q2 in fits[i + 1:]:
                if abs(f1.radius - f2.radius) < 0.05 or abs(g._dot(f1.direction, f2.direction)) < 0.999:
                    continue
                joined = q1 == q2 or m.rigid_root[q1] == m.rigid_root[q2] or (m.is_ground(q1) and m.is_ground(q2))
                if joined:
                    out.append(result(f"double_fits:{body}", "fail",
                                      f"{body!r} is centred twice: on a diameter of {2 * f1.radius:.2f} mm against {q1!r} and "
                                      f"on {2 * f2.radius:.2f} mm against {q2!r}, and those two are joined", [body, q1, q2],
                                      "keep one centring fit and give the other diameter 0.5 mm or more of clearance"))
    return out


# 2. unintended motion --------------------------------------------------------------------------------------------------

def check_unintended_motion(ctx: Context) -> list[dict]:
    if not ctx.brief.get("housings"):
        return [result("unintended_motion", "skip", "the brief names no housing to hold fixed", [],
                       "list the housing positions in `housings`")]
    m = mechanics(ctx)
    system = mot.System(ctx, m)
    out = []
    ignore = c.overlap_allowed(ctx)
    for mo, ref, roots, tw in system.declared():
        name = mo.get("name") or mo["type"]
        senses = (1.0, -1.0) if mo["type"] == "rotate" else (1.0,)
        for sg in senses:
            ok, blockers = system.required(mo, ref, roots, tw, sg)
            sense = ("positive" if sg > 0 else "negative") + " sense" if mo["type"] == "rotate" else "declared direction"
            if not ok:
                bodies = sorted({b for pair in blockers for b in pair}) or system.members[ref]
                out.append(result(f"required_motion:{name}", "fail",
                                  f"the declared {mo['type']} {name!r} is blocked in the {sense}: "
                                  + (", ".join(f"{a!r} against {b!r}" for a, b in blockers[:4]) or "the contacts allow no such motion"),
                                  bodies, "open a clearance, or remove the stop that blocks the motion"))
                break
        else:
            out.append(result(f"required_motion:{name}", "pass",
                              f"the declared {mo['type']} {name!r} is feasible " + ("in both senses" if mo["type"] == "rotate"
                                                                                       else "in its direction")))
    free = system.free_motions()
    bad, play = [], []
    probed = 0
    for mo in free:
        if probed >= MAX_PROBES * 4:
            break
        probed += 1
        kind, where = mot.probe(system, mo, ignore)
        if kind == "loose":
            bad.append(mo)
        else:
            play.append((mo, where))
    seen = set()
    for mo in bad:
        key = tuple(sorted(mo.bodies))
        if key in seen:
            continue
        seen.add(key)
        out.append(result(f"unintended_motion:{mo.bodies[0]}", "fail",
                          f"{', '.join(map(repr, mo.bodies))} can move freely ({mo.label}) beyond the declared motions: "
                          f"{mot.PROBE_MM:g} mm of travel meets nothing", list(mo.bodies),
                          "locate it: a shoulder, ring, spacer, nut or key on each side it can move toward"))
    unprobed = len(free) - probed
    if unprobed:
        out.append(result("unintended_motion", "skip",
                          f"{unprobed} of {len(free)} free motions were not probed (the limit is {MAX_PROBES * 4} probes)"
                          + ("" if bad else "; none of the probed ones is loose"), sorted({b for mo in free[probed:] for b in mo.bodies}),
                          "simplify the assembly or raise rules.MAX_PROBES"))
    elif not bad:
        out.append(result("unintended_motion", "pass",
                          f"with the housing held, no part moves beyond the declared motions; {len(play)} free motions "
                          f"meet a stop within {mot.PROBE_MM:g} mm and count as play"))
    return out


# 3. bearing support ---------------------------------------------------------------------------------------------------

def _bearings_on(ctx: Context, m, axis: dict) -> list[str]:
    point, d = tuple(axis["point"]), g.unit(axis["direction"])
    out = []
    for b, info in m.bearing.items():
        if abs(g._dot(info["dir"], d)) > 0.999 and g._off_axis(info["point"], point, d) < 1.0:
            out.append(b)
    return out


def _carry(m, members, bearing: str, d) -> tuple[bool, bool]:
    cut = frozenset([frozenset((f"{bearing}|i", f"{bearing}|o"))])
    start = [n for b in members for n in m.nodes_of(b)]
    inner = f"{bearing}|i" in m.reach(start, d, cut)
    outer = any(m.is_ground(x) for x in m.reach([f"{bearing}|o"], d, cut))
    return inner, outer


def _stops_axial(m, bearing: str, ring: str, a) -> bool:
    node = f"{bearing}|{ring}"
    return any(s == node and abs(g._dot(n, a)) > 0.999 for s, t, n in m.edges() if m.body_of(t) != bearing)


def check_bearing_support(ctx: Context) -> list[dict]:
    arr = ctx.brief.get("arrangements", [])
    m = mechanics(ctx)
    axes = {a["name"]: a for a in ctx.brief.get("axes", [])}
    if not arr:
        if m.bearing:
            return [result("bearing_support", "skip", "no bearing arrangement is declared in the brief", sorted(m.bearing),
                           "declare `arrangements`: the intent per rotating member (locating_floating, adjusted_O, "
                           "adjusted_X, cross_located or thrust)")]
        return [result("bearing_support", "pass", "no bearings")]
    out = []
    for ar in arr:
        ax = axes[ar["axis"]]
        a = g.unit(ax["direction"])
        members = ctx.select(ax["members"])
        bearings = _bearings_on(ctx, m, ax)
        cid = f"bearing_support:{ar['axis']}"
        if not bearings:
            out.append(result(cid, "fail", f"no bearing sits on the axis {ar['axis']!r}", members,
                              "put bearings on the shaft, or fix the axis in the brief"))
            continue
        held = {b: {sg: _carry(m, members, b, tuple(sg * x for x in a)) for sg in (1, -1)} for b in bearings}
        carries = {b: {sg for sg in (1, -1) if all(held[b][sg])} for b in bearings}
        table = "; ".join(f"{b!r}: holds {''.join(_dir_name(sg) for sg in sorted(carries[b], reverse=True)) or 'nothing'}"
                          + "".join(f" (axial {_dir_name(sg)}: inner ring {'held' if held[b][sg][0] else 'free'}, outer ring "
                                    f"{'held' if held[b][sg][1] else 'free'})" for sg in (1, -1) if any(held[b][sg]) and not all(held[b][sg]))
                          for b in bearings)
        carriers = {sg: [b for b in bearings if sg in carries[b]] for sg in (1, -1)}
        problems, hint = [], ""
        t = ar["type"]
        if t == "locating_floating":
            loc = [b for b in bearings if carries[b] == {1, -1}]
            if not loc:
                loc = _locating_pair(m, bearings, carries, members)
            elif len(loc) != 1:
                problems.append(f"exactly one bearing must hold both axial directions; {len(loc)} do")
            if not loc:
                problems.append("exactly one bearing must hold both axial directions; 0 do (two bearings next to each other "
                                "that hold one direction each count together)")
            for b in bearings:
                if b not in loc and carries[b]:
                    problems.append(f"{b!r} also holds the {''.join(_dir_name(sg) for sg in carries[b])} direction: it must float")
                if b not in loc and _stops_axial(m, b, "i", a) and _stops_axial(m, b, "o", a):
                    problems.append(f"the floating bearing {b!r} has axial stops on both rings: one ring must stay free to slide")
            hint = ("make one bearing, or two next to each other, the locating position (inner ring against a shoulder and a "
                    "ring or nut, outer ring between a shoulder and a cover) and let the others slide: no stop on one of "
                    "their rings")
        elif t in ("cross_located", "adjusted_O", "adjusted_X"):
            for sg in (1, -1):
                if len(carriers[sg]) != 1:
                    problems.append(f"the {_dir_name(sg)} direction is held by {len(carriers[sg])} bearings "
                                    f"({', '.join(map(repr, carriers[sg])) or 'none'}); exactly one must hold it")
            if not problems and carriers[1] == carriers[-1]:
                problems.append("one bearing holds both directions: that is a locating bearing, not a cross-located pair")
            hint = "give each axial direction one bearing: a shoulder or ring on the inner ring and a stop on the outer ring"
            if t != "cross_located" and not problems:
                if not _adjusting_element(ctx, m, members, bearings, carries, a):
                    problems.append(f"{t} needs an adjusting element (shims, a spacer, a shaft nut or an adjusting ring) in the "
                                    "load path of the inner rings or of the outer rings")
                    hint = "add shims, a shaft nut or an adjusting ring there, or declare the arrangement that matches the design"
        else:   # thrust
            want = g.unit(ar["direction"])
            sg = 1 if g._dot(want, a) > 0 else -1
            if len(carriers[sg]) != 1:
                problems.append(f"the thrust direction {_dir_name(sg)} is held by {len(carriers[sg])} bearings; exactly one must hold it")
            if len(carriers[-sg]) > 1:
                problems.append(f"the opposite direction is held by {len(carriers[-sg])} bearings; at most one may")
            if carriers[sg] and carriers[sg] == carriers[-sg]:
                problems.append("the thrust bearing also holds the opposite direction")
            hint = "hold the thrust direction through one bearing only"
        if problems:
            out.append(result(cid, "fail", f"{ar['axis']!r} ({t}): " + "; ".join(problems) + f". Held: {table}",
                              sorted(set(bearings)), hint or "fix the bearing seats"))
        else:
            out.append(result(cid, "pass", f"{ar['axis']!r} matches {t}: {table}", bearings))
    return out


def _locating_pair(m, bearings, carries, members) -> list[str]:
    """The two bearings that together hold both axial directions, when they sit next to each other: one holds each direction,
    no other bearing holds any, and they touch each other or the same part that is not a rotating member (a spacer, a housing
    rib). Empty when there is no such pair."""
    holding = [b for b in bearings if carries[b]]
    if len(holding) != 2 or any(len(carries[b]) != 1 for b in holding) or carries[holding[0]] == carries[holding[1]]:
        return []
    b1, b2 = holding

    def touching(x):
        return {(p.b if p.a == x else p.a) for p in m.patches if x in (p.a, p.b)}
    if b2 in touching(b1) or (touching(b1) & touching(b2)) - set(members):
        return holding
    return []


def _adjusting_element(ctx, m, members, bearings, carries, a) -> bool:
    """Is there an adjusting element in the load path of one of the bearings, on the shaft side (against the inner ring) or
    on the housing side (against the outer ring)?"""
    start = [n for b in members for n in m.nodes_of(b)]
    cands = [n for n in m.names if ctx.family.get(n) in ADJUSTERS]
    for b in bearings:
        cut = frozenset([frozenset((f"{b}|i", f"{b}|o"))])
        for sg in carries[b]:
            d = tuple(sg * x for x in a)
            for e in cands:
                inner = e in m.reach(start, d, cut) and f"{b}|i" in m.reach([e], d, cut)
                outer = e in m.reach([f"{b}|o"], d, cut) and any(m.is_ground(x) for x in m.reach([e], d, cut))
                if inner or outer:
                    return True
    return False


# 4. seats -------------------------------------------------------------------------------------------------------------

def check_seats(ctx: Context) -> list[dict]:
    m = mechanics(ctx)
    out = []
    tol = ctx.opts["dimension_tolerance"]
    for n in m.names:
        fam = ctx.family.get(n)
        row = ctx.catalogue.lookup(ctx.designation(n)) if (ctx.catalogue and ctx.designation(n)) else None
        if fam == "retaining_ring":
            out += _seat_ring(ctx, m, n, row, tol)
        elif fam == "key":
            out += _seat_key(ctx, m, n, row, tol)
        elif fam == "seal":
            out += _seat_seal(ctx, m, n, row, tol)
        elif fam == "o_ring":
            out += _seat_o_ring(ctx, m, n, row)
        elif fam == "nut":
            out += _seat_shaft_nut(ctx, m, n)
    if not out:
        return [result("seats", "pass", "no retaining rings, keys, seals, O-rings or shaft nuts")]
    return out


def _seat_ring(ctx, m, n, row, tol):
    carrier, slack, radius, width = m.groove.get(n, (None, 0.0, 0.0, 0.0))
    cid = f"seats:ring:{n}"
    if carrier is None:
        return [result(cid, "fail", f"{n!r} sits in no groove: no coaxial cylinder of another body has the diameter of its seat",
                       [n], "cut the groove to the ring's catalogue groove diameter and let the ring rest in it")]
    thick = g.measure(ctx.bodies[n])["length"]
    problems = []
    if width < thick - 0.01:
        problems.append(f"the groove is {width:.2f} mm wide, the ring {thick:.2f} mm thick")
    if row is None:
        return [result(cid, "skip", f"{n!r} has no catalogue row: groove diameter and width were not compared", [n, carrier],
                       "give the ring its designation and the catalogue its groove size")] if not problems else \
               [result(cid, "fail", "; ".join(problems), [n, carrier], "cut the groove to the ring's groove width")]
    if "d2" in row.dims and abs(2 * radius - row.dims["d2"]) > tol:
        problems.append(f"the groove diameter is {2 * radius:.2f}, the catalogue gives {row.dims['d2']:g}")
    if "groove_width" in row.dims and abs(width - row.dims["groove_width"]) > tol:
        problems.append(f"the groove is {width:.2f} mm wide, the catalogue gives {row.dims['groove_width']:g}")
    if problems:
        return [result(cid, "fail", f"{n!r} in {carrier!r}: " + "; ".join(problems), [n, carrier],
                       "cut the groove to the catalogue's groove diameter and width")]
    return [result(cid, "pass", f"{n!r} sits in a groove of catalogue size ({2 * radius:.2f} mm, {width:.2f} mm wide)", [n, carrier])]


def key_frame(ctx, m, key: str):
    """(axis point, axis direction, unit vector from the axis to the key, shaft body, hub body) of a key between a shaft
    and a hub; None when it is not between two coaxial bodies."""
    others = sorted({(p.b if p.a == key else p.a) for p in m.patches if key in (p.a, p.b)})
    if len(others) < 2:
        return None
    ax = _axis_of(ctx, key)
    if ax:
        point, d = tuple(ax["point"]), g.unit(ax["direction"])
    else:
        point, d = g.main_axis(ctx.bodies[others[0]])
    pts = [(v.X, v.Y, v.Z) for v in ctx.bodies[key].vertices()]
    mid = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))
    rel = mech._sub(mid, point)
    rel = tuple(rel[i] - g._dot(rel, d) * d[i] for i in range(3))
    if g._dot(rel, rel) < 1e-9:
        return None
    up = g.unit(rel)
    cyl_r = {o: max([x.radius for x in m.cyl[o] if abs(g._dot(x.direction, d)) > 0.999
                     and g._off_axis(x.point, point, d) < 0.1] + [0.0]) for o in others}
    hub = [o for o in others if any(x.internal and abs(g._dot(x.direction, d)) > 0.999 and g._off_axis(x.point, point, d) < 0.1
                                    for x in m.cyl[o])]
    shaft = [o for o in others if o not in hub]
    if len(hub) != 1 or len(shaft) < 1:
        return None
    return point, d, up, shaft[0], hub[0]


def _seat_key(ctx, m, n, row, tol):
    cid = f"seats:key:{n}"
    fr = key_frame(ctx, m, n)
    if fr is None:
        return [result(cid, "fail", f"{n!r} does not sit between a shaft and a hub on one axis", [n],
                       "put the key in a keyway of the shaft with the hub's keyway over it")]
    point, d, up, shaft, hub = fr
    ext = [x.radius for x in m.cyl[shaft] if not x.internal and abs(g._dot(x.direction, d)) > 0.999
           and g._off_axis(x.point, point, d) < 0.1 and x.t0 - 0.1 <= g._dot(mech._sub(
               _centre(ctx, n), point), d) <= x.t1 + 0.1]
    if not ext:
        return [result(cid, "fail", f"{n!r}: the shaft {shaft!r} has no cylinder under the key", [n, shaft], "seat the key on a cylindrical shaft")]
    r_shaft = max(ext)
    dia = 2 * r_shaft

    def height(v):
        rel = mech._sub((v.X, v.Y, v.Z), point)
        return g._dot(rel, up)

    kv = ctx.bodies[n].vertices()
    bottom, top = min(height(v) for v in kv), max(height(v) for v in kv)
    ts = [g._dot(mech._sub((v.X, v.Y, v.Z), point), d) for v in kv]
    length = max(ts) - min(ts)
    side = g.unit(mech._cross(d, up))
    width_ = max(g._dot(mech._sub((v.X, v.Y, v.Z), point), side) for v in kv) - min(g._dot(mech._sub((v.X, v.Y, v.Z), point), side) for v in kv)
    b, h = width_, top - bottom
    entry = next((e for e in KEY_TABLE if e[0] < dia <= e[1]), None)
    problems = []
    if entry is None:
        return [result(cid, "skip", f"no standard key section is tabulated for a {dia:.1f} mm shaft", [n, shaft])]
    if abs(b - entry[2]) > tol or abs(h - entry[3]) > tol:
        problems.append(f"the key is {b:.2f} x {h:.2f}, the standard section for a {dia:.0f} mm shaft is {entry[2]} x {entry[3]}")
    t1_std = row.dims.get("t1", entry[4]) if row else entry[4]
    t2_std = row.dims.get("t2", entry[5]) if row else entry[5]
    t1 = r_shaft - bottom
    hub_floor = [max(height(v) for v in f.vertices()) for f, nn, cc, bb in mech._planar(ctx.bodies[hub])
                 if g._dot(nn, up) < -0.999 and abs(g._dot(mech._sub(cc, point), up) - top) < 3.0
                 and abs(g._dot(mech._sub(cc, point), d) - g._dot(mech._sub(_centre(ctx, n), point), d)) < length]
    if abs(t1 - t1_std) > tol:
        problems.append(f"the shaft keyway is {t1:.2f} mm deep, the standard depth is {t1_std:g}")
    if hub_floor:
        t2 = min(hub_floor) - r_shaft
        if abs(t2 - t2_std) > tol:
            problems.append(f"the hub keyway is {t2:.2f} mm deep, the standard depth is {t2_std:g}")
    else:
        problems.append("the hub has no keyway floor over the key")
    ht = [g._dot(mech._sub((v.X, v.Y, v.Z), point), d) for v in ctx.bodies[hub].vertices()]
    if length > max(ht) - min(ht) + 1e-6:
        problems.append(f"the key is {length:.1f} mm long, longer than the hub ({max(ht) - min(ht):.1f} mm)")
    if problems:
        return [result(cid, "fail", f"{n!r}: " + "; ".join(problems), [n, shaft, hub],
                       "use the standard section and keyway depths (DIN 6885-1) for the shaft diameter, and a key shorter than the hub")]
    return [result(cid, "pass", f"{n!r}: standard {entry[2]} x {entry[3]} section for a {dia:.0f} mm shaft, keyway depths "
                   f"{t1:.2f} and {min(hub_floor) - r_shaft:.2f} mm, shorter than the hub", [n, shaft, hub])]


def _seat_seal(ctx, m, n, row, tol):
    cid = f"seats:seal:{n}"
    on_shaft = [f for f in m.fits if f.int == n]
    in_bore = [f for f in m.fits if f.ext == n]
    mm = g.measure(ctx.bodies[n])
    problems = []
    if not on_shaft:
        problems.append("it does not run on a shaft: no external cylinder of another body has its bore diameter")
    elif row and "d" in row.dims and abs(2 * on_shaft[0].radius - row.dims["d"]) > tol:
        problems.append(f"the shaft is {2 * on_shaft[0].radius:.2f} mm, the seal is for {row.dims['d']:g}")
    elif on_shaft[0].t1 - on_shaft[0].t0 < mm["length"] - tol:
        problems.append("the shaft under the seal is shorter than the seal")
    if not in_bore:
        problems.append("it is not in a bore: no internal cylinder of another body has its outside diameter")
    elif row and "outer" in row.dims and abs(2 * in_bore[0].radius - row.dims["outer"]) > tol:
        problems.append(f"the bore is {2 * in_bore[0].radius:.2f} mm, the seal is for {row.dims['outer']:g}")
    if problems:
        return [result(cid, "fail", f"{n!r}: " + "; ".join(problems), [n] + [f.ext for f in on_shaft] + [f.int for f in in_bore],
                       "seat the seal on a shaft and in a bore of its own size")]
    return [result(cid, "pass", f"{n!r} runs on a {2 * on_shaft[0].radius:.1f} mm shaft in a {2 * in_bore[0].radius:.1f} mm bore",
                   [n, on_shaft[0].ext, in_bore[0].int])]


def _seat_o_ring(ctx, m, n, row):
    cid = f"seats:o_ring:{n}"
    if row is None or "squeeze_min" not in row.dims or "squeeze_max" not in row.dims:
        return [result(cid, "skip", f"{n!r}: the catalogue gives no squeeze range", [n], "give the O-ring's row squeeze_min and squeeze_max")]
    point, d, r_in, r_out, lo, hi = g.ring_frame(ctx.bodies[n])
    cs, rc = r_out - r_in, (r_in + r_out) / 2
    centre = tuple(point[i] + d[i] * (lo + hi) / 2 for i in range(3))
    circle = Edge.make_circle(rc, Plane(origin=Vector(*centre), z_dir=Vector(*d)))
    pens = sorted(((max(0.0, cs / 2 - circle.distance_to(s)), o) for o, s in ctx.bodies.items() if o != n), reverse=True)[:2]
    squeeze = 100 * sum(p for p, _ in pens) / cs
    lo_p, hi_p = row.dims["squeeze_min"], row.dims["squeeze_max"]
    if not lo_p <= squeeze <= hi_p:
        return [result(cid, "fail", f"{n!r} is squeezed {squeeze:.0f} % of its cross-section, the catalogue range is "
                       f"{lo_p:g} to {hi_p:g} %", [n] + [o for p, o in pens if p > 0],
                       "change the groove depth or the gap so the squeeze falls in the catalogue range")]
    return [result(cid, "pass", f"{n!r} is squeezed {squeeze:.0f} %, inside {lo_p:g} to {hi_p:g} %", [n])]


def _seat_shaft_nut(ctx, m, n):
    joins = [j for j in m.joins if j.fastener == n and j.kind == "thread"]
    members = {b for a in ctx.brief.get("axes", []) for b in ctx.select(a["members"])}
    if not any(j.receiver in members for j in joins):
        return []
    cid = f"seats:shaft_nut:{n}"
    touching = {(p.b if p.a == n else p.a) for p in m.patches if n in (p.a, p.b)}
    entry = _entry(ctx, n)
    how = None
    if entry.get("locking"):
        how = "is declared locked in the brief"
    elif any(_is_lock_washer(ctx, w) for w in touching if ctx.family.get(w) == "washer"):
        how = "has a lock washer"
    elif any(ctx.family.get(w) == "nut" for w in touching):
        how = "has a lock nut against it"
    elif any(_entry(ctx, w).get("locking") for w in touching):
        how = "has a declared locking element against it"
    if how:
        return [result(cid, "pass", f"shaft nut {n!r} {how}", [n])]
    return [result(cid, "fail", f"shaft nut {n!r} is not locked: no lock washer, lock nut or declared locking element against it",
                   [n], "lock the nut: a tab (lock) washer between the nut and the bearing, a lock or jam nut against it, or "
                   "`locking: true` on the nut's (or its locking element's) brief entry when something else locks it")]


def _entry(ctx: Context, body: str) -> dict:
    p = ctx.parsed.get(body)
    return next((e for e in ctx.brief.get("parts", []) if p and e["pos"] == p.pos), {})


def _is_lock_washer(ctx: Context, body: str) -> bool:
    """A washer with a tab or a lock: its name says so, or its designation is a bearing lock washer (MB, MBL, DIN 5406)."""
    name = ctx.parsed[body].name.lower() if body in ctx.parsed else ""
    des = (ctx.designation(body) or "").upper()
    return any(w in name for w in LOCK_WASHER_WORDS) or any(des == k or des.startswith(k + " ") for k in LOCK_WASHER_DESIGNATIONS)


def _is_thin_nut(ctx: Context, body: str) -> bool:
    """A nut that only locks: a thin nut by designation (ISO 4035, DIN 439, DIN 936), or one that its name or brief `role`
    calls a jam or lock nut."""
    entry = _entry(ctx, body)
    text = f"{ctx.parsed[body].name} {entry.get('role') or ''}".lower() if body in ctx.parsed else ""
    des = (ctx.designation(body) or "").upper()
    return any(w in text for w in THIN_NUT_WORDS) or bool(THIN_NUT_DESIGNATION.search(des))


# 5. abutments --------------------------------------------------------------------------------------------------------

def check_abutments(ctx: Context) -> list[dict]:
    m = mechanics(ctx)
    if not m.bearing:
        return [result("abutments", "pass", "no bearings")]
    if ctx.catalogue is None:
        return [result("abutments", "skip", "no catalogue given: the abutment limits of the bearings were not checked",
                       sorted(m.bearing), "give the catalogue file (--catalog FILE) with the abutment limits")]
    out = []
    tol = ctx.opts["dimension_tolerance"]
    for b, info in m.bearing.items():
        row = ctx.catalogue.lookup(ctx.designation(b)) if ctx.designation(b) else None
        keys = ("shaft_abut_min", "shaft_abut_max", "bore_abut_min", "bore_abut_max")
        lim = {k: row.dims[k] for k in keys if row and k in row.dims}
        cid = f"abutments:{b}"
        if not lim:
            out.append(result(cid, "skip", f"{b!r}: the catalogue gives no abutment limits", [b]))
            continue
        problems, bodies = [], [b]
        for p in m.patches:
            if b not in (p.a, p.b):
                continue
            w = p.b if p.a == b else p.a
            if ctx.family.get(w) == "bearing" or abs(g._dot(p.n, info["dir"])) < 0.999:
                continue
            radii = [g._off_axis(q, info["point"], info["dir"]) for q in p.pts]
            zones = {m.node_for_point(b, q).split("|")[1] for q in p.pts}
            rs_lo, rs_hi = min(radii), max(radii)
            if zones == {"i", "o"}:
                problems.append(f"{w!r} bears on both rings of the bearing (radius {rs_lo:.1f} to {rs_hi:.1f} mm)")
                bodies.append(w)
            elif zones == {"i"}:
                dab = 2 * rs_hi
                if "shaft_abut_min" in lim and dab < lim["shaft_abut_min"] - tol:
                    problems.append(f"{w!r} abuts the inner ring on {dab:.1f} mm, below the minimum {lim['shaft_abut_min']:g}")
                    bodies.append(w)
                if "shaft_abut_max" in lim and dab > lim["shaft_abut_max"] + tol:
                    problems.append(f"{w!r} abuts the inner ring on {dab:.1f} mm, above the maximum {lim['shaft_abut_max']:g}")
                    bodies.append(w)
            else:
                dab = 2 * rs_lo
                if "bore_abut_min" in lim and dab < lim["bore_abut_min"] - tol:
                    problems.append(f"{w!r} abuts the outer ring from {dab:.1f} mm, below the minimum {lim['bore_abut_min']:g}")
                    bodies.append(w)
                if "bore_abut_max" in lim and dab > lim["bore_abut_max"] + tol:
                    problems.append(f"{w!r} abuts the outer ring from {dab:.1f} mm, above the maximum {lim['bore_abut_max']:g}")
                    bodies.append(w)
        if problems:
            out.append(result(cid, "fail", f"{b!r}: " + "; ".join(problems), sorted(set(bodies)),
                              "give the shoulder, spacer or cover the abutment diameter the bearing catalogue lists, and keep it clear of the other ring"))
        else:
            out.append(result(cid, "pass", f"{b!r}: every shoulder, spacer and cover is within the abutment limits and touches one ring", [b]))
    return out


# 6. screw joints -------------------------------------------------------------------------------------------------------

def check_screw_joints(ctx: Context) -> list[dict]:
    m = mechanics(ctx)
    screws = [n for n, f in ctx.family.items() if f == "screw"]
    if not screws:
        return [result("screw_joints", "pass", "no screws")]
    per_screw = []
    for n in screws:
        own = [x for x in m.cyl[n] if not x.internal]
        if not own:
            continue
        shank = max(own, key=lambda x: x.length)
        d_nom = 2 * shank.radius
        cid = f"screw_joints:{n}"
        threads = [j for j in m.joins if j.kind == "thread" and n in (j.fastener, j.receiver)]
        joins = [j for j in threads if j.fastener == n and ctx.family.get(j.receiver) != "nut"]
        nuts = [j for j in threads if j.receiver == n and ctx.family.get(j.fastener) == "nut"]
        problems, skipped, bodies = [], [], [n]
        if not joins and not nuts:
            problems.append("it is threaded into no part and carries no nut")
        for j in joins:
            bodies.append(j.receiver)
            word = _material_word(ctx, j.receiver)
            mat = _material(ctx, j.receiver)
            if mat is None:
                skipped.append(f"{j.receiver!r} has " + (f"material {word!r}, for which no engagement rule exists" if word
                                                         else "no material in the brief"))
                continue
            need = THREAD_ENGAGEMENT[mat] * d_nom
            if j.length < need - 0.05:
                problems.append(f"engaged {j.length:.1f} mm in {j.receiver!r} ({mat.replace('_', ' ')}), needs "
                                f"{THREAD_ENGAGEMENT[mat]:g} d = {need:.1f} mm")
        for j in nuts:
            bodies.append(j.fastener)
            if _is_thin_nut(ctx, j.fastener):
                continue
            if j.length < NUT_MIN_HEIGHT * d_nom - 0.05:
                problems.append(f"its nut {j.fastener!r} engages {j.length:.1f} mm, less than {NUT_MIN_HEIGHT:g} d")
        series = next((v for k, v in ISO273.items() if abs(k - d_nom) < 0.05), None)
        head_r = max([x.radius for x in own] + [0.0])
        if head_r <= shank.radius + 0.05:
            head_r = 2 * shank.radius
        receivers = {j.receiver for j in joins}
        for o in m.names:
            if o == n or o in receivers or ctx.family.get(o) in ("washer", "nut", "screw"):
                continue
            for y in m.cyl[o]:
                if not y.internal or abs(g._dot(y.direction, shank.direction)) < 0.999 \
                        or g._off_axis(y.point, shank.point, shank.direction) > c.COAXIAL or y.radius <= shank.radius + 0.05 \
                        or y.radius >= head_r or min(y.t1, shank.t1) - max(y.t0, shank.t0) < 0.5:
                    continue
                bodies.append(o)
                if series is None:
                    skipped.append(f"no ISO 273 value for M{d_nom:g}")
                    continue
                fine, medium, coarse = series
                dia = 2 * y.radius
                if dia < fine - HOLE_TOL or dia > coarse + HOLE_TOL:
                    problems.append(f"the hole in {o!r} is {dia:.2f} mm, outside the ISO 273 clearance series for M{d_nom:g} "
                                    f"(fine {fine:g}, medium {medium:g}, coarse {coarse:g})")
        if problems:
            per_screw.append(result(cid, "fail", f"{n!r}: " + "; ".join(problems), sorted(set(bodies)),
                              "lengthen the thread engagement (longer screw, deeper hole, thread insert, or a nut), and drill "
                              "the clamped holes to an ISO 273 clearance (fine, medium or coarse)"))
        elif skipped:
            per_screw.append(result(cid, "skip", f"{n!r}: " + "; ".join(sorted(set(skipped))), sorted(set(bodies)),
                              "give the receiving part's material in the brief (steel, cast iron or aluminium)"))
        else:
            per_screw.append(result(cid, "pass", f"{n!r}: thread engagement and clamped holes are as the rules need", sorted(set(bodies))))
    return _by_position(ctx, per_screw)


def _by_position(ctx: Context, results: list[dict]) -> list[dict]:
    """One result per position: the worst of its screws, with the count."""
    rank = {"fail": 0, "skip": 1, "pass": 2}
    groups: dict[str, list[dict]] = {}
    for r in results:
        pos = ctx.parsed[r["id"].split(":", 1)[1]].pos
        groups.setdefault(pos, []).append(r)
    out = []
    for pos, rs in groups.items():
        worst = min(rs, key=lambda r: rank[r["status"]])
        same = [r for r in rs if r["status"] == worst["status"]]
        extra = {"bodies": sorted({b for r in same for b in r["bodies"]})}
        msg = worst["message"] + (f" ({len(same)} of {len(rs)} screws of position {pos})" if len(rs) > 1 else "")
        out.append({**worst, "id": f"screw_joints:{pos}", "message": msg, **extra})
    return out


CHECKS = (check_double_fits, check_unintended_motion, check_bearing_support, check_seats, check_abutments, check_screw_joints)
