"""Which motions the contacts of an assembly leave free, by linear programming on the contact normals.

Every rigid group (see `mechanics`) has a twist (v, w): v the velocity of the point at the origin, w = L x omega, with L a
length that makes translation and rotation comparable. A contact with normal n at point p, from node A into node B,
allows only (vel_B(p) - vel_A(p)) . n >= 0. A bearing adds the turn psi of its inner ring about its axis. Equalities hold
the rings of a bearing against turning on the parts they are fitted to, couple a power screw to its nut, and fix the
declared motions' reference group. With the ground held, a group can still move when a twist other than zero
satisfies every row: that motion is *free*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from build123d import Axis, Location, Vector
from scipy.optimize import linprog

from fab_agent.assembly import geometry as g
from fab_agent.assembly.mechanics import Mechanics, SYMMETRIC_FREE, _cross, _sub

FREE_EPS = 1e-6
PROBE_MM = 2.0            # a free motion is probed this far; a collision before then makes it play, none makes it loose
PROBE_STEPS = 4


@dataclass
class Motion:
    group: str                 # root body of the group that moves
    bodies: list[str]
    twist: np.ndarray          # (v, omega) of every group that moves with it, keyed by root
    others: dict[str, np.ndarray] = field(default_factory=dict)
    label: str = ""


class System:
    def __init__(self, ctx, mech: Mechanics):
        self.ctx, self.mech = ctx, mech
        self.L = max(g.span(ctx.bodies) / 2, 1.0)
        groups = mech.groups()
        ground_roots = {mech.rigid_root[n] for n in mech.ground}
        self.roots = [r for r in groups if r not in ground_roots]
        self.members = {r: groups[r] for r in self.roots}
        self.index = {r: i for i, r in enumerate(self.roots)}
        self.psi = {b: 6 * len(self.roots) + k for k, b in enumerate(mech.bearing)}
        self.nvar = 6 * len(self.roots) + len(self.psi)
        self.rows: list[tuple[np.ndarray, tuple[str, str]]] = []
        self.eq: list[np.ndarray] = []
        self._contacts()
        self._locks()
        self._helical()

    # -- velocity of a point of a node, as a linear form of the unknowns ---------------------------------------------------

    def _vel(self, node: str, p: g.Vec, n: g.Vec) -> np.ndarray:
        row = np.zeros(self.nvar)
        body = self.mech.body_of(node)
        root = self.mech.rigid_root[body]
        if root in self.index:
            k = 6 * self.index[root]
            row[k:k + 3] += n
            row[k + 3:k + 6] += np.array(_cross(p, n)) / self.L
        if node.endswith("|i"):
            b = self.mech.bearing[body]
            row[self.psi[body]] += g._dot(_cross(b["dir"], _sub(p, b["point"])), n)
        return row

    def _omega_axis(self, node: str, a: g.Vec) -> np.ndarray:
        """omega . a of a node as a linear form."""
        row = np.zeros(self.nvar)
        body = self.mech.body_of(node)
        root = self.mech.rigid_root[body]
        if root in self.index:
            k = 6 * self.index[root]
            row[k + 3:k + 6] += np.array(a) / self.L
        if node.endswith("|i"):
            row[self.psi[body]] += 1.0
        return row

    def _contacts(self) -> None:
        m = self.mech
        for p in m.patches:
            for q in p.pts:
                x, y = m.node_for_point(p.a, q), m.node_for_point(p.b, q)
                self.rows.append((self._vel(y, q, p.n) - self._vel(x, q, p.n), (p.a, p.b)))
        for f in m.fits:
            x, y = m.fit_nodes(f)
            for q, rad in f.pts:
                self.rows.append((self._vel(y, q, rad) - self._vel(x, q, rad), (f.ext, f.int)))

    def _locks(self) -> None:
        """A bearing ring fitted on a shaft or in a bore turns with it."""
        m = self.mech
        for f in m.fits:
            x, y = m.fit_nodes(f)
            if f.ext in m.bearing or f.int in m.bearing:
                self.eq.append(self._omega_axis(x, f.direction) - self._omega_axis(y, f.direction))

    def _helical(self) -> None:
        m = self.mech
        for f, lead in m.helical():
            screw, nut = (f.ext, f.int) if m.family.get(f.ext) == "power_screw" else (f.int, f.ext)
            a, q = f.direction, f.point
            axial = self._vel(nut, q, a) - self._vel(screw, q, a)
            turn = self._omega_axis(nut, a) - self._omega_axis(screw, a)
            self.eq.append(axial - lead / (2 * math.pi) * turn)

    # -- declared motions ----------------------------------------------------------------------------------------------

    def twist_form(self, root: str) -> np.ndarray:
        k = 6 * self.index[root]
        sel = np.zeros((6, self.nvar))
        for i in range(6):
            sel[i, k + i] = 1.0
        return sel

    def declared(self):
        """[(motion dict, reference root, member roots, twist of the reference at unit rate)] for the brief's motions."""
        out = []
        ctx, m = self.ctx, self.mech
        axes = {a["name"]: a for a in ctx.brief.get("axes", [])}
        for mo in ctx.brief.get("motions", []):
            if mo["type"] == "rotate":
                ax = axes[mo["axis"]]
                names = ctx.select(mo.get("members") or ax["members"])
                a = g.unit(ax["direction"])
                p0 = ax["point"]
                omega = np.array(a)
                v = np.array(_cross(p0, a))
                tw = {"v": v, "w": self.L * omega, "key": ("rotate", a)}
            else:
                names = ctx.select(mo["members"])
                d = g.unit(mo["direction"])
                tw = {"v": np.array(d), "w": np.zeros(3), "key": ("translate", d)}
            roots = [m.rigid_root[n] for n in names if m.rigid_root[n] in self.index]
            if not roots:
                continue
            ref = max(roots, key=lambda r: sum(ctx.bodies[n].volume for n in self.members[r]))
            out.append((mo, ref, sorted(set(roots)), tw))
        return out

    def _reference_row(self, ref: str, tw) -> np.ndarray:
        """Row that is zero when the reference group has no part in the declared motion."""
        k = 6 * self.index[ref]
        row = np.zeros(self.nvar)
        kind, d = tw["key"]
        if kind == "rotate":
            row[k + 3:k + 6] = np.array(d)
        else:
            c = np.array(g.main_axis(self.ctx.bodies[max(self.members[ref], key=lambda n: self.ctx.bodies[n].volume)])[0])
            row[k:k + 3] = np.array(d)
            row[k + 3:k + 6] = np.array(_cross(c, d)) / self.L
        return row

    # -- the questions ---------------------------------------------------------------------------------------------------

    def _lp(self, c, extra_eq=(), bounded=True):
        a_ub = -np.array([r for r, _ in self.rows]) if self.rows else None
        b_ub = np.zeros(len(self.rows)) if self.rows else None
        eq = list(self.eq) + list(extra_eq)
        a_eq = np.array(eq) if eq else None
        b_eq = np.zeros(len(eq)) if eq else None
        return linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=[(-1, 1)] * self.nvar if bounded
                       else [(None, None)] * self.nvar, method="highs")

    def free_motions(self) -> list[Motion]:
        """Free motions of each group, other than those declared (the declared turn or slide of the reference of each
        motion, and a turn of a ring, washer, shim or spacer about its own axis)."""
        extra = []
        for mo, ref, roots, tw in self.declared():
            extra.append(self._reference_row(ref, tw))
        for root, names in self.members.items():
            if len(names) == 1 and self.mech.family.get(names[0]) in SYMMETRIC_FREE:
                a = g.main_axis(self.ctx.bodies[names[0]])[1]
                row = np.zeros(self.nvar)
                k = 6 * self.index[root]
                row[k + 3:k + 6] = np.array(a)
                extra.append(row)
        found = []
        for root in self.roots:
            k = 6 * self.index[root]
            for j in range(6):
                for sign in (1.0, -1.0):
                    c = np.zeros(self.nvar)
                    c[k + j] = -sign
                    res = self._lp(c, extra)
                    if res.status == 0 and -res.fun > FREE_EPS:
                        x = self._least(k + j, sign * -res.fun, extra, res.x)
                        found.append(self._motion(root, x, ("x", "y", "z", "rx", "ry", "rz")[j], sign))
        return found

    def _least(self, var: int, value: float, extra, fallback: np.ndarray) -> np.ndarray:
        """The motion with variable `var` at `value` that moves the fewest other groups: minimise sum |x| over the rest."""
        n = self.nvar
        c = np.concatenate([np.zeros(n), np.ones(n)])
        c[n + var] = 0.0
        a_ub = [np.concatenate([-r, np.zeros(n)]) for r, _ in self.rows]
        for i in range(n):
            up, lo = np.zeros(2 * n), np.zeros(2 * n)
            up[i], up[n + i] = 1.0, -1.0
            lo[i], lo[n + i] = -1.0, -1.0
            a_ub += [up, lo]
        eq = [np.concatenate([r, np.zeros(n)]) for r in list(self.eq) + list(extra)]
        pin = np.zeros(2 * n)
        pin[var] = 1.0
        eq.append(pin)
        res = linprog(c, A_ub=np.array(a_ub), b_ub=np.zeros(len(a_ub)), A_eq=np.array(eq),
                      b_eq=np.array([0.0] * (len(eq) - 1) + [value]), bounds=[(-1, 1)] * n + [(0, 1)] * n,
                      method="highs")
        return res.x[:n] if res.status == 0 else fallback

    def _motion(self, root: str, x: np.ndarray, axis: str, sign: float) -> Motion:
        others = {}
        for r in self.roots:
            k = 6 * self.index[r]
            tw = np.concatenate([x[k:k + 3], x[k + 3:k + 6] / self.L])
            if r == root or np.abs(tw).max() > 1e-9:
                others[r] = tw
        label = f"{'+' if sign > 0 else '-'}{axis}"
        return Motion(root, self.members[root], others[root], {r: t for r, t in others.items() if r != root}, label)

    def required(self, mo, ref, roots, tw, sign: float):
        """Is the declared motion feasible in the sense `sign`? Returns (feasible, [pairs blocking it])."""
        extra = []
        k = 6 * self.index[ref]
        target = np.concatenate([tw["v"], tw["w"]]) * sign
        for i in range(6):
            row = np.zeros(self.nvar)
            row[k + i] = 1.0
            extra.append((row, target[i]))
        a_eq = np.array(list(self.eq) + [r for r, _ in extra]) if self.eq or extra else None
        b_eq = np.array([0.0] * len(self.eq) + [t for _, t in extra])
        a_ub = -np.array([r for r, _ in self.rows]) if self.rows else None
        res = linprog(np.zeros(self.nvar), A_ub=a_ub, b_ub=np.zeros(len(self.rows)) if self.rows else None,
                      A_eq=a_eq, b_eq=b_eq, bounds=[(None, None)] * self.nvar, method="highs")
        if res.status == 0:
            return True, []
        x = np.zeros(self.nvar)
        for r in roots:
            kk = 6 * self.index[r]
            x[kk:kk + 6] = target
        bad = {frozenset(pair) for row, pair in self.rows if float(row @ x) < -1e-7}
        return False, sorted(sorted(p) for p in bad)


def displace(shape, tw: np.ndarray, u: float):
    """The shape moved by the twist tw = (v, omega) scaled by u: a screw motion (turn about the line where the velocity
    is along omega, and slide along it)."""
    v, om = tw[:3] * u, tw[3:] * u
    ang = float(np.linalg.norm(om))
    if ang < 1e-12:
        return shape.moved(Location(Vector(*v)))
    axis = om / ang
    v_par = float(v @ axis) * axis
    v_perp = v - v_par
    centre = np.array(_cross(tuple(om), tuple(v_perp))) / ang ** 2
    moved = shape.rotate(Axis(Vector(*centre), Vector(*axis)), math.degrees(ang))
    return moved.moved(Location(Vector(*v_par)))


def reach_of(shape, tw: np.ndarray) -> float:
    """Largest speed of any point of the shape's bounding box under the twist."""
    bb = shape.bounding_box()
    best = 0.0
    for x in (bb.min.X, bb.max.X):
        for y in (bb.min.Y, bb.max.Y):
            for z in (bb.min.Z, bb.max.Z):
                p = np.array((x, y, z))
                best = max(best, float(np.linalg.norm(tw[:3] + np.cross(tw[3:], p))))
    return best


def probe(system: System, motion: Motion, ignore) -> tuple[str, str]:
    """Move everything that moves in the free motion by PROBE_MM of its largest displacement. ('play', body pair) when it
    hits something on the way, ('loose', '') when it does not."""
    ctx, mech = system.ctx, system.mech
    twists = {motion.group: motion.twist, **motion.others}
    movers: dict[str, np.ndarray] = {}
    for root, tw in twists.items():
        for n in system.members[root]:
            movers[n] = tw
    speed = max(reach_of(ctx.bodies[n], tw) for n, tw in movers.items())
    if speed < 1e-12:
        return "loose", ""
    scale = PROBE_MM / speed
    boxes = {n: g._bb(s) for n, s in ctx.bodies.items()}
    for k in range(1, PROBE_STEPS + 1):
        u = scale * k / PROBE_STEPS
        moved = {n: displace(ctx.bodies[n], tw, u) for n, tw in movers.items()}
        now = {n: moved.get(n, s) for n, s in ctx.bodies.items()}
        for m_name in moved:
            mb = g._bb(now[m_name])
            for o, so in now.items():
                if o == m_name or (o in moved and o < m_name):
                    continue
                if mech.rigid_root[o] == mech.rigid_root[m_name]:
                    continue
                if not g._bb_overlap(mb, g._bb(so)):
                    continue
                v, pieces = g.overlap(now[m_name], so)
                if v > g.MIN_VOLUME and not (ignore and ignore(m_name, o, v, pieces)):
                    return "play", f"{m_name} / {o}"
    return "loose", ""
