"""What can go wrong with a part on the printer, measured on its mesh and on the sliced file. No judgement of a model or agent.

The mesh is the part as it stands on the bed. Every rule works for any printer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from fab_agent.job import Job

# Flat area on the bed, in mm2, that a part needs for each mm of its height to hold without a brim.
GRIP_PER_MM = 15.0
FOOT_MM2 = 40.0             # a separate foot smaller than this comes off on its own
FOOT_HEIGHT_MM = 5.0        # lower parts hold on small feet
SLENDER_WARN, SLENDER_MAX = 10.0, 20.0      # height over thickness of a post or blade that stands free
BRIDGE_WARN_MM, BRIDGE_MAX_MM = 12.0, 30.0  # length of a line printed over air between two supports
STEP_MM = 1.0               # spacing of the heights that are looked at
MISSING_MM = 4.0            # outline that is not printed at one height before it counts
NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+))"


@dataclass
class Island:
    """One closed piece of a horizontal cut."""
    area: float             # holes taken off
    thickness: float        # of its outer shape, as a tube is stiff: a round piece's diameter, a long one's width
    centre: np.ndarray
    low: np.ndarray
    high: np.ndarray


def _thickness(area: float, perimeter: float) -> float:
    """The short side of the rectangle with this area and perimeter; the diameter for a rounder shape."""
    square = perimeter ** 2 - 16 * area
    return (perimeter - math.sqrt(square)) / 4 if square > 0 else 4 * area / max(perimeter, 1e-9)


def _cut(mesh: trimesh.Trimesh, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Line pieces (n, 2, 2) of the outline at height z and the outward direction at each."""
    lines, faces = trimesh.intersections.mesh_plane(mesh, (0, 0, 1), (0, 0, z), return_faces=True)
    if not len(lines):
        return np.empty((0, 2, 2)), np.empty((0, 2))
    out = mesh.face_normals[faces][:, :2]
    return lines[:, :, :2], out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def islands(mesh: trimesh.Trimesh, z: float) -> list[Island]:
    lines, out = _cut(mesh, z)
    if not len(lines):
        return []
    _, ids = np.unique(np.round(lines.reshape(-1, 2), 4), axis=0, return_inverse=True)
    a, b = ids.reshape(-1, 2).T
    n = ids.max() + 1
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    solids, holes = [], []
    for k in np.unique(label[a]):
        mine = lines[label[a] == k]
        d = np.linalg.norm(mine[:, 1] - mine[:, 0], axis=1)
        middle, pts = mine.mean(axis=1), mine.reshape(-1, 2)
        area = float((((middle - pts.mean(axis=0)) * out[label[a] == k]).sum(axis=1) * d).sum() / 2)
        piece = Island(abs(area), _thickness(abs(area), float(d.sum())), np.average(middle, axis=0, weights=d + 1e-12), pts.min(axis=0), pts.max(axis=0))
        (solids if area > 0 else holes).append(piece)
    for h in holes:
        around = [s for s in solids if (s.low <= h.low + 1e-6).all() and (s.high >= h.high - 1e-6).all()]
        if around:
            s = min(around, key=lambda s: s.area)
            s.area = max(s.area - h.area, 0.0)
    return solids


def needs_brim(mesh: trimesh.Trimesh) -> bool:
    """Whether the part stands on too little of the bed for its height, in all or at one foot."""
    lo, hi = mesh.bounds[:, 2]
    down = (mesh.face_normals[:, 2] < -0.99) & (mesh.triangles_center[:, 2] < lo + 0.05)
    if mesh.area_faces[down].sum() < GRIP_PER_MM * (hi - lo):
        return True
    return hi - lo > FOOT_HEIGHT_MM and any(i.area < FOOT_MM2 for i in islands(mesh, lo + 0.1))


def slender(mesh: trimesh.Trimesh) -> tuple[float, str, bool] | None:
    """The worst free-standing post or blade as (height over thickness, words, whether it is a wall), or None. A wall is
    over 10 times as long as it is thick, which keeps it from falling over one way."""
    lo, hi = mesh.bounds[:, 2]
    worst, below = None, []
    for z in np.arange(lo + STEP_MM / 2, hi, STEP_MM):
        now = []
        for i in islands(mesh, z):
            if i.thickness <= 0:
                continue
            under = [(b, run, thick) for b, run, thick in below if (b.low <= i.centre).all() and (b.high >= i.centre).all()
                     and b.area < 2 * i.area]               # on something much wider it starts anew
            run, thick = max(((r + STEP_MM, (t * r + i.thickness * STEP_MM) / (r + STEP_MM)) for _, r, t in under),
                             default=(STEP_MM, i.thickness))
            now.append((i, run, thick))
            if worst is None or run / thick > worst[0]:
                worst = (run / thick, f"a piece about {thick:.1f} mm thick stands {run:.0f} mm high on its own, up to z = {z:.0f} mm",
                         float((i.high - i.low).max()) > 10 * thick)
        below = now
    return worst


@dataclass
class Move:
    """One G-code move over the bed after the part was begun. An arc has the corners of its chords."""
    z: float
    feature: str
    points: list[tuple[float, float]]
    prints: bool            # False when the nozzle only travels or wipes
    width: float            # of the printed line, and its height, as the slicer gives them; 0 when it does not
    height: float


def moves(job: Job, arc_error_mm: float | None = None):
    """Every `Move` in print order. Arcs are cut every 0.3 mm, or as coarsely as `arc_error_mm` allows."""
    from fab_agent.gcode_check import _arc_points
    feature, at, absolute_e, e = "", {"X": 0.0, "Y": 0.0, "Z": 0.0}, False, 0.0
    width = height = 0.0
    for raw in job.gcode().splitlines():
        if raw.startswith(";"):
            if raw.startswith(("; FEATURE:", ";TYPE:")):
                feature = raw.split(":", 1)[1].strip()
            elif m := re.match(rf";\s*(LINE_WIDTH|WIDTH|LAYER_HEIGHT|HEIGHT):\s*{NUMBER}", raw):
                if "WIDTH" in m[1]:
                    width = float(m[2])
                else:
                    height = float(m[2])
            continue
        line = raw.split(";", 1)[0].strip()
        if line in ("M82", "M83"):
            absolute_e = line == "M82"
        m = re.match(r"G(0|1|2|3|92)\s", line)
        if not m:
            continue
        p = {k: float(v) for k, v in re.findall(rf"([XYZEIJ]){NUMBER}", line)}
        if m[1] == "92":
            e = p.get("E", e)
            continue
        x, y = at["X"], at["Y"]
        at |= {k: p[k] for k in "XYZ" if k in p}
        pushed = p.get("E", e if absolute_e else 0.0) - (e if absolute_e else 0.0)
        e = p.get("E", e) if absolute_e else e
        if feature in ("", "Custom") or (m[1] in "01" and (x, y) == (at["X"], at["Y"])):
            continue
        points = [(x, y), (at["X"], at["Y"])]
        if m[1] in "23":
            i, j = p.get("I", 0.0), p.get("J", 0.0)
            step = max(0.3, math.sqrt(8 * math.hypot(i, j) * arc_error_mm)) if arc_error_mm else 0.3
            points = [(x, y), *_arc_points(x, y, at["X"], at["Y"], i, j, m[1] == "2", step)]
        yield Move(at["Z"], feature, points, pushed > 0, width, height)


def toolpath(job: Job):
    """The part's printed lines as (z, feature, x0, y0, x1, y1), arcs as their chords' pieces."""
    for m in moves(job):
        if m.prints:
            for (x0, y0), (x1, y1) in zip(m.points, m.points[1:]):
                yield m.z, m.feature, x0, y0, x1, y1


def print_problems(mesh: trimesh.Trimesh, job: Job, nozzle_mm: float, offset: tuple[float, float] = (0.0, 0.0)) -> tuple[list[str], list[str]]:
    """Compares the sliced file with the part: (reasons to refuse it, warnings)."""
    refuse, warn = [], []
    layers: dict[float, list] = {}
    longest = 0.0
    for z, feature, x0, y0, x1, y1 in toolpath(job):
        if re.search("brim|skirt|prime|wipe", feature, re.I):
            continue
        layers.setdefault(round(z, 3), []).append((x0, y0, x1, y1))
        if re.fullmatch(r"(external )?bridge( infill)?", feature, re.I):
            longest = max(longest, math.hypot(x1 - x0, y1 - y0))
    if longest > BRIDGE_WARN_MM:
        (refuse if longest > BRIDGE_MAX_MM else warn).append(
            f"bridge: lines up to {longest:.0f} mm long are printed over air and will sag; turn the part over, slope the ceiling at 45 degrees or add "
            f"a wall under it (at most {BRIDGE_MAX_MM:.0f} mm, better under {BRIDGE_WARN_MM:.0f})")

    heights = sorted(layers)
    missing = []
    for top in heights[1::max(1, round(STEP_MM / max(0.05, np.median(np.diff(heights))))) ] if len(heights) > 2 else []:
        below = heights[heights.index(top) - 1]
        lines, _ = _cut(mesh, (top + below) / 2 + 0.013 + mesh.bounds[0][2])        # off the round heights flat faces lie at
        missing.append((_unprinted(lines, np.array(layers[top]) + [*offset, *offset], nozzle_mm), top))
    height = mesh.bounds[1][2] - mesh.bounds[0][2]
    for z in np.arange(heights[-1] + STEP_MM / 2, height, STEP_MM / 2) if heights else []:          # above the last layer
        lines, _ = _cut(mesh, z + mesh.bounds[0][2])
        missing.append((float(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1).sum()), z))
    gone = [min(a, b) for a, b in zip(missing, missing[1:]) if min(a[0], b[0]) > MISSING_MM]      # at two heights in a row
    if gone:
        m, z = max(gone)
        refuse.append(f"missing: at z = {z:.1f} mm, {m:.0f} mm of the part's outline is not printed: it is thinner than the {nozzle_mm:g} mm nozzle can print")

    thin = slender(mesh)
    if thin and thin[0] > SLENDER_WARN:
        (refuse if thin[0] > SLENDER_MAX and not thin[2] else warn).append(
            f"slender: {thin[1]}; it can wobble and break off while printing. Thicken it, brace it or print it lying down")
    return refuse, warn


def _unprinted(lines: np.ndarray, printed: np.ndarray, nozzle_mm: float) -> float:
    """Length of outline with no printed line close by."""
    if not len(lines):
        return 0.0
    tree = cKDTree(_sampled(printed, 0.4)[0])
    points, share = _sampled(lines.reshape(-1, 4), 0.3)
    far = tree.query(points, distance_upper_bound=2.5 * nozzle_mm)[0] > 2 * nozzle_mm
    return float(share[far].sum())


def _sampled(lines: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along the lines and the length each stands for."""
    length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    n = np.maximum(1, np.ceil(length / step).astype(int))
    which = np.repeat(np.arange(len(lines)), n)
    k = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[which]
    return lines[which, :2] + (lines[which, 2:] - lines[which, :2]) * k[:, None], (length / n)[which]
