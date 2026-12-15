"""Start from a part a person already has: a look at what is in its file, and proof of what a new design changed.

The design folder holds the person's part as `original.step`. Its part.py opens that file, says how the part is laid on the
bed with `placement`, and names in `changes` the areas it means to change. `compare` opens the file itself, lays it down
the same way and refuses every difference outside those areas. A placement can turn and move the part and nothing else,
so a part that was scaled, mirrored or edited on the way is noticed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ORIGINAL = "original.step"
SEAL = "original.sha256"    # made at import, so that a changed original is noticed
PLACED = "original_placed.step"     # the original as `placement` lays it on the bed, written by every run that compares
DESIGNS = Path(__file__).resolve().parents[1] / "out" / "designs"
FITS = Path(__file__).resolve().parents[1] / "sim/fitcases/fitcases.json"
SAME_MM = 0.02              # two surfaces this close are the same surface
MESH_MM = 0.004             # how far the triangles are asked to lie from the true surface; on freeform faces it can be more
SPARE_MM = 3.0              # how far past its change a declared area may cover the original's surface
SHOWN = 20                  # entries of a list that are reported

STARTER = '''from build123d import *

# The person's part, untouched, laid on the bed. `placement` only turns and moves it: choose how it is printed, resting on z = 0.
placement = {placement}
original = (placement * import_step("{file}")).solid()

# Areas that are meant to change, each as a solid a little larger than the change. Everything outside them must stay as it is.
changes = {{
    # "wider foot": Pos(40, 0, 3) * Box(22, 30, 7),
}}

part = original

# What must be true of the new part; see the rules.
intent = {{}}
'''


class Unusable(RuntimeError):
    """The file cannot be the start of a design; the message says why and what to do."""


def _round(v, digits: int = 2) -> list[float]:
    return [round(c, digits) + 0.0 for c in (v.X, v.Y, v.Z)]


def _solids(shape) -> list:
    return [] if shape is None else list(shape.solids())


def _triangles(solid) -> tuple[list, list]:
    """The corners and triangles of the surface. A face the mesher gives up on at the fine tolerance is meshed more coarsely."""
    solid.mesh(MESH_MM, 0.2)
    for coarse in (MESH_MM, 0.02, 0.05):
        try:
            return solid.tessellate(coarse, 0.2 if coarse == MESH_MM else 0.3)
        except AttributeError:                  # build123d's answer to a face without triangles
            continue
    raise Unusable("a face of the part cannot be meshed, so the part cannot be measured: repair it in the program it was made in, "
                   "or export it again")


class Surface:
    """A solid's surface as triangles with short edges, to measure how far points lie from it.

    Two parts are compared this way and not by subtracting one from the other: the CAD kernel often cannot subtract parts
    that share curved faces, and answers with a wrong volume. Distances to the triangles are quick and slightly off, so
    `exact` measures again on the true surface wherever they find a difference.
    """

    def __init__(self, solid):
        corners, faces = _triangles(solid)
        corners = np.array([(c.X, c.Y, c.Z) for c in corners])
        edge = max(1.0, float(np.ptp(corners, axis=0).max()) / 100)
        corners, faces = trimesh.remesh.subdivide_to_size(corners, np.array(faces), edge, max_iter=20)
        self.triangles = corners[faces]
        middles = self.triangles.mean(axis=1)
        # corners alone miss a small hole through a thin sheet: all corners of its wall lie on the sheet's faces
        self.points = np.unique(np.round(np.vstack([corners, middles]), 5), axis=0)
        self._tree, self._same = cKDTree(middles), cKDTree(self.points)
        self._reach = float(np.linalg.norm(self.triangles - middles[:, None], axis=2).max())
        self._solid, self._faces = solid, list(solid.faces())
        boxes = [f.bounding_box() for f in self._faces]
        self._low = np.array([(b.min.X, b.min.Y, b.min.Z) for b in boxes])
        self._high = np.array([(b.max.X, b.max.Y, b.max.Z) for b in boxes])

    def _nearest(self, points: np.ndarray, k: int) -> np.ndarray:
        k, found = min(k, len(self.triangles)), []
        for part in np.array_split(points, max(1, len(points) * k // 1_000_000 + 1)):
            near = self._tree.query(part, k=k)[1].reshape(len(part), -1)
            p = np.repeat(part, near.shape[1], axis=0)
            on = trimesh.triangles.closest_point(self.triangles[near.ravel()], p)
            found.append(np.linalg.norm(on - p, axis=1).reshape(near.shape).min(axis=1))
        return np.concatenate(found) if found else np.empty(0)

    def matches(self, points: np.ndarray) -> bool:
        """Whether all points lie on the surface; a few are tried first, as most answers are no."""
        return bool(self.distance(points[:: max(1, len(points) // 200)]).max() <= SAME_MM and self.distance(points).max() <= SAME_MM)

    def distance(self, points: np.ndarray) -> np.ndarray:
        """From each point to the surface in mm."""
        d = self._same.query(points, workers=4)[0]              # untouched faces have the same corners in both parts
        near = self._tree.query(points, workers=4)[0] - self._reach < SAME_MM
        for k in (4, 30, 300):                      # beside many small triangles the right one may not be among the first
            far = np.flatnonzero((d > SAME_MM) & (near | (k == 4)))
            if len(far):
                d[far] = np.minimum(d[far], self._nearest(points[far], k))
        return d

    def exact(self, point: np.ndarray) -> tuple[float, np.ndarray]:
        """The distance to the true surface in mm and the nearest point on it."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        to_box = np.linalg.norm(np.maximum(0, np.maximum(self._low - point, point - self._high)), axis=1)
        best, where = math.inf, point
        for n in np.argsort(to_box):
            if to_box[n] >= best:
                break
            found = BRepExtrema_DistShapeShape(vertex, self._faces[n].wrapped)
            if found.IsDone() and found.NbSolution() and found.Value() < best:
                at = found.PointOnShape2(1)
                best, where = found.Value(), np.array([at.X(), at.Y(), at.Z()])
        return best, where


def _differs(point: np.ndarray, own: Surface, other: Surface) -> float:
    """How far the true surface of `own` lies from that of `other` near a point of its triangles."""
    return other.exact(own.exact(point)[1])[0]


def _inside(solid, points: np.ndarray) -> np.ndarray:
    from build123d import Vector
    box = solid.bounding_box()
    lo, hi = np.array(_round(box.min, 6)) - SAME_MM, np.array(_round(box.max, 6)) + SAME_MM
    inside = ((points >= lo) & (points <= hi)).all(axis=1)
    for n in np.flatnonzero(inside):
        inside[n] = solid.is_inside(Vector(*points[n]), SAME_MM)
    return inside


def read(path: Path, solid: int | None = None):
    """The one solid in a STEP or BREP file. `solid` picks one of several, counted from 1."""
    from build123d import import_brep, import_step
    kind = path.suffix.lower()
    if not path.is_file():
        raise Unusable(f"{path} does not exist")
    if kind in (".stl", ".3mf", ".obj"):
        raise Unusable(f"{kind} files hold only triangles, so holes and faces cannot be measured or changed exactly: export the part as STEP")
    if kind not in (".step", ".stp", ".brep"):
        raise Unusable(f"{kind or 'this'} files cannot be opened: export the part as STEP from the program it was made in")
    try:
        found = _solids(import_brep(path) if kind == ".brep" else import_step(path))
    except Exception as err:
        raise Unusable(f"{path.name} cannot be read: {err}") from None
    if not found:
        raise Unusable(f"{path.name} holds no solid, perhaps only surfaces: make it a closed solid and export it again")
    if solid is None and len(found) > 1:
        listed = "; ".join(f"{n}: {' x '.join(f'{c:.1f}' for c in _round(s.bounding_box().size))} mm" for n, s in enumerate(found[:SHOWN], 1))
        raise Unusable(f"{path.name} holds {len(found)} solids; choose one with --solid ({listed})")
    if solid is not None and not 1 <= solid <= len(found):
        raise Unusable(f"{path.name} has solids 1 to {len(found)}")
    return found[(solid or 1) - 1]


def _bores(part) -> tuple[list[dict], int]:
    """Round holes, and the number of other round faces: fillets, bosses and partial rounds."""
    from build123d import GeomType
    rounds: list[dict] = []                     # faces on one axis with one radius, hollow or not
    for f in part.faces().filter_by(GeomType.CYLINDER):
        axis, r = f.axis_of_rotation, f.radius
        d = axis.direction
        if max((d.X, d.Y, d.Z), key=abs) < 0:
            d = -d
        foot = axis.position - d * axis.position.dot(d)         # the axis' point nearest the origin, the same for every face on it
        p = f.position_at(0.5, 0.5)
        hollow = f.normal_at(p).dot(p - (foot + d * p.dot(d))) < 0
        along = [v.center().dot(d) for v in f.vertices()]
        face = (min(along), max(along), f.area)
        for g in rounds:
            if g["hollow"] == hollow and abs(g["r"] - r) < 0.005 and (g["d"] - d).length < 1e-3 and (g["foot"] - foot).length < 0.01:
                g["faces"].append(face)
                break
        else:
            rounds.append({"r": r, "d": d, "foot": foot, "hollow": hollow, "faces": [face]})
    bores, others = [], 0
    for g in rounds:
        runs: list[list[tuple]] = []            # holes one behind the other, as through both walls of a bracket, are separate
        for face in sorted(g["faces"]):
            if runs and face[0] <= max(hi for _, hi, _ in runs[-1]) + 0.01:
                runs[-1].append(face)
            else:
                runs.append([face])
        for run in runs:
            lo, hi = run[0][0], max(hi for _, hi, _ in run)
            around = sum(area for *_, area in run) / max(2 * math.pi * g["r"] * (hi - lo), 1e-9)
            if not g["hollow"] or around < 0.6:
                others += len(run)
                continue
            ends_open = [not part.is_inside(g["foot"] + g["d"] * t) for t in (lo - 0.05, hi + 0.05)]
            bores.append({"diameter_mm": round(2 * g["r"], 3), "length_mm": round(hi - lo, 2), "axis": _round(g["d"], 3),
                          "from": _round(g["foot"] + g["d"] * lo), "to": _round(g["foot"] + g["d"] * hi),
                          "open": ["both ends", "one end", "no end"][ends_open.count(False)]})
    return sorted(bores, key=lambda b: (b["diameter_mm"], b["from"])), others


def _maybe(diameter: float) -> list[str]:
    """What a hole of this size could be for, from the table of fits. A guess to ask the person about."""
    return [c["reference"] for c in json.loads(FITS.read_text())
            if re.search("hole|bore", c["feature"]) and not re.search("horizontal|shaft", c["feature"]) and c["window_mm"][0] <= diameter <= c["window_mm"][1]]


def describe(part) -> dict:
    """What a person would want to know about the shape of a part that rests on z = 0."""
    from build123d import GeomType
    box = part.bounding_box()
    bores, others = _bores(part)
    for b in bores:
        b["maybe_for"] = _maybe(b["diameter_mm"])
    flats = sorted(part.faces().filter_by(GeomType.PLANE), key=lambda f: -f.area)
    surface, middle = Surface(_solids(part)[0]), np.array([box.center().X, box.center().Y, box.center().Z])
    mirrored = {name: np.where(np.arange(3) == k, 2 * middle - surface.points, surface.points) for k, name in enumerate(("YZ", "XZ", "XY"))}
    size = box.size
    return {"size_mm": _round(size), "volume_mm3": round(part.volume, 1), "valid": bool(part.is_valid),
            "symmetric_about_its_middle": sorted(n for n, p in mirrored.items() if surface.matches(p)),
            "holes": bores[:SHOWN], "more_holes": max(0, len(bores) - SHOWN), "other_round_faces": others,
            "largest_flat_faces": [{"area_mm2": round(f.area, 1), "faces": _round(f.normal_at(), 3), "at": _round(f.center())} for f in flats[:6]],
            "on_the_bed_mm2": round(sum(f.area for f in flats if abs(f.center().Z - box.min.Z) < SAME_MM), 1),
            "check_units": min(size.X, size.Y, size.Z) < 0.2 or max(size.X, size.Y, size.Z) < 3 or max(size.X, size.Y, size.Z) > 2000}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start(source: Path, name: str | None, machine, solid: int | None = None) -> dict:
    """Makes a design folder around an existing part, and reports what is in it and whether it can be printed as it is."""
    from build123d import Pos, export_step
    from fab_agent import design
    part = read(source, solid)
    name = re.sub(r"[^a-z0-9]+", "-", (name or source.stem).lower()).strip("-") or "part"
    folder = DESIGNS / name
    if folder.exists() and any(folder.iterdir()):
        raise Unusable(f"{folder} is in use; choose another name with --name")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if solid is None and source.suffix.lower() in (".step", ".stp"):
            shutil.copyfile(source, folder / ORIGINAL)
        else:
            export_step(part, str(folder / ORIGINAL))
        (folder / SEAL).write_text(_sha256(folder / ORIGINAL))
        box = part.bounding_box()
        move = [round(v, 4) + 0.0 for v in (-box.center().X, -box.center().Y, -box.min.Z)]
        (folder / "part.py").write_text(STARTER.format(placement=f"Pos({', '.join(f'{v:g}' for v in move)})", file=ORIGINAL))
        run = design.run_file(folder / "part.py", folder, machine)      # in a process of its own: a damaged file can hang the CAD kernel
        problems = [p for p in design.part_problems(run) if not p.startswith("intent: no design intent")]
        if not run.get("ok"):
            raise Unusable(f"{source.name} cannot be meshed for printing, so a face in it is probably damaged: repair it in the program it "
                           f"was made in and export it again ({problems[0][:200]})")
        try:
            report = describe(Pos(*move) * part)
        except Unusable:
            raise
        except Exception as err:
            raise Unusable(f"{source.name} cannot be measured: {type(err).__name__}: {err}") from None
    except BaseException:
        shutil.rmtree(folder)                   # made just now, so that the repaired file can have the name
        raise
    return {"folder": str(folder), "original": str(folder / ORIGINAL), "part": report,
            "as_it_lies": {"printable": not problems, "problems": problems, "warnings": design.warning_lines(run)},
            "next": "agree with the person what changes and which surfaces must stay as they are, then edit part.py"}


def _places(points: np.ndarray, off: np.ndarray) -> list[dict]:
    """Points that lie close together as one place each: the box around them and the largest distance, worst first."""
    cells, of = np.unique(np.floor(points / 2), axis=0, return_inverse=True)
    pairs = cKDTree(cells).query_pairs(1.8, output_type="ndarray")
    label = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T.reshape(2, -1)), (len(cells),) * 2), directed=False)[1][of.ravel()]
    found = [{"from": [round(float(v), 2) + 0.0 for v in points[label == k].min(axis=0)],
              "to": [round(float(v), 2) + 0.0 for v in points[label == k].max(axis=0)],
              "off_mm": round(float(off[label == k].max()), 2)} for k in np.unique(label)]
    return sorted(found, key=lambda p: -p["off_mm"])


def compare(part, folder: Path, placement, changes) -> dict:
    """Where `part` differs from the original. `problems` is empty when that is only inside the declared areas.

    Every point of either surface must lie on the other one or in an area. Differences up to `SAME_MM` are not seen."""
    from build123d import Location, Pos, Shape
    out: dict = {"areas": [], "problems": []}
    placement = Pos(0, 0, 0) if placement is None else placement
    changes = {} if changes is None else changes
    if not isinstance(placement, Location):
        return out | {"problems": ["`placement` must be a build123d location, such as Pos(0, 0, 5) * Rot(90, 0, 0)"]}
    if not isinstance(changes, dict) or not all(isinstance(a, Shape) and _solids(a) for a in changes.values()):
        return out | {"problems": ["`changes` must map the name of each area to a solid"]}
    if len(_solids(part)) != 1:
        return out | {"problems": ["only a part that is one solid can be compared"]}
    if not (folder / ORIGINAL).is_file() or not (folder / SEAL).is_file() or _sha256(folder / ORIGINAL) != (folder / SEAL).read_text().strip():
        return out | {"problems": [f"{ORIGINAL} is missing or not the file that was imported: run `fab import` again under another name"]}
    try:
        original = _solids(placement * read(folder / ORIGINAL))[0]
    except Unusable as err:
        return out | {"problems": [str(err)]}
    part = _solids(part)[0]
    out["volume_change_mm3"] = round(part.volume - original.volume, 1)
    try:
        old, new = Surface(original), Surface(part)
    except Unusable as err:
        return out | {"problems": [str(err)]}
    points = np.vstack([new.points, old.points])
    off = np.concatenate([old.distance(new.points), new.distance(old.points)])
    is_new = np.arange(len(points)) < len(new.points)
    points, off, is_new = points[off > SAME_MM], off[off > SAME_MM], is_new[off > SAME_MM]
    true = lambda n: _differs(points[n], *((new, old) if is_new[n] else (old, new)))
    open_ = np.ones(len(points), bool)
    for name, area in changes.items():
        hit = np.zeros(len(points), bool)
        for solid in _solids(area):
            hit |= _inside(solid, points)
        sizes = np.linalg.norm(np.cross(old.triangles[:, 1] - old.triangles[:, 0], old.triangles[:, 2] - old.triangles[:, 0]), axis=1)
        sample = old.triangles.mean(axis=1)[np.random.default_rng(0).choice(len(sizes), min(2000, len(sizes)), p=sizes / sizes.sum())]
        covered = np.zeros(len(sample), bool)
        for solid in _solids(area):
            covered |= _inside(solid, sample)
        box = area.bounding_box()
        out["areas"].append({"name": str(name), "from": _round(box.min), "to": _round(box.max), "share_of_surface": round(float(covered.mean()), 3)})
        changed = np.array([n for n in np.flatnonzero(hit) if off[n] > 5 * SAME_MM or true(n) > SAME_MM], dtype=int)
        if not len(changed):
            out["problems"].append(f"nothing changed in the declared area {str(name)!r}")
        else:
            a, b = points[changed].min(axis=0), points[changed].max(axis=0)
            kept = sample[covered]                  # the original's surface that this area exempts from the comparison
            if ((kept < a - SPARE_MM) | (kept > b + SPARE_MM)).any():
                out["problems"].append(f"the declared area {str(name)!r} reaches more than {SPARE_MM:g} mm past its change, which lies between "
                                       f"{[round(float(v), 2) for v in a]} and {[round(float(v), 2) for v in b]}: make it smaller, or several areas")
        open_ &= ~hit
    for n in np.flatnonzero(open_ & (off <= 5 * SAME_MM)):         # so near that it may only be the triangles
        off[n] = true(n)
    open_ &= off > SAME_MM
    if open_.any():
        places = _places(points[open_], off[open_])
        out["problems"] += [f"different outside the declared areas: between {p['from']} and {p['to']}, by up to {p['off_mm']:g} mm" for p in places[:SHOWN]]
        if len(places) > SHOWN:
            out["problems"].append(f"and at {len(places) - SHOWN} more places")
    return out


def export_placed(folder: Path, placement, path: Path) -> bool:
    """Writes the original, laid on the bed by `placement`, to `path`, so that it can be shown without running the design's
    script again. False when the original is not the sealed file or `placement` is not a location."""
    from build123d import Location, Pos, export_step
    placement = Pos(0, 0, 0) if placement is None else placement
    if not isinstance(placement, Location) or not (folder / ORIGINAL).is_file() or not (folder / SEAL).is_file():
        return False
    if _sha256(folder / ORIGINAL) != (folder / SEAL).read_text().strip():
        return False
    try:
        export_step(_solids(placement * read(folder / ORIGINAL))[0], str(path))
    except (Unusable, IndexError):
        return False
    return path.is_file()


def warnings(comparison: dict | None) -> list[str]:
    """Declared areas so large that they prove little, for the person to judge."""
    return [f"large_change: the area {a['name']!r} covers {a['share_of_surface']:.0%} of the original, where nothing was checked to have stayed the same"
            for a in (comparison or {}).get("areas", []) if a["share_of_surface"] > 0.3]
