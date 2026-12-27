"""Checks of a built asset against posed pictures and two scans of the real object.

  python -m fab_agent.simasset.viewcheck FOLDER      (`fab simasset views FOLDER`: the same measurements, written as the
                                                      contact sheets and views/report.json, with no pass or fail on the checks)

Nothing here asks a person or a model to judge: every number comes from geometry and from the pictures. Everything about the
object (which scan points belong to it, where the floor is) is found in the scan frame, never from the asset, so the asset's frame,
its mesh and part names, its box and its stated pose do not change a verdict. The asset is first aligned rigidly to the scan from
the asset standing on the scan's floor in each of its axis directions (`align`, only the start), then its pose and scale are
fitted to the pictures (`posed`).
Then:

- view_alignment: the fitted scale is within the declared uncertainty of the scan's size plus three standard errors of the fit, and no principal axis is stretched
  beyond the position error floor over half the diagonal of the object's box (not run when too few azimuth sectors remain to judge it).
- view_depth: the surface of the model and the surface the two scans show explain each other, both ways, everywhere (`evidence`): every
  patch of scan surface on the object lies on an opaque surface of the model (else missing), and every patch of the model's opaque
  surface that can be seen from outside lies on scan surface (else extra when the pictures look through it, else unproven). Fails for
  a missing or an extra patch.
- view_position: the displacement of every cell that the pictures prove, from registering the coloured render to each picture.
- view_extra: structure the model has and the pictures do not; a see-through part that views.json does not declare fails it.
- view_missing: structure the pictures have that the model's colours and normals cannot explain, fixed to the surface; declared
  exceptions are listed and capped.
- view_coverage: passes only with no unproven patch (outside surface of the model that no scan shows) and no scan surface beside the object that is not joined to it; else not_run with the largest patches, each with its part, area, place, why and the
  direction to photograph it from.
- view_clear: passes without see-through parts; else not_run naming each part and the scan surface on it, because only a person can accept that a part is clear.
- held_out_photo (in `check`): the photo that no scan used registers against the fitted asset.

A check whose error floor is not finite or above `posed.CEILING_REL` of the object's size is not run. Any exception inside the
analysis is reported as an error on every check from view_alignment to view_missing; view_coverage and view_clear are always in the report.

Numpy, scipy and opencv; the renders are made by `raster`, so no GPU is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fab_agent.simasset import align, posed, raster, scan as scanmod, scene as scenemod, schema, views as V
from fab_agent.simasset import evidence as surfaces

# ---- limits (docs/sim-assets.md, Views) ----
IGNORE_MAX_FRACTION = 0.10  # declared ignore regions: at most this part of the object's picture area, per view and in total
BLACK_LEVEL, SATURATED_LEVEL = 8, 247  # of 255: pixels at or beyond these carry no gradient
MAX_BLACK_SHARE = MAX_SATURATED_SHARE = 0.5  # of the object's pixels in a usable picture
MIN_CONTRAST = 30  # grey levels between the 5th and the 95th percentile of the object's pixels
MIN_OBJECT_PX = 2500
MIN_VIEWS = 8  # usable pictures that made a scan
MIN_DIRECTIONS = 6  # viewing-direction bins (azimuth and elevation) with a usable picture
MIN_MEASURE_VIEWS = 3  # fewer usable pictures that made a scan are not measured at all
MIN_CHECK_SHARE = 0.25  # a picture check (position, extra, missing) that judged less than this part of the cells the pictures saw says nothing about
#                         the asset: it is not_run, unless it has located a failing cluster
MAX_RELATIVE_UNCERTAINTY = 0.05  # above this the scan's size is not known well enough to judge sizes
HELD_OUT_MIN_OBSERVATIONS = 30  # places of the held-out photo that must register for it to be judged; fewer is not_run
STRETCH_SIGMAS = 3.0
SCALE_SIGMAS = 3.0  # standard errors of the fitted scale added to the declared uncertainty of the scan's size
SCALE_RESOLUTION_PIXELS = 0.25  # the standard error of the fitted scale is at least this many pixels over half the object's size
AZIMUTH_BINS, ELEVATION_EDGES_DEG = 12, (-90, -10, 15, 40, 65, 90)
REPORT_CLUSTERS = 30  # clusters listed per check, largest first

CHECKS = ("view_alignment", "view_depth", "view_position", "view_extra", "view_missing")
PICTURE_CHECKS = (*CHECKS, "view_coverage", "view_clear")
CHANNEL_CHECK = {"position": "view_position", "extra": "view_extra", "missing": "view_missing"}
NO_VIEWS = "no posed views"
SIZE_UNKNOWN = "size not known well enough: the scale uncertainty is over {:.0%}"


@dataclass
class Study:
    folder: Path
    scene: raster.Scene
    vs: V.ViewSet
    bounds: tuple[np.ndarray, np.ndarray]
    notes: list[str] = field(default_factory=list)


def make_study(folder: Path, scene: raster.Scene | None = None, vs: V.ViewSet | None = None) -> Study:
    vs = vs or V.load(folder)
    scene = scene or scenemod.load(folder)
    return Study(Path(folder), scene, vs, (scene.vertices.min(axis=0), scene.vertices.max(axis=0)))


# ---------------------------------------------------------------- alignment: the start of the fit

def align_asset(st: Study) -> dict:
    """Multi-start ICP of the asset to the object's scan points: the start of the fit to the pictures. `status` is `ok`, `not_run`
    (nothing to align to) or `poor` (`problems` says why the fit cannot be trusted)."""
    vs = st.vs
    start = vs.pose if vs.pose is not None else (np.eye(3), np.zeros(3))
    out = {"start_pose": None if vs.pose is None else {"R": start[0].tolist(), "t_m": start[1].tolist()}}
    if vs.scan is None:
        return {**out, "status": "not_run", "reason": vs.scan_reason or "views.json has no scan", "R": start[0], "t": start[1]}
    opaque = [(st.scene.vertices, st.scene.triangles[st.scene.part == i]) for i in range(len(st.scene.names)) if st.scene.opaque[i]]
    if not opaque:
        return {**out, "status": "not_run", "reason": "every part of the asset is see-through", "R": start[0], "t": start[1]}
    samples, normals = align.asset_samples(opaque)
    o = vs.scan
    tolerance = posed.CEILING_REL * o.size_m
    res = align.align(samples, normals, o.points, vs.scans[0].normals[o.index], vs.pose, o.up, o.size_m, float(np.median(o.points @ o.up - o.height)))
    res["problems"] = align.judge(res, tolerance)
    res["tolerance_m"] = tolerance
    res["status"] = "poor" if res["problems"] else "ok"
    return {**out, **res}


# ---------------------------------------------------------------- the pictures

@dataclass
class ViewWork:
    view: V.View
    rgb: np.ndarray
    gray: np.ndarray
    cam_s: raster.Camera  # in the scan frame (metres), at the picture's size
    factor: float
    ignore: np.ndarray | None
    ignore_boxes: list[dict]
    group: int  # 0 or 1 for the scan made from it, -1 for neither
    mask: np.ndarray | None = None  # the asset's silhouette at the start pose
    quality: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.quality.get("usable", False)


def picture_quality(gray: np.ndarray, obj: np.ndarray) -> dict:
    """Is the picture usable over the object: not mostly black, not mostly saturated, with contrast above the 8-bit noise."""
    if obj.sum() < MIN_OBJECT_PX:
        return {"usable": False, "reason": "the object covers too little of the picture", "object_px": int(obj.sum())}
    lum = gray[obj] * 255.0
    black, sat = float((lum <= BLACK_LEVEL).mean()), float((lum >= SATURATED_LEVEL).mean())
    contrast = float(np.percentile(lum, 95) - np.percentile(lum, 5))
    reasons = []
    if black > MAX_BLACK_SHARE:
        reasons.append(f"{black:.0%} of the object is black")
    if sat > MAX_SATURATED_SHARE:
        reasons.append(f"{sat:.0%} of the object is saturated")
    if contrast < MIN_CONTRAST:
        reasons.append(f"the contrast over the object is {contrast:.0f} grey levels, under {MIN_CONTRAST}")
    return {"usable": not reasons, "reason": "; ".join(reasons), "black_share": black, "saturated_share": sat, "contrast_levels": contrast,
            "object_px": int(obj.sum())}


def prepare_pictures(st: Study, start_pose, workers: int) -> list[ViewWork]:
    """Every picture, undistorted and reduced, with its camera in the scan frame, its ignore mask, the asset's silhouette at the start
    pose and its quality. `group` is the scan a picture made (with one scan, 0 or 1 by alternation), -1 for none."""
    vs = st.vs
    group = {}
    for k, s in enumerate(vs.scans):
        for j, i in enumerate(s.views):
            group[i] = j % 2 if len(vs.scans) == 1 else k  # one scan: its pictures alternate, so that two disjoint sets still exist
    works = []
    for v in vs.views:
        rgb, factor, full = V.read_picture(v)
        cam = V.camera_for(v, vs, (np.eye(3), np.zeros(3)), full, factor)
        cam = raster.Camera(cam.K, cam.R, cam.t, (rgb.shape[1], rgb.shape[0]))
        boxes = [g for g in vs.ignore if g["view"] == v.id]
        ignore = None
        if boxes:
            ignore = np.zeros(rgb.shape[:2], bool)
            for g in boxes:
                u0, v0, u1, v1 = np.array(g["box"], float) * factor
                ignore[max(0, int(math.floor(v0))):max(0, int(math.ceil(v1))), max(0, int(math.floor(u0))):max(0, int(math.ceil(u1)))] = True
        works.append(ViewWork(v, rgb, V.gray(rgb), cam, factor, ignore, boxes, group.get(v.id, -1)))
    placed = st.scene.transformed(*start_pose)
    rend = posed.render_all(placed, [w.cam_s for w in works], workers)
    for w, (_, tri) in zip(works, rend):
        w.mask = tri >= 0
        w.quality = picture_quality(w.gray, w.mask & ~(w.ignore if w.ignore is not None else np.zeros_like(w.mask)))
    return works


def ignore_report(works: list[ViewWork]) -> dict:
    """Declared ignore regions, their reasons, and the area they take of the asset's silhouette, per view and in total."""
    per, tot_obj, tot_ign = [], 0, 0
    for w in works:
        obj = int(w.mask.sum())
        ign = int((w.ignore & w.mask).sum()) if w.ignore is not None else 0
        tot_obj += obj
        tot_ign += ign
        if w.ignore_boxes:
            per.append({"view": w.view.id, "fraction": ign / max(obj, 1), "regions": [{"box": g["box"], "reason": g["reason"]} for g in w.ignore_boxes]})
    total = tot_ign / max(tot_obj, 1)
    over = [p["view"] for p in per if p["fraction"] > IGNORE_MAX_FRACTION]
    return {"limit": IGNORE_MAX_FRACTION, "total_fraction": total, "views": per, "views_over_limit": over, "ok": total <= IGNORE_MAX_FRACTION and not over}


def view_direction(w: ViewWork, centre: np.ndarray, up: np.ndarray) -> tuple[float, float]:
    """(azimuth, elevation) in degrees of the camera about `centre`, in the floor frame of the scan."""
    c = w.cam_s.centre - centre
    return scanmod.azimuth_deg(w.cam_s.centre, centre, up), math.degrees(math.asin(float(np.clip(c @ up / np.linalg.norm(c), -1, 1))))


def _direction_bin(az: float, el: float) -> tuple[int, int]:
    return int((az % 360) // (360 / AZIMUTH_BINS)) % AZIMUTH_BINS, min(int(np.searchsorted(ELEVATION_EDGES_DEG, el, side="right")) - 1, len(ELEVATION_EDGES_DEG) - 2)


def evidence(st: Study, works: list[ViewWork]) -> dict:
    """The evidence floors, counted over the pictures that made a scan and are usable (the pictures that fit), and the viewing
    directions they cover."""
    o = st.vs.scan
    centre, up = (o.centre if o is not None else st.vs.centre_m), st.vs.up
    fitted = [w for w in works if w.group >= 0]
    usable = [w for w in fitted if w.usable]
    bins = set(_direction_bin(*view_direction(w, centre, up)) for w in usable)
    reasons = []
    if len(usable) < MIN_VIEWS:
        reasons.append(f"{len(usable)} usable pictures made a scan, fewer than {MIN_VIEWS}")
    if len(bins) < MIN_DIRECTIONS:
        reasons.append(f"the usable pictures cover {len(bins)} viewing directions, fewer than {MIN_DIRECTIONS}")
    empty = []
    for g in (0, 1):
        if not any(w.group == g for w in usable):
            empty.append(f"no usable picture made scan {g}" if len(st.vs.scans) > 1 else f"no usable picture in half {g} of the scan's pictures")
    reasons += empty
    return {"views": len(works), "fitted_views": len(fitted), "usable_views": len(usable), "min_views": MIN_VIEWS, "directions": len(bins),
            "min_directions": MIN_DIRECTIONS, "reasons": reasons, "empty_sets": empty,
            "unusable": [{"view": w.view.id, "reason": w.quality.get("reason")} for w in fitted if not w.usable][:20],
            "unusable_count": int(len(fitted) - len(usable))}


# ---------------------------------------------------------------- the measurement and its clusters

def _part_names(scene: raster.Scene, parts: np.ndarray, n: int = 3) -> tuple[str, dict]:
    count = np.bincount(parts, minlength=len(scene.names))
    order = np.argsort(-count)
    return scene.names[int(order[0])], {scene.names[int(i)]: int(count[i]) for i in order[:n] if count[i]}


def _cluster_list(st: Study, m: posed.Measurement, channel: str, flags: np.ndarray) -> list[dict]:
    """The clusters (at least `posed.CLUSTER_MIN_CELLS` cells) of failing cells of one channel, largest first, with place and size."""
    pl = m.placed
    scene = st.scene
    out = []
    radius = posed.CLUSTER_RADIUS_CELLS * m.cell
    for ids in [np.nonzero(flags)[0]]:
        for q in posed.clusters(m.p, ids, radius):
            if len(q) < posed.CLUSTER_MIN_CELLS:
                continue
            ctr = m.p[q].mean(axis=0)
            part, parts = _part_names(scene, m.part[q])
            c = {"cells": int(len(q)), "area_cm2": float(len(q) * m.cell ** 2 * 1e4), "centre_scan_m": ctr.tolist(),
                 "centre_asset_m": pl.to_asset(ctr).tolist(), "part": part, "parts": parts, "cell_ids": q}
            box = pl.to_asset(m.p[q]) * 1e3
            c["bbox_asset_mm"] = {"min": box.min(axis=0).tolist(), "max": box.max(axis=0).tolist(), "cell_edge": m.cell * 1e3 / pl.k}
            nrm = pl.R.T @ m.n[q].mean(axis=0)
            nrm /= np.linalg.norm(nrm)
            c["normal_asset"] = nrm.tolist()
            if channel == "position":
                v = np.median(m.displacement[q], axis=0) * 1e-3
                move = (pl.R.T @ v) / pl.k
                c["move_mm_asset"] = (move * 1e3).tolist()
                c["signed_mm"] = float(np.median(np.einsum("ij,ij->i", m.displacement[q], m.n[q])))
                c["direction"] = "the pictures show the surface displaced from the asset's by move_mm_asset (the asset has to move that way)"
            elif channel == "extra":
                c["best_correlation"] = float(np.nanmedian(m.value["extra"][q]))
                c["direction"] = "the asset has contrast here that no picture shows (an extra part, an extra mark or a wrong colour)"
            else:
                c["unexplained_contrast"] = float(np.nanmedian(m.value["missing"][q]))
                c["direction"] = "the pictures show structure here that the asset's colours and normals cannot explain (a missing part or mark)"
            ids_obs = np.isin(m.O[:, 0], q)
            c["pictures"] = int(len(np.unique(m.O[ids_obs, 8]))) if ids_obs.any() else 0
            out.append(c)
    out.sort(key=lambda c: -c["cells"])
    return out


def _exceptions(st: Study, m: posed.Measurement) -> tuple[list[dict], np.ndarray]:
    """The declared exceptions with the cells in them, and a mask over the measured cells that lie in any of them."""
    pa = m.placed.to_asset(m.p)
    inside = np.zeros(len(m.p), bool)
    listed = []
    for g in st.vs.exceptions:
        b = np.array(g["box_m"], float)
        k = np.all((pa >= b[:3]) & (pa <= b[3:]), axis=1)
        inside |= k
        listed.append({"box_m": g["box_m"], "reason": g["reason"], "cells": int(k.sum()), "area_cm2": float(k.sum() * m.cell ** 2 * 1e4),
                       "failing_cells": int((k & m.failed["missing"]).sum())})
    return listed, inside


def _jsonable_clusters(cl: list[dict]) -> list[dict]:
    return [{k: v for k, v in c.items() if k != "cell_ids"} for c in cl[:REPORT_CLUSTERS]]


def next_views(st: Study, works: list[ViewWork]) -> dict:
    """The viewing directions without a usable picture."""
    o = st.vs.scan
    have = set(_direction_bin(*view_direction(w, o.centre, st.vs.up)) for w in works if w.usable)
    missing = [f"azimuth {a * 360 // AZIMUTH_BINS} to {(a + 1) * 360 // AZIMUTH_BINS} degrees, elevation {ELEVATION_EDGES_DEG[e]} to {ELEVATION_EDGES_DEG[e + 1]} degrees"
               for a in range(AZIMUTH_BINS) for e in range(len(ELEVATION_EDGES_DEG) - 1) if (a, e) not in have]
    return {"directions_without_a_usable_picture": missing}


CELL_FIELDS = {
    "centre_mm": "place of the cell on the asset's surface: asset frame, millimetres",
    "normal": "outward unit normal of the cell: asset frame",
    "part": "the asset's part (geom name) the cell lies on",
    "displacement_mm": "the way the asset has to move to meet the pictures: asset frame, millimetres; null where position was not judged",
    "displacement_half_width_mm": "half width of the displacement (millimetres); null where position was not judged",
    "extra": "best correlation of the asset's contrast with a picture near the cell, null where extra was not judged",
    "missing": "contrast the asset's colours and normals cannot explain, null where missing was not judged",
    "judged": "per check, whether the cell was judged",
    "failing": "per check, whether the cell failed",
}
SAMPLE_FIELDS = {
    "centre_mm": "place of the sample on the asset's outside opaque surface: asset frame, millimetres",
    "normal": "outward unit normal: asset frame",
    "part": "the asset's part (geom name)",
    "distance_mm": "distance to the surface the two scans show, in millimetres of the asset's scale",
    "proven": "whether that distance is within the error floor: a scan shows this surface",
}
MISSING_FIELDS = {
    "centre_mm": "place of an element of the surface both scans show on the object that no opaque part of the asset explains: asset frame, millimetres",
    "normal": "unit normal of the element: asset frame",
    "distance_mm": "distance to the asset's opaque surface, in millimetres of the asset's scale",
}


def cells_report(result: dict) -> dict | None:
    """Every measured surface cell with what the pictures measured there, the samples of the asset's outside surface with their distance to
    the scans' surface, and the elements of the scans' surface that the asset lacks, for correcting the asset. Every length is millimetres
    of the asset's scale and every vector is in the asset frame; a value that was not judged is null. None when nothing was measured."""
    if not result.get("measured"):
        return None
    internal = result["_internal"]
    st, m, failed = internal["study"], internal["measurement"], internal["failed"]
    pl = m.placed
    centre = pl.to_asset(m.p) * 1e3
    normal = m.n @ pl.R
    move = (m.displacement @ pl.R) / pl.k

    def num(x, ok=True):
        return None if not ok or not np.isfinite(x) else round(float(x), 3)

    cells = []
    for i in range(len(m.p)):
        jp, je, jm = (bool(m.judged[c][i]) for c in ("position", "extra", "missing"))
        cells.append({
            "centre_mm": [round(float(x), 2) for x in centre[i]], "normal": [round(float(x), 3) for x in normal[i]], "part": st.scene.names[int(m.part[i])],
            "displacement_mm": [round(float(x), 2) for x in move[i]] if jp else None, "displacement_half_width_mm": num(m.position_half[i], jp),
            "extra": num(m.value["extra"][i], je), "missing": num(m.value["missing"][i], jm),
            "judged": {ch: bool(m.judged[ch][i]) for ch in m.judged}, "failing": {ch: bool(failed[ch][i]) for ch in failed}})
    out = {"frame": "asset", "unit": "millimetres", "fields": CELL_FIELDS, "cell_edge_mm": m.cell * 1e3 / pl.k, "count": len(cells), "cells": cells}
    s = internal.get("surface")
    if s is not None and s.floor["usable"]:
        k = 1 / pl.k
        sp, sn = pl.to_asset(s.p) * 1e3, s.n @ pl.R
        samples = [{"centre_mm": [round(float(x), 2) for x in sp[i]], "normal": [round(float(x), 3) for x in sn[i]], "part": st.scene.names[int(s.part[i])],
                    "distance_mm": round(float(s.model_mm[i] * k), 3), "proven": bool(s.good[i])} for i in range(len(s.p))]
        e = s.missing_elements
        mp, mn = pl.to_asset(s.E.p[e]) * 1e3, s.E.n[e] @ pl.R
        lacking = [{"centre_mm": [round(float(x), 2) for x in mp[i]], "normal": [round(float(x), 3) for x in mn[i]],
                    "distance_mm": round(float(s.missing_mm[e[i]] * k), 3)} for i in range(len(e))]
        out.update({"sample_fields": SAMPLE_FIELDS, "samples": samples, "missing_fields": MISSING_FIELDS, "missing_elements": lacking})
    return out


def write_reports(folder: Path, result: dict) -> list[str]:
    """Write build/views/report.json and, when something was measured, build/views/cells.json; returns the files written."""
    out = Path(folder) / "build" / "views"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(public(result), indent=2, default=plain))
    files = ["build/views/report.json"]
    cells = cells_report(result)
    if cells is not None:
        (out / "cells.json").write_text(json.dumps(cells, default=plain))
        files.append("build/views/cells.json")
    elif (out / "cells.json").exists():
        (out / "cells.json").unlink()
    return files


def plain(o):
    """`json.dumps(default=plain)`: numpy numbers and arrays as Python ones."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def public(result: dict) -> dict:
    """The result without the working data kept for the sheets."""
    return {k: v for k, v in result.items() if k != "_internal"}


def see_through_report(scene: raster.Scene, declared: list[dict]) -> dict:
    """The see-through parts of the asset: the ones views.json declares with their area (square metres, asset frame), the ones it does
    not, declared names that are no part of the asset, and the area of all of them."""
    area = scene.part_areas()
    names = [n for n, op in zip(scene.names, scene.opaque) if not op]
    reasons = {g["part"]: g["reason"] for g in declared}
    return {"declared": [{"part": n, "reason": reasons[n], "area_m2": float(area[scene.names.index(n)])} for n in names if n in reasons],
            "undeclared": [n for n in names if n not in reasons], "unknown": sorted(set(reasons) - set(names)),
            "area_m2": float(sum(area[scene.names.index(n)] for n in names))}


OUTPUT_FILES = ("report.json", "cells.json", "sheet_overview.png")


def clear_outputs(folder: Path) -> None:
    """Delete the files an earlier analysis of `folder` wrote to build/views/ (only the names this module writes), so that none of them is
    taken for the result of this one."""
    out = Path(folder) / "build" / "views"
    for name in OUTPUT_FILES:
        (out / name).unlink(missing_ok=True)
    for pattern in ("cluster_*.png", "clear_*.png"):
        for old in out.glob(pattern):
            old.unlink()


def analyse(folder: Path, st: Study | None = None, sheets: bool = True, workers: int | None = None) -> dict:
    """All measurements for a folder with views.json. Anything that goes wrong inside is returned as `{"error": ...}`."""
    folder = Path(folder)
    clear_outputs(folder)
    try:
        return _analyse(folder, st, sheets, workers)
    except Exception as err:
        text = f"{type(err).__name__}: {err}"
        for shown in (str(folder.resolve()), str(folder)):
            text = text.replace(shown + "/", "").replace(shown, ".")
        return {"error": text}


def _not_measured(result: dict, reason: str, internal: dict, timing: dict) -> dict:
    result.update({"measured": False, "reason": reason, "_internal": internal, "timing_s": timing})
    return result


def _analyse(folder: Path, st: Study | None, sheets: bool, workers: int | None) -> dict:
    vs = st.vs if st is not None else V.load(folder)
    if vs.problems:
        return {"problems": vs.problems}
    st = st or make_study(folder, vs=vs)
    workers = workers or posed.workers_default()
    clock = [time.perf_counter()]
    timing = {}

    def lap(name):
        now = time.perf_counter()
        timing[name] = round(now - clock[0], 2)
        clock[0] = now

    result = {"scan_uncertainty": vs.scale_uncertainty, "scan": None, "shared_pictures": vs.shared_views,
              "see_through": see_through_report(st.scene, vs.see_through)}
    internal = {"study": st}
    if vs.scan is None:
        result["alignment"] = {"status": "not_run", "reason": vs.scan_reason or "views.json has no scan"}
        result["evidence"] = {"reasons": [result["alignment"]["reason"]], "usable_views": 0}
        return _not_measured(result, result["alignment"]["reason"], internal, timing)
    o = vs.scan
    result["scan"] = {"object_points": int(len(o.points)), "sigma_m": o.sigma_m, "floor_margin_m": o.margin_m, "floor_points_left_out": o.floor_fringe, "spacing_m": o.spacing_m,
                      "size_m": o.size_m, "scans": len(vs.scans), "notes": o.problems}
    ali = align_asset(st)
    lap("alignment_start")
    start = (ali["R"], ali["t"]) if "R" in ali else None
    result["alignment"] = {k: v for k, v in ali.items() if k not in ("R", "t")}
    if ali["status"] != "ok":
        return _not_measured(result, ali.get("reason") or "; ".join(ali["problems"]), internal, timing)
    works = prepare_pictures(st, start, workers)
    lap("pictures")
    ev = evidence(st, works)
    result["evidence"] = ev
    result["ignore"] = ignore_report(works)
    internal["works"] = works
    fitted = [w for w in works if w.group >= 0 and w.usable]
    if len(fitted) < MIN_MEASURE_VIEWS or ev["empty_sets"]:
        return _not_measured(result, "; ".join(ev["reasons"]) or "no usable picture made a scan", internal, timing)
    pics = [posed.Picture(w.view.id, w.gray, w.cam_s, w.group, w.ignore) for w in works if w.usable]
    see = result["see_through"]
    if st.scene.opaque.all():
        clear = 0.0
    elif vs.clear_thickness_mm is not None:
        clear = vs.clear_thickness_mm
    else:
        clear = schema.MAX_CLEAR_MM
        result["clear_thickness_note"] = (f"the asset has see-through parts and views.json declares no `clear` thickness: {clear:g} mm, the most it may declare, "
                                          "is used for the refraction")
    result["clear_thickness_mm"] = clear
    scans = [(s.points * vs.m_per_unit, s.normals) for s in vs.scans]
    m = posed.measure(st.scene, start, pics, vs.up, o.size_m, clear, workers, floor=(o.up, float(o.up @ o.centre)),
                     object_points=o.points, object_spacing_m=o.spacing_m)
    lap("measure")
    result["floor_picture"] = {"used": bool(m.floor_picture), **m.floor_picture}
    n = len(m.p)
    exc, inside = _exceptions(st, m)
    failed = dict(m.failed)
    failed["missing"] = m.failed["missing"] & ~inside
    judged = {ch: m.judged[ch].copy() for ch in m.judged}
    judged["missing"] &= ~inside
    clusters = {ch: _cluster_list(st, m, ch, failed[ch]) for ch in CHANNEL_CHECK}
    surface = None
    if len(scans) < 2:
        result["surface_reason"] = "only one scan: the scans' surface cannot be told from the scan's own noise"
    elif vs.shared_views:
        result["surface_reason"] = f"the two scans share {len(vs.shared_views)} pictures (for example {vs.shared_views[0]}): they are not independent"
    else:
        fit = [p for p in pics if p.group >= 0]
        surface = surfaces.compare(m.placed.scene_in_scan(), scans, o, [p.cam for p in fit], [p.gray for p in fit], clear, m.floors["position"]["pixel_mm"] * 1e-3,
                                   o.size_m, workers)
        result["surface"] = surface_report(st, m, surface, vs.up)
        lap("surface")
    cell, area, half = m.cell, m.cell ** 2, o.size_m / 2
    pos = m.floors["position"]
    limit = pos["T_mm"] * 1e-3 / half if pos["usable"] else float("nan")
    sd = m.stretch
    ratio = sd["size_ratio"] / sd["mean_ratio"]
    stretch_judged = bool(pos["usable"] and sd["judged"])
    worst = np.abs(ratio - 1) - STRETCH_SIGMAS * sd["se"]
    stretch = [{"axis_asset": (m.placed.R.T @ sd["axes"][i]).tolist(), "size_ratio": float(sd["size_ratio"][i]), "relative_to_mean": float(ratio[i] - 1),
                "standard_error": float(sd["se"][i]), "fails": bool(stretch_judged and worst[i] > limit)} for i in range(3)]
    scale_se = max(0.0 if math.isnan(sd["scale_se"]) else sd["scale_se"], SCALE_RESOLUTION_PIXELS * m.floors["position"]["pixel_mm"] * 1e-3 / half)
    scale_limit = vs.scale_uncertainty + SCALE_SIGMAS * scale_se
    if "surface" in result:
        result["surface"]["smallest_provable_defect"]["size_error_mm"] = scale_limit * o.size_m * 1e3
    result["alignment"].update({"pose": {"R": m.placed.R.tolist(), "t_m": m.placed.t.tolist(), "scale": float(m.placed.k)}, "scale": float(m.placed.k),
                                "scale_uncertainty": vs.scale_uncertainty, "scale_source": vs.scale_source, "scale_error": float(m.placed.k - 1),
                                "scale_standard_error": scale_se, "scale_jackknife_error": sd["scale_se"],
                                "scale_limit": scale_limit, "scale_ok": bool(abs(m.placed.k - 1) <= scale_limit),
                                "stretch": stretch, "stretch_judged": stretch_judged, "stretch_sectors": sd["sectors"], "stretch_limit": limit,
                                "stretch_limit_derivation": "position error floor over half the diagonal of the object's box",
                                "steps": m.pose_steps, "observations": int(len(m.O)), "judged_share": float(judged["position"].mean())})
    result["error_floor"] = {**m.floors, "ceiling_rel": posed.CEILING_REL}
    result["cells"] = {"count": n, "edge_m": cell, "area_m2": n * area, "judged": {ch: float(judged[ch].mean()) for ch in judged},
                       "min_check_share": MIN_CHECK_SHARE, "failing": {ch: int(failed[ch].sum()) for ch in failed},
                       "pictures_fitted": m.fit_count, "window_mm": posed.WINDOW_CELLS * cell * 1e3}
    result["faint_pattern"] = {"contrast": [posed.PATTERN_MIN, posed.MODEL_CONTRAST], "share": float(m.value["faint"].mean()),
                               "parts": sorted({st.scene.names[int(k)] for k in m.part[m.value["faint"]]})}
    result["clusters"] = {ch: _jsonable_clusters(c) for ch, c in clusters.items()}
    result["cluster_counts"] = {ch: len(c) for ch, c in clusters.items()}
    share = float(inside.mean())
    result["exceptions"] = {"listed": exc, "area_share": share, "limit": posed.EXCEPTION_MAX_SHARE, "ok": share <= posed.EXCEPTION_MAX_SHARE}
    result["coverage"] = next_views(st, works)
    result["held_out_pictures"] = m.extra_pictures
    result["measured"] = True
    internal.update({"measurement": m, "clusters": clusters, "failed": failed, "pics": pics, "surface": surface})
    result["_internal"] = internal
    if sheets:
        from fab_agent.simasset import sheets as sheets_module
        result["sheets"] = sheets_module.write(st, result, Path(folder) / "build" / "views")
        lap("sheets")
    result["timing_s"] = timing
    result["peak_rss_mb"] = {"process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                             "largest_worker": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024}
    return result


# ---------------------------------------------------------------- the two surfaces

PHOTOGRAPH_FRAME = "azimuth: degrees counterclockwise seen from above, zero along `azimuth_zero_asset`; elevation: degrees above the floor plane"
MIN_NORMAL_MEAN = 0.3  # a patch whose unit normals average to less than this faces no one way: it has no direction to photograph from


def photograph_from(normals: np.ndarray, centre: np.ndarray, up: np.ndarray) -> dict | None:
    """The azimuth and elevation (degrees, scan frame) to photograph a patch from, along the mean of its normals; None when they cancel.
    A patch that faces down is photographed from the height of the floor: the object stands on it, so no camera is lower."""
    mean = normals.mean(axis=0)
    length = float(np.linalg.norm(mean))
    if length < MIN_NORMAL_MEAN:
        return None
    mean /= length
    return {"azimuth_deg": scanmod.azimuth_deg(centre + mean, centre, up), "elevation_deg": math.degrees(math.asin(float(np.clip(mean @ up, 0, 1))))}


def surface_report(st: Study, m: posed.Measurement, s, up: np.ndarray) -> dict:
    """The comparison of the asset's surface with the scans' (`evidence.compare`) in the asset's frame: what the asset lacks (missing), what
    it adds (extra), what no scan proves (unproven, with the patches that have scan surface right under them first), scan surface beside the object, and the
    see-through parts with the scan surface on them."""
    pl = m.placed
    out = {"error_floor": s.floor, "smallest_provable_defect": s.smallest, "scan_spread_mm": s.E.spread * 1e3, "element_mm": s.E.edge * 1e3,
           "scan_area_cm2": float(s.E.area[s.E.object].sum() * 1e4)}
    if not s.floor["usable"]:
        return out
    names = st.scene.names

    def row(p, n, area, q, **more):
        box = pl.to_asset(p[q]) * 1e3
        return {"area_cm2": float(area[q].sum() * 1e4), "centre_asset_m": pl.to_asset(p[q].mean(0)).tolist(),
                "bbox_asset_mm": {"min": box.min(0).tolist(), "max": box.max(0).tolist()}, "normal_asset": (pl.R.T @ n[q].mean(0)).tolist(), **more}

    def part(ids):
        return names[int(np.bincount(ids, minlength=len(names)).argmax())]

    photo = lambda p, n, q: photograph_from(n[q], p[q].mean(0), up)
    out["missing"] = [row(s.E.p, s.E.n, s.E.area, q, distance_mm=float(np.median(s.missing_mm[q])), part=part(s.missing_part[q]),
                          photograph_from=photo(s.E.p, s.E.n, q)) for q in s.missing]
    out["beside"] = [row(s.E.p, s.E.n, s.E.area, q, photograph_from=photo(s.E.p, s.E.n, q)) for q in s.beside]
    out["extra"] = [row(s.p, s.n, s.area, q, part=part(s.part[q]), distance_mm=float(np.median(s.model_mm[q]))) for q in s.extra]
    out["overruled"] = [row(s.E.p, s.E.n, s.E.area, q, distance_mm=said["distance_mm"], part=part(s.missing_part[q]), pictures=said["pictures"], bins_decided=said["bins_decided"],
                            weight_for_model=said["weight_for_model"], why=said["why"]) for q, said in sorted(s.overruled, key=lambda x: -s.E.area[x[0]].sum())]
    out["overruled_total"] = {"pieces": len(s.overruled), "area_cm2": float(sum(s.E.area[q].sum() for q, _ in s.overruled)) * 1e4}
    unseen = [float((s.seen[q] == 0).mean()) for q in s.unproven]
    out["unproven"] = [row(s.p, s.n, s.area, q, part=part(s.part[q]), suspect=suspect, no_picture=no,
                           why="no picture shows it" if no >= 0.5 else "no scan surface lies on it", photograph_from=photo(s.p, s.n, q))
                       for q, suspect, no in zip(s.unproven, s.suspect, unseen)]
    out["proven_share"] = s.proven_area / max(s.model_area, 1e-12)
    out["model_area_cm2"] = s.model_area * 1e4
    out["clear"] = [{**c, "part": names[c["part"]], "centre": pl.to_asset(c["centre"]).tolist()} for c in s.clear]
    out["photograph_frame"] = {"text": PHOTOGRAPH_FRAME, "azimuth_zero_asset": (pl.R.T @ scanmod._floor_axis(up)).tolist(), "up_asset": (pl.R.T @ up).tolist()}
    return out


# ---------------------------------------------------------------- entries of the check report

TARGETS = {
    "view_alignment": "the pose and scale of the asset fitted to the pictures: the scale within the declared uncertainty of the scan's size, and "
                      "no principal axis stretched beyond the position error floor over half the diagonal of the object's box (three standard errors)",
    "view_depth": "no patch (a cell squared, a fortieth of the object's size each way) of the surface both scans show on the object that no opaque part of the "
                  "asset lies on, and none of the asset's outside opaque surface that the scans lack where the pictures look through it, each judged within "
                  "the surface error floor of the two scans",
    "view_position": "no cluster of at least 3 neighbouring surface cells whose displacement between the asset and the pictures, proven by at "
                     "least 3 viewing-direction bins at 99.9 %, exceeds the position error floor",
    "view_extra": "every see-through part declared in views.json with a reason, and no cluster of at least 3 neighbouring surface cells where the "
                  "asset has contrast that the pictures do not show in 3 of 4 viewing-direction bins",
    "view_missing": "no cluster of at least 3 neighbouring surface cells where the pictures have structure the asset's colours and normals cannot "
                    "explain, fixed to the surface; declared exceptions are listed and cover at most 5 % of the measured cells",
}
COVERAGE_TARGET = ("every patch of the asset's outside opaque surface lies on surface that both scans show (within the surface error floor), and no scan surface "
                   "beside the object is left unjoined to it; what is unproven is listed with where to photograph it from")
CLEAR_TARGET = "the asset has no see-through parts: only a person can accept that a part is clear"


def _entry(*a, **k):
    from fab_agent.simasset.check import entry
    return entry(*a, **k)


def _not_run(*a):
    from fab_agent.simasset.check import not_run
    return not_run(*a)


def _all(reason: str, fail: bool = False, measured=None, skip=()) -> list[dict]:
    """Every picture check not run (or failed, with `measured`), the coverage and the clear entries not run."""
    checks = [_entry(n, TARGETS[n], measured, False) if fail else _not_run(n, TARGETS[n], reason) for n in CHECKS if n not in skip]
    return checks + [_not_run("view_coverage", COVERAGE_TARGET, reason), _not_run("view_clear", CLEAR_TARGET, reason)]


def _size_reason(result: dict) -> str | None:
    unc = result.get("scan_uncertainty")
    return SIZE_UNKNOWN.format(MAX_RELATIVE_UNCERTAINTY) if unc is not None and unc > MAX_RELATIVE_UNCERTAINTY else None


def _see_through_problems(see: dict) -> list[str]:
    out = [f"the see-through part {n!r} is not declared in views.json (`see_through`: part and reason): nothing behind it can be judged" for n in see["undeclared"]]
    return out + [f"views.json declares the see-through part {n!r}, which the asset does not have" for n in see["unknown"]]


def _pct(x: float) -> str:
    return "not measured" if x != x else f"{SCALE_SIGMAS * x:.2%}"


def _share_text(x: float, limit: float) -> str:
    """`x` as a percentage with as many digits as it takes not to read equal to the percentage `limit` when it is not."""
    for digits in range(4):
        text = f"{x * 100:.{digits}f}"
        if x == limit or float(text) != limit * 100:
            return text + " %"
    return f"{x * 100:.4f} %"


def _alignment_entry(result: dict, low: list[str]) -> dict:
    ali = result["alignment"]
    if ali["status"] == "poor":
        fit = {k: ali[k] for k in ("residual_m", "tolerance_m", "points", "converged", "iterations", "starts_tried", "problems", "start_pose")}
        poor_fit = [p for p in ali["problems"] if "residual" in p]
        if poor_fit:
            return _entry("view_alignment", TARGETS["view_alignment"], fit, False)
        return _not_run("view_alignment", TARGETS["view_alignment"], "; ".join(ali["problems"]))
    if ali["status"] == "not_run":
        return _not_run("view_alignment", TARGETS["view_alignment"], ali["reason"])
    problems = []
    if not ali["scale_ok"]:
        problems.append(f"the scale fitted to the pictures is {ali['scale']:.3f} ({ali['scale_error']:+.2%}), over the declared uncertainty of {ali['scale_uncertainty']:.1%} "
                        f"plus {SCALE_SIGMAS:g} standard errors of the fit ({_pct(ali['scale_standard_error'])}); the uncertainty's source: {ali['scale_source']}")
    problems += [f"the asset is stretched along {s['axis_asset']}: {s['relative_to_mean']:+.1%} against a limit of {ali['stretch_limit']:.1%}"
                 for s in ali["stretch"] if s["fails"]]
    if not problems:
        if low:
            return _not_run("view_alignment", TARGETS["view_alignment"], "; ".join(low))
        if not ali["stretch_judged"]:
            floor = result["error_floor"]["position"]
            why = floor["reason"] or f"only {ali['stretch_sectors']} azimuth sectors of the pictures remain for the jackknife, fewer than {posed.STRETCH_MIN_SECTORS}"
            return _not_run("view_alignment", TARGETS["view_alignment"], f"the stretch of the asset could not be judged: {why}")
    keys = ("pose", "scale", "scale_error", "scale_standard_error", "scale_jackknife_error", "scale_source", "scale_uncertainty", "stretch", "stretch_judged", "stretch_sectors", "stretch_limit", "stretch_limit_derivation", "steps",
            "observations", "judged_share", "start_pose", "residual_m", "tolerance_m", "converged")
    measured = {k: ali[k] for k in keys} | {"error_floor": result["error_floor"]["position"], "problems": problems}
    return _entry("view_alignment", TARGETS["view_alignment"], measured, not problems)


def _where(c: dict) -> str:
    return f"{c['area_cm2']:.1f} cm2 at {[round(x * 1e3) for x in c['centre_asset_m']]} mm"


def _from(c: dict) -> str:
    p = c.get("photograph_from")
    return f", photograph from azimuth {p['azimuth_deg']:.0f}, elevation {p['elevation_deg']:.0f} degrees" if p else ""


def _surface_entries(result: dict, low: list[str]) -> list[dict]:
    """view_depth, view_coverage and view_clear from the comparison of the two surfaces."""
    s = result.get("surface")
    if s is None or not s["error_floor"]["usable"]:
        why = result.get("surface_reason") or s["error_floor"]["reason"]
        return [_not_run("view_depth", TARGETS["view_depth"], why), _not_run("view_coverage", COVERAGE_TARGET, why), _not_run("view_clear", CLEAR_TARGET, why)]
    measured = {k: s[k] for k in ("error_floor", "smallest_provable_defect", "scan_spread_mm", "element_mm", "scan_area_cm2", "model_area_cm2", "proven_share")}
    measured |= {"scale_uncertainty": result["scan_uncertainty"], "missing": s["missing"][:REPORT_CLUSTERS], "extra": s["extra"][:REPORT_CLUSTERS],
                 "overruled": s["overruled"][:REPORT_CLUSTERS], "overruled_total": s["overruled_total"]}
    if s["missing"] or s["extra"]:
        reason = "; ".join([f"missing {_where(c)} on {c['part']}, {c['distance_mm']:.1f} mm from the model" for c in s["missing"][:3]]
                           + [f"extra {_where(c)} on {c['part']}, {c['distance_mm']:.1f} mm from the scans" for c in s["extra"][:3]])
        depth = _entry("view_depth", TARGETS["view_depth"], {**measured, "problems": [reason]}, False)
    elif low:
        depth = _not_run("view_depth", TARGETS["view_depth"], "; ".join(low))
    else:
        depth = _entry("view_depth", TARGETS["view_depth"], measured, True)
    cov = {**measured, "unproven": s["unproven"][:REPORT_CLUSTERS], "beside": s["beside"][:REPORT_CLUSTERS], "photograph_frame": s["photograph_frame"]}
    if s["unproven"] or s["beside"] or low:
        parts = list(low)
        if s["unproven"]:
            parts.append(f"{len(s['unproven'])} unproven patches of the asset's outside surface, those with scan surface just under them first, then the largest: "
                         + "; ".join(f"{_where(c)} on {c['part']}, {c['why']}{_from(c)}" for c in s["unproven"][:3]))
        if s["beside"]:
            parts.append(f"{len(s['beside'])} patches of scan surface beside the object that are not joined to it: " + "; ".join(_where(c) + _from(c) for c in s["beside"][:3]))
        coverage = {**_not_run("view_coverage", COVERAGE_TARGET, "; ".join(parts)), "measured": cov}
    else:
        coverage = _entry("view_coverage", COVERAGE_TARGET, cov, True)
    if s["clear"]:
        reason = "a person must accept: " + "; ".join(f"{c['part']}, {c['area_cm2']:.0f} cm2; the scans show a surface on {c['scan_surface_cm2']:.1f} cm2 of it, "
                                                     f"{c['unexplained_scan_surface_cm2']:.1f} cm2 of which no opaque part explains" for c in s["clear"])
        clear = {**_not_run("view_clear", CLEAR_TARGET, reason), "measured": {"parts": s["clear"], "sheets": result.get("sheets")}}
    else:
        clear = _entry("view_clear", CLEAR_TARGET, {"parts": []}, True)
    return [depth, coverage, clear]


def view_entries(folder: Path, result: dict | None) -> list[dict]:
    """The entries of the check report for the posed views: alignment, depth, position, extra, missing, coverage, clear."""
    if result is None:
        return _all(NO_VIEWS)
    if "problems" in result:
        return _all("views.json is invalid", fail=True, measured={"problems": result["problems"]})
    if "error" in result:
        return _all(result["error"], fail=True, measured={"error": result["error"]})
    size = _size_reason(result)
    if size:
        return _all(size)
    see_problems = _see_through_problems(result["see_through"]) if "see_through" in result else []
    if not result.get("measured"):
        reason = result["reason"] or "nothing could be measured"
        out = [_alignment_entry(result, [reason]) if result["alignment"]["status"] == "poor" else _not_run("view_alignment", TARGETS["view_alignment"], reason)]
        for n in CHECKS[1:]:
            if n == "view_extra" and see_problems:
                out.append(_entry(n, TARGETS[n], {"see_through": result["see_through"], "problems": see_problems}, False))
            else:
                out.append(_not_run(n, TARGETS[n], reason))
        return out + [_not_run("view_coverage", COVERAGE_TARGET, reason), _not_run("view_clear", CLEAR_TARGET, reason)]
    ev = result["evidence"]
    cells = result["cells"]
    floors = result["error_floor"]
    low = list(ev["reasons"])
    share_position = cells["judged"]["position"]
    low_alignment = low + ([f"only {_share_text(share_position, MIN_CHECK_SHARE)} of the cells the pictures saw could be judged by position, under {MIN_CHECK_SHARE:.0%}"]
                           if share_position < MIN_CHECK_SHARE else [])
    ign = result["ignore"]
    common = {"cells": cells, "sheets": result.get("sheets"), "note": result.get("clear_thickness_note"), "see_through": result["see_through"]}
    surface = _surface_entries(result, low)
    out = [_alignment_entry(result, low_alignment), surface[0]]
    for ch in ("position", "extra", "missing"):
        name = CHANNEL_CHECK[ch]
        cl = result["clusters"][ch]
        reasons = list(low)
        extra, problems = {}, []
        if ch == "position":
            fl = floors["position"]
            extra["error_floor"] = fl
            if not fl["usable"]:
                out.append(_not_run(name, TARGETS[name], fl["reason"]))
                continue
        elif ch == "extra":
            problems += see_problems
            extra["faint_pattern"] = result["faint_pattern"]
        else:
            extra["exceptions"] = result["exceptions"]
            if not result["exceptions"]["ok"]:
                problems.append(f"the declared exceptions cover {_share_text(result['exceptions']['area_share'], posed.EXCEPTION_MAX_SHARE)} of the measured cells, "
                                f"over {posed.EXCEPTION_MAX_SHARE:.0%}")
        if not ign["ok"]:
            problems.append("the declared ignore regions exceed their area limit")
        share = cells["judged"][ch]
        if share < MIN_CHECK_SHARE:
            reasons.append(f"only {_share_text(share, MIN_CHECK_SHARE)} of the cells the pictures saw could be judged by {ch}, under {MIN_CHECK_SHARE:.0%}")
        if reasons and not cl and not problems:
            out.append(_not_run(name, TARGETS[name], "; ".join(reasons)))
            continue
        measured = {**common, **extra, "judged_share": share, "failing_cells": cells["failing"][ch], "clusters": cl, "ignore": ign, "problems": problems}
        out.append(_entry(name, TARGETS[name], measured, not cl and not problems))
    return out + surface[1:]


def photo_registration(folder: Path, asset: dict, result: dict | None, vs: V.ViewSet | None = None) -> tuple[str, dict]:
    """State of the asset.json held-out photo as a posed view that no scan used: ("not_run" | "fail" | "pass", details). The photo is
    identified by the content of its file: a posed view with the same bytes is the photo, whatever its id or name. Not run whenever the
    scan's size is not known well enough, the picture checks were not measured or lack the evidence, or fewer than
    `HELD_OUT_MIN_OBSERVATIONS` places of the photo could be registered."""
    if result is None:
        return "not_run", {"reason": f"{NO_VIEWS}: the held-out photo has not been compared"}
    if "problems" in result:
        return "not_run", {"reason": "views.json is invalid: the held-out photo has not been compared"}
    if "error" in result:
        return "not_run", {"reason": f"the analysis stopped with an error: {result['error']}"}
    size = _size_reason(result)
    if size:
        return "not_run", {"reason": f"{size}: the held-out photo has not been compared"}
    held = [p for p in asset.get("photos", []) if p.get("held_out")]
    if len(held) != 1:
        return "not_run", {"reason": "no single held-out photo to compare"}
    target = (Path(folder) / held[0]["file"]).resolve()
    vs = vs or V.load(Path(folder))
    digest = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else ""
    match = [v for v in vs.views if digest and v.digest == digest]
    if not match:
        return "not_run", {"reason": f"{held[0]['file']} is not one of the posed views in views.json: it has not been compared"}
    if match[0].id in {i for s in vs.scans for i in s.views}:
        return "not_run", {"reason": f"{held[0]['file']} was used to make a scan: it is not held out"}
    if not result.get("measured"):
        return "not_run", {"reason": "the picture checks could not be measured, so the held-out photo has not been compared: " + result["reason"]}
    if result["evidence"]["reasons"]:
        return "not_run", {"reason": "the picture checks lack the evidence to measure the held-out photo: " + "; ".join(result["evidence"]["reasons"])}
    floor = result["error_floor"]["position"]
    if not floor["usable"]:
        return "not_run", {"reason": floor["reason"]}
    row = result["held_out_pictures"].get(match[0].id)
    if row is None:
        return "not_run", {"reason": "the held-out photo is not usable: the object is too dark, too bright or too small in it"}
    info = {"view": match[0].id, **row, "limit_mm": floor["T_mm"], "error_floor": floor, "min_observations": HELD_OUT_MIN_OBSERVATIONS}
    if row["observations"] < HELD_OUT_MIN_OBSERVATIONS:
        return "not_run", {**info, "reason": f"only {row['observations']} places of the held-out photo could be registered, fewer than {HELD_OUT_MIN_OBSERVATIONS}"}
    reasons = []
    if row["shift_mm"] > floor["T_mm"]:
        reasons.append(f"the translation that best brings the render onto the photo is {row['shift_mm']:.1f} mm, over the error floor of {floor['T_mm']:.1f} mm: it did not register")
    if not result["ignore"]["ok"]:
        reasons.append("the declared ignore regions exceed their area limit")
    info["problems"] = reasons
    return ("fail" if reasons else "pass"), info


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: fab simasset views FOLDER", file=sys.stderr)
        return 2
    folder = Path(argv[0]).resolve()
    if not V.exists(folder):
        print(f"not_run: {NO_VIEWS} (views/views.json is missing)")
        return 0
    result = analyse(folder)
    files = write_reports(folder, result)
    print(json.dumps(public(result), indent=2, default=plain))
    print("written: " + ", ".join(files), file=sys.stderr)
    return 1 if "problems" in result or "error" in result else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
