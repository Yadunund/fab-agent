"""`fab simasset scan CAPTURE_DIR ASSET_DIR`: a person's capture (videos, photos, one known length) becomes `ASSET_DIR/views/`.

No judgement by a model enters: the frames, the two sets of pictures, the floor, the object, the scale and every limit come from the
pictures by fixed rules, so the same capture gives the same views whoever runs it. Runs in the `scan` pixi environment: ffmpeg and
COLMAP (CUDA) run as programs, the rest is numpy, scipy and opencv.

Steps: frames and photos -> COLMAP sparse model (one lens per video, one per photo camera) -> markers, tape marks or the height give the scale -> the
registered pictures are split into two disjoint sets spread round the object plus a few held out -> dense stereo on each set -> the floor
(a robust plane, up towards the cameras) and the object (`scan.extract`) -> `views/views.json` as docs/sim-assets.md, Views, defines it.
`views/` appears only when the result can be used by `fab simasset check`; every other outcome leaves it absent and writes
`ASSET_DIR/scan-report.json` with the reasons.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fab_agent.simasset import capture as capturemod, coverage, frames, heights, markers, marks, scan as scanmod, sfm
from fab_agent.simasset import views as viewsmod

REPORT = "scan-report.json"
WORK = ".scan-work"
STAGE = ".scan-stage"
MAX_SCAN_POINTS = 1_000_000  # per scan file; a scan with more is thinned by a fixed-seed random draw
CROP_SIZES = 3.0  # scan points further than this many object sizes from the object are dropped from the files
MIN_REGISTERED_SHARE = 0.5
MIN_FREE_GB = 6.0  # a scan of a video of 100 frames wrote about 3 GB below the work folder; twice that is asked for
CAMERA_DISTANCE_M = (0.03, 15.0)  # a hand-held camera: closer than 3 cm cannot focus (a ring), further than 15 m shows a room, not an object (a wardrobe filmed from across a hall)
EXIT_UNEXPECTED = 3  # the scan stopped on a fault of its own: not the capture's doing (exit 1) and not a refusal before any work (exit 2)
MARKER_PAPERS = ("a4", "letter")  # the sheet layouts that are tried; the one the markers fit better is used
LEFT_OUT_WARN = 0.01  # of the object's points left out as floor texture (scan.py) above which the summary warns
SHEET_RESIDUAL_FLOOR_MM = 0.5
SHEET_RESIDUAL_NOISE_FACTOR = 5.0
HEIGHT_FIRST_DISTANCE_M = 0.5  # the first guess of the scale takes the cameras to be this far from the object; the height then sets it (tolerance and cap below)
HEIGHT_TOLERANCE = 0.002
HEIGHT_ITERATIONS = 8
COMBINED_FLOOR = 0.5  # sources that agree never state less than this part of the smallest uncertainty among them: they share the reconstruction
MAX_SCALE_UNCERTAINTY = 0.05  # over this every picture check of `fab simasset check` is not run (docs/sim-assets.md, Views)
SILHOUETTE_VIEWS = 24
SILHOUETTE_NEAR_SPACINGS = 4.0
SILHOUETTE_WARN = 0.15  # a hollow (a mug's inside, a bowl's opening) also has no point inside the outline
SILHOUETTE_FAIL = 0.50  # with this much of the outline without depth the check can prove nothing about the object
FLOOR_TOLERANCE_REL = 0.006  # of the cameras' distance from the object
FLOOR_TRIPLES = 1500
FLOOR_MAX_TILT_DEG = 35.0  # the floor's normal is within this angle of the cameras' up
FLOOR_SAMPLE = 30000
FLOOR_POOL_REL = 3.0  # the floor is looked for among the points this many camera distances from the look point
FLOOR_SUPPORT_REL = 1.0  # a plane's support is its points within this many camera distances (sideways) of the look point
FLOOR_MAX_PLANES = 5
FLOOR_MIN_POINTS = 300
FLOOR_STRONG_SHARE = 0.2  # a plane with this share of the best support is a surface things can stand on
FLOOR_WEAK_SHARE = 0.05  # a plane between the two shares, nearer the object than the surface chosen, leaves it unclear what the object stands on
FLOOR_SHEET_WINDOW_REL = 0.05  # the floor is looked for this part of a camera distance either side of the sheet's plane
FLOOR_SHEET_TILT_DEG = 3.0
FLOOR_SHEET_TILT_SEARCH_DEG = 8.0


class ScanRefused(Exception):
    """The command cannot start (environment, input); nothing was done."""


class ScanFailed(Exception):
    """The capture cannot give usable views; `reasons` say why and what to film again."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


@dataclass
class Report:
    data: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def gpu_present() -> str | None:
    """The name of the first NVIDIA GPU, or None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return names[0] if r.returncode == 0 and names else None


def preflight(needs_video: bool) -> None:
    """Refuse plainly, before any work, when COLMAP, ffmpeg or an NVIDIA GPU is missing."""
    if sfm.colmap_binary() is None:
        raise ScanRefused("COLMAP is not installed: run `pixi install -e scan` and start the command with `pixi run fab simasset scan ...`")
    if needs_video:
        for tool in ("ffmpeg", "ffprobe"):
            if shutil.which(tool) is None:
                raise ScanRefused(f"{tool} is not installed: install ffmpeg and put it on PATH")
    if gpu_present() is None:
        raise ScanRefused("no NVIDIA GPU found (nvidia-smi lists none): COLMAP's dense stereo needs a CUDA GPU")
    binary = sfm.colmap_binary()
    if not sfm.colmap_has_cuda(binary):
        raise ScanRefused(f"the COLMAP in use ({binary}) is not a CUDA build, so its dense stereo cannot run, and the scan would fail only after an hour of work: "
                          "start the command with `pixi run fab simasset scan ...` so that the `scan` environment's COLMAP is used")


def check_disk(folders: list[Path]) -> None:
    """Refuse plainly when the disk under any of `folders` (the nearest folder that exists) has less than `MIN_FREE_GB` free."""
    for f in folders:
        probe = Path(os.path.abspath(f))
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free / 1e9
        if free < MIN_FREE_GB:
            raise ScanRefused(f"only {free:.1f} GB are free where {f} is, and a scan needs about {MIN_FREE_GB / 2:.0f} GB (it asks for {MIN_FREE_GB:.0f}): free disk space, "
                              "or give `--work FOLDER` on a larger disk")


def check_camera_distance(distance_m: float) -> None:
    """Fail plainly when, at the scale found, the cameras' median distance from the object is not one a hand can film from."""
    lo, hi = CAMERA_DISTANCE_M
    if lo <= distance_m <= hi:
        return
    near = distance_m < lo
    raise ScanFailed([f"at the scale found, the cameras are {distance_m:.3g} m from the object, but a hand-held camera is between {lo:g} m and {hi:g} m away. "
                      f"The length in capture.json is probably {'too small' if near else 'too large'}: a unit slip (millimetres, centimetres, metres and inches are easily mixed up) or a wrong zero. "
                      "Check the numbers against the object and the sheet's control bar, in millimetres"])


def check_folders(cap_dir: Path, asset_dir: Path, work_dir: Path | None) -> None:
    """Refuse when the folders the scan deletes or fills could hold the capture: it removes only what it made itself (the stage, the replaced
    `views/`, its default work folder), and a `--work` folder must be new or empty."""
    real = lambda p: Path(os.path.realpath(p))  # noqa: E731
    cap, asset = real(cap_dir), real(asset_dir)
    doomed = [asset / STAGE, asset / ".views-old", asset / "views"] + ([asset / WORK] if work_dir is None else [])
    for d in doomed:
        if cap == d or cap.is_relative_to(d):
            raise ScanRefused(f"the capture folder {cap_dir} lies inside {d}, which the scan replaces or deletes: keep the capture outside the asset's `views` folder and the scan's work folders")
    if work_dir is None:
        return
    work = real(work_dir)
    if work.exists() and not (work.is_dir() and not any(work.iterdir())):
        raise ScanRefused(f"--work {work_dir} exists and is not an empty folder: the scan fills its work folder and never deletes what it did not make. Name a folder that does not exist yet")
    for what, other in (("the capture folder", cap), ("the asset folder", asset)):
        if work == other or other.is_relative_to(work):
            raise ScanRefused(f"--work {work_dir} is {what} {other}, or holds it: choose another folder")
    if work.is_relative_to(cap):
        raise ScanRefused(f"--work {work_dir} lies inside the capture folder {cap_dir}: choose a folder outside it")
    for d in doomed:
        if work.is_relative_to(d):
            raise ScanRefused(f"--work {work_dir} lies inside {d}, which the scan replaces or deletes: choose another folder")


# ---------------------------------------------------------------- geometry helpers

def fit_floor(points: np.ndarray, up_hint: np.ndarray, distance: float, rng: np.random.RandomState,
              max_tilt_deg: float = FLOOR_MAX_TILT_DEG) -> tuple[np.ndarray, float, int]:
    """(unit normal pointing up, offset, inlier count) of the largest plane of `points` whose normal is within `max_tilt_deg` of
    `up_hint`: a seeded RANSAC over triples, then least squares over the inliers. `distance` is the cameras' distance from the object."""
    p = points[rng.permutation(len(points))[:FLOOR_SAMPLE]]
    tol = FLOOR_TOLERANCE_REL * distance
    cos_tilt = np.cos(np.radians(max_tilt_deg))
    best = (0, None, None)
    for _ in range(FLOOR_TRIPLES):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if abs(n @ up_hint) < cos_tilt:
            continue
        k = int((np.abs((p - a) @ n) < tol).sum())
        if k > best[0]:
            best = (k, n, a)
    if best[1] is None:
        raise ScanFailed(["no floor plane was found in the scan: film with the object standing on a flat, textured surface that fills part of every picture"])
    _, n, a = best
    for _ in range(3):
        sel = p[np.abs((p - a) @ n) < tol]
        a = sel.mean(axis=0)
        n2 = np.linalg.svd(sel - a, full_matrices=False)[2][2]
        n = n2 * np.sign(n2 @ up_hint)
    return n, float(n @ a), int((np.abs((points - a) @ n) < tol).sum())


def find_floor(points: np.ndarray, up_hint: np.ndarray, distance: float, look: np.ndarray, sheet: tuple | None = None,
               seed: int = 0) -> tuple[np.ndarray, float, int, dict]:
    """(unit normal pointing up, offset, inlier count, report entry) of the surface the object stands on, in scan units.

    With the printed sheet (`sheet` is its (normal, offset, centroid) from the triangulated markers) the floor is the scan's plane within
    `FLOOR_SHEET_WINDOW_REL` camera distances of the sheet's, and it must agree with the sheet: within `FLOOR_SHEET_TILT_DEG` and
    twice the plane tolerance at the sheet. Without it the surface is the nearest plane below the look point among the planes that carry
    a strong share of the support near the look point (a seeded sequence of RANSAC planes, the room's floor among them); a plane of weaker
    support nearer to the object leaves it unclear what the object stands on, and the scan is refused."""
    rng = np.random.RandomState(seed)
    tol = FLOOR_TOLERANCE_REL * distance
    if sheet is not None:
        normal, offset, centre = sheet
        if normal @ up_hint < 0:
            normal, offset = -normal, -offset
        near = points[(np.abs(points @ normal - offset) < FLOOR_SHEET_WINDOW_REL * distance) & (np.linalg.norm(points - centre, axis=1) < FLOOR_POOL_REL * distance)]
        if len(near) < FLOOR_MIN_POINTS:
            raise ScanFailed(["the scan shows no surface at the printed sheet: the sheet is too plain or too small in the pictures, or it lies on nothing the scan could see. "
                              "Lay it flat on the surface the object stands on, in good light, and film it close enough to show its pattern"])
        try:
            n, d, k = fit_floor(near, normal, distance, rng, FLOOR_SHEET_TILT_SEARCH_DEG)
        except ScanFailed:
            raise ScanFailed(["the scan shows no flat surface at the printed sheet: the sheet is bent, or it is not on a flat surface. Tape it flat and film again"])
        tilt = float(np.degrees(np.arccos(np.clip(n @ normal, -1, 1))))
        gap = float(abs(n @ centre - d))
        entry = {"chosen_by": "printed sheet", "sheet_tilt_deg": round(tilt, 2), "sheet_gap_units": gap}
        if tilt > FLOOR_SHEET_TILT_DEG or gap > 2 * tol:
            raise ScanFailed([f"the scan's surface at the printed sheet disagrees with the sheet: it is tilted {tilt:.1f} degrees from the sheet's plane (up to {FLOOR_SHEET_TILT_DEG:g} allowed) "
                              f"and {gap / distance * 100:.1f} % of the camera distance away from it (up to {2 * tol / distance * 100:.1f} %). The sheet is bent or moved, or it does not lie on the "
                              "surface the object stands on: tape it flat on that surface, keep it still and film again"])
        return n, d, k, entry
    pool = points[np.linalg.norm(points - look, axis=1) < FLOOR_POOL_REL * distance]
    planes, rest = [], pool
    for _ in range(FLOOR_MAX_PLANES):
        if len(rest) < FLOOR_MIN_POINTS:
            break
        try:
            n, d, k = fit_floor(rest, up_hint, distance, rng)
        except ScanFailed:
            break
        if k < FLOOR_MIN_POINTS:
            break
        inl = np.abs(pool @ n - d) < tol
        lateral = pool - np.outer(pool @ n, n)
        sideways = np.linalg.norm(lateral - (look - (look @ n) * n), axis=1)
        planes.append({"n": n, "d": d, "k": int(inl.sum()), "support": int((inl & (sideways < FLOOR_SUPPORT_REL * distance)).sum()), "height": float(look @ n - d)})
        rest = rest[np.abs(rest @ n - d) >= tol]
    below = [p for p in planes if p["height"] >= -tol]
    if not below:
        raise ScanFailed(["no flat surface was found under the point the cameras look at: film with the object standing on a flat, textured surface that fills part of every picture"])
    best = max(p["support"] for p in below)
    strong = [p for p in below if p["support"] >= FLOOR_STRONG_SHARE * best]
    chosen = min(strong, key=lambda p: p["height"])
    weak = [p for p in below if p["height"] < chosen["height"] - tol and p["support"] >= FLOOR_WEAK_SHARE * best]
    if weak:
        raise ScanFailed([f"it is not clear what the object stands on: the scan has a flat surface {chosen['height'] / distance * 100:.0f} % of the camera distance under the object, "
                          f"and another, smaller one {weak[0]['height'] / distance * 100:.0f} % under it (a shelf, a step or the object's own flat part). "
                          "Put the object on one plain, textured surface with the printed sheet beside it and film again"])
    entry = {"chosen_by": "support plane under the look point", "planes": [{"height_under_look_units": p["height"], "support_points": p["support"]} for p in planes]}
    return chosen["n"], chosen["d"], chosen["k"], entry


def scan_difference(a: np.ndarray, b: np.ndarray, nb: np.ndarray, spacing: float) -> np.ndarray:
    """Distances of the points `a` from the surface of scan `b`, along b's normals, for those with a neighbour within 4 spacings."""
    d, i = cKDTree(b).query(a, distance_upper_bound=4 * spacing)
    ok = np.isfinite(d)
    return np.abs(np.einsum("ij,ij->i", a[ok] - b[i[ok]], nb[i[ok]]))


def silhouette_without_depth(points: np.ndarray, normals: np.ndarray, spacing: float, views: list, max_views: int = SILHOUETTE_VIEWS) -> tuple[float, float, int]:
    """(mean share, worst share, pictures) of the object's convex outline in the pictures that has no scan point near it.

    In each of up to `max_views` pictures spread through the list, the points the picture can see (facing it, and nearest in their pixel, within 6 spacings of the front) are projected,
    their 2D convex hull is the outline, and a pixel of it has no depth when no visible point lies within `SILHOUETTE_NEAR_SPACINGS` spacings of it.
    `points`, their unit `normals` and `spacing` are in scan units; each view has K, R and t. A hollow of the object counts too, as far as the hull spans it."""
    import cv2
    chosen = views[:: max(1, len(views) // max_views)]
    shares = []
    for v in chosen:
        xc = points @ v.R.T + v.t
        z = xc[:, 2]
        w, h = int(round(2 * v.K[0, 2])), int(round(2 * v.K[1, 2]))
        with np.errstate(divide="ignore", invalid="ignore"):
            u = v.K[0, 0] * xc[:, 0] / z + v.K[0, 2]
            r = v.K[1, 1] * xc[:, 1] / z + v.K[1, 2]
        facing = np.einsum("ij,ij->i", normals, -v.R.T @ v.t - points) > 0
        ok = (z > 0) & (u >= 0) & (u < w) & (r >= 0) & (r < h) & facing
        if ok.sum() < 50:
            continue
        u, r, z = u[ok], r[ok], z[ok]
        cell = (np.floor(r / 2).astype(int) * (w // 2 + 1) + np.floor(u / 2).astype(int))
        zmin = np.full(cell.max() + 1, np.inf)
        np.minimum.at(zmin, cell, z)
        seen = z <= zmin[cell] + 6 * spacing
        u, r, z = u[seen], r[seen], z[seen]
        if len(u) < 50:
            continue
        near = max(3.0, SILHOUETTE_NEAR_SPACINGS * spacing * v.K[0, 0] / float(np.median(z)))
        hull = cv2.convexHull(np.stack([u, r], axis=1).astype(np.float32))
        inside = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(inside, hull.astype(np.int32).reshape(-1, 2), 1)
        occupied = np.zeros((h, w), np.uint8)
        occupied[np.clip(r.astype(int), 0, h - 1), np.clip(u.astype(int), 0, w - 1)] = 1
        dist = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 3)
        shares.append(float(((dist > near) & (inside > 0)).sum() / max(inside.sum(), 1)))
    if not shares:
        return 1.0, 1.0, 0
    return float(np.mean(shares)), float(np.max(shares)), len(shares)


# ---------------------------------------------------------------- the run

def _arrange(pics: list[frames.Picture], root: Path) -> list[frames.Picture]:
    """Photos of one camera go to one folder (COLMAP shares a lens per folder); returns the pictures with their final paths."""
    groups = sorted({p.group for p in pics if p.kind == "photo"})
    out = []
    for p in pics:
        if p.kind == "photo":
            dest = root / f"camera{groups.index(p.group)}" / p.path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p.path), dest)
            p.path = dest
            p.group = dest.parent.name
        out.append(p)
    return out


def _relative(p: frames.Picture, root: Path) -> str:
    return p.path.relative_to(root).as_posix()


def _picture_id(p: frames.Picture, index: dict[str, int]) -> str:
    return f"f{p.group[5:]}_{p.frame:06d}" if p.kind == "video" else f"p{index[p.source]:02d}"


def _cameras(model: sfm.Model, names: list[str]) -> list[coverage.Camera]:
    out = []
    for n in names:
        im = model.images[n]
        out.append(coverage.Camera(n, im.centre, im.R[2], im.R[1]))
    return out


def detect_scale_markers(cap, pics: list[frames.Picture], model: sfm.Model, root: Path) -> markers.MarkerScale:
    import cv2
    obs: dict[tuple[int, int], list] = {}
    sides = []
    for p in pics:
        name = _relative(p, root)
        if name not in model.images:
            continue
        im = model.images[name]
        cam = model.cameras[im.camera]
        found = markers.detect(cv2.imread(str(p.path), cv2.IMREAD_GRAYSCALE))
        for mid, c in found.items():
            xn = cam.normalise(c)
            for k in range(4):
                obs.setdefault((mid, k), []).append((im.R, im.t, xn[k], cam.focal))
            sides.append(float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])))
    corners: dict[int, np.ndarray] = {}
    rms = []
    for mid in sorted({m for m, _ in obs}):
        pts = []
        for k in range(4):
            views = obs.get((mid, k), [])
            t = markers.triangulate([(R, t_, xy) for R, t_, xy, _ in views], float(np.median([f for *_, f in views])) if views else 1.0)
            if t is None:
                break
            pts.append(t[0])
            rms.append(t[1])
        else:
            corners[mid] = np.array(pts)
    if not obs:
        raise markers.MarkerError("no marker of the sheet was found in any picture: lay the printed sheet flat in view, and see the capture guide")
    return choose_sheet(corners, cap.bar_mm, float(np.sqrt(np.mean(np.square(rms)))) if rms else 0.0, float(np.median(sides)) if sides else 1.0)


def choose_sheet(corners: dict[int, np.ndarray], bar_mm: float, corner_px_rms: float, marker_px: float) -> markers.MarkerScale:
    """The scale from the sheet's layout that the triangulated corners fit best. Every paper size is fitted and the smaller residual wins; the
    residual must then stay within `SHEET_RESIDUAL_NOISE_FACTOR` times the corner noise (the reprojection error in pixels, at the pictures' scale
    of the sheet) and at least `SHEET_RESIDUAL_FLOOR_MM`, or the sheet is not the printed layout: bent, moved while filming, or printed from another file."""
    fits, errors = [], []
    for paper in MARKER_PAPERS:
        try:
            fits.append(markers.scale_from_markers(paper, corners, bar_mm, corner_px_rms, marker_px))
        except markers.MarkerError as err:
            errors.append(str(err))
    if not fits:
        raise markers.MarkerError(errors[0])
    best = min(fits, key=lambda f: f.residual_mm)
    noise_mm = corner_px_rms * markers.MARKER_MM * bar_mm / markers.BAR_MM / marker_px if marker_px > 0 else 0.0
    limit = max(SHEET_RESIDUAL_FLOOR_MM, SHEET_RESIDUAL_NOISE_FACTOR * noise_mm)
    if best.residual_mm > limit:
        raise ScanFailed([f"the markers do not lie where the printed sheet puts them: the best fit of the {' and '.join(MARKER_PAPERS)} layouts leaves {best.residual_mm:.2f} mm, "
                          f"more than the {limit:.2f} mm the picture noise allows. The sheet was bent, creased or moved while filming, or it is another print: "
                          "print it again at 100 % on a flat page, tape it flat to a table, keep it still, and film again"])
    return best


def scale_from_marks(cap, pics, model: sfm.Model, root: Path, cloud_a: np.ndarray, cloud_b: np.ndarray) -> tuple[float, float, dict]:
    by_source = {p.source: p for p in pics if p.kind == "photo"}
    rng = np.random.RandomState(marks.SEED)
    estimates, used, refused = [], [], []
    for m in cap.marks:
        pic = by_source.get(m.photo)
        if pic is None:
            refused.append({"photo": m.photo, "reason": "the photo was refused (see pictures.refused)"})
            continue
        name = _relative(pic, root)
        if name not in model.images:
            refused.append({"photo": m.photo, "reason": "the photo was not registered in the reconstruction, so it cannot place the mark"})
            continue
        im = model.images[name]
        cam = model.cameras[im.camera]
        width = m.width_px or pic.source_size[0]
        k = pic.scale * pic.source_size[0] / width
        rays = cam.normalise(np.array([m.a, m.b]) * k)
        try:
            est = marks.estimate(m.mm, (rays[0], rays[1]), cam.focal, (cloud_a @ im.R.T + im.t, cloud_b @ im.R.T + im.t), float(max(cam.width, cam.height)), rng)
        except marks.MarkError as err:
            refused.append({"photo": m.photo, "reason": str(err)})
            continue
        estimates.append(est)
        used.append({"photo": m.photo, "mm": m.mm, "m_per_unit": est.m_per_unit, "relative_uncertainty_1sigma": est.relative_uncertainty,
                     "from_scan_a": est.from_scans[0], "from_scan_b": est.from_scans[1], "monte_carlo": est.monte_carlo,
                     "scan_difference": est.scan_difference})
    if not estimates:
        raise ScanFailed(["no tape mark could be placed on the scan surface: " + "; ".join(f"{r['photo']}: {r['reason']}" for r in refused)
                          + ". A mark is placed on the surface the scan shows: the tape must lie on a textured surface (not stretch across an opening), and its photo must register; "
                          "photograph each mark from the side while filming so that the surface under it is scanned"])
    mean, unc, terms = marks.combine(estimates)
    return mean, unc, {"marks_used": used, "marks_refused": refused, "terms": terms, "marks": len(estimates)}


def scale_from_height(cap, pa: np.ndarray, pb: np.ndarray, normal: np.ndarray, offset: float, look: np.ndarray, distance: float,
                      first_m: float | None = None) -> tuple[float, float, dict]:
    """Scale from the stated height of the object's highest point above the floor. The object is found with `scan.extract`, whose limits are
    metres, so the scale is settled by iteration: the first guess is `first_m`, the scale another source gave, or else it takes the cameras to be `HEIGHT_FIRST_DISTANCE_M` from the object; each pass
    finds the object and its top at the scale so far and rescales so that the top has the stated height, until the factor is within `HEIGHT_TOLERANCE` of 1."""
    m = first_m or HEIGHT_FIRST_DISTANCE_M / distance
    first = m
    for iteration in range(1, HEIGHT_ITERATIONS + 1):
        objs = [scanmod.extract(c * m, normal, offset * m, look * m, distance * m) for c in (pa, pb)]
        if any(o is None for o in objs):
            raise ScanFailed([f"no object was found in the scan above its floor at the scale the stated height of {cap.height_mm:g} mm implies ({m * 1000:.3f} mm per unit), so the height cannot be read: "
                              "the object has too little texture for the scan to show it, it does not stand on the floor, or the height is mistyped (another source of scale would name the disagreement). "
                              "Film again with patterned tape or removable matt spray on plain or shiny surfaces"])
        try:
            top = heights.top_of_scans(objs[0].points, objs[0].height, objs[1].points, objs[1].height, max(o.spacing_m for o in objs), scanmod.spacing)
            est = heights.estimate(cap.height_mm, cap.height_reading_mm, top, max(o.sigma_m for o in objs))
        except heights.HeightError as err:
            raise ScanFailed([f"the height cannot be read from the scan: {err}. Film the top of the object from above and the side, with texture on it"])
        m_used, m = m, m * est.factor
        if abs(est.factor - 1) < HEIGHT_TOLERANCE:
            break
    else:
        raise ScanFailed([f"the scale from the height did not settle in {HEIGHT_ITERATIONS} passes (the last one changed it by {abs(est.factor - 1) * 100:.1f} %): the object and floor "
                          "are not found the same way at each scale; film again with the object on a flat, textured floor"])
    info = {"height_mm": cap.height_mm, "reading_mm": cap.height_reading_mm, "iterations": iteration, "first_guess_m_per_unit": first,
            "top_above_floor_units": [t / m_used for t in est.tops_m], "top_above_floor_mm": [t * est.factor * 1000 for t in est.tops_m], "terms_1sigma": est.terms, "top_patch_points": list(top.patch_points),
            "supported_points_compared": top.candidates, "spacing_at_top_mm": round(top.spacing_m * 1000, 3), "floor_noise_mm": round(max(o.sigma_m for o in objs) * 1000, 3)}
    return m, est.relative_uncertainty, info


def reconcile(sources: dict[str, tuple[float, float, dict]], cap) -> tuple[float, float, dict]:
    """(m_per_unit, relative uncertainty, report entry) of every source together. Sources must agree within their combined uncertainties, or the
    scan fails naming both values: a mistyped length shows up here. Agreeing sources are combined by inverse variance; because they share the
    reconstruction, the result is never stated tighter than `COMBINED_FLOOR` of the smallest uncertainty among them."""
    names = list(sources)
    if len(names) == 1:
        v = sources[names[0]]
        return v[0], v[1], {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (ma, ua, _), (mb, ub, _) = sources[a], sources[b]
            gap = abs(np.log(ma / mb))
            allowed = float(np.hypot(ua, ub))
            if gap > allowed:
                raise ScanFailed([f"the scale sources disagree: {_describe_source(cap, a, sources)} against {_describe_source(cap, b, sources)}. They differ by {gap * 100:.1f} %, "
                                  f"and their uncertainties allow {allowed * 100:.1f} %. One of the lengths is probably mistyped or measured on the wrong thing: "
                                  "check the numbers in capture.json against the object, or drop the source you doubt"])
    m = np.array([sources[k][0] for k in names])
    sd = np.array([sources[k][1] for k in names]) / 2.0  # one standard deviation
    w = 1.0 / sd ** 2
    mean = float((w * m).sum() / w.sum())
    own = float(2.0 / np.sqrt(w.sum()))
    unc = max(own, COMBINED_FLOOR * float(min(sources[k][1] for k in names)))
    return mean, unc, {"combined_from": names, "largest_gap_between_sources": max(abs(np.log(sources[a][0] / sources[b][0])) for i, a in enumerate(names) for b in names[i + 1:])}


def _describe_source(cap, kind: str, sources) -> str:
    m, u = sources[kind][0], sources[kind][1]
    what = {"markers": f"the printed control bar stated as {cap.bar_mm} mm", "marks": "the tape marks (" + ", ".join(f"{x.mm:g} mm" for x in cap.marks) + ")",
            "height": f"the height stated as {cap.height_mm} mm"}[kind]
    return f"{what} gives {m * 1000:.3f} mm per unit (+/- {u * 100:.1f} %)"


def _scale_source(cap, sources) -> str:
    parts = []
    if "markers" in sources:
        parts.append(f"printed marker sheet: control bar measured by the person at {cap.bar_mm} mm, {len(sources['markers'][2]['markers_used'])} markers triangulated "
                     "from the registered pictures; uncertainty is two standard deviations of the corner noise propagated through the fit, a systematic floor and the bar-reading term")
    if "marks" in sources:
        parts.append(f"{sources['marks'][2]['marks']} tape mark(s) of known length read in photos and placed on the scan surface of each of the two scans; "
                     "uncertainty is two standard deviations of the combined pixel, patch, scan-difference and length-reading terms")
    if "height" in sources:
        parts.append(f"height of the highest surface above the scan's floor plane stated by the person at {cap.height_mm} mm (reading +/- {cap.height_reading_mm} mm); "
                     "uncertainty is two standard deviations of the reading, the difference between the tops of the two scans, the floor noise, the point spacing at the top and the patch noise")
    return "; ".join(parts) + ("; sources agree within their uncertainties and are combined by inverse variance" if len(parts) > 1 else "")


def _scale_advice(cap, sources) -> str:
    kind = max(sources, key=lambda k: sources[k][1])
    return {"markers": "film the printed sheet flat and sharp from all sides, with all its markers in view",
            "marks": "mark a longer distance, or add a second mark, and photograph it from the front while filming",
            "height": "measure the height with a ruler and a flat book on the top, to the millimetre; a small object or a rough top (a ridge, a dome) gives a wide interval, so give the printed sheet too"}[kind]


def _write_scan(path: Path, points: np.ndarray, normals: np.ndarray, rng: np.random.RandomState) -> int:
    if len(points) > MAX_SCAN_POINTS:
        keep = np.sort(rng.permutation(len(points))[:MAX_SCAN_POINTS])
        points, normals = points[keep], normals[keep]
    np.savez(path, points=points.astype(np.float32), normals=normals.astype(np.float32))
    return len(points)


def _crop(points: np.ndarray, normals: np.ndarray, centre: np.ndarray, radius: float):
    k = np.linalg.norm(points - centre, axis=1) < radius
    return points[k], normals[k]


def _view_entry(vid: str, rel: str, cam: sfm.Camera, im: sfm.Image, source: str) -> dict:
    return {"id": vid, "image": rel, "K": cam.K().tolist(), "R": im.R.tolist(), "t": im.t.tolist(), "source": source}


def _describe(p: frames.Picture) -> str:
    if p.kind == "video":
        return f"frame {p.frame} ({p.seconds:.2f} s) of {p.source}, camera from COLMAP structure from motion"
    return f"photo {p.source}, camera from COLMAP structure from motion"


def run(cap_dir: Path, asset_dir: Path, force: bool = False, keep_work: bool = False, work_dir: Path | None = None) -> int:
    cap_dir, asset_dir = Path(cap_dir), Path(asset_dir)
    try:
        cap = capturemod.load(cap_dir)
    except capturemod.CaptureError as err:
        print("capture.json is not usable:", file=sys.stderr)
        for p in err.problems:
            print(f"  {p}", file=sys.stderr)
        return 2
    try:
        preflight(bool(cap.videos))
    except ScanRefused as err:
        print(f"fab simasset scan: {err}", file=sys.stderr)
        return 2
    if (asset_dir / "views").exists() and not force:
        print(f"fab simasset scan: {asset_dir / 'views'} exists; nothing was changed. Use --force to replace it.", file=sys.stderr)
        return 2
    work = Path(work_dir) if work_dir else asset_dir / WORK
    try:
        check_folders(cap_dir, asset_dir, work_dir)
        check_disk([work, asset_dir])
    except ScanRefused as err:
        print(f"fab simasset scan: {err}", file=sys.stderr)
        return 2
    asset_dir.mkdir(parents=True, exist_ok=True)
    stage = asset_dir / STAGE
    for d in ((stage,) if work_dir else (work, stage)):  # only the folders the scan made itself are removed
        shutil.rmtree(d, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    (stage / "views" / "images").mkdir(parents=True)
    rep = Report()
    code = 1
    try:
        _pipeline(cap, work, stage, rep)
        summary_lines = summarise(rep)
        report = {"result": "usable", "warnings": rep.warnings, **rep.data, "seconds": {k: round(v, 1) for k, v in rep.timings.items()}}
        (stage / "views" / REPORT).write_text(json.dumps(report, indent=2))
        _commit(stage, asset_dir)
        (asset_dir / REPORT).unlink(missing_ok=True)
        print("\n".join(summary_lines))
        print(f"views written to {asset_dir / 'views'}; next: fab simasset check {asset_dir}")
        code = 0
    except ScanFailed as err:
        rep.reasons = err.reasons
        report = {"result": "not usable", "reasons": rep.reasons, "warnings": rep.warnings, **rep.data, "seconds": {k: round(v, 1) for k, v in rep.timings.items()}}
        (asset_dir / REPORT).write_text(json.dumps(report, indent=2))
        print("\n".join(summarise(rep)))
        print("the capture cannot be used by `fab simasset check`:")
        for r in rep.reasons:
            print(f"  - {r}")
        print(f"report: {asset_dir / REPORT}")
    except (sfm.ColmapError, frames.FrameError, markers.MarkerError) as err:
        rep.reasons = [str(err)]
        (asset_dir / REPORT).write_text(json.dumps({"result": "not usable", "reasons": rep.reasons, "warnings": rep.warnings, **rep.data}, indent=2))
        print(f"the capture cannot be used by `fab simasset check`:\n  - {err}\nreport: {asset_dir / REPORT}")
    except Exception as err:  # a fault of the program, not of the capture
        code = EXIT_UNEXPECTED
        what = f"{type(err).__name__}: {err}"
        report = {"result": "failed", "reasons": [f"the scan stopped on an unexpected error ({what}); this is a fault of the program, not of the capture"],
                  "warnings": rep.warnings, **rep.data, "error": traceback.format_exc()}
        (asset_dir / REPORT).write_text(json.dumps(report, indent=2))
        print(f"fab simasset scan: stopped on an unexpected error ({what}). The capture may be fine; this is a fault of the program.\n"
              f"report with the details: {asset_dir / REPORT}", file=sys.stderr)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if not keep_work and work_dir is None:
            shutil.rmtree(work, ignore_errors=True)
    return code


def _commit(stage: Path, asset_dir: Path) -> None:
    """Move the finished views into place in one rename; an existing views/ (only with --force) is removed after the new one is in."""
    target = asset_dir / "views"
    old = None
    if target.exists():
        old = asset_dir / ".views-old"
        shutil.rmtree(old, ignore_errors=True)
        target.rename(old)
    (stage / "views").rename(target)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


class _Timer:
    def __init__(self, rep: Report, name: str):
        self.rep, self.name = rep, name

    def __enter__(self):
        self.t = time.time()
        print(f"[{self.name}]", flush=True)

    def __exit__(self, *exc):
        self.rep.timings[self.name] = time.time() - self.t


def _pipeline(cap, work: Path, stage: Path, rep: Report) -> None:
    images = work / "images"
    with _Timer(rep, "frames"):
        g = frames.gather([(p, str(p.relative_to(cap.folder))) for p in cap.videos], [(p, str(p.relative_to(cap.folder))) for p in cap.photos], images)
    pics = _arrange(g.pictures, images)
    refused = [{"source": r.source, "reason": r.reason} for r in g.refused]
    if len(pics) < coverage.MIN_REGISTERED:
        raise ScanFailed([f"only {len(pics)} usable pictures; at least {coverage.MIN_REGISTERED} are needed. Film a longer, slower loop"])
    with _Timer(rep, "structure from motion"):
        model, features = sfm.reconstruct(images, work)
    by_name = {_relative(p, images): p for p in pics}
    registered = [p for n, p in by_name.items() if n in model.images]
    for n, p in by_name.items():
        if n not in model.images:
            refused.append({"source": p.source if p.kind == "photo" else f"{p.source} frame {p.frame}", "reason": "not registered: too few matches with the other pictures"})
    photo_index = {p.source: i for i, p in enumerate(sorted((p for p in pics if p.kind == "photo"), key=lambda p: p.source))}
    ids = {n: _picture_id(p, photo_index) for n, p in by_name.items()}
    per_image = [im.reproj_px for im in model.images.values() if np.isfinite(im.reproj_px)]
    kp = [features.get(n, 0) for n in by_name]
    rep.data["pictures"] = {"videos": len(cap.videos), "photos": len(cap.photos), "after_frame_choice": len(pics), "registered": len(registered),
                            "refused": refused}
    rep.data["reconstruction"] = {"cameras": len(model.cameras), "sparse_points": int(len(model.points)),
                                  "mean_reprojection_px": round(model.mean_reprojection_px, 3),
                                  "median_picture_reprojection_px": round(float(np.median(per_image)), 3) if per_image else None,
                                  "max_picture_reprojection_px": round(float(np.max(per_image)), 3) if per_image else None,
                                  "median_keypoints_per_picture": int(np.median(kp)) if kp else 0,
                                  "lens": [{"camera": c.id, "focal_px": round(c.focal, 2), "k1": round(c.radial()[0], 5), "size": [c.width, c.height]}
                                           for c in model.cameras.values()]}
    print(f"  {len(registered)} of {len(pics)} pictures registered, mean reprojection error {model.mean_reprojection_px:.2f} px")
    if len(registered) < max(coverage.MIN_REGISTERED, MIN_REGISTERED_SHARE * len(pics)):
        raise ScanFailed([f"only {len(registered)} of {len(pics)} pictures could be placed: film again with more overlap, slower, in even light, "
                          "and keep the object and its floor in every picture"])

    # scale from the markers needs only the sparse model
    sources: dict[str, tuple[float, float, dict]] = {}  # type -> (m_per_unit, relative uncertainty, report entry)
    marker_scale = None
    if "markers" in cap.scale_types:
        with _Timer(rep, "markers"):
            try:
                marker_scale = detect_scale_markers(cap, registered, model, images)
            except markers.MarkerError as err:
                raise ScanFailed([str(err)])
        sources["markers"] = (marker_scale.m_per_unit, marker_scale.relative_uncertainty,
                              {"type": "markers", "bar_mm": cap.bar_mm, "paper": marker_scale.paper, "sheet_residual_mm": round(marker_scale.residual_mm, 4), "markers_used": marker_scale.markers_used, "m_per_unit": marker_scale.m_per_unit,
                               "relative_uncertainty": marker_scale.relative_uncertainty, "terms_1sigma": marker_scale.terms,
                               "corner_reprojection_px": marker_scale.corner_px_rms, "marker_side_px": marker_scale.marker_px,
                               "similarity_residual_units": marker_scale.rms_unit})

    # the two sets of pictures
    cams = _cameras(model, sorted(n for n in model.images))
    up0 = coverage.up_from_cameras(cams)
    look0 = coverage.look_at(cams)
    az, el = coverage.directions(cams, look0, up0)
    mark_photos = {_relative(p, images) for p in registered if p.kind == "photo" and p.source in {m.photo for m in cap.marks}}
    a_names, b_names, h_names = coverage.split(cams, az, el, excluded=mark_photos)
    if set(a_names) & set(b_names) or set(a_names) & set(h_names) or set(b_names) & set(h_names):
        raise RuntimeError("the split of the pictures is not disjoint")
    rep.data["split"] = {"scan_a": [ids[n] for n in a_names], "scan_b": [ids[n] for n in b_names], "held_out": [ids[n] for n in h_names]}

    # dense scans, one GPU job at a time
    clouds = {}
    undist = {}
    for tag, names in (("a", a_names), ("b", b_names)):
        with _Timer(rep, f"dense scan {tag}"):
            sub = work / f"model_{tag}"
            sfm.keep_only(model.folder, names, sub, work)
            ws = work / f"dense_{tag}"
            undist[tag] = (ws, sfm.undistort(images, sub, ws, names, work))
            ply = sfm.dense_cloud(ws, work)
            clouds[tag] = sfm.read_ply(ply)
            print(f"  scan {tag}: {len(clouds[tag][0])} points from {len(names)} pictures")
    with _Timer(rep, "held-out pictures"):
        ws = work / "dense_h"
        undist["h"] = (ws, sfm.undistort(images, model.folder, ws, h_names, work))
    pa, na = clouds["a"]
    pb, nb = clouds["b"]
    if len(pa) < scanmod.MIN_OBJECT_POINTS or len(pb) < scanmod.MIN_OBJECT_POINTS:
        raise ScanFailed([f"the dense scans hold only {len(pa)} and {len(pb)} points: the surfaces have too little texture or the pictures are too blurry. "
                          "Film in good light, and add removable matt spray or patterned tape on plain or shiny surfaces"])

    # floor of the scan (scale free), then the scale from each source the capture gives
    centres = np.array([c.centre for c in cams])
    distance = float(np.median(np.linalg.norm(centres - look0, axis=1)))
    n_floor, offset, inliers, how = find_floor(np.concatenate([pa, pb]), up0, distance, look0, marker_scale.plane if marker_scale else None)
    rep.data["floor"] = {**how, "normal": n_floor.tolist(), "offset": offset, "inliers": inliers,
                         "tilt_from_camera_up_deg": round(float(np.degrees(np.arccos(np.clip(n_floor @ up0, -1, 1)))), 2)}
    if "marks" in cap.scale_types:
        with _Timer(rep, "marks"):
            m_marks, unc_marks, info = scale_from_marks(cap, registered, model, images, pa, pb)
        sources["marks"] = (m_marks, unc_marks, {"type": "marks", "m_per_unit": m_marks, "relative_uncertainty": unc_marks, **info})
    if "height" in cap.scale_types:
        with _Timer(rep, "height"):
            others = [v[0] for k, v in sources.items()]
            m_height, unc_height, info = scale_from_height(cap, pa, pb, n_floor, offset, look0, distance, float(np.median(others)) if others else None)
        sources["height"] = (m_height, unc_height, {"type": "height", "m_per_unit": m_height, "relative_uncertainty": unc_height, **info})
    m_per_unit, unc, combined = reconcile(sources, cap)
    source = _scale_source(cap, sources)
    rep.data["scale"] = {"m_per_unit": m_per_unit, "relative_uncertainty": unc, "type": "+".join(cap.scale_types),
                         "sources": {k: v[2] for k, v in sources.items()}, **combined}
    print(f"  scale {m_per_unit * 1000:.3f} mm per unit, relative uncertainty {unc * 100:.2f} %")
    rep.data["scale"]["camera_distance_m"] = round(distance * m_per_unit, 3)
    check_camera_distance(distance * m_per_unit)
    if unc > MAX_SCALE_UNCERTAINTY:
        raise ScanFailed([f"the scale is uncertain to {unc * 100:.1f} %, over the {MAX_SCALE_UNCERTAINTY * 100:.0f} % at which every picture check is not run: "
                          + _scale_advice(cap, sources)])

    with _Timer(rep, "floor and object"):
        entries = []
        for tag, names in (("a", a_names), ("b", b_names), ("h", h_names)):
            ws, um = undist[tag]
            for n in names:
                uim = um.images[n]
                vid = ids[n]
                dest = stage / "views" / "images" / f"{vid}.jpg"
                shutil.copy(ws / "images" / n, dest)
                entries.append(_view_entry(vid, f"views/images/{vid}.jpg", um.cameras[uim.camera], uim, _describe(by_name[n])))
        entries.sort(key=lambda e: e["id"])
        m = m_per_unit
        views_json = {"scale": {"m_per_unit": m_per_unit, "relative_uncertainty": unc, "source": source},
                      "floor": {"normal": n_floor.tolist(), "offset": offset},
                      "scans": [{"file": "views/scan_a.npz", "key": "points", "normals": "normals", "views": [ids[n] for n in a_names]},
                                {"file": "views/scan_b.npz", "key": "points", "normals": "normals", "views": [ids[n] for n in b_names]}],
                      "views": entries}
        for name, (p, n) in (("scan_a.npz", (pa, na)), ("scan_b.npz", (pb, nb))):
            np.savez(stage / "views" / name, points=p.astype(np.float32), normals=n.astype(np.float32))
    _finish(rep, stage, views_json, m, cams, ids)


def _finish(rep: Report, stage: Path, views_json: dict, m: float, cams: list[coverage.Camera], ids: dict[str, str]) -> None:
    """Find the object the way `check` does, measure the two scans against each other and decide whether the result can be used."""
    (stage / "views" / "views.json").write_text(json.dumps(views_json))
    vs = viewsmod.load(stage)
    if vs.problems:
        raise ScanFailed(["views.json does not pass the format check: " + "; ".join(vs.problems[:5])])
    if vs.scan is None:
        raise ScanFailed([f"no object was found in the scan ({vs.scan_reason or 'no cluster of points above the floor'}): the object has too little texture for "
                          "the scan to show it, or it does not stand on the floor. Film again with patterned tape or removable matt spray on plain or shiny "
                          "surfaces and the object on a textured floor (the printed sheet)"])
    obj_a = vs.scan
    sa, sb = vs.scans
    centres_m = np.array([viewsmod.camera_centre_m(v, m) for v in vs.views])
    distance_m = float(np.median(np.linalg.norm(centres_m - obj_a.look, axis=1)))
    obj_b = scanmod.extract(sb.points * m, vs.floor[0], vs.floor[1] * m, obj_a.look, distance_m)
    if obj_b is None:
        raise ScanFailed(["scan B shows no object where scan A does: the two scans disagree about the object. Film again with more overlap between the loops"])
    spacing = max(obj_a.spacing_m, obj_b.spacing_m)
    pa_m, pb_m = obj_a.points, obj_b.points
    d = np.concatenate([scan_difference(pa_m, pb_m, sb.normals[obj_b.index], spacing),
                        scan_difference(pb_m, pa_m, sa.normals[obj_a.index], spacing)]) * 1000.0
    matched = len(d) / (len(pa_m) + len(pb_m))
    rep.data["object"] = {"points_scan_a": int(len(pa_m)), "points_scan_b": int(len(pb_m)), "size_m": round(obj_a.size_m, 4),
                          "height_m": round(obj_a.height_m, 4), "spacing_mm": round(spacing * 1000, 2), "noise_mm": round(obj_a.sigma_m * 1000, 2),
                          "floor_margin_mm": round(obj_a.margin_m * 1000, 2), "floor_points_left_out": obj_a.floor_fringe,
                          **left_out_entry(obj_a)}
    warning = left_out_warning(obj_a)
    if warning:
        rep.warnings.append(warning)
    rep.data["scan_difference_on_object"] = {"median_mm": round(float(np.median(d)), 3) if len(d) else None,
                                             "p95_mm": round(float(np.percentile(d, 95)), 3) if len(d) else None,
                                             "share_of_points_matched": round(float(matched), 3)}
    share, worst, n_views = silhouette_without_depth(np.concatenate([pa_m, pb_m]) / m, np.concatenate([sa.normals[obj_a.index], sb.normals[obj_b.index]]),
                                                     spacing / m, vs.views)
    rep.data["silhouette_without_depth"] = {"mean_share": round(share, 3), "worst_picture_share": round(worst, 3), "pictures": n_views}
    target = obj_a.centre + vs.up * obj_a.height_m / 2
    cams_m = [coverage.Camera(c.name, c.centre * m, c.axis, c.down) for c in cams]
    az, el = coverage.directions(cams_m, target, vs.up)
    first = min(range(len(cams_m)), key=lambda i: ids[cams_m[i].name])
    regions, uncovered = coverage.gaps(az, el, float(az[first]))
    rep.data["coverage"] = {"uncovered_share": round(uncovered, 3), "gaps": regions, "pictures": len(cams_m), "cover_deg": coverage.COVER_DEG}
    rep.data["views"] = {"count": len(vs.views), "scan_a": len(sa.views), "scan_b": len(sb.views), "held_out": rep.data["split"]["held_out"]}
    reasons = []
    if len(d) < 100:
        reasons.append("the two scans share no surface on the object: film again with more overlap between the loops")
    if share > SILHOUETTE_FAIL:
        reasons.append(f"{share * 100:.0f} % of the object's outline in the pictures has no scan point near it (little texture: the pictures show no detail there). "
                       "Add patterned tape or removable matt spray to plain or glossy surfaces and film again")
    elif share > SILHOUETTE_WARN:
        rep.warnings.append(f"{share * 100:.0f} % of the object's outline in the pictures has no scan point near it (little texture or a hollow): `check` leaves plain, glossy patches unproven; "
                            "patterned tape or removable matt spray on them closes the gaps")
    if regions:
        rep.warnings.append(f"no picture within {coverage.COVER_DEG:.0f} degrees of {len(regions)} direction(s) round the object; film from there")
    if reasons:
        raise ScanFailed(reasons)
    radius = max(CROP_SIZES * obj_a.size_m, 0.3) / m
    rng = np.random.RandomState(0)
    for name, sc in (("scan_a.npz", sa), ("scan_b.npz", sb)):
        p, n = _crop(sc.points, sc.normals, obj_a.centre / m, radius)
        _write_scan(stage / "views" / name, p, n, rng)
    again = viewsmod.load(stage)
    if again.problems or again.scan is None:
        raise ScanFailed(["the scans cut to the scene round the object no longer show it: " + "; ".join(again.problems[:3] or [again.scan_reason])])


def left_out_share(obj) -> float:
    """The part of the object's points (with those left out) that `scan.extract` left out as floor texture."""
    return obj.floor_fringe / max(len(obj.points) + obj.floor_fringe, 1)


def left_out_entry(obj) -> dict:
    return {"floor_points_left_out_share": round(left_out_share(obj), 4), "floor_points_left_out_height_mm": [round(v * 1000, 2) for v in obj.fringe_height_m]}


def left_out_warning(obj) -> str | None:
    """A plain warning when more than `LEFT_OUT_WARN` of the object's points were left out as floor texture, else None."""
    share = left_out_share(obj)
    if share <= LEFT_OUT_WARN:
        return None
    lo, hi = obj.fringe_height_m
    return (f"{share * 100:.1f} % of the points on the object ({obj.floor_fringe}) were left out as floor texture, between {lo * 1000:.1f} and {hi * 1000:.1f} mm above the floor. "
            "If the object has a low rim, cable or foot in that range, it is missing from the scan: film it from a lower angle, or stand it on a smoother, evenly lit floor")


def summarise(rep: Report) -> list[str]:
    d = rep.data
    out = []
    if "pictures" in d:
        p = d["pictures"]
        out.append(f"pictures: {p['registered']} registered of {p['after_frame_choice']} chosen from {p['videos']} video(s) and {p['photos']} photo(s); {len(p['refused'])} refused")
        for r in p["refused"][:6]:
            out.append(f"  refused {r['source']}: {r['reason']}")
        if len(p["refused"]) > 6:
            out.append(f"  ... and {len(p['refused']) - 6} more (see {REPORT})")
    if "reconstruction" in d:
        r = d["reconstruction"]
        out.append(f"reconstruction: mean reprojection error {r['mean_reprojection_px']} px, {r['sparse_points']} sparse points")
    if "scale" in d:
        s = d["scale"]
        out.append(f"scale: {s['m_per_unit'] * 1000:.3f} mm per unit, relative uncertainty {s['relative_uncertainty'] * 100:.2f} % ({s['type']})")
        for kind, src in s.get("sources", {}).items():
            if len(s["sources"]) > 1:
                out.append(f"  {kind}: {src['m_per_unit'] * 1000:.3f} mm per unit, relative uncertainty {src['relative_uncertainty'] * 100:.2f} %")
        if "markers" in s.get("sources", {}):
            k = s["sources"]["markers"]
            out.append(f"  sheet: the {k['paper'].upper()} layout, markers fit it to {k['sheet_residual_mm']} mm")
        if "height" in s.get("sources", {}):
            h = s["sources"]["height"]
            out.append(f"  height: the top of the object is {h['top_above_floor_mm'][0]:.1f} mm and {h['top_above_floor_mm'][1]:.1f} mm above the floor in the two scans, "
                       f"stated as {h['height_mm']:g} mm (reading +/- {h['reading_mm']:g} mm)")
    if "object" in d:
        o = d["object"]
        out.append(f"object: {o['size_m'] * 1000:.0f} mm across (diagonal of its box), {o['height_m'] * 1000:.0f} mm high; the cameras were {d['scale']['camera_distance_m']:.2f} m away")
        out.append(f"  left out as floor texture: {o['floor_points_left_out']} points ({o['floor_points_left_out_share'] * 100:.2f} % of the object), "
                   f"{o['floor_points_left_out_height_mm'][0]:.1f} to {o['floor_points_left_out_height_mm'][1]:.1f} mm above the floor")
    if "scan_difference_on_object" in d:
        s = d["scan_difference_on_object"]
        out.append(f"the two scans differ on the object by {s['median_mm']} mm (median), {s['p95_mm']} mm (95 %)")
    if "silhouette_without_depth" in d:
        out.append(f"outline of the object in the pictures without depth: {d['silhouette_without_depth']['mean_share'] * 100:.0f} % (worst picture {d['silhouette_without_depth']['worst_picture_share'] * 100:.0f} %)")
    if "coverage" in d:
        c = d["coverage"]
        if c["gaps"]:
            out.append(f"directions with no picture within {coverage.COVER_DEG:.0f} degrees ({c['uncovered_share'] * 100:.0f} % of the upper hemisphere):")
            for g in c["gaps"][:5]:
                out.append(f"  - {g['words']}")
        else:
            out.append("every direction round the object has a picture within %.0f degrees" % coverage.COVER_DEG)
    for w in rep.warnings:
        out.append(f"warning: {w}")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="fab simasset scan", description="Make ASSET_DIR/views from the videos and photos in CAPTURE_DIR/capture.json.")
    ap.add_argument("capture_dir")
    ap.add_argument("asset_dir")
    ap.add_argument("--force", action="store_true", help="replace an existing views/ folder")
    ap.add_argument("--keep-work", action="store_true", help="keep ASSET_DIR/.scan-work (pictures, COLMAP database, dense folders)")
    ap.add_argument("--work", help="work folder (kept afterwards)")
    a = ap.parse_args(argv)
    return run(Path(a.capture_dir), Path(a.asset_dir), a.force, a.keep_work, Path(a.work) if a.work else None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
