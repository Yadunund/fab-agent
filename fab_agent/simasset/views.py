"""Posed pictures of the real object (`views/views.json`): loading, undistortion and the two scans.

Numpy and scipy only (photos are read with opencv or pillow, whichever is there). Frames: the scan frame has an arbitrary unit;
`scale.m_per_unit` turns it into metres. A camera maps scan units to camera coordinates, X_cam = R X + t. The pose of the asset in
the scan frame, `asset_pose`, maps asset metres to scan metres, X_scan_m = rotation X_asset + translation_m; it is only the start
of the alignment. The object and the floor are found in the scan frame alone.

Two scans of the object, each a cloud with normals made from its own set of pictures (`scans[].views`), say how far the scan can be
trusted: the sets must not share a picture. A picture in neither set is registered but never used to fit the pose.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fab_agent.simasset import raster, scan as scanmod, schema

VIEWS_FILE = "views/views.json"
WORK_MAX_PX = 1280  # the longest side of the pictures the checks work on: that of the pictures the scan step writes (`sfm.DENSE_MAX_SIDE`). What the checks can prove goes with the size of a pixel


@dataclass
class View:
    id: str
    image: Path
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    radial: tuple[float, ...]
    source: str
    digest: str = ""  # sha256 of the picture file's bytes: a picture is the same picture whatever its name or id


@dataclass
class Scan:
    points: np.ndarray  # (n, 3) scan units
    normals: np.ndarray  # (n, 3) unit
    views: list[str]  # the pictures this scan was made from


@dataclass
class ViewSet:
    folder: Path
    m_per_unit: float
    scale_uncertainty: float
    scale_source: str
    pose: tuple[np.ndarray, np.ndarray] | None
    views: list[View]
    scans: list[Scan]
    floor: tuple[np.ndarray, float] | None  # unit normal pointing up and offset: normal . x = offset, in scan units
    ignore: list[dict] = field(default_factory=list)
    exceptions: list[dict] = field(default_factory=list)
    clear_thickness_mm: float | None = None  # thickness of the clear plastic the pictures see through, as declared
    see_through: list[dict] = field(default_factory=list)  # declared see-through parts: {"part", "reason"}
    problems: list[str] = field(default_factory=list)
    scan: scanmod.ScanObject | None = None  # the object in the first scan, scan frame, metres
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # unit vector pointing up in the scan frame
    centre_m: np.ndarray = field(default_factory=lambda: np.zeros(3))  # the object's centre (scan frame, metres)
    scan_reason: str = ""  # why `scan` is None although there is a cloud

    @property
    def shared_views(self) -> list[str]:
        """Pictures that belong to more than one scan."""
        if len(self.scans) < 2:
            return []
        return sorted(set(self.scans[0].views) & set(self.scans[1].views))

    @property
    def fitted(self) -> list[View]:
        """The pictures the scans were made from: they fit the pose; the others are only registered."""
        used = {i for s in self.scans for i in s.views}
        return [v for v in self.views if v.id in used]


def exists(folder: Path) -> bool:
    return (Path(folder) / VIEWS_FILE).is_file()


def _pose_matrix(views: dict):
    if "asset_pose" not in views:
        return None
    p = views["asset_pose"]
    return np.array(p["rotation"], float), np.array(p["translation_m"], float)


def camera_centre_m(v: View, m_per_unit: float) -> np.ndarray:
    return (-v.R.T @ v.t) * m_per_unit


def load(folder: Path) -> ViewSet | None:
    """The view set of an asset folder, or None when it has no views.json. `problems` lists everything wrong with the file."""
    folder = Path(folder)
    path = folder / VIEWS_FILE
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text())  # NaN and Infinity are read as floats and named by `schema.views_problems`
    except json.JSONDecodeError as err:
        return ViewSet(folder, 1.0, 0.0, "", None, [], [], None, problems=[f"views.json: not valid JSON ({err})"])
    problems = schema.views_problems(raw)
    if problems:
        return ViewSet(folder, 1.0, 0.0, "", None, [], [], None, problems=problems)
    root = folder.resolve()
    views = []
    for v in raw["views"]:
        image = (folder / v["image"]).resolve()
        if not image.is_relative_to(root):
            problems.append(f"views[{v['id']}].image: {v['image']} is outside the asset folder")
        elif not image.is_file():
            problems.append(f"views[{v['id']}].image: {v['image']} is missing")
        digest = hashlib.sha256(image.read_bytes()).hexdigest() if image.is_file() and image.is_relative_to(root) else ""
        views.append(View(v["id"], image, np.array(v["K"], float), np.array(v["R"], float), np.array(v["t"], float),
                          tuple(v.get("radial", ())), v["source"], digest))
    first: dict[str, str] = {}
    for v in views:
        key = v.digest or str(v.image)
        if key in first:
            problems.append(f"views[{v.id}].image: the same picture as views[{first[key]}].image: a picture is listed once")
        first.setdefault(key, v.id)
    scale = raw["scale"]
    scans = []
    for i, c in enumerate(raw.get("scans", [])):
        cpath = (folder / c["file"]).resolve()
        if not cpath.is_relative_to(root) or not cpath.is_file():
            problems.append(f"scans[{i}].file: {c['file']} is missing or outside the asset folder")
            continue
        try:
            data = np.load(cpath)
            key, nkey = c.get("key", "points"), c.get("normals", "normals")
            if key not in data or nkey not in data:
                problems.append(f"scans[{i}]: {c['file']} has no arrays {key!r} and {nkey!r}")
                continue
            pts, nrm = np.asarray(data[key], float), np.asarray(data[nkey], float)
        except (OSError, ValueError, KeyError) as err:
            problems.append(f"scans[{i}].file: {c['file']} cannot be read as a numpy archive ({type(err).__name__})")
            continue
        shape = [f"scans[{i}].{name}: {c['file']} array {k!r} has shape {list(a.shape)}, expected (n, 3)" for name, k, a in (("points", key, pts), ("normals", nkey, nrm))
                 if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0]
        if shape:
            problems += shape
            continue
        if len(pts) != len(nrm):
            problems.append(f"scans[{i}]: {len(pts)} points but {len(nrm)} normals")
            continue
        bad = [f"scans[{i}].{name}: {c['file']} array {k!r} has {int((~np.isfinite(a).all(axis=1)).sum())} rows that are not finite" for name, k, a in
               (("points", key, pts), ("normals", nkey, nrm)) if not np.isfinite(a).all()]
        if not bad and (np.linalg.norm(nrm, axis=1) < 1e-9).any():
            bad.append(f"scans[{i}].normals: {c['file']} array {nkey!r} has {int((np.linalg.norm(nrm, axis=1) < 1e-9).sum())} normals of zero length")
        if bad:
            problems += bad
            continue
        scans.append(Scan(pts, nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12), list(c["views"])))
    ids = {v.id for v in views}
    for i, c in enumerate(raw.get("scans", [])):
        for vid in c["views"]:
            if vid not in ids:
                problems.append(f"scans[{i}].views: {vid!r} is not a view id")
    floor = None
    if "floor" in raw:
        n = np.array(raw["floor"]["normal"], float)
        floor = (n / np.linalg.norm(n), float(raw["floor"]["offset"]) / float(np.linalg.norm(n)))
    m = scale["m_per_unit"]
    centres = np.array([camera_centre_m(v, m) for v in views])
    axes = np.array([v.R.T @ np.array([0.0, 0.0, 1.0]) for v in views])
    look = scanmod.look_point(centres, axes)
    obj, reason = None, ""
    if floor is not None:
        up = floor[0]
        if scans:
            obj = scanmod.extract(scans[0].points * m, floor[0], floor[1] * m, look, float(np.median(np.linalg.norm(centres - look, axis=1))))
            if obj is None:
                reason = "no object cluster above the floor plane near the point the cameras look at"
    else:
        if scans:
            reason = "the scans have no floor plane"
        up = -np.mean([v.R.T @ np.array([0.0, 1.0, 0.0]) for v in views], axis=0)
        up = up / np.linalg.norm(up)
    centre = obj.centre if obj is not None else look
    clear = raw.get("clear")
    return ViewSet(folder, float(scale["m_per_unit"]), float(scale["relative_uncertainty"]), str(scale["source"]), _pose_matrix(raw), views, scans, floor,
                   list(raw.get("ignore", [])), list(raw.get("exceptions", [])), None if clear is None else float(clear["thickness_mm"]),
                   list(raw.get("see_through", [])), problems, obj, up, centre, reason)


def undistort(img: np.ndarray, K: np.ndarray, radial: tuple[float, ...]) -> np.ndarray:
    """The picture as a pinhole camera with the same K would have taken it: x_d = x (1 + k1 r^2 + k2 r^4) is undone."""
    if not radial or not any(radial):
        return img
    from scipy.ndimage import map_coordinates
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    xn, yn = (xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1]
    r2 = xn ** 2 + yn ** 2
    k = list(radial) + [0.0] * (2 - len(radial))
    f = 1 + k[0] * r2 + k[1] * r2 ** 2
    src = [yn * f * K[1, 1] + K[1, 2] - 0.5, xn * f * K[0, 0] + K[0, 2] - 0.5]
    chans = [map_coordinates(img[..., c].astype(float), src, order=1, mode="nearest") for c in range(img.shape[2])]
    return np.clip(np.stack(chans, axis=2) + 0.5, 0, 255).astype(np.uint8)


def read_picture(view: View, max_side: int = WORK_MAX_PX):
    """(rgb uint8 undistorted and reduced to at most `max_side` pixels, factor to full size, full-size (w, h))."""
    from fab_agent.simasset import render
    img = undistort(render.read_photo(view.image), view.K, view.radial)
    h, w = img.shape[:2]
    factor = min(1.0, max_side / max(h, w))
    if factor < 1.0:
        img = render.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))))
    return img, factor, (w, h)


def camera_for(view: View, vs: ViewSet, pose: tuple[np.ndarray, np.ndarray], full_size: tuple[int, int], factor: float = 1.0) -> raster.Camera:
    """The camera of `view` in the asset frame (metres), for the asset placed at `pose` in the scan frame, at the picture scale `factor`."""
    r_pose, t_pose = pose
    r_cam = view.R @ r_pose
    t_cam = view.R @ t_pose + view.t * vs.m_per_unit
    cam = raster.Camera(view.K, r_cam, t_cam, full_size)
    return cam.scaled(factor) if factor != 1.0 else cam


def gray(rgb: np.ndarray) -> np.ndarray:
    """Luma of an sRGB picture in [0, 1], not linearised (gradients are compared, not light amounts)."""
    x = rgb.astype(np.float32) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
