"""Measurements of an asset against posed pictures and two scans of the real object.

The asset is placed in the scan frame, its surface is cut into cells, and three kinds of evidence are gathered for every cell:

- position: the coloured render (materials' base colours, silhouettes, no shading) of a window around the cell is registered to every
  picture that sees the cell; the image shifts of all pictures give the 3D displacement of the cell, with a covariance in which the
  picture's viewing direction (15 x 15 degree bins) is the unit of evidence. The same shifts fit the pose and the scale of the asset.
- extra: the model has contrast that no picture shows (the best normalised correlation within a few mm of the cell's place is low).
- missing: a picture has structure that the model's colour and normals cannot explain under any distant light, and the pictures'
  patches agree with each other when laid on the model's surface, so it is fixed to the surface and is not a reflection.

Every limit is computed from the data at hand: the cell edge is the object's size over 40, the windows and radii are fixed multiples
of it, and the smallest error the pictures can prove (`error_floor`) is three times a spread, one pixel and the refraction of
see-through material added in quadrature. The spread of the position floor is the repeatability of two disjoint picture sets at the
asset's cells; the surfaces of the two scans have their own floor (`evidence`). A
floor above `CEILING_REL` of the object's size is too coarse to prove anything and its checks are not run. Nothing here knows a part
name, the asset's frame or who built it.
Numpy, scipy and opencv; processes are forked and everything is deterministic.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy import stats
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from fab_agent.simasset import floorbg, raster

CELL_REL = 1 / 40  # cell edge, of the object's size
WINDOW_CELLS = 2.6  # the window registered around a cell: a defect shows in at least three adjoining cells
SEARCH_CELLS = 1.4  # how far the picture is searched for the render
NEAR_CELLS = 0.35  # "near its place": the best correlation within this distance counts for the extra check
CLUSTER_RADIUS_CELLS = 1.57  # cells closer than this are one cluster
CLUSTER_MIN_CELLS = 3
BIN_DEG = 15  # viewing directions in bins of this size are the unit of evidence
MIN_BINS = 4
MIN_COS_POSITION = 0.02  # a cell is seen by a picture within 89 degrees: the outline fixes the normal displacement of a plain shell
MIN_COS_STRUCTURE = 0.35
MIN_COS_AGREE = 0.4
NCC_MIN = 0.8  # a registration is informative above this correlation and MODEL_CONTRAST
CONTRAST_MIN = 0.08  # of full range: a picture has structure above this
MODEL_FLAT = 0.04  # the model says "uniform" below this contrast; a picture says "structure" above CONTRAST_MIN
MODEL_CONTRAST = 0.03  # a pattern of the model is judged, and registered, from this contrast up: pictures of a right print still correlate with it, a wrong print does not
NEAR_NCC_MAX = 0.5  # the model explains under a quarter of the picture's local contrast
PATTERN_MIN = 0.02  # the model's own pattern is looked for under the light when it has at least this contrast there
GUESS_FLAT = 0.02  # a guessed background is used, for the outline against it, where the picture beside the object is this plain
LIGHT_RANK = 0.02  # light terms weaker than this part of the constant (the direction hardly changes) are left out
GREY_NOISE = 0.004  # one grey level of 255
TURN_MIN = 0.1  # the surface's direction changes by at least this (6 degrees) in a window with more than one face
KNOWN_MIN = 0.6  # of a window's pixels the render must know (the object, or the rebuilt floor)
UNEXPLAINED_R2, UNEXPLAINED_RES = 0.5, 0.04
AGREEMENT_MIN = 0.7  # of the bins' patches laid on the model's surface
VOTE_SHARE = 0.75  # of >= MIN_BINS bins agree
STRETCH_BLOCK_DEG = 45
AGREE_HALF_CELLS = 1.13  # half edge of the surface patch whose pictures are compared
AGREE_DROP_CELLS = 1.04  # model surface lower than this below the cell is not part of the patch
AGREE_REACH_CELLS = 1.215  # the bins' agreement is the best over depths along the normal this far each way, in steps of AGREE_STEP_PIXELS
AGREE_STEP_PIXELS = 1.355  # of the picture's pixel on the object (about 0.4 mm for a 25 cm object in 640 pixel pictures)
FLAT_BACKGROUND_CELLS = 1.3  # the render's background is the picture's own, from the nearest pixel at least this far (cells) from the silhouette
REPEAT_DIRECTION_PIXELS = 2.0  # repeatability uses the directions both picture sets determine to within this many pixels
RIGID_FLOOR_PIXELS = 0.4  # the spread of the held-out photo's observations is never taken below this many pixels
OBSERVATION_MAX_PIXELS = 1.8  # an observation counts when its standard deviation is below this many pixels
SHIFT_ITERATIONS = 3
REFRACTION_INDEX = 1.5
CEILING_REL = 0.01  # an error floor above this part of the object's size proves nothing of use, and its checks are not run
STRETCH_MIN_SECTORS = 4  # azimuth sectors that must remain for the jackknife of the stretch's standard errors
SAMPLE_ROW = 4096  # picture positions in one row of a remap
SPREAD_MIN_CELLS = 50  # cells that both scans (or both picture sets) must show for a spread to be measured
MIN_CELL_VIEWS = 3
P_LEVEL = 0.001  # position: Student t half width at 99.9 %
MIN_CONSISTENT = 0.6
EXCEPTION_MAX_SHARE = 0.05  # declared exceptions: at most this share of the measured cells (the surface the pictures saw)

COL = SimpleNamespace(cell=0, flag=1, dx=2, dy=3, ncc=4, gxx=5, gxy=6, gyy=7, contrast=8, edge=9, cos=10, near=11, bin=12)  # columns of a registration row; contrast: of what the light terms and the unknown pixels leave of the render's window
LUM = np.array([0.299, 0.587, 0.114])
_G: SimpleNamespace | None = None  # shared with forked workers


def pmap(fn, items, workers: int, chunksize: int = 3):
    """`fn` over `items` in order, in forked processes sharing the module's state (`_G`), or in this one when `workers` is 1."""
    items = list(items)
    import cv2
    cv2.setNumThreads(1)  # a forked process that finds opencv's thread pool running in its parent waits for it for ever
    if workers <= 1 or len(items) < 2:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(min(workers, len(items)), mp_context=multiprocessing.get_context("fork")) as pool:
        return list(pool.map(fn, items, chunksize=chunksize))


def workers_default() -> int:
    return max(1, min(8, os.cpu_count() or 1))


# ------------------------------------------------------------------ model and cells

@dataclass
class Placed:
    """The asset in the scan frame: a rotation, a translation (metres) and a uniform scale of the asset's vertices."""
    scene: raster.Scene  # asset frame, metres
    R: np.ndarray
    t: np.ndarray
    k: float = 1.0

    def scene_in_scan(self) -> raster.Scene:
        return self.scene.transformed(self.R, self.t, self.k)

    def to_asset(self, p: np.ndarray) -> np.ndarray:
        return ((p - self.t) @ self.R) / self.k

    def apply(self, x: np.ndarray, centre: np.ndarray) -> None:
        """A correction x = (translation mm, rotation (rad x 100 per 100 mm), scale (% per 100 mm)) about `centre`, in the scan frame."""
        w = x[3:6] * 1e-3 / 0.1
        th = float(np.linalg.norm(w))
        if th < 1e-12:
            rot = np.eye(3)
        else:
            kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / th
            rot = np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * kx @ kx
        k = 1 + x[6] * 1e-3 / 0.1
        self.t = k * (rot @ (self.t - centre)) + centre + x[:3] * 1e-3
        self.R = rot @ self.R
        self.k *= k


def bin_of(cam_centre: np.ndarray, centre: np.ndarray, axes: np.ndarray) -> int:
    """The 15 x 15 degree bin (azimuth about the vertical, elevation) of a camera, as one integer."""
    w = cam_centre - centre
    az = math.degrees(math.atan2(w @ axes[0], w @ axes[1]))
    el = math.degrees(math.asin(float(np.clip(w @ axes[2] / np.linalg.norm(w), -1, 1))))
    return int((az + 180) // BIN_DEG) * 100 + int(el // BIN_DEG) + 20


def floor_axes(up: np.ndarray) -> np.ndarray:
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a = a / np.linalg.norm(a)
    return np.array([a, np.cross(up, a), up])


def sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The values of `img` at the picture positions (u, v), any number of them, interpolated between pixel centres; the border pixel outside.
    OpenCV takes at most 32766 positions in a row, so they are laid out in several rows."""
    import cv2
    n = len(u)
    rows = -(-n // SAMPLE_ROW) or 1
    at = np.zeros((2, rows * SAMPLE_ROW), np.float32)
    at[0, :n], at[1, :n] = u - 0.5, v - 0.5
    return cv2.remap(img, at[0].reshape(rows, -1), at[1].reshape(rows, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n]


def visible(p, n, cam: raster.Camera, z: np.ndarray, cos_min: float, tol: float):
    """(ok, u, v, depth, cos) of surface points seen by `cam` against its depth buffer `z`."""
    u, v, d = cam.project(p)
    w, h = cam.size
    with np.errstate(invalid="ignore"):
        ok = (d > 0) & (u > 2) & (v > 2) & (u < w - 3) & (v < h - 3)
    ui = np.clip(np.nan_to_num(u), 0, w - 1).astype(int)
    vi = np.clip(np.nan_to_num(v), 0, h - 1).astype(int)
    r = cam.centre - p
    c = (r * n).sum(1) / np.maximum(np.linalg.norm(r, axis=1), 1e-12)
    ok &= (c > cos_min) & (d < z[vi, ui] + tol)
    return ok, u, v, d, c


def make_cells(placed_scene: raster.Scene, cams: list[raster.Camera], rend: list, cell: float):
    """Visible surface points on a grid of `cell`: position, mean normal, part and the number of views of one cell's samples."""
    P, N, I = [], [], []
    normals = placed_scene.face_normals
    for cam, (z, t) in zip(cams, rend):
        y, x = np.nonzero(t >= 0)
        y, x = y[::7], x[::7]
        if not len(y):
            continue
        p = cam.backproject(x + 0.5, y + 0.5, z[y, x].astype(float))
        nn = normals[t[y, x]]
        nn = nn * np.sign((nn * (cam.centre - p)).sum(1))[:, None]
        c = (nn * (cam.centre - p)).sum(1) / np.linalg.norm(cam.centre - p, axis=1)
        k = c > 0.3
        P.append(p[k])
        N.append(nn[k])
        I.append(placed_scene.part[t[y, x]][k])
    P, N, I = np.concatenate(P), np.concatenate(N), np.concatenate(I)
    key = np.floor(P / cell).astype(int)
    ax = np.abs(N).argmax(1)
    key = np.c_[key, ax * 2 + (N[np.arange(len(N)), ax] > 0)]
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    mean = np.stack([np.bincount(inv, P[:, d]) for d in range(3)], 1) / cnt[:, None]
    d = np.linalg.norm(P - mean[inv], axis=1)
    o = np.lexsort((d, inv))
    first = np.r_[0, np.nonzero(np.diff(inv[o]))[0] + 1]
    j = o[first]
    nm = np.stack([np.bincount(inv, N[:, q]) for q in range(3)], 1)
    nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-12)
    k = cnt >= 20
    return P[j][k], nm[k], I[j][k]


def _render_one(i: int):
    g = _G
    return raster.render_ids(g.scene, g.cams[i])


def render_all(scene: raster.Scene, cams: list[raster.Camera], workers: int) -> list:
    global _G
    _G = SimpleNamespace(scene=scene, cams=cams)
    return pmap(_render_one, range(len(cams)), workers, chunksize=2)


# ------------------------------------------------------------------ registration of the render to a picture

def flat_render(lum: np.ndarray, gray: np.ndarray, cam: raster.Camera, z: np.ndarray, t: np.ndarray, cell: float, floor: tuple | None = None):
    """(picture, blurred render, object mask, known pixels): the model's base colours, silhouettes and no shading. Outside the object the render carries
    the floor's picture (`floorbg`: (value, valid) through this camera) where it is valid, and elsewhere the picture's own blurred
    background, taken from the nearest pixel at least `FLAT_BACKGROUND_CELLS` cells from the silhouette: a guess, not a known pixel."""
    import cv2
    s = t >= 0
    known = s if floor is None else s | floor[1]
    f = cam.K[0, 0] / max(float(np.median(z[s])), 1e-6)
    far = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5) > FLAT_BACKGROUND_CELLS * cell * f
    gb = cv2.GaussianBlur(gray, (0, 0), 3)
    if far.any():
        _, lab = cv2.distanceTransformWithLabels((~far).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(int(lab.max()) + 1, np.float32)
        lut[lab[far]] = gb[far]
        o = lut[lab]
    else:
        o = np.full(gray.shape, float(np.median(gb)), np.float32)
    if floor is not None:
        o = np.where(floor[1], floor[0], o).astype(np.float32)
    o[s] = np.clip(lum[t[s]], 0, 1) * 0.85
    return gray, cv2.GaussianBlur(o, (0, 0), 0.8), s, known


def light_map(T: np.ndarray, G: np.ndarray, N: np.ndarray, known: np.ndarray):
    """(correlation at every shift, what is left of `T`): the normalised correlation of the render window `T` with the picture `G` (larger by the
    search on every side) over the `known` pixels, when both are freed of a constant and of the light terms `N` (h, w, k). Projecting the terms out
    of the window makes the numerator one correlation, and the picture's own rest its energy less that of its projections, so the map is exact."""
    import cv2
    M = known.astype(np.float32)
    A = np.concatenate([M[..., None], N * M[..., None]], -1).reshape(-1, N.shape[-1] + 1).astype(float)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    Q = U[:, s > LIGHT_RANK * s[0]]
    a = (T * M).ravel().astype(float)
    a -= Q @ (Q.T @ a)
    G = (G - float(G.mean())).astype(np.float32)
    corr = lambda x: cv2.matchTemplate(G, x.reshape(T.shape).astype(np.float32), cv2.TM_CCORR).astype(float)
    rest = cv2.matchTemplate(G * G, M, cv2.TM_CCORR).astype(float) - sum(corr(q) ** 2 for q in Q.T)
    cc = corr(a) / np.sqrt(max(float(a @ a), 1e-12) * np.maximum(rest, M.sum() * GREY_NOISE ** 2))
    return np.clip(cc, -1, 1).astype(np.float32), a.reshape(T.shape).astype(np.float32)


def under_light(T: np.ndarray, G: np.ndarray, N: np.ndarray, known: np.ndarray, reach: float) -> float:
    """The best correlation, over shifts of up to `reach` pixels, of the render window `T` with the picture `G` when both are freed of what
    the light may add: a brightness of its own for the object and for every direction its surface faces (`N`: object mask and normals, (h, w, 4)).
    Guessed background takes no part. The render has no shading, so a step of brightness between two
    faces of one colour would otherwise hide a pattern that is there. A part or a print that the picture lacks gains nothing: its pattern is
    not in the picture, and the picture's own edges stay in what is left. -1 when the window shows too little of the model's own pattern."""
    if known.mean() < KNOWN_MIN:
        return -1.0
    cc, a = light_map(T, G, N, known)
    if a[known].std() < PATTERN_MIN:
        return -1.0
    r = (G.shape[0] - T.shape[0]) // 2
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return float(cc[np.hypot(xx, yy) <= reach].max())


def _register_view(k: int) -> np.ndarray:
    """One registration row (see `COL`) per cell seen by picture `k`; cells whose window leaves the picture are left out."""
    import cv2
    c = _G
    pic, (z, t) = c.pics[k], c.rend[k]
    cam = pic.cam
    bg = c.floor.background(k, cam, cam.size) if c.floor is not None else None
    g, o, s, known = flat_render(c.lum, pic.gray, cam, z, t, c.cell, bg)
    gap = bg[2] & ~s if bg is not None else np.zeros(s.shape, bool)
    guess = ~known
    beside = guess & (cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5) > NEAR_CELLS * c.cell * cam.K[0, 0] / max(float(np.median(z[s])), 1e-6)) if s.any() else guess
    facing = np.zeros((*g.shape, 4), np.float32)
    facing[s, 0] = 1
    facing[s, 1:] = c.face_normals[t[s]]
    facing = cv2.GaussianBlur(facing, (0, 0), 0.8)
    ok, u, v, d, cs = visible(c.p, c.n, cam, z, MIN_COS_POSITION, c.depth_tol)
    if pic.ignore is not None:
        ui, vi = np.clip(np.nan_to_num(u), 0, cam.size[0] - 1).astype(int), np.clip(np.nan_to_num(v), 0, cam.size[1] - 1).astype(int)
        ok &= ~pic.ignore[vi, ui]
    H, Wd = g.shape
    res = []
    for i in np.nonzero(ok)[0]:
        f = cam.K[0, 0] / d[i]
        h = max(6, int(round(c.window / 2 * f)))
        r = max(4, int(round(c.search * f)))
        x, y = int(u[i]), int(v[i])
        if x - h - r < 0 or y - h - r < 0 or x + h + r + 1 > Wd or y + h + r + 1 > H:
            continue
        T = o[y - h:y + h + 1, x - h:x + h + 1]
        G = g[y - h - r:y + h + r + 1, x - h - r:x + h + r + 1]
        sT = float(T.std())
        if sT < 0.02:
            res.append((i, 0, 0, 0, 0, 0, 0, 0, sT, 0, cs[i], 0))
            continue
        at = np.s_[y - h:y + h + 1, x - h:x + h + 1]
        hidden = gap[at]
        if guess[at].any():
            near_by = beside[y - h - r:y + h + r + 1, x - h - r:x + h + r + 1]
            if near_by.any() and float(G[near_by].std()) > GUESS_FLAT:  # the picture has a pattern or an edge there that the guess does not know
                hidden = guess[at]
        if hidden.any():  # kept clear of the outline by the render's blur and one pixel: a shift would else bring the unknown strip into the match on one side only
            hidden = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if hidden.mean() > 1 - KNOWN_MIN:  # mostly background that is not known: this picture says nothing about the cell
            continue
        turn = facing[at][..., 1:]  # how the surface's direction departs from its mean over the window's object pixels; none outside the object
        turn = turn - facing[at][..., :1] * (turn.sum((0, 1)) / max(float(facing[at][..., 0].sum()), 1e-6))
        rest = T
        if hidden.any() or np.abs(turn).max() > TURN_MIN:  # a step of light between two faces is no displacement, the outline against the background is one
            cc, rest = light_map(T, G, turn, ~hidden)
            sT = float(rest[~hidden].std())
            if sT < PATTERN_MIN:  # what is known of the window is plain: the model says nothing here that a picture could deny
                res.append((i, 0, 0, 0, 0, 0, 0, 0, sT, 0, cs[i], 0))
                continue
        else:
            cc = cv2.matchTemplate(G, T, cv2.TM_CCOEFF_NORMED)
        _, mx, _, (a0, b0) = cv2.minMaxLoc(cc)
        e = 0
        dx, dy = float(a0 - r), float(b0 - r)
        if 0 < a0 < 2 * r and 0 < b0 < 2 * r:
            q = cc[b0 - 1:b0 + 2, a0 - 1:a0 + 2]
            dd = 2 * q[1, 1] - q[1, 0] - q[1, 2]
            dx += np.clip(0.5 * (q[1, 2] - q[1, 0]) / max(dd, 1e-6), -0.5, 0.5)
            dd = 2 * q[1, 1] - q[0, 1] - q[2, 1]
            dy += np.clip(0.5 * (q[2, 1] - q[0, 1]) / max(dd, 1e-6), -0.5, 0.5)
        else:
            e = 1
        gx = cv2.Sobel(rest, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(rest, cv2.CV_32F, 0, 1, ksize=3) / 8
        if hidden.any():
            seen = cv2.erode((~hidden).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
            gx, gy = gx * seen, gy * seen
        k_info = 1 / (max(1 - mx * mx, 0.02) * max(sT, 1e-3) ** 2 * 12)  # information per px^2, 12 px correlation area
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        rr = np.hypot(xx, yy) / f
        near = cc[rr <= c.near].max()
        if near < NEAR_NCC_MAX and sT >= MODEL_CONTRAST and cs[i] > MIN_COS_STRUCTURE:
            near = max(near, under_light(T, G, facing[at], known[at], c.near * f))
        res.append((i, 1, dx, dy, mx, k_info * (gx * gx).sum(), k_info * (gx * gy).sum(), k_info * (gy * gy).sum(), sT, e, cs[i], near))
    return np.array(res, np.float64).reshape(-1, 12)


def observations(rows: list, cams: list, p: np.ndarray, centre: np.ndarray, axes: np.ndarray, pixel_mm: float) -> np.ndarray:
    """Informative 1D observations from the registration rows: along the strong and the weak direction of each patch's structure
    tensor. Columns: cell, unit 3D direction (3), shift (mm), its standard deviation (mm), bin, ncc, picture index, 0/1 direction."""
    out = []
    for k, x in enumerate(rows):
        x = x[(x[:, COL.flag] == 1) & (x[:, COL.ncc] > NCC_MIN) & (x[:, COL.contrast] >= MODEL_CONTRAST) & (x[:, COL.edge] == 0)] if len(x) else x
        if not len(x):
            continue
        cam = cams[k]
        b = bin_of(cam.centre, centre, axes)
        G = np.stack([np.stack([x[:, COL.gxx], x[:, COL.gxy]], 1), np.stack([x[:, COL.gxy], x[:, COL.gyy]], 1)], 1)
        w_, U = np.linalg.eigh(G)
        i = x[:, 0].astype(int)
        X = cam.to_camera(p[i])
        f = cam.K[0, 0]
        z0 = np.zeros(len(X))
        Jx = np.stack([f / X[:, 2], z0, -f * X[:, 0] / X[:, 2] ** 2], 1) @ cam.R
        Jy = np.stack([z0, f / X[:, 2], -f * X[:, 1] / X[:, 2] ** 2], 1) @ cam.R
        for e in (1, 0):
            u = U[:, :, e]
            s2 = 1 / np.maximum(w_[:, e], 1e-9)
            keep = (w_[:, e] > 0.2 * w_[:, 1]) & (s2 < (OBSERVATION_MAX_PIXELS * pixel_mm) ** 2)
            cshift = (x[:, COL.dx:COL.dy + 1] * u).sum(1)
            J = u[:, :1] * Jx + u[:, 1:] * Jy
            g = np.linalg.norm(J, axis=1)
            q = np.c_[i, J / g[:, None], cshift / g * 1e3, np.sqrt(s2) / g * 1e3, np.full(len(i), b), x[:, COL.ncc], np.full(len(i), k), np.full(len(i), e)]
            out.append(q[keep])
    return np.concatenate(out) if out else np.zeros((0, 10))


def rigid_shift(o: np.ndarray, floor_mm: float) -> float:
    """Length (mm) of the one 3D translation of the asset that best explains the observations of one picture (robust)."""
    D, y = o[:, 1:4], o[:, 4]
    w = np.ones(len(y))
    t = np.zeros(3)
    for _ in range(20):
        t = np.linalg.solve((D * w[:, None]).T @ D + 1e-6 * np.eye(3), (D * w[:, None]).T @ y)
        r = y - D @ t
        s = max(floor_mm, 1.48 * float(np.median(abs(r))))
        w = np.where(abs(r) < 4 * s, (1 - (r / 4 / s) ** 2) ** 2, 0) + 1e-6
    return float(np.linalg.norm(t))


def refine(p: np.ndarray, O: np.ndarray, floor_mm: float):
    """Robust least squares for the pose (translation mm, rotation, scale) from the observations; returns x and the centre."""
    i = O[:, 0].astype(int)
    D = O[:, 1:4]
    c = p.mean(0)
    q = (p[i] - c) * 1e3 / 100
    A = np.c_[D, np.cross(q, D), (q * D).sum(1)]
    cnt = np.bincount(i, minlength=len(p))
    w0 = 1 / cnt[i]
    x = np.zeros(A.shape[1])
    for _ in range(30):
        r = O[:, 4] - A @ x
        s = max(floor_mm, 1.48 * np.median(abs(r)))
        w = w0 * np.where(abs(r) < 4 * s, (1 - (r / 4 / s) ** 2) ** 2, 0)
        x = np.linalg.solve((A * w[:, None]).T @ A + 1e-6 * np.eye(A.shape[1]), (A * w[:, None]).T @ O[:, 4])
    return x, c


def stretch(p: np.ndarray, O: np.ndarray, scale_so_far: float, floor_mm: float) -> dict:
    """The size of the scan over the asset along its three principal directions: a symmetric 3 x 3 stretch fitted to the observations
    (after the pose and uniform scale), with a jackknife over 45 degree sectors of the viewing azimuth for the standard errors. With
    fewer than `STRETCH_MIN_SECTORS` sectors left the standard errors are nan and the stretch is not judged."""
    i = O[:, 0].astype(int)
    D = O[:, 1:4]
    c = p.mean(0)
    q = (p[i] - c) * 1e3 / 100
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    S = np.stack([q[:, a] * D[:, b] + (q[:, b] * D[:, a] if a != b else 0) for a, b in pairs], 1)
    A = np.c_[D, np.cross(q, D), S]
    w0 = 1 / np.bincount(i, minlength=len(p))[i]

    def fit(sel):
        x = np.zeros(A.shape[1])
        for _ in range(40):
            e = O[sel, 4] - A[sel] @ x
            s = max(floor_mm, 1.48 * np.median(abs(e)))
            w = w0[sel] * np.where(abs(e) < 4 * s, (1 - (e / 4 / s) ** 2) ** 2, 0)
            x = np.linalg.solve((A[sel] * w[:, None]).T @ A[sel] + 1e-6 * np.eye(A.shape[1]), (A[sel] * w[:, None]).T @ O[sel, 4])
        return x[6:] / 100  # relative stretch

    def principal(s):
        m = np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])
        w, U = np.linalg.eigh(m)
        return w, U

    full = fit(np.ones(len(O), bool))
    ref_w, ref_U = principal(full)
    az = (O[:, 6] // 100 // (STRETCH_BLOCK_DEG // BIN_DEG)).astype(int)
    jack, jack_scale = [], []
    for b in np.unique(az):
        sel = az != b
        if sel.sum() < 50:
            continue
        jw, jU = principal(fit(sel))
        # the matrix in the full fit's principal frame, so that the same directions are compared
        s = jU @ np.diag(jw) @ jU.T
        jack.append(np.diag(ref_U.T @ s @ ref_U))
        jack_scale.append(scale_so_far * (1 + float(np.mean(jw))))
    jack = np.array(jack)
    n = len(jack)
    judged = n >= STRETCH_MIN_SECTORS
    se = np.sqrt((n - 1) / n * ((jack - jack.mean(0)) ** 2).sum(0)) if judged else np.full(3, np.nan)
    scale_se = float(np.sqrt((n - 1) / n * ((np.array(jack_scale) - np.mean(jack_scale)) ** 2).sum())) / scale_so_far if judged else float("nan")
    sizes = scale_so_far * (1 + ref_w)
    return {"size_ratio": sizes, "se": se, "scale_se": scale_se, "axes": ref_U.T, "mean_ratio": float(sizes.mean()), "sectors": int(n), "judged": bool(judged)}


# ------------------------------------------------------------------ position from the observations

def solve_cell(o: np.ndarray, obs_floor: float, prior: float):
    """Robust 3D displacement (mm) of one cell with its covariance, view bins as the unit of evidence."""
    D = o[:, 1:4]
    y = o[:, 4]
    s = np.hypot(o[:, 5], obs_floor)
    b = np.unique(o[:, 6], return_inverse=True)[1].ravel()
    nb = b.max() + 1
    w0 = 1 / np.bincount(b)[b] / s ** 2
    pr = np.eye(3) / prior ** 2
    best = None
    for start in (None, 0):  # the least squares start and zero displacement
        d = np.zeros(3) if start == 0 else np.linalg.solve((D * w0[:, None]).T @ D + pr, (D * w0[:, None]).T @ y)
        for _ in range(15):
            r = (y - D @ d) / s
            w = w0 * np.where(abs(r) < 4, (1 - (r / 4) ** 2) ** 2, 0) + 1e-6 * w0
            d = np.linalg.solve((D * w[:, None]).T @ D + pr, (D * w[:, None]).T @ y)
        r = (y - D @ d) / s
        cost = (np.bincount(b, np.minimum(r * r, 16)) / np.bincount(b)).sum()
        if best is None or cost < best[0] - 1e-6:
            best = (cost, d, r, w)
    _, d, r, w = best
    A = (D * w[:, None]).T @ D + pr
    Ai = np.linalg.inv(A)
    inb = np.bincount(b, abs(r) < 3) / np.bincount(b)
    g = np.stack([np.bincount(b, w * (y - D @ d) * D[:, k]) for k in range(3)], 1)
    C = Ai @ (g.T @ g) @ Ai * nb / max(nb - 1, 1) + Ai
    lam, U = np.linalg.eigh(C)
    eff = np.array([(np.bincount(b, (D @ U[:, k]) ** 2 * (w > 0.05 * w0)) > 0.25).sum() for k in range(3)])
    return d, C, lam, U, eff, float((inb >= 0.5).mean()), nb


def _solve_chunk(args):
    O, a, b, obs_floor, prior = args
    out = []
    for lo, hi in zip(a, b):
        o = O[lo:hi]
        out.append(solve_cell(o, obs_floor, prior) if len(np.unique(o[:, 6])) >= MIN_CELL_VIEWS else None)
    return out


def solve_cells(O: np.ndarray, n_cells: int, obs_floor: float, prior: float, workers: int) -> list:
    o = O[np.argsort(O[:, 0], kind="stable")]
    if not len(o):
        return [None] * n_cells
    k = np.r_[0, np.nonzero(np.diff(o[:, 0]))[0] + 1, len(o)]
    cells = o[k[:-1], 0].astype(int)
    chunks = np.array_split(np.arange(len(cells)), max(1, min(workers * 3, len(cells))))
    res = pmap(_solve_chunk, [(o, k[c], k[c + 1], obs_floor, prior) for c in chunks if len(c)], workers, chunksize=1)
    out = [None] * n_cells
    for cs, rr in zip([c for c in chunks if len(c)], res):
        for ci, r in zip(cs, rr):
            out[cells[ci]] = r
    return out


def repeatability(sol_a: list, sol_b: list, limit_mm: float) -> float:
    """The 95th percentile (mm) of the difference of the displacements of the same place from two disjoint picture sets, along the
    directions both determine to within `limit_mm` (`REPEAT_DIRECTION_PIXELS` pixels)."""
    raw = []
    for x, y in zip(sol_a, sol_b):
        if x is None or y is None or x[5] < MIN_CONSISTENT or y[5] < MIN_CONSISTENT:
            continue
        w, U = np.linalg.eigh(x[1] + y[1])
        v = (x[0] - y[0]) @ U
        raw += [abs(v[k]) for k in range(3) if math.sqrt(max(w[k], 0)) < limit_mm]
    return float(np.percentile(raw, 95)) if len(raw) >= SPREAD_MIN_CELLS else float("nan")


def judge_position(sol: list, T: float):
    """Per cell: judged, failing, the displacement vector proven (mm, scan frame) and the largest half width (mm) of the directions
    that inform it (nan where none does)."""
    n = len(sol)
    J = np.zeros(n, bool)
    F = np.zeros(n, bool)
    V = np.zeros((n, 3))
    H = np.full(n, np.nan)
    for i, o in enumerate(sol):
        if o is None:
            continue
        d, C, lam, U, eff, cons, nb = o
        if cons < MIN_CONSISTENT:
            continue
        for k in range(3):
            if eff[k] < MIN_BINS - 1:
                continue
            h = stats.t.ppf(1 - P_LEVEL / 2, eff[k] - 1) * math.sqrt(max(lam[k], 0))
            H[i] = h if np.isnan(H[i]) else max(H[i], h)
            v = d @ U[:, k]
            if h < T:
                J[i] = True
            lo = abs(v) - h
            if lo > 0:
                V[i] += v * U[:, k]
            if lo > T:
                J[i] = F[i] = True
    return J, F, V, H


# ------------------------------------------------------------------ structure: extra and missing

def structure_extra(rows: list, cams: list, centre: np.ndarray, axes: np.ndarray, n_cells: int):
    """(judged, failing, best correlation near its place, too faint): per cell, over view bins. A cell is too faint when enough bins show it
    with a pattern of at least `PATTERN_MIN` but too few with `MODEL_CONTRAST`: whether the pictures have that pattern is not known."""
    L = []
    for k, x in enumerate(rows):
        if len(x):
            L.append(np.c_[x, np.full(len(x), bin_of(cams[k].centre, centre, axes))])
    judged = np.zeros(n_cells, bool)
    fail = judged.copy()
    faint = judged.copy()
    near = np.full(n_cells, np.nan)
    if not L:
        return judged, fail, near, faint
    X = np.concatenate(L)
    X = X[X[:, COL.cos] > MIN_COS_STRUCTURE]
    X = X[np.lexsort((X[:, COL.bin], X[:, COL.cell]))]
    i = np.r_[0, np.nonzero(np.diff(X[:, 0]))[0] + 1, len(X)]
    for a, b in zip(i[:-1], i[1:]):
        q = X[a:b]
        c = int(q[0, 0])
        k = [np.median(u[u[:, COL.contrast] >= MODEL_CONTRAST, COL.near]) for u in (q[q[:, COL.bin] == v] for v in np.unique(q[:, COL.bin]))
             if (u[:, COL.contrast] >= MODEL_CONTRAST).any()]
        if len(k) >= MIN_BINS:
            judged[c] = True
            near[c] = np.median(k)
            fail[c] = np.mean(np.array(k) < NEAR_NCC_MAX) >= VOTE_SHARE
        else:
            faint[c] = len(np.unique(q[q[:, COL.contrast] >= PATTERN_MIN, COL.bin])) >= MIN_BINS
    return judged, fail, near, faint


def _unexplained_view(k: int) -> np.ndarray:
    """Per cell seen by picture `k`: (cell, R^2 of the patch on the model's own colour and normals, picture contrast, residual)."""
    import cv2
    c = _G
    pic, (z, t) = c.pics[k], c.rend[k]
    cam = pic.cam
    g = cv2.GaussianBlur(pic.gray, (0, 0), 1.0)
    s = t >= 0
    H, Wd = g.shape
    F = np.zeros((H, Wd, 5), np.float32)
    y, x = np.nonzero(s)
    P = cam.backproject(x + 0.5, y + 0.5, z[s].astype(float))
    nn = c.face_normals[t[s]]
    nn = nn * np.sign((nn * (cam.centre - P)).sum(1))[:, None]
    F[s, 0] = 1
    F[s, 1] = c.lum[t[s]]
    F[s, 2:] = nn
    F = cv2.GaussianBlur(F, (0, 0), 1.2)
    F[s] /= np.maximum(F[s][:, :1], 0.05)
    ok, u, v, d, cs = visible(c.p, c.n, cam, z, MIN_COS_STRUCTURE, c.depth_tol)
    if pic.ignore is not None:
        ui, vi = np.clip(np.nan_to_num(u), 0, cam.size[0] - 1).astype(int), np.clip(np.nan_to_num(v), 0, cam.size[1] - 1).astype(int)
        ok &= ~pic.ignore[vi, ui]
    sl = cv2.erode(s.astype(np.uint8), np.ones((3, 3))) > 0
    out = []
    for i in np.nonzero(ok)[0]:
        f = cam.K[0, 0] / d[i]
        h = max(6, int(round(c.window / 2 * f)))
        q = max(1, int(round(c.shift * f)))
        x0, y0 = int(u[i]), int(v[i])
        if x0 - h - q < 0 or y0 - h - q < 0 or x0 + h + q + 1 > Wd or y0 + h + q + 1 > H:
            continue
        A = F[y0 - h:y0 + h + 1:2, x0 - h:x0 + h + 1:2].reshape(-1, 5)
        k_ = sl[y0 - h:y0 + h + 1:2, x0 - h:x0 + h + 1:2].ravel()
        if k_.mean() < 0.6:
            continue
        A = A[k_].astype(float)
        Gi = np.linalg.inv(A.T @ A + np.diag([1e-6] + [1e-3 * len(A) * 0.01] * 4))
        best = (-1.0, 0.0, 0.0)
        for dy in (-q, 0, q):
            for dx in (-q, 0, q):
                b = g[y0 - h + dy:y0 + h + 1 + dy:2, x0 - h + dx:x0 + h + 1 + dx:2].ravel()[k_].astype(float)
                w = Gi @ (A.T @ b)
                rs = ((b - A @ w) ** 2).mean()
                vr = b.var()
                r2 = 1 - rs / (vr + 1e-9)
                if r2 > best[0]:
                    best = (r2, math.sqrt(vr), math.sqrt(rs))
        out.append((i, *best))
    return np.array(out, float).reshape(-1, 4)


def _agreement_chunk(idx):
    """For the cells `idx`: how well the pictures agree with each other when a patch of the model's surface is moved along its normal
    by each of the depths of `AGREE_REACH_CELLS`; (cell, bins, agreement at each depth) per cell with enough evidence."""
    c = _G
    NG = 21
    half = c.agree_half
    k = half * 2 / NG
    out = []
    ds = c.agree_depths
    for i in idx:
        p, n = c.p[i], c.n[i]
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.8 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        ids = np.array(c.tri_tree.query_ball_point(p, 3.5 * half), int)
        if not len(ids):
            continue
        ids = ids[c.opaque_tri[ids]]
        if not len(ids):
            continue
        q = c.tri_vertices[ids] - p
        uvz = np.stack([(q @ a + half) / k, (q @ b + half) / k, 1 - (q @ n)], -1)
        z = np.full(NG * NG, np.inf)
        for _, pix, zz in raster.covered(uvz, np.arange(len(ids)), NG, NG, perspective=False):
            np.minimum.at(z, pix, zz)
        z = z.reshape(NG, NG)
        h = 1 - z
        h[~(h > -AGREE_DROP_CELLS * c.cell)] = np.nan
        gr = (np.arange(NG) + 0.5) * k - half
        X = p + gr[None, :, None] * a + gr[:, None, None] * b + np.nan_to_num(h)[..., None] * n
        ok = np.isfinite(h)
        if ok.mean() < 0.5:
            continue
        S_, B = [], []
        for j, pic in enumerate(c.pics):
            cam = pic.cam
            if pic.group < 0 or not c.agree_vis[j][i]:
                continue
            u, v, d = cam.project(X[ok])
            w_, h_ = cam.size
            if not (np.isfinite(u).all() and np.isfinite(v).all()) or u.min() < 9 or v.min() < 9 or u.max() > w_ - 10 or v.max() > h_ - 10:
                continue
            if (d > c.rend[j][0][v.astype(int), u.astype(int)] + 0.52 * c.cell).mean() > 0.15:
                continue
            Y = (X[ok][None] + ds[:, None, None] * n).reshape(-1, 3)
            u, v, _ = cam.project(Y)
            sm = sample(c.blurred[j], u, v).reshape(len(ds), -1)
            S_.append(sm)
            B.append(c.bins[j])
        if len(S_) < 3:
            continue
        A, B = np.array(S_, np.float32), np.array(B)
        sd = A.std(2)
        x = (A - A.mean(2, keepdims=True)) / (sd[..., None] + 0.004)
        ub = np.unique(B)
        x = np.stack([x[B == bb].mean(0) for bb in ub])
        nb = len(ub)
        if nb < MIN_BINS - 1:
            continue
        N = x.shape[2]
        full = ((x.sum(0) ** 2).sum(1) / N - (x ** 2).sum((0, 2)) / N) / (nb * (nb - 1))
        out.append((i, nb, float(full.max())))
    return out


def agreement(cells_n: int, workers: int) -> np.ndarray:
    """Per cell, the best agreement between the view bins over the depths of `AGREE_REACH_CELLS`; nan where it could not be measured."""
    order = np.random.default_rng(0).permutation(cells_n)
    chunks = np.array_split(order, max(1, min(24, cells_n // 10 or 1)))
    res = pmap(_agreement_chunk, chunks, workers, chunksize=1)
    out = np.full(cells_n, np.nan)
    for r in res:
        for i, nb, f in r:
            out[i] = f
    return out


def structure_missing(per_view: list, cams: list, centre: np.ndarray, axes: np.ndarray, agree: np.ndarray, n_cells: int):
    """(judged, failing, unexplained residual): picture structure the model's colours and normals cannot explain, fixed to the surface."""
    X = []
    for k, x in enumerate(per_view):
        if len(x):
            X.append(np.c_[x, np.full(len(x), bin_of(cams[k].centre, centre, axes))])
    judged = np.zeros(n_cells, bool)
    fail = judged.copy()
    resid = np.full(n_cells, np.nan)
    if not X:
        return judged, fail, resid
    X = np.concatenate(X)
    X = X[np.argsort(X[:, 0], kind="stable")]
    i = np.r_[0, np.nonzero(np.diff(X[:, 0]))[0] + 1, len(X)]
    for a, b in zip(i[:-1], i[1:]):
        q = X[a:b]
        ub = [q[q[:, 4] == u] for u in np.unique(q[:, 4])]
        c = int(q[0, 0])
        if len(ub) >= MIN_BINS and np.isfinite(agree[c]):
            judged[c] = True
            resid[c] = np.median([np.median(u[:, 3]) for u in ub])
            votes = np.mean([np.median((u[:, 3] > MODEL_FLAT) & (u[:, 1] < UNEXPLAINED_R2)) >= 0.5 for u in ub])
            fail[c] = votes >= VOTE_SHARE and agree[c] >= AGREEMENT_MIN
    return judged, fail, resid


# ------------------------------------------------------------------ clusters

def clusters(p: np.ndarray, ids: np.ndarray, radius: float) -> list[np.ndarray]:
    """Groups of cells (indices into p) connected through neighbours closer than `radius`, largest first."""
    ids = np.asarray(ids, int)
    if not len(ids):
        return []
    t = cKDTree(p[ids])
    nc, lab = connected_components(t.sparse_distance_matrix(t, radius) > 0)
    return sorted([ids[lab == c] for c in range(nc)], key=lambda q: -len(q))


# ------------------------------------------------------------------ the whole measurement

@dataclass
class Picture:
    id: str
    gray: np.ndarray  # (H, W) float32 in [0, 1]
    cam: raster.Camera  # scan frame, metres, at the picture's size
    group: int  # 0 or 1: the scan made from it; -1: in neither (registered, never used to fit)
    ignore: np.ndarray | None = None  # (H, W) bool: pixels not to be used


@dataclass
class Measurement:
    placed: Placed
    cell: float
    p: np.ndarray  # (N, 3) cell centres on the surface, scan frame, metres
    n: np.ndarray
    part: np.ndarray  # part index of each cell
    fit_count: int  # pictures used to fit
    floors: dict  # "position": the error floor of the position check, see `floor_entry`
    stretch: dict
    judged: dict  # channel -> bool per cell
    failed: dict
    value: dict  # channel -> per-cell value (correlation, residual)
    displacement: np.ndarray  # (N, 3) proven displacement, scan frame, mm
    position_half: np.ndarray  # (N,) half width of the displacement (mm), nan where no direction is informed
    O: np.ndarray
    extra_pictures: dict  # id -> {"observations", "shift_mm"}
    pose_steps: list = field(default_factory=list)
    floor_picture: dict = field(default_factory=dict)  # `floorbg.Floor.stats` of the last iteration; empty without a rebuilt floor


def _set_globals(**kw):
    global _G
    _G = SimpleNamespace(**kw)


def error_floor(spread_mm: float, pixel_mm: float, clear_mm: float) -> tuple[float, dict]:
    """The smallest error these pictures can prove: three times a spread (the repeatability of two disjoint picture sets for position,
    the spread of two scans for the surface comparison), one pixel, and the shift of what lies behind clear plastic of the given thickness, added in
    quadrature."""
    refraction = clear_mm * (1 - 1 / REFRACTION_INDEX)
    parts = {"spread_mm": spread_mm, "three_spreads_mm": 3 * spread_mm, "pixel_mm": pixel_mm, "refraction_mm": refraction}
    return math.hypot(3 * spread_mm, pixel_mm, refraction), parts


def floor_entry(spread_mm: float, pixel_mm: float, clear_mm: float, size_m: float, what: str) -> dict:
    """The error floor T of one check with the ceiling `CEILING_REL` of the object's size, and whether the check can be run: T must be
    finite and not above the ceiling, else `reason` says what the pictures cannot prove."""
    T, parts = error_floor(spread_mm, pixel_mm, clear_mm)
    ceiling = CEILING_REL * size_m * 1e3
    reason = ""
    if not math.isfinite(T):
        reason = f"the {what} could not be measured (fewer than {SPREAD_MIN_CELLS} places seen by both), so the error floor is not known"
    elif T > ceiling:
        reason = f"the pictures cannot prove errors smaller than {T:.1f} mm, over {CEILING_REL:.0%} of the object's size ({ceiling:.1f} mm)"
    return {"T_mm": T, "smallest_provable_error_mm": T, "ceiling_mm": ceiling, **parts, "usable": not reason, "reason": reason}


def measure(scene: raster.Scene, pose: tuple[np.ndarray, np.ndarray], pics: list[Picture], up: np.ndarray, size_m: float,
            clear_mm: float, workers: int | None = None, log=None, floor: tuple[np.ndarray, float] | None = None,
            object_points: np.ndarray | None = None, object_spacing_m: float = 0.0) -> Measurement:
    """Fit the asset's pose and scale to the pictures, then measure every cell of its surface. The pictures of group 0 and 1 made the two
    scans (any other picture is registered and never fits); the pictures' cameras are in the scan frame. `floor` is the floor plane (unit
    normal pointing up, offset in metres): its picture is rebuilt from the pictures for the renders' background (`floorbg`) at every
    iteration whose model has moved more than `floorbg.REBUILD_DRIFT` of the silhouette's margin since the last one, because the silhouettes
    it leaves out move with the pose; without it each render's background is the picture's own guess.
    `object_points` are the real object's scan points (scan frame, metres, `object_spacing_m` apart): the floor they hide is not rebuilt."""
    workers = workers or workers_default()
    log = log or (lambda *a: None)
    cell = size_m * CELL_REL
    axes = floor_axes(up)
    placed = Placed(scene, np.array(pose[0], float), np.array(pose[1], float))
    fit = [i for i, p in enumerate(pics) if p.group >= 0]
    lum = scene.colour @ LUM if scene.colour is not None else np.full(len(scene.triangles), 0.6)
    opaque_tri = scene.opaque[scene.part]
    steps = []
    base = dict(lum=lum, window=WINDOW_CELLS * cell, search=SEARCH_CELLS * cell, near=NEAR_CELLS * cell, depth_tol=NEAR_CELLS * cell,
                shift=0.22 * cell, cell=cell, floor=None, agree_half=AGREE_HALF_CELLS * cell, agree_vis=None, agree_depths=None)
    pixel_mm = None
    floor_stats: dict = {}
    fl, built = None, None  # the floor picture and the model's vertices it was built for
    for it in range(SHIFT_ITERATIONS + 1):
        ps = placed.scene_in_scan()
        log("iteration", it, "render")
        rend = render_all(ps, [p.cam for p in pics], workers)
        p, n, part = make_cells(ps, [pics[i].cam for i in fit], [rend[i] for i in fit], cell)
        if floor is not None and (built is None or np.linalg.norm(ps.vertices - built, axis=1).max() > floorbg.REBUILD_DRIFT * floorbg.MARGIN_CELLS * cell):
            fl = floorbg.build(pics, rend, floor[0], floor[1], ps.vertices, size_m, cell, pmap, workers, object_points, object_spacing_m)
            built = ps.vertices
            floor_stats = fl.stats if fl is not None else {}
            log("floor", floor_stats)
        _set_globals(pics=pics, rend=rend, p=p, n=n, face_normals=ps.face_normals, **{**base, "floor": fl})
        log("cells", len(p), "register")
        rows = pmap(_register_view, range(len(pics)), workers)
        log("registered")
        ok_px = []
        for i in fit[:: max(1, len(fit) // 12)]:
            cam = pics[i].cam
            ok, _, _, d, _ = visible(p, n, cam, rend[i][0], MIN_COS_POSITION, base["depth_tol"])
            if ok.any():
                ok_px.append(np.median(d[ok]) / cam.K[0, 0] * 1e3)
        pixel_mm = float(np.median(ok_px))
        O_all = observations(rows, [p_.cam for p_ in pics], p, p.mean(0), axes, pixel_mm)
        O = O_all[np.isin(O_all[:, 8], fit)]
        if it == SHIFT_ITERATIONS:
            break
        x, c = refine(p, O, 0.6 * pixel_mm)
        placed.apply(x, c)
        steps.append({"translation_mm": x[:3].tolist(), "rotation_deg": np.degrees(x[3:6] * 1e-2).tolist(), "scale": placed.k, "observations": int(len(O)),
                      "median_abs_shift_mm": float(np.median(abs(O[:, 4])))})
        log("pose step", it, steps[-1])
    n_cells = len(p)
    centre = p.mean(0)
    reach = AGREE_REACH_CELLS * cell
    base["agree_depths"] = np.arange(-reach, reach + 1e-9, AGREE_STEP_PIXELS * pixel_mm * 1e-3)
    obs_floor, prior = 0.85 * pixel_mm, 10 * pixel_mm
    groups = np.array([pics[int(v)].group for v in O[:, 8]])
    log("solve")
    sol = solve_cells(O, n_cells, obs_floor, prior, workers)
    sa = solve_cells(O[groups == 0], n_cells, obs_floor, prior, workers)
    sb = solve_cells(O[groups == 1], n_cells, obs_floor, prior, workers)
    repeat = repeatability(sa, sb, REPEAT_DIRECTION_PIXELS * pixel_mm)
    floors = {"position": floor_entry(repeat, pixel_mm, clear_mm, size_m, "repeatability of the two picture sets")}
    no = np.zeros(n_cells, bool)
    Jp, Fp, V, Hp = (judge_position(sol, floors["position"]["T_mm"]) if floors["position"]["usable"]
                     else (no, no, np.zeros((n_cells, 3)), np.full(n_cells, np.nan)))
    st = stretch(p, O, placed.k, 0.6 * pixel_mm)
    ex_j, ex_f, ex_v, ex_faint = structure_extra([rows[i] for i in fit], [pics[i].cam for i in fit], centre, axes, n_cells)
    ps = placed.scene_in_scan()
    import cv2
    blurred = [cv2.GaussianBlur(pic.gray, (0, 0), 0.7) for pic in pics]
    tri_v = ps.vertices[ps.triangles]
    agree_vis = [visible(p, n, pic.cam, rend[j][0], MIN_COS_AGREE, base["depth_tol"])[0] for j, pic in enumerate(pics)]
    bins = [bin_of(pic.cam.centre, centre, axes) for pic in pics]
    _set_globals(pics=pics, rend=rend, p=p, n=n, face_normals=ps.face_normals, tri_tree=cKDTree(tri_v.mean(1)), tri_vertices=tri_v,
                 opaque_tri=opaque_tri, blurred=blurred, bins=bins, **{**base, "agree_vis": agree_vis})
    log("unexplained")
    unexpl = pmap(_unexplained_view, fit, workers)
    log("agreement")
    agree = agreement(n_cells, workers)
    ms_j, ms_f, ms_v = structure_missing(unexpl, [pics[i].cam for i in fit], centre, axes, agree, n_cells)
    judged = {"position": Jp, "extra": ex_j, "missing": ms_j}
    failed = {"position": Fp, "extra": ex_f, "missing": ms_f}
    value = {"extra": ex_v, "missing": ms_v, "faint": ex_faint}
    extras = {}
    for i, pic in enumerate(pics):
        if pic.group < 0:
            o = O_all[O_all[:, 8] == i]
            extras[pic.id] = {"observations": int(len(o)), "shift_mm": rigid_shift(o, RIGID_FLOOR_PIXELS * pixel_mm) if len(o) else None}
    return Measurement(placed, cell, p, n, part, len(fit), floors, st, judged, failed, value, V, Hp, O, extras, steps, floor_stats)
