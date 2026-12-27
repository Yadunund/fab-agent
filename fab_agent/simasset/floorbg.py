"""The floor behind the model, as the other pictures show it.

The coloured render that is registered to a picture needs something behind the model. The floor is a known plane, so its picture is
rebuilt from all pictures and drawn behind the model through each picture's camera:

- the plane is cut into texels about as large as the finest picture's pixel on it;
- a picture gives a texel when the model's silhouette grown by `MARGIN_CELLS` cells (the pose is not exact) and `BLUR_PIXELS` pixels (the
  outline is blurred) does not hide it, nor the scan's points of the real object (a part the model lacks), nor an ignored region, and the
  picture's pixel does not smear over more than `SMEAR_MAX` texels (oblique views);
- the pictures differ in exposure: each is mapped to the median's exposure by a robust line (gain and offset) before the texel's value
  is taken;
- a texel's value for a picture is the median of the other pictures' values at the texel (leave one out), so that a picture is never
  compared with a background made from itself and a part that only it sees through is outvoted by the other viewing directions;
- a texel is used only when at least `MIN_VIEWS` other pictures give it and they agree: their inter-quartile spread is at most
  `SPREAD_REL` of the floor's contrast, and never under `SPREAD_NOISE` times the typical spread (the noise of the pictures). A texel whose
  pictures disagree (the parallax of a real part the model lacks, a moving shadow) is not used.

Where a pixel's ray misses the rebuilt area, or its texel is not used, the caller keeps its own guess of the background.
Numpy and opencv only; deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

MARGIN_CELLS = 0.1  # the model's silhouette is grown by this many cells (of the object's size over 40) for the pose error
REBUILD_DRIFT = 0.5  # the floor is rebuilt when the model has moved this part of the margin since it was built
BLUR_PIXELS = 1.5  # and by this many pixels for the blur of the outline in the pictures
MIN_VIEWS = 5  # other pictures that must give a texel
SMEAR_MAX = 3.0  # a pixel's footprint on the floor, along the viewing direction, at most this many texels
SPREAD_REL = 0.25  # the texel's inter-quartile spread, of the floor's contrast (5th to 95th percentile of the texels' values)
SPREAD_NOISE = 3.0  # but at least this many times the typical (median) spread
FINEST_PERCENTILE = 20  # the texel is the pixel footprint on the floor that this share of the pictures is finer than
MAX_TEXELS = 700_000
REACH_REL = 0.5  # the rebuilt area reaches this part of the object's size, and `REACH_CELLS` cells, beyond the model's footprint
REACH_CELLS = 4
EXPOSURE_SAMPLES = 40_000
EXPOSURE_RANGE = (0.5, 2.0)  # the gain of a picture relative to the median
EXPOSURE_MIN_TEXELS = 300

_B: SimpleNamespace | None = None  # shared with forked workers


@dataclass
class Floor:
    """The rebuilt floor: its texel grid in the plane, every picture's texel values (normalised exposure) and each picture's exposure."""
    up: np.ndarray
    offset: float  # plane: up . x = offset
    axes: np.ndarray  # (2, 3) unit vectors in the plane
    origin: np.ndarray  # (2,) coordinates of the grid's corner along the axes (metres)
    texel: float
    shape: tuple[int, int]  # (ny, nx)
    values: np.ndarray  # (T, N) float32: normalised value of each picture at each texel, inf where it gives none
    ordered: np.ndarray  # (T, N) the values of each texel in ascending order
    counts: np.ndarray  # (T,) pictures that give the texel
    usable: np.ndarray  # (T,) the pictures that give a texel agree
    gain: np.ndarray  # (N,)
    offset_level: np.ndarray  # (N,)
    stats: dict = field(default_factory=dict)

    def background(self, k: int, cam, size: tuple[int, int]):
        """(value, valid, gap) of the floor drawn through picture `k`'s camera at the picture's exposure, `size` = (width, height): the median of
        the other pictures; valid where the pixel's ray meets a texel that enough other pictures agree on, a gap where it meets
        the rebuilt area elsewhere (the strip that the object hides in every picture)."""
        import cv2
        T = self.values.shape[0]
        ny, nx = self.shape
        own = self.values[:, k]
        has = np.isfinite(own)
        rank = (self.ordered < own[:, None]).sum(1)
        rest = self.counts - has
        lo, hi = (rest - 1) // 2, rest // 2
        n_col = self.ordered.shape[1]

        def pick(j):
            j = np.clip(j + (has & (j >= rank)), 0, n_col - 1)
            return np.take_along_axis(self.ordered, j[:, None], 1)[:, 0]

        med = 0.5 * (pick(lo) + pick(hi))
        ok = (rest >= MIN_VIEWS) & self.usable & np.isfinite(med)
        val = np.where(ok, self.gain[k] * med + self.offset_level[k], 0).astype(np.float32).reshape(ny, nx)
        w, h = size
        ys, xs = np.mgrid[0:h, 0:w]
        K = cam.K
        d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones((h, w))], -1) @ cam.R  # world directions of the pixels
        c = cam.centre
        denom = d @ self.up
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (self.offset - c @ self.up) / denom
        hit = (np.abs(denom) > 1e-9) & (s > 0)
        X = c + np.where(hit, s, 0)[..., None] * d
        gx = ((X @ self.axes[0] - self.origin[0]) / self.texel - 0.5).astype(np.float32)
        gy = ((X @ self.axes[1] - self.origin[1]) / self.texel - 0.5).astype(np.float32)
        out = cv2.remap(val, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        good = cv2.remap(ok.astype(np.float32).reshape(ny, nx), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = hit & (good > 1 - 1e-3)
        return out, valid, hit & ~valid & (gx > 0) & (gy > 0) & (gx < nx - 1) & (gy < ny - 1)


def _grid(vertices: np.ndarray, up: np.ndarray, offset: float, axes: np.ndarray, size_m: float, cell: float, texel: float):
    lat = vertices @ axes.T
    reach = REACH_REL * size_m + REACH_CELLS * cell
    lo, hi = lat.min(0) - reach, lat.max(0) + reach
    texel = max(texel, math.sqrt(float(np.prod(hi - lo)) / MAX_TEXELS))
    n = np.ceil((hi - lo) / texel).astype(int)
    return lo, texel, (int(n[1]), int(n[0]))


def _sample(k: int) -> np.ndarray:
    """Picture `k`'s value at every texel, nan where it gives none."""
    import cv2
    b = _B
    pic, (z, t) = b.pics[k], b.rend[k]
    cam = pic.cam
    u, v, d = cam.project(b.points)
    w, h = cam.size
    ray = b.points - cam.centre
    sin_el = np.abs(ray @ b.up) / np.maximum(np.linalg.norm(ray, axis=1), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        smear = d / cam.K[0, 0] / np.maximum(sin_el, 1e-6) / b.texel
        ok = (d > 0) & (u > 2) & (v > 2) & (u < w - 3) & (v < h - 3) & (smear <= SMEAR_MAX)
    s = t >= 0
    if s.any():
        f = cam.K[0, 0] / max(float(np.median(z[s])), 1e-6)
        r = int(math.ceil(b.margin * f + BLUR_PIXELS))
        hidden = cv2.dilate(s.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    else:
        hidden = np.zeros(s.shape, bool)
    if b.hide is not None:  # the real object's own scan points hide the floor too, whatever the model has
        uo, vo, do = cam.project(b.hide)
        inside = (do > 0) & (uo >= 0) & (vo >= 0) & (uo < w) & (vo < h)
        if inside.any():
            f = cam.K[0, 0] / float(np.median(do[inside]))
            r = int(math.ceil((b.margin + b.spacing) * f + BLUR_PIXELS))
            m = np.zeros(s.shape, np.uint8)
            m[vo[inside].astype(int), uo[inside].astype(int)] = 1
            hidden |= cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    if pic.ignore is not None:
        hidden |= pic.ignore
    ui = np.clip(np.nan_to_num(u), 0, w - 1).astype(int)
    vi = np.clip(np.nan_to_num(v), 0, h - 1).astype(int)
    ok &= ~hidden[vi, ui]
    footprint = float(np.median(d[ok] / cam.K[0, 0])) if ok.any() else b.texel
    gray = pic.gray
    if b.texel > 1.5 * footprint:  # several pixels to a texel: average them
        gray = cv2.GaussianBlur(gray, (0, 0), 0.35 * b.texel / footprint)
    ny, nx = b.shape
    val = cv2.remap(gray, (np.nan_to_num(u) - 0.5).astype(np.float32).reshape(ny, nx), (np.nan_to_num(v) - 0.5).astype(np.float32).reshape(ny, nx),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    return np.where(ok, val, np.nan).astype(np.float32)


def _median(ordered: np.ndarray, counts: np.ndarray) -> np.ndarray:
    n = ordered.shape[1]
    lo = np.clip((counts - 1) // 2, 0, n - 1)
    hi = np.clip(counts // 2, 0, n - 1)
    m = 0.5 * (np.take_along_axis(ordered, lo[:, None], 1)[:, 0] + np.take_along_axis(ordered, hi[:, None], 1)[:, 0])
    return np.where(counts > 0, m, np.nan)


def _line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Robust gain and offset of y on x (Tukey weights from the median absolute residual)."""
    a, b = 1.0, 0.0
    w = np.ones(len(x))
    for _ in range(6):
        A = np.c_[x, np.ones(len(x))] * w[:, None]
        a, b = np.linalg.lstsq(A.T @ A + 1e-9 * np.eye(2), A.T @ (y * w), rcond=None)[0]
        r = y - (a * x + b)
        s = max(1.48 * float(np.median(np.abs(r))), 0.004)
        w = np.where(np.abs(r) < 4 * s, (1 - (r / (4 * s)) ** 2) ** 2, 0) + 1e-9
    return float(a), float(b)


def build(pics: list, rend: list, up: np.ndarray, offset: float, vertices: np.ndarray, size_m: float, cell: float, pmap, workers: int,
          hide: np.ndarray | None = None, hide_spacing: float = 0.0) -> Floor | None:
    """The floor of the plane `up . x = offset` from every picture, around the model whose vertices are given (scan frame, metres); the
    pictures' silhouettes are those of `rend` (`render_ids` buffers). `hide` are scan points (scan frame, metres, `hide_spacing` apart) of the
    real object: the floor they hide in a picture is not taken from it. None when no texel is given by enough pictures."""
    global _B
    up = np.asarray(up, float) / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    axes = np.array([a, np.cross(up, a)])
    centre = np.median(vertices, axis=0)
    base = centre - (centre @ up - offset) * up
    footprints = []
    for p in pics:
        _, _, d = p.cam.project(base[None])
        footprints.append(d[0] / p.cam.K[0, 0] if d[0] > 0 else np.nan)
    footprints = np.array(footprints)
    if not np.isfinite(footprints).any():
        return None
    finest = float(np.nanpercentile(footprints, FINEST_PERCENTILE))
    origin, texel, shape = _grid(vertices, up, offset, axes, size_m, cell, finest)
    ny, nx = shape
    gx, gy = np.meshgrid(origin[0] + (np.arange(nx) + 0.5) * texel, origin[1] + (np.arange(ny) + 0.5) * texel)
    points = gx[..., None] * axes[0] + gy[..., None] * axes[1] + (offset * up)
    _B = SimpleNamespace(pics=pics, rend=rend, points=points.reshape(-1, 3), up=up, texel=texel, shape=shape, margin=MARGIN_CELLS * cell, hide=hide, spacing=hide_spacing)
    cols = pmap(_sample, range(len(pics)), workers, chunksize=2)
    _B = None
    V = np.stack(cols, axis=1)
    N = V.shape[1]
    V = np.where(np.isfinite(V), V, np.inf).astype(np.float32)
    counts = np.isfinite(V).sum(1)
    if (counts >= MIN_VIEWS + 1).sum() < 100:
        return None
    ordered = np.sort(V, axis=1)
    med = _median(ordered, counts)
    use = np.nonzero(counts >= MIN_VIEWS + 1)[0]
    use = use[:: max(1, len(use) // EXPOSURE_SAMPLES)]
    gain, level = np.ones(N), np.zeros(N)
    for k in range(N):
        y = V[use, k]
        keep = np.isfinite(y)
        if keep.sum() >= EXPOSURE_MIN_TEXELS:
            g, o = _line(med[use][keep].astype(float), y[keep].astype(float))
            if EXPOSURE_RANGE[0] <= g <= EXPOSURE_RANGE[1]:
                gain[k], level[k] = g, o
    V = ((V - level[None].astype(np.float32)) / gain[None].astype(np.float32)).astype(np.float32)
    ordered = np.sort(V, axis=1)
    med = _median(ordered, counts)
    rows = np.arange(len(counts))
    i25 = np.clip(np.floor(0.25 * (counts - 1)).astype(int), 0, N - 1)
    i75 = np.clip(np.ceil(0.75 * (counts - 1)).astype(int), 0, N - 1)
    with np.errstate(invalid="ignore"):
        spread = np.where(counts >= MIN_VIEWS, ordered[rows, i75] - ordered[rows, i25], np.nan)
    ok = np.isfinite(spread)
    contrast = float(np.percentile(med[ok], 95) - np.percentile(med[ok], 5))
    noise = float(np.median(spread[ok]))
    limit = max(SPREAD_REL * contrast, SPREAD_NOISE * noise)
    usable = ok & (spread <= limit)
    stats = {"texel_mm": texel * 1e3, "texels": int(len(counts)), "given": int((counts >= MIN_VIEWS + 1).sum()), "agreeing": int(usable.sum()), "contrast": contrast,
             "typical_spread": noise, "spread_limit": limit, "gain_range": [float(gain.min()), float(gain.max())]}
    return Floor(up, float(offset), axes, origin, texel, shape, V, ordered, counts, usable, gain, level, stats)
