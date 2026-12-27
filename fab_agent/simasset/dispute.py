"""Do the pictures side with the scans or with the model where the two disagree?

Dense stereo is wrong in the same way in two scans made from disjoint pictures: it compares windows of pixels, so it rounds an inside corner, and
on a plain spot it carries on the depth of the surroundings. The spread of the two scans does not show such an error; the pictures do. A piece of
scan surface that the model lacks is one claim about the place, the model's surface (with the floor it stands on) is the other. Each claim says
where a pixel of one picture is found in another one. The claim under which the pictures look more alike has the better residual, and each 15 degree
bin of viewing directions has one vote, weighted by how clear it is. `verdict` says whether the pictures contradict the scans, cannot tell, or
neither; `evidence.settle` decides what follows from it.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from fab_agent.simasset import posed, raster

PIECE_CELLS = 1.5  # a patch is judged in pieces of this radius (cells), so that a wrong and a right part of one patch are told apart
WINDOW_CELLS = 1.0  # the picture is compared over the piece and this far (cells) round it: a plain spot is judged by what borders it
MIN_COS = 0.25  # a picture shows the scan's surface when it faces the camera by at least this cosine
PAIR_DEG = (8.0, 40.0)  # angle between the two lines of sight: below it both claims look alike, above it the pictures differ by themselves
NOISE = 0.006  # grey value noise of a picture (1.5 of 255 levels), added to both residuals
DECIDED = 0.02  # a bin votes when the residuals differ by more than this ratio (natural logarithm)
VOTE_CAP = 0.3  # a vote weighs as much as the logarithm of its ratio, up to this: a hair's breadth counts little, and no single bin decides
MIN_PIXELS = 25
MIN_SHARED = 0.6  # of the window's pixels both pictures must show under both claims
BEHIND_EDGES = 0.25  # an element this far (edges) behind the scans' own surface is still on it


def pieces(p: np.ndarray, radius: float) -> list[np.ndarray]:
    """The points `p` split into pieces about centres at least `radius` apart (farthest point first), as index arrays."""
    centres = [int(np.argmax(np.linalg.norm(p - p.mean(0), axis=1)))]
    d = np.linalg.norm(p - p[centres[0]], axis=1)
    while d.max() > radius:
        centres.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(p - p[centres[-1]], axis=1))
    owner = cKDTree(p[centres]).query(p)[1]
    return [np.nonzero(owner == k)[0] for k in range(len(centres))]


def rays(cam: raster.Camera) -> np.ndarray:
    """The world vector from the camera centre to depth 1 through every pixel centre, (H, W, 3)."""
    w, h = cam.size
    x, y = np.meshgrid((np.arange(w) + 0.5 - cam.K[0, 2]) / cam.K[0, 0], (np.arange(h) + 0.5 - cam.K[1, 2]) / cam.K[1, 1])
    return np.stack([x, y, np.ones_like(x)], axis=-1) @ cam.R


def with_floor(cam: raster.Camera, ray: np.ndarray, depth: np.ndarray, up: np.ndarray, ground: float) -> np.ndarray:
    """The model's depth buffer with the floor plane behind and under it (inf where neither is seen)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (ground - cam.centre @ up) / (ray @ up)
    return np.minimum(np.where(np.isfinite(depth), depth, np.inf), np.where(z > 0, z, np.inf))


def outline(depth: np.ndarray, jump: float) -> np.ndarray:
    """Pixels on either side of a jump in the depth buffer: the picture mixes two surfaces there, and a small error of the pose swaps them."""
    z = np.pad(np.where(np.isfinite(depth), depth, 1e3), 1, mode="edge")
    bend = np.maximum(abs(z[1:-1, 2:] + z[1:-1, :-2] - 2 * z[1:-1, 1:-1]), abs(z[2:, 1:-1] + z[:-2, 1:-1] - 2 * z[1:-1, 1:-1]))
    return bend > jump


def splat(cam: raster.Camera, ray: np.ndarray, p: np.ndarray, n: np.ndarray, edge: float) -> np.ndarray:
    """Depth of the surface through the elements `p` (planes with normals `n`, blended within one edge of each) where it covers the picture, else inf."""
    w, h = cam.size
    u, v, d = cam.project(p)
    r = int(math.ceil(1.2 * edge * cam.K[0, 0] / np.median(d)))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    ix = np.floor(u).astype(int)[:, None] + ox.ravel()
    iy = np.floor(v).astype(int)[:, None] + oy.ravel()
    ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    e = np.broadcast_to(np.arange(len(p))[:, None], ix.shape)[ok]
    ix, iy = ix[ok], iy[ok]
    way, m = ray[iy, ix], n[e]
    along = (way * m).sum(1)
    t = ((p[e] - cam.centre) * m).sum(1) / np.where(abs(along) < 1e-6, 1e-6, along)
    beside = np.linalg.norm(cam.centre + way * t[:, None] - p[e], axis=1)
    k = (beside < edge) & (t > 0)
    pix, t, weight = (iy * w + ix)[k], t[k], np.exp(-(beside[k] / (0.6 * edge)) ** 2)
    front = np.full(h * w, np.inf)
    np.minimum.at(front, pix, t)
    k = t <= front[pix] + edge
    total = np.bincount(pix[k], weight[k], h * w)
    out = np.full(h * w, np.inf)
    out[total > 0] = np.bincount(pix[k], weight[k] * t[k], h * w)[total > 0] / total[total > 0]
    return out.reshape(h, w)


def _residual(a: np.ndarray, b: np.ndarray) -> float:
    """What is left of the variance of `a` after the best gain (not negative) and offset of `b`, with the noise."""
    a, b = a - a.mean(), b - b.mean()
    c = max(float(a @ b), 0.0)
    return float(a @ a - c * c / max(float(b @ b), 1e-12)) / len(a) + NOISE ** 2


def _scan_depth(i: int) -> np.ndarray:
    """Depth of the scans' surface in picture `i`: the elements that face the camera."""
    g = posed._G
    cam = g.cams[i]
    r = cam.centre - g.E.p
    k = ((r * g.E.n).sum(1) > 0.1 * np.linalg.norm(r, axis=1)) & (cam.project(g.E.p)[2] > 0)
    return splat(cam, g.ray[i], g.E.p[k], g.E.n[k], g.E.edge).astype(np.float32) if k.any() else np.full(cam.size[::-1], np.inf, np.float32)


def _piece(q: np.ndarray):
    """(pictures that show the piece in the scan's claim, rows (bin, log ratio of the model's residual to the scan's) per pair of pictures)."""
    import cv2
    g = posed._G
    p, n, edge = g.E.p[q], g.E.n[q], g.E.edge
    centre = p.mean(0)
    claim = {}
    for i, cam in enumerate(g.cams):
        u, v, d = cam.project(p)
        w, h = cam.size
        with np.errstate(invalid="ignore"):
            ok = (d > 0) & (u > 8) & (v > 8) & (u < w - 9) & (v < h - 9)
        r = cam.centre - p
        ok &= (r * n).sum(1) > MIN_COS * np.linalg.norm(r, axis=1)
        ok &= d <= g.scan[i][np.where(ok, v, 0).astype(int), np.where(ok, u, 0).astype(int)] + BEHIND_EDGES * edge
        if ok.mean() > 0.5:
            claim[i] = splat(cam, g.ray[i], p[ok], n[ok], edge)
    way = {i: (g.cams[i].centre - centre) / np.linalg.norm(g.cams[i].centre - centre) for i in claim}
    rows = []
    for i in claim:
        cam, core = g.cams[i], np.isfinite(claim[i])
        k = max(1, int(round(WINDOW_CELLS * g.cell * cam.K[0, 0] / np.median(claim[i][core]))))
        y, x = np.nonzero((cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) > 0) & np.isfinite(g.model[i]) & ~g.outline[i])
        if len(y) < MIN_PIXELS:
            continue
        zm = g.model[i][y, x]
        zs = np.where(core[y, x], claim[i][y, x], zm)
        own = g.gray[i][y, x].astype(float)
        for j in claim:
            if j == i or not PAIR_DEG[0] <= math.degrees(math.acos(min(1.0, float(way[i] @ way[j])))) <= PAIR_DEG[1]:
                continue
            other, shared, seen = g.cams[j], np.ones(len(y), bool), []
            w, h = other.size
            for z, buffer in ((zm, g.model[j]), (zs, np.where(np.isfinite(claim[j]), claim[j], g.model[j]))):
                u, v, d = other.project(cam.centre + g.ray[i][y, x] * z[:, None])
                with np.errstate(invalid="ignore"):
                    ok = (d > 0) & (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
                ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
                near = cv2.dilate(np.where(np.isfinite(buffer), buffer, 1e3).astype(np.float32), np.ones((3, 3)))
                shared &= ok & (d <= near[vi, ui] + 0.5 * edge) & ~g.outline[j][vi, ui]
                seen.append(posed.sample(g.gray[j], np.where(ok, u, 0.5), np.where(ok, v, 0.5)).astype(float))
            if shared.sum() >= MIN_PIXELS and shared.mean() >= MIN_SHARED:
                rows.append((g.bins[i], math.log(_residual(own[shared], seen[0][shared]) / _residual(own[shared], seen[1][shared]))))
    return len(claim), np.array(rows).reshape(-1, 2)


def verdict(pictures: int, rows: np.ndarray) -> dict:
    """What the pictures say of one piece: `contradicted` (the scan is wrong there), `untold` (too few bins tell the two claims apart), and the votes."""
    ratio = np.array([np.median(rows[rows[:, 0] == b, 1]) for b in np.unique(rows[:, 0])]) if len(rows) else np.zeros(0)
    weight = np.where(abs(ratio) > DECIDED, np.clip(ratio, -VOTE_CAP, VOTE_CAP), 0.0)
    decided = int((weight != 0).sum())
    share = float(-weight[weight < 0].sum() / abs(weight).sum()) if decided else None
    untold = decided < posed.MIN_BINS
    contradicted = not untold and share >= posed.VOTE_SHARE
    why = ("the pictures cannot tell the two surfaces apart there" if untold else "the pictures agree on the model's surface there and not on the scans'" if contradicted
           else "the pictures do not side with the model")
    return {"pictures": pictures, "bins": len(ratio), "bins_decided": decided, "weight_for_model": share, "contradicted": contradicted, "untold": untold, "why": why}


def judge(patches: list[np.ndarray], E, model_depth: list, cams: list, gray: list, bins: list, up: np.ndarray, ground: float, cell: float,
          workers: int) -> list[list[tuple[np.ndarray, dict]]]:
    """For every patch of elements (indices into `E`): its pieces with the verdict of the pictures on each."""
    split = [[q[k] for k in pieces(E.p[q], PIECE_CELLS * cell)] for q in patches]
    flat = [q for s in split for q in s]
    if not flat:
        return []
    ray = [rays(c) for c in cams]
    posed._G = SimpleNamespace(E=E, cams=cams, gray=gray, bins=bins, ray=ray, cell=cell,
                               model=[with_floor(c, r, z, up, ground) for c, r, z in zip(cams, ray, model_depth)])
    posed._G.outline = [outline(z, 0.5 * E.edge) for z in posed._G.model]
    posed._G.scan = posed.pmap(_scan_depth, range(len(cams)), workers, chunksize=2)
    said = [verdict(*x) for x in posed.pmap(_piece, flat, workers, chunksize=1)]
    out, k = [], 0
    for s in split:
        out.append(list(zip(s, said[k:k + len(s)])))
        k += len(s)
    return out
