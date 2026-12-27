"""A deterministic software renderer for pinhole cameras: depth, face normal, part and triangle buffers (numpy only).

A pixel shows a triangle that covers its centre, so an outline lies where it lies in a picture, to within half a pixel either way and
without bias: a pixel that is only touched is not drawn. The depth is that of the triangle's plane at the pixel's centre. There is no
GPU, no random number and no dependency beyond numpy. Both sides of every triangle are drawn.

Camera: X_cam = R X + t, x right, y down, z forward; u = cx + fx x/z, v = cy + fy y/z (see `fit`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

EDGE_PX = 1e-6  # a centre this close to an edge is covered, so that rounding opens no gap between neighbours
NEAR_M = 0.005
CHUNK_PIXELS = 4_000_000
CHUNK_TRIANGLES = 200_000  # about 800 bytes a triangle while its rows are worked out


@dataclass
class Camera:
    """Pinhole camera with a pose; the size is that of the images it renders."""
    K: np.ndarray  # 3x3
    R: np.ndarray
    t: np.ndarray
    size: tuple[int, int]  # (width, height)

    def scaled(self, factor: float) -> "Camera":
        K = self.K.copy()
        K[:2] *= factor
        return Camera(K, self.R, self.t, (max(1, int(round(self.size[0] * factor))), max(1, int(round(self.size[1] * factor)))))

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        return points @ self.R.T + self.t

    def project(self, points: np.ndarray):
        """(u, v, depth) of world points, as three arrays; depth is negative or zero behind the camera."""
        xc = self.to_camera(points)
        z = xc[:, 2]
        zs = np.where(z > 1e-9, z, np.nan)
        return self.K[0, 2] + self.K[0, 0] * xc[:, 0] / zs, self.K[1, 2] + self.K[1, 1] * xc[:, 1] / zs, z

    def backproject(self, u, v, depth) -> np.ndarray:
        """World points of pixels (u, v) at `depth`."""
        xc = np.stack([(u - self.K[0, 2]) / self.K[0, 0] * depth, (v - self.K[1, 2]) / self.K[1, 1] * depth, depth], axis=-1)
        return (xc - self.t) @ self.R


@dataclass
class Buffers:
    depth: np.ndarray  # (H, W) float32, inf where nothing is drawn
    normal: np.ndarray  # (H, W, 3) float32, unit, in camera coordinates, facing the camera
    part: np.ndarray  # (H, W) int16, part index or -1
    triangle: np.ndarray  # (H, W) int32, global triangle index or -1

    @property
    def mask(self) -> np.ndarray:
        return self.part >= 0


@dataclass
class Scene:
    """Triangles of all parts: vertices (n, 3), triangles (m, 3), the part index of every triangle."""
    vertices: np.ndarray
    triangles: np.ndarray
    part: np.ndarray
    names: list[str]
    opaque: np.ndarray  # per part: drawn into the depth test of shaded renders
    colour: np.ndarray | None = None  # (m, 3) RGB in [0, 1] per triangle: the material's base colour, no shading

    @classmethod
    def from_parts(cls, parts: list[tuple]) -> "Scene":
        """`parts` are (name, vertices, triangles, see_through) or (name, vertices, triangles, see_through, colour per triangle)."""
        vs, ts, ps, cs, off = [], [], [], [], 0
        for i, p in enumerate(parts):
            v, t = p[1], p[2]
            vs.append(np.asarray(v, float))
            ts.append(np.asarray(t, int) + off)
            ps.append(np.full(len(t), i, np.int16))
            cs.append(np.asarray(p[4], float).reshape(len(t), 3) if len(p) > 4 else np.full((len(t), 3), 0.6))
            off += len(v)
        if not vs:
            return cls(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, np.int16), [], np.zeros(0, bool), np.zeros((0, 3)))
        return cls(np.concatenate(vs), np.concatenate(ts), np.concatenate(ps), [p[0] for p in parts],
                   np.array([not p[3] for p in parts], bool), np.concatenate(cs))

    def transformed(self, R: np.ndarray, t: np.ndarray, scale: float = 1.0) -> "Scene":
        return Scene(scale * (self.vertices @ R.T) + t, self.triangles, self.part, self.names, self.opaque, self.colour)

    def part_areas(self) -> np.ndarray:
        """The surface area of every part (square units of the vertices)."""
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        return np.bincount(self.part, 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1), minlength=len(self.names))

    @cached_property
    def face_normals(self) -> np.ndarray:
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def _spread(first: np.ndarray, count: np.ndarray):
    """(owner, value) of the runs first[i], first[i] + 1, ... of count[i] values."""
    owner = np.repeat(np.arange(len(count)), count)
    return owner, first[owner] + np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)


def covered(uvz: np.ndarray, sel: np.ndarray, width: int, height: int, perspective: bool = True):
    """Yield (triangle indices, pixel index, depth) chunks of the pixels whose centres the triangles `sel` cover; `uvz` is (n, 3, 3).

    With `perspective` the inverse depth is linear on the screen (a pinhole camera), else the depth is (a parallel projection)."""
    if len(sel) > CHUNK_TRIANGLES:
        for s in range(0, len(sel), CHUNK_TRIANGLES):
            yield from covered(uvz, sel[s:s + CHUNK_TRIANGLES], width, height, perspective)
        return
    t = uvz[sel]
    lo = np.clip(np.ceil(t[:, :, 1].min(axis=1) - 0.5 - EDGE_PX), 0, height).astype(np.int64)
    hi = np.clip(np.floor(t[:, :, 1].max(axis=1) - 0.5 + EDGE_PX), -1, height - 1).astype(np.int64)
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    use = np.nonzero((hi >= lo) & (np.abs(det) > 1e-12))[0]
    owner, row = _spread(lo[use], (hi - lo + 1)[use])
    owner = use[owner]
    y = row + 0.5
    left, right = np.full(len(row), np.inf), np.full(len(row), -np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):  # where the row through the centres enters and leaves the triangle
        p, q = t[owner, i], t[owner, j]
        dy = q[:, 1] - p[:, 1]
        meets = (y >= np.minimum(p[:, 1], q[:, 1]) - EDGE_PX) & (y <= np.maximum(p[:, 1], q[:, 1]) + EDGE_PX)
        level = np.abs(dy) < EDGE_PX
        s = np.clip((y - p[:, 1]) / np.where(level, 1.0, dy), 0, 1)
        x = p[:, 0] + s * (q[:, 0] - p[:, 0])
        left = np.where(meets, np.minimum(left, np.where(level, np.minimum(p[:, 0], q[:, 0]), x)), left)
        right = np.where(meets, np.maximum(right, np.where(level, np.maximum(p[:, 0], q[:, 0]), x)), right)
    first = np.clip(np.ceil(left - 0.5 - EDGE_PX), 0, width).astype(np.int64)
    last = np.clip(np.floor(right - 0.5 + EDGE_PX), -1, width - 1).astype(np.int64)
    keep = last >= first
    owner, row, first, count = owner[keep], row[keep], first[keep], (last - first + 1)[keep]
    w = 1 / t[:, :, 2] if perspective else t[:, :, 2]
    e1, e2 = w[:, 1] - w[:, 0], w[:, 2] - w[:, 0]
    safe = np.where(np.abs(det) > 1e-12, det, 1.0)
    gx, gy = (e1 * d2[:, 1] - e2 * d1[:, 1]) / safe, (e2 * d1[:, 0] - e1 * d2[:, 0]) / safe
    w_lo, w_hi = w.min(axis=1), w.max(axis=1)
    ends = np.cumsum(count)
    s = 0
    while s < len(count):
        e = max(s + 1, int(np.searchsorted(ends, (ends[s - 1] if s else 0) + CHUNK_PIXELS, side="right")))
        run, col = _spread(first[s:e], count[s:e])
        o, r = owner[s:e][run], row[s:e][run]
        v = w[o, 0] + gx[o] * (col + 0.5 - t[o, 0, 0]) + gy[o] * (r + 0.5 - t[o, 0, 1])
        v = np.clip(v, w_lo[o], w_hi[o])  # a sliver's plane is ill-defined: never beyond its corners
        yield sel[o], r * width + col, 1 / v if perspective else v
        s = e


def _screen(scene: Scene, cam: Camera):
    xc = scene.vertices @ cam.R.T + cam.t
    z = xc[:, 2]
    zs = np.where(z > NEAR_M, z, 1.0)
    u = cam.K[0, 2] + cam.K[0, 0] * xc[:, 0] / zs
    v = cam.K[1, 2] + cam.K[1, 1] * xc[:, 1] / zs
    uvz = np.stack([u, v, z], axis=1)
    tri = uvz[scene.triangles]
    width, height = cam.size
    front = (tri[:, :, 2] > NEAR_M).all(axis=1)
    inside = ~((tri[:, :, 0].max(axis=1) < 0) | (tri[:, :, 0].min(axis=1) >= width)
               | (tri[:, :, 1].max(axis=1) < 0) | (tri[:, :, 1].min(axis=1) >= height))
    return tri, front & inside


def render_ids(scene: Scene, cam: Camera, only_opaque: bool = True, keep: np.ndarray | None = None):
    """(depth (H, W) float32 with inf where nothing is drawn, global triangle index (H, W) int32 with -1) of the scene seen by `cam`."""
    width, height = cam.size
    tri, ok = _screen(scene, cam)
    allowed = scene.opaque if only_opaque else np.ones(len(scene.names), bool)
    if keep is not None:
        allowed = allowed & keep
    sel = np.nonzero(ok & allowed[scene.part])[0] if len(scene.part) else np.zeros(0, int)
    zbuf = np.full(height * width, np.inf, np.float32)
    chunks = []
    for t_idx, pix, z in covered(tri, sel, width, height):
        z = z.astype(np.float32)
        np.minimum.at(zbuf, pix, z)
        chunks.append((t_idx.astype(np.int32), pix, z))
    tri_buf = np.full(height * width, -1, np.int32)
    for t_idx, pix, z in chunks:
        win = z <= zbuf[pix] * (1 + 1e-6)
        tri_buf[pix[win]] = t_idx[win]
    return zbuf.reshape(height, width), tri_buf.reshape(height, width)


def render(scene: Scene, cam: Camera, only_opaque: bool = True, keep: np.ndarray | None = None) -> Buffers:
    """Buffers of the scene seen by `cam` (the scene is in the frame cam.R and cam.t belong to).

    `only_opaque` leaves out see-through parts. `keep` is an optional boolean per part to draw.
    """
    zbuf, tri_buf = render_ids(scene, cam, only_opaque, keep)
    return _buffers(scene, cam, zbuf, tri_buf)


def _buffers(scene: Scene, cam: Camera, depth: np.ndarray, tri_buf: np.ndarray) -> Buffers:
    valid = tri_buf >= 0
    part = np.full(tri_buf.shape, -1, np.int16)
    normal = np.zeros(tri_buf.shape + (3,), np.float32)
    if valid.any():
        idx = tri_buf[valid]
        part[valid] = scene.part[idx]
        n = scene.face_normals[idx]
        ys, xs = np.nonzero(valid)
        ray = np.stack([(xs + 0.5 - cam.K[0, 2]) / cam.K[0, 0], (ys + 0.5 - cam.K[1, 2]) / cam.K[1, 1], np.ones(len(xs))], axis=1)
        n = np.where(((n * ray).sum(axis=1) > 0)[:, None], -n, n)
        normal[valid] = n
    depth = np.where(valid, depth, np.inf).astype(np.float32)
    return Buffers(depth, normal, part, tri_buf)


def edge_strength(b: Buffers, depth_rel: float = 0.02, normal_deg: float = 30.0) -> np.ndarray:
    """Geometry edges of the buffers in [0, 1]: depth jumps, normal creases and part borders, between 4-neighbours.

    A pixel gets the strongest edge to its right and lower neighbours; inf depth (background) counts as a jump.
    """
    h, w = b.depth.shape
    out = np.zeros((h, w), np.float32)
    cos_limit = np.cos(np.radians(normal_deg))
    for dy, dx in ((0, 1), (1, 0)):
        a_sl = (slice(0, h - dy), slice(0, w - dx))
        b_sl = (slice(dy, h), slice(dx, w))
        da, db = b.depth[a_sl], b.depth[b_sl]
        both = np.isfinite(da) & np.isfinite(db)
        with np.errstate(invalid="ignore"):
            jump = np.where(both, np.abs(da - db) / np.maximum(np.minimum(da, db), 1e-9) / depth_rel, 0.0)
        jump = np.where(np.isfinite(da) != np.isfinite(db), 1.0, jump)
        cos = (b.normal[a_sl] * b.normal[b_sl]).sum(axis=2)
        crease = np.where(both, (1 - cos) / (1 - cos_limit), 0.0)
        border = np.where(both & (b.part[a_sl] != b.part[b_sl]), 1.0, 0.0)
        e = np.clip(np.maximum.reduce([jump, crease, border]), 0, 1).astype(np.float32)
        out[a_sl] = np.maximum(out[a_sl], e)
        out[b_sl] = np.maximum(out[b_sl], e)
    return out
