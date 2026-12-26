"""A deterministic software renderer for pinhole cameras: depth, face normal, part and triangle buffers (numpy only).

Triangles are filled by dense barycentric lattices (at most `SPACING_PX` apart) that are splatted into a z-buffer, so there
is no GPU, no random number and no dependency beyond numpy. Both sides of every triangle are drawn.

Camera: X_cam = R X + t, x right, y down, z forward; u = cx + fx x/z, v = cy + fy y/z (see `fit`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

SPACING_PX = 0.7  # largest distance between lattice points of a triangle on the screen
MAX_SUBDIVISIONS = 400
NEAR_M = 0.005
CHUNK_POINTS = 4_000_000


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


def _lattice(m: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
    keep = i + j <= m
    return np.stack([i[keep], j[keep]], axis=1) / m


def _lattice_points(uvz: np.ndarray, sel: np.ndarray, width: int, height: int):
    """Yield (triangle indices, pixel index, depth) chunks of the lattice points of triangles `sel` that fall in the image."""
    a, b, c = uvz[sel, 0], uvz[sel, 1], uvz[sel, 2]
    edge = np.maximum.reduce([np.linalg.norm((b - a)[:, :2], axis=1), np.linalg.norm((c - b)[:, :2], axis=1),
                              np.linalg.norm((a - c)[:, :2], axis=1)])
    sub = np.clip(np.ceil(edge / SPACING_PX).astype(int), 1, MAX_SUBDIVISIONS)
    for m in np.unique(sub):
        grp = np.nonzero(sub == m)[0]
        lat = _lattice(int(m))
        per = max(1, CHUNK_POINTS // len(lat))
        for s in range(0, len(grp), per):
            g = grp[s:s + per]
            w1, w2 = lat[:, 0][None, :, None], lat[:, 1][None, :, None]
            p = (1 - w1 - w2) * a[g][:, None, :] + w1 * b[g][:, None, :] + w2 * c[g][:, None, :]
            u = np.floor(p[..., 0]).astype(np.int64)
            v = np.floor(p[..., 1]).astype(np.int64)
            ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            tri = np.broadcast_to(sel[g][:, None], ok.shape)
            yield tri[ok], (v * width + u)[ok], p[..., 2][ok], np.broadcast_to(np.arange(len(lat))[None, :], ok.shape)[ok]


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
    for chunk in _lattice_points(tri, sel, width, height):
        t_idx, pix, z, _ = chunk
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
