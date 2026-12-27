"""A rendered capture for the end-to-end test of `fab simasset scan`: a textured object standing on the printed marker sheet.

The software renderer (fab_agent.simasset.raster) draws the depth and triangle buffers; the colour of a pixel is a texture fixed to
the surface (a function of the point's position on the object, and the sheet's own picture on the floor), plus sensor noise. The
cameras follow three rings round the object and become a video. Scene units are metres; the sheet is printed at its nominal size.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from fab_agent.simasset import markers, raster

IMAGE = (800, 600)
FOCAL = 800.0
FPS = 4
RINGS = ((20.0, 24), (42.0, 24), (62.0, 18))  # (elevation in degrees, cameras)
DISTANCE = 0.40
SHEET_PX_PER_MM = 2.0
PAPER = "a4"


def grid_box(lo, hi, step):
    lo, hi = np.array(lo, float), np.array(hi, float)
    verts, tris, off = [], [], 0
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        nb, nc = max(1, round((hi[b] - lo[b]) / step)), max(1, round((hi[c] - lo[c]) / step))
        gb, gc = np.linspace(lo[b], hi[b], nb + 1), np.linspace(lo[c], hi[c], nc + 1)
        for side in (0, 1):
            pts = np.zeros(((nb + 1) * (nc + 1), 3))
            pts[:, a] = hi[a] if side else lo[a]
            pts[:, b] = np.repeat(gb, nc + 1)
            pts[:, c] = np.tile(gc, nb + 1)
            idx = np.arange((nb + 1) * (nc + 1)).reshape(nb + 1, nc + 1)
            quads = [(idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]) for i in range(nb) for j in range(nc)]
            t = np.array([[q[i] for i in tri] for q in quads for tri in ((0, 1, 2), (0, 2, 3))])
            verts.append(pts)
            tris.append(t + off)
            off += len(pts)
    return np.concatenate(verts), np.concatenate(tris)


def cylinder(centre, radius, z0, z1, n=48):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([centre[0] + radius * np.cos(ang), centre[1] + radius * np.sin(ang)])
    verts = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)]), [[*centre, z0]], [[*centre, z1]]])
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i), (2 * n + 1, n + i, n + j), (2 * n, j, i)]
    return verts, np.array(tris)


OBJECT_HEIGHT_MM = 75.0  # the block's top: the object's highest point above the floor


def object_mesh():
    """A body with a block on top and a round boss on its side, in metres, standing on z = 0 (the floor), centred on the origin."""
    parts = [grid_box((-0.045, -0.035, 0.0), (0.045, 0.035, 0.05), 0.004), grid_box((-0.02, -0.03, 0.05), (0.03, 0.02, 0.075), 0.004)]
    verts, tris, off = [], [], 0
    for pv, pt in parts:
        verts.append(pv)
        tris.append(pt + off)
        off += len(pv)
    cv_, ct = cylinder((0.0, 0.0), 0.014, 0.0, 0.02)
    cv_ = cv_[:, [2, 1, 0]]  # axis along x
    cv_ = cv_ + np.array([0.045, 0.0, 0.025])
    verts.append(cv_)
    tris.append(ct + off)
    return np.concatenate(verts), np.concatenate(tris)


def surface_texture(p: np.ndarray) -> np.ndarray:
    """Albedo in [0, 1] of points on the object: a fixed multi-scale pattern in object coordinates (so it sticks to the surface)."""
    v = np.zeros(len(p))
    rng = np.random.RandomState(5)
    for _ in range(14):
        k = rng.normal(size=3)
        k = k / np.linalg.norm(k) * rng.uniform(120, 700)
        v += rng.uniform(0.5, 1.0) * np.sin(p @ k + rng.uniform(0, 6.28))
    g = 0.5 + 0.5 * np.tanh(v / 2.5)
    return np.column_stack([g * 0.9 + 0.05, g * 0.7 + 0.1, g * 0.5 + 0.15])


def camera_pose(elevation_deg: float, azimuth_deg: float, target: np.ndarray):
    e, a = np.radians(elevation_deg), np.radians(azimuth_deg)
    centre = target + DISTANCE * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ centre, centre


def cameras():
    out = []
    for r, (el, n) in enumerate(RINGS):
        for k in range(n):
            out.append((el, 360.0 * k / n + 11.0 * r))
    return out


def render_frames(folder: Path) -> list[np.ndarray]:
    ov, ot = object_mesh()
    w, h = markers.PAPERS[PAPER]
    floor_v, floor_t = grid_box((-0.5, -0.5, -0.001), (0.5, 0.5, 0.0), 0.02)  # small triangles: the renderer fills a triangle by a lattice of limited density
    top = floor_v[floor_t].mean(axis=1)[:, 2] > -1e-6
    floor_t = floor_t[top]
    scene = raster.Scene.from_parts([("object", ov, ot, False), ("floor", floor_v, floor_t, False)])
    n_obj = len(ot)
    sheet = markers.render_sheet(PAPER, SHEET_PX_PER_MM)
    rng = np.random.RandomState(0)
    # the sheet's middle is the origin; the rest of the floor repeats a fixed noise pattern
    noise = (rng.rand(256, 256) * 255).astype(np.uint8)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.5)
    noise = cv2.normalize(noise, None, 40, 215, cv2.NORM_MINMAX)
    images = []
    for el, az in cameras():
        R, t, _ = camera_pose(el, az, np.array([0.0, 0.0, 0.03]))
        cam = raster.Camera(np.array([[FOCAL, 0, IMAGE[0] / 2], [0, FOCAL, IMAGE[1] / 2], [0, 0, 1.0]]), R, t, IMAGE)
        depth, tri = raster.render_ids(scene, cam)
        img = np.full((IMAGE[1], IMAGE[0], 3), 0.45, np.float32)
        ys, xs = np.nonzero(tri >= 0)
        pts = cam.backproject(xs + 0.5, ys + 0.5, depth[ys, xs].astype(float))
        is_obj = tri[ys, xs] < n_obj
        col = np.zeros((len(xs), 3))
        if is_obj.any():
            col[is_obj] = surface_texture(pts[is_obj])
        if (~is_obj).any():
            fp = pts[~is_obj]
            sx = (fp[:, 0] * 1000 + w / 2) * SHEET_PX_PER_MM
            sy = (h / 2 - fp[:, 1] * 1000) * SHEET_PX_PER_MM
            inside = (sx >= 0) & (sx < sheet.shape[1] - 1) & (sy >= 0) & (sy < sheet.shape[0] - 1)
            g = ndimage.map_coordinates(noise.astype(float), [(fp[:, 1] * 900) % 255, (fp[:, 0] * 900) % 255], order=1, mode="grid-wrap") / 255.0
            if inside.any():
                g[inside] = ndimage.map_coordinates(sheet.astype(float), [sy[inside], sx[inside]], order=1) / 255.0
            col[~is_obj] = g[:, None]
        img[ys, xs] = col
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = np.clip(img * 255 + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        images.append(img)
    return images


def make_capture(folder: Path, bar_mm: float = markers.BAR_MM, scale=None):
    """Write `capture.json` (the marker sheet's bar, or the given `scale`) and `orbit.mp4` into `folder`; returns (folder, truth) where truth has the camera centres in metres by frame."""
    folder.mkdir(parents=True, exist_ok=True)
    images = render_frames(folder)
    frames_dir = folder / "frames"
    frames_dir.mkdir()
    for i, im in enumerate(images):
        cv2.imwrite(str(frames_dir / f"{i:04d}.png"), im)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "%04d.png"), "-pix_fmt", "yuv420p", "-crf", "12",
                    str(folder / "orbit.mp4")], check=True)
    for f in frames_dir.iterdir():
        f.unlink()
    frames_dir.rmdir()
    (folder / "capture.json").write_text(json.dumps({"videos": ["orbit.mp4"], "scale": scale or {"type": "markers", "bar_mm": bar_mm}}))
    centres = [camera_pose(el, az, np.array([0.0, 0.0, 0.03]))[2] for el, az in cameras()]
    return folder, {"centres_m": np.array(centres)}
