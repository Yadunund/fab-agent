"""Camera fit from 2D-3D point pairs: pose and focal length by least squares (numpy and scipy only).

Camera model: pinhole, principal point at the image centre, square pixels, no distortion. A point X in the asset frame
is X_cam = R X + t (x right, y down, z forward) and projects to u = cx + f x/z, v = cy + f y/z.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MIN_PAIRS = 6


class FitError(Exception):
    pass


def project(points: np.ndarray, rvec: np.ndarray, t: np.ndarray, f: float, size: tuple[int, int]) -> np.ndarray:
    xc = Rotation.from_rotvec(rvec).apply(points) + t
    z = np.where(xc[:, 2] > 1e-9, xc[:, 2], np.nan)
    return np.stack([size[0] / 2 + f * xc[:, 0] / z, size[1] / 2 + f * xc[:, 1] / z], axis=1)


def _residual(p, points, uv, size):
    xc = Rotation.from_rotvec(p[:3]).apply(points) + p[3:6]
    behind = xc[:, 2] <= 1e-6
    z = np.where(behind, 1e-6, xc[:, 2])
    r = np.stack([size[0] / 2 + p[6] * xc[:, 0] / z, size[1] / 2 + p[6] * xc[:, 1] / z], axis=1) - uv
    r[behind] += 1e4
    return r.ravel()


def _look_at(centre, eye):
    """World-to-camera rotation for a camera at `eye` looking at `centre`, world up +Z."""
    z = centre - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def fit(points, uv, size) -> dict:
    """Fit pose and focal length. `points` (n,3) in the asset frame, `uv` (n,2) in pixels, `size` (width, height)."""
    points, uv = np.asarray(points, float), np.asarray(uv, float)
    if points.shape[0] != uv.shape[0] or points.ndim != 2 or points.shape[1] != 3 or uv.shape[1] != 2:
        raise FitError("points are (n,3) and uv are (n,2) with the same n")
    if len(points) < MIN_PAIRS:
        raise FitError(f"{len(points)} point pairs: at least {MIN_PAIRS} are needed to fit pose and focal length")
    if np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-6) < 3:
        raise FitError("the 3D points lie in a plane or a line: add points off it")
    centre = points.mean(axis=0)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    best = None
    for az in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        for el in (0.2, 0.6, 1.0):
            for f0 in (0.8 * size[0], 1.6 * size[0]):
                dist = f0 * extent / (0.5 * min(size))
                eye = centre + dist * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
                r = _look_at(centre, eye)
                rot = Rotation.from_matrix(r)
                p0 = np.concatenate([rot.as_rotvec(), -r @ eye, [f0]])
                lower = np.array([-np.inf] * 6 + [1.0])  # a negative focal length is a mirrored camera that fits just as well
                sol = least_squares(_residual, p0, args=(points, uv, size), bounds=(lower, np.full(7, np.inf)),
                                    x_scale=np.array([1, 1, 1, extent, extent, extent, size[0]]))
                if best is None or sol.cost < best.cost:
                    best = sol
    p = best.x
    proj = project(points, p[:3], p[3:6], p[6], size)
    err = np.linalg.norm(proj - uv, axis=1)
    if not np.isfinite(err).all():
        raise FitError("a fitted point lies behind the camera")
    r = Rotation.from_rotvec(p[:3]).as_matrix()
    eye = -r.T @ p[3:6]
    return {
        "rvec": p[:3].tolist(), "t": p[3:6].tolist(), "focal_px": float(p[6]),
        "fovy_deg": float(math.degrees(2 * math.atan(size[1] / (2 * p[6])))),
        "position": eye.tolist(), "forward": (r.T @ [0, 0, 1.0]).tolist(), "up": (-(r.T @ [0, 1.0, 0])).tolist(),
        "reprojection_px": {"mean": float(err.mean()), "max": float(err.max()), "rms": float(np.sqrt((err ** 2).mean())),
                            "each": err.tolist()},
        "projected_uv": proj.tolist(),
    }
