"""Camera fit from 2D-3D point pairs: pose and focal length by least squares (numpy and scipy only).

Camera model: pinhole, principal point at the image centre, square pixels, no distortion. A point X in the asset frame
is X_cam = R X + t (x right, y down, z forward) and projects to u = cx + f x/z, v = cy + f y/z.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MIN_PAIRS = 6  # pose and focal length
MIN_PAIRS_FIXED_FOCAL = 4  # pose alone
FOV_RANGE_DEG = (1.0, 170.0)  # the vertical field of view that a given focal length may mean


class FitError(Exception):
    pass


def project(points: np.ndarray, rvec: np.ndarray, t: np.ndarray, f: float, size: tuple[int, int]) -> np.ndarray:
    xc = Rotation.from_rotvec(rvec).apply(points) + t
    z = np.where(xc[:, 2] > 1e-9, xc[:, 2], np.nan)
    return np.stack([size[0] / 2 + f * xc[:, 0] / z, size[1] / 2 + f * xc[:, 1] / z], axis=1)


def _residual(p, points, uv, size, focal=None):
    f = p[6] if focal is None else focal
    xc = Rotation.from_rotvec(p[:3]).apply(points) + p[3:6]
    behind = xc[:, 2] <= 1e-6
    z = np.where(behind, 1e-6, xc[:, 2])
    r = np.stack([size[0] / 2 + f * xc[:, 0] / z, size[1] / 2 + f * xc[:, 1] / z], axis=1) - uv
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


def check_focal(focal_px, size) -> float:
    """A given focal length in pixels of the full photo as a float; FitError unless it is a finite positive number of a sane field of view."""
    if isinstance(focal_px, bool) or not isinstance(focal_px, (int, float)) or not math.isfinite(focal_px) or focal_px <= 0:
        raise FitError(f"focal_px must be a finite number of pixels greater than 0, not {focal_px!r}")
    fov = math.degrees(2 * math.atan(size[1] / (2 * focal_px)))
    if not FOV_RANGE_DEG[0] <= fov <= FOV_RANGE_DEG[1]:
        raise FitError(f"focal_px {focal_px:g} gives a vertical field of view of {fov:.1f} degrees for a photo {size[0]}x{size[1]} "
                       f"px: it is the focal length in pixels of the full photo, between {FOV_RANGE_DEG[0]:g} and {FOV_RANGE_DEG[1]:g} degrees")
    return float(focal_px)


def fit(points, uv, size, focal_px=None) -> dict:
    """Fit pose and focal length, or the pose alone when `focal_px` (pixels of the full photo) is given.

    `points` (n,3) in the asset frame, `uv` (n,2) in pixels, `size` (width, height).
    """
    points, uv = np.asarray(points, float), np.asarray(uv, float)
    focal = None if focal_px is None else check_focal(focal_px, size)
    need = MIN_PAIRS if focal is None else MIN_PAIRS_FIXED_FOCAL
    if points.shape[0] != uv.shape[0] or points.ndim != 2 or points.shape[1] != 3 or uv.shape[1] != 2:
        raise FitError("points are (n,3) and uv are (n,2) with the same n")
    if not (np.isfinite(points).all() and np.isfinite(uv).all()):
        raise FitError("points and uv must be finite numbers")
    if len(points) < need:
        what = "pose and focal length" if focal is None else "the pose with a given focal_px"
        raise FitError(f"{len(points)} point pairs: at least {need} are needed to fit {what}")
    if np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-6) < 3:
        raise FitError("the 3D points lie in a plane or a line: add points off it")
    centre = points.mean(axis=0)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    best = None
    for az in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        for el in (0.2, 0.6, 1.0):
            for f0 in ((0.8 * size[0], 1.6 * size[0]) if focal is None else (focal,)):
                dist = f0 * extent / (0.5 * min(size))
                eye = centre + dist * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
                r = _look_at(centre, eye)
                rot = Rotation.from_matrix(r)
                p0 = np.concatenate([rot.as_rotvec(), -r @ eye, [f0]])
                lower = np.array([-np.inf] * 6 + [1.0])  # a negative focal length is a mirrored camera that fits just as well
                if focal is None:
                    sol = least_squares(_residual, p0, args=(points, uv, size), bounds=(lower, np.full(7, np.inf)),
                                        x_scale=np.array([1, 1, 1, extent, extent, extent, size[0]]))
                else:
                    sol = least_squares(_residual, p0[:6], args=(points, uv, size, focal),
                                        x_scale=np.array([1, 1, 1, extent, extent, extent]))
                if best is None or sol.cost < best.cost:
                    best = sol
    p = best.x if focal is None else np.append(best.x, focal)
    proj = project(points, p[:3], p[3:6], p[6], size)
    err = np.linalg.norm(proj - uv, axis=1)
    if not np.isfinite(err).all():
        raise FitError("a fitted point lies behind the camera")
    r = Rotation.from_rotvec(p[:3]).as_matrix()
    eye = -r.T @ p[3:6]
    return {
        "rvec": p[:3].tolist(), "t": p[3:6].tolist(), "focal_px": float(p[6]), "focal_given": focal is not None,
        "fovy_deg": float(math.degrees(2 * math.atan(size[1] / (2 * p[6])))),
        "position": eye.tolist(), "forward": (r.T @ [0, 0, 1.0]).tolist(), "up": (-(r.T @ [0, 1.0, 0])).tolist(),
        "reprojection_px": {"mean": float(err.mean()), "max": float(err.max()), "rms": float(np.sqrt((err ** 2).mean())),
                            "each": err.tolist()},
        "projected_uv": proj.tolist(),
    }
