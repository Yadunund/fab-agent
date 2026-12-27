"""The scale from tape marks: two points a known distance apart, read in a photo, placed on the scan surface.

The photo's ray through each end of a mark meets the scan surface in the photo's own camera. Round the ray the surface patch of the
front layer of the scan (the points within `PATCH_PX` pixels of it and within a ball of that size in space round the nearest point) is
fitted with a plane and the ray is intersected with it, so that a surface tilted to the camera does not bias the depth. Each mark is
measured on each of the two scans separately: they must both show surface under both ends, and their difference is a computed
cross-check on the surface. A mark's relative uncertainty combines a Monte Carlo of the pixel reading (`PIXEL_SIGMA`) and of the patch
(bootstrap), the difference between the two scans, and the reading of the stated length. Several marks combine as a weighted mean
with the spread between them as an extra term; one mark has no spread to average, so its uncertainty is larger.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PATCH_PX = 8.0 / 2000  # radius of the patch round a mark end, as a share of the picture's long side
PIXEL_SIGMA = 1.5  # px: a person's reading of a tape end in a photo is good to a pixel or two
MIN_PATCH_POINTS = 12
TRIALS = 300
SEED = 0
MM_READING = 0.5  # mm: half of the smallest division of a millimetre ruler
CONFIDENCE_SIGMAS = 2.0
MIN_RAY_PLANE_COS = 0.2  # a plane more edge-on to the ray than this is not intersected


class MarkError(Exception):
    pass


def front_patch(points_cam: np.ndarray, ray_xy: np.ndarray, focal_px: float, patch_px: float) -> np.ndarray | None:
    """Points of the front layer within `patch_px` pixels of the ray (camera coordinates, ray through normalised `ray_xy`)."""
    z = points_cam[:, 2]
    ok = z > 1e-9
    xy = np.full((len(z), 2), np.inf)
    xy[ok] = points_cam[ok, :2] / z[ok, None]
    near = np.linalg.norm(xy - ray_xy, axis=1) * focal_px < patch_px
    if near.sum() < MIN_PATCH_POINTS:
        return None
    p = points_cam[near]
    ray = np.array([ray_xy[0], ray_xy[1], 1.0])
    ray /= np.linalg.norm(ray)
    along = p @ ray
    first = p[np.argsort(along)[max(0, int(0.02 * len(p)))]]
    radius = 1.5 * patch_px * first[2] / focal_px
    layer = p[np.linalg.norm(p - first, axis=1) < radius]
    return layer if len(layer) >= MIN_PATCH_POINTS else None


def intersect(patch: np.ndarray, ray_xy: np.ndarray) -> np.ndarray | None:
    """Where the ray through `ray_xy` meets the least-squares plane of `patch`; the patch's median depth when the plane is edge-on."""
    c = patch.mean(axis=0)
    n = np.linalg.svd(patch - c, full_matrices=False)[2][2]
    d = np.array([ray_xy[0], ray_xy[1], 1.0])
    d /= np.linalg.norm(d)
    if abs(n @ d) < MIN_RAY_PLANE_COS:
        z = float(np.median(patch[:, 2]))
        return np.array([ray_xy[0] * z, ray_xy[1] * z, z])
    return d * float(n @ c) / float(n @ d)


@dataclass
class MarkEstimate:
    m_per_unit: float
    relative_uncertainty: float  # one standard deviation
    from_scans: tuple[float, float]
    monte_carlo: float
    scan_difference: float
    depth_units: float


def estimate(mm: float, rays: tuple[np.ndarray, np.ndarray], focal_px: float, scans_cam: tuple[np.ndarray, np.ndarray],
             long_side_px: float, rng: np.random.RandomState) -> MarkEstimate:
    """Scale from one mark. `rays` are the two ends in normalised undistorted coordinates, `scans_cam` the points of scan A and of scan B
    in camera coordinates."""
    patch_px = PATCH_PX * long_side_px
    lengths, mc_all = [], []
    patches = []
    for cloud in scans_cam:
        ends = [front_patch(cloud, r, focal_px, patch_px) for r in rays]
        if any(e is None for e in ends):
            raise MarkError("the scan has no surface under both ends of the mark")
        patches.append(ends)
        p = [intersect(e, r) for e, r in zip(ends, rays)]
        if any(x is None for x in p):
            raise MarkError("no surface under the mark")
        lengths.append(float(np.linalg.norm(p[0] - p[1])))
    # Monte Carlo over the pixel reading and the patches of both scans together
    for _ in range(TRIALS):
        pts = []
        for e, r in zip(zip(*patches), rays):
            pa = e[int(rng.randint(2))]
            sel = pa[rng.randint(len(pa), size=len(pa))]
            pix = r + rng.normal(0, PIXEL_SIGMA / focal_px, 2)
            q = intersect(sel, pix)
            pts.append(q)
        mc_all.append(float(np.linalg.norm(pts[0] - pts[1])))
    mc = float(np.std(mc_all) / np.mean(mc_all))
    la, lb = lengths
    diff = abs(la - lb) / (la + lb)  # half the difference between the two scans, relative
    length = float(np.mean(lengths))
    reading = MM_READING / mm
    total = float(np.sqrt(mc ** 2 + diff ** 2 + reading ** 2))
    return MarkEstimate(mm / 1000.0 / length, total, (mm / 1000.0 / la, mm / 1000.0 / lb), mc, diff, length)


def combine(estimates: list[MarkEstimate]) -> tuple[float, float, dict[str, float]]:
    """(m_per_unit, relative uncertainty at CONFIDENCE_SIGMAS, terms) of the marks together."""
    s = np.array([e.m_per_unit for e in estimates])
    u = np.array([e.relative_uncertainty for e in estimates])
    w = 1.0 / u ** 2
    mean = float((w * s).sum() / w.sum())
    own = float(1.0 / np.sqrt(w.sum()))
    spread = float(np.std(s, ddof=1) / mean / np.sqrt(len(s))) if len(s) > 1 else 0.0
    total = float(np.hypot(own, spread))
    return mean, min(CONFIDENCE_SIGMAS * total, 0.5), {"marks_own": own, "spread_between_marks": spread}
