"""The scale from the object's height: the person measures the object's highest point above the floor (a book laid flat on top, a ruler down
to the floor), and that length over the height of the top in the scan above the scan's own floor plane is the scale.

The highest surface of the scan is not its highest point: a stray point or a floating speck of the fusion lies higher, and a percentile of the
heights cuts a small knob or the top of a dome. The rule here:
- a point of the object counts as surface when each of the two half scans holds at least `MIN_SUPPORT` of its own points within the
  support radius (`SUPPORT_SPACINGS` point spacings) of it, so a point no second picture set confirms is not surface;
- the local height of a supported point is the median height of the points of both scans within that radius;
- the top is the highest local height; each half scan's top is the median height of its own points within the radius of that place.
The median of a patch takes out the noise of single points, which a maximum would add (about two noise deviations). The remaining bias: the
patch reaches `SUPPORT_SPACINGS` spacings sideways, so a sharp crest or the tip of a knob narrower than the patch reads lower than its
highest point, by at most the radius times the slope of its flanks. A floating cluster of at least `MIN_SUPPORT` points in both scans passes
as surface. A top with no points of its own (plain or glossy) is not in the scan: the highest surface that is scanned counts, and the scale is
then too large by the height of what is missing.

The uncertainty is one standard deviation of five terms in quadrature, shown as a relative value at `CONFIDENCE_SIGMAS` deviations: the
reading of the person's length, the difference between the tops of the two half scans, the noise of the floor (the floor under the
object is not known better than one floor point), half the point spacing at the top and the noise of the patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

SUPPORT_SPACINGS = 2.0
MIN_SUPPORT = 6
CONFIDENCE_SIGMAS = 2.0
MAX_RELATIVE_UNCERTAINTY = 0.5
TOP_SPACING_TERM = 0.5  # of the point spacing at the top, one standard deviation: the highest point of the surface lies between scan points, and a crest narrower than the patch reads lower by up to about one spacing
TOP_SPACING_REGION = 6.0  # the point spacing at the top is measured on the points within this many support radii of the top


class HeightError(Exception):
    pass


@dataclass
class Top:
    height_a_m: float  # of scan A's own points, above the floor plane
    height_b_m: float
    seed: np.ndarray  # (3,) metres: where the top is
    patch_points: tuple[int, int]
    spacing_m: float  # of the surface at the top
    candidates: int  # supported points near the top that were compared


def top_of_scans(points_a: np.ndarray, height_a: np.ndarray, points_b: np.ndarray, height_b: np.ndarray, spacing_m: float,
                 spacing_fn=None) -> Top:
    """The top of the object in two scans. `points_*` are metres, `height_*` their heights above the floor plane. `spacing_fn(points)` gives the
    point spacing of a surface patch (`scan.spacing`); it is only used to state the spacing at the top."""
    radius = SUPPORT_SPACINGS * spacing_m
    pts = np.concatenate([points_a, points_b])
    h = np.concatenate([height_a, height_b])
    tree_a, tree_b, tree = cKDTree(points_a), cKDTree(points_b), cKDTree(pts)
    supported = (tree_a.query_ball_point(pts, radius, return_length=True) >= MIN_SUPPORT) & \
                (tree_b.query_ball_point(pts, radius, return_length=True) >= MIN_SUPPORT)
    if not supported.any():
        raise HeightError("no part of the object's top is supported by both half scans: the points of the highest region of the scan are isolated, "
                          "so the height of the object cannot be read from it")
    # a point's local height is at most its own height plus the radius: only the highest supported points can decide the top
    cand = np.nonzero(supported & (h >= h[supported].max() - 2 * radius))[0]
    local = np.array([float(np.median(h[ix])) for ix in tree.query_ball_point(pts[cand], radius)])
    seed = int(cand[int(np.argmax(local))])
    patch = []
    tops = []
    for t, hh in ((tree_a, height_a), (tree_b, height_b)):
        ix = t.query_ball_point(pts[seed], radius)
        patch.append(len(ix))
        tops.append(float(np.median(hh[ix])))
    near = tree.query_ball_point(pts[seed], TOP_SPACING_REGION * radius)
    sp = spacing_fn(pts[near]) if spacing_fn is not None and len(near) >= 100 else spacing_m
    return Top(tops[0], tops[1], pts[seed], (patch[0], patch[1]), float(sp), len(cand))


@dataclass
class HeightEstimate:
    factor: float  # the stated height over the mean top of the two scans: metres of the person per metre of the scans' own scale
    relative_uncertainty: float  # at CONFIDENCE_SIGMAS standard deviations
    terms: dict[str, float]  # one standard deviation each, relative to the height
    tops_m: tuple[float, float]


def estimate(height_mm: float, reading_mm: float, top: Top, noise_m: float) -> HeightEstimate:
    """Scale from the stated height and the top of the two scans (metres in the scans' own scale, which is the scale of `noise_m` and of the top's spacing)."""
    mean_m = 0.5 * (top.height_a_m + top.height_b_m)
    if mean_m <= 0:
        raise HeightError("the top of the object is not above the floor plane of the scan")
    patch = max(1, min(top.patch_points))
    factor = (height_mm / 1000.0) / mean_m
    scan_terms = {
        "difference_between_scans": 0.5 * abs(top.height_a_m - top.height_b_m),
        "floor_noise": noise_m,
        "spacing_at_top": TOP_SPACING_TERM * top.spacing_m,
        "patch_noise": noise_m / np.sqrt(patch),
    }
    terms = {"reading": reading_mm / height_mm}
    terms.update({k: float(v / mean_m) for k, v in scan_terms.items()})
    total = float(np.sqrt(sum(v * v for v in terms.values())))
    return HeightEstimate(factor, min(CONFIDENCE_SIGMAS * total, MAX_RELATIVE_UNCERTAINTY), terms, (top.height_a_m, top.height_b_m))
