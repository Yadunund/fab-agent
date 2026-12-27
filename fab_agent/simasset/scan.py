"""The object in the scan cloud, found in the scan frame only: no asset box, no asset pose, no part names.

The cloud is the scan of the room with the object in it. The object is the connected cluster of points above the floor that
is nearest the point the cameras look at. Everything here is metres in the scan frame, with the floor plane given by a unit
normal pointing up and an offset: normal . x = offset.

Limits and their reasons (docs/sim-assets.md, Views):
- The scan noise `sigma` is the robust spread of floor points about the plane (median absolute deviation, 4-sigma clipped).
- The floor is not flat at scan resolution (rugs, cables, shadows). The floor margin is three times the 90th percentile of the
  heights of the floor ring around the object, and at least 5 sigma, so that floor texture does not join the object cluster.
- Clusters are 26-connected occupied voxels of four times the median spacing of the scan points.
- Floor texture rises above the margin in places, and such points chain into the object's cluster through neighbouring voxels. A point of the
  cluster lower than the floor ring's own reach (its 99.9th percentile) is left out when its column (a square of one voxel on the floor plane)
  holds more floor than surface and it is a floor bump: it is joined to the floor in its column (the next point below it in the column is within
  `GAP_SPACINGS` spacings of it, or no other point stands near it at all). A low part of the object (a flange, a foot, a cable, a rim that hovers over the floor
  beside it) stays: its column holds surface only, or the points of it have a gap of empty space below them in the column and neighbours at their own height.
  The cluster is then taken again on the same voxel lattice. The number of points left out, their share and their height range are reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MARGIN_SIGMAS = 5.0
MARGIN_RING_P90_FACTOR = 3.0
RING_INNER, RING_OUTER = 1.5, 4.0  # of the object's lateral radius
RING_MAX_HEIGHT_REL = 0.15  # floor ring points are lower than this part of the object's height
VOXEL_SPACINGS = 4.0
MIN_CLUSTER_SHARE = 0.05  # a cluster counts when it holds this part of the points above the margin
MIN_OBJECT_POINTS = 2000
GAP_SPACINGS = 0.8  # a step up of more than this many spacings (`spacing`, about 1.4 times the distance between neighbouring points of a clean surface) is a gap: a slope of 45 degrees steps 0.7
SUPPORT_SPACINGS = 3.0  # radius in which a low point must have neighbours to be part of a surface
SUPPORT_MIN = 9  # fewer neighbours than this (itself not counted) leave a point alone: a few raised floor points together are not a surface
LOW_ZONE_SIGMAS = 3.0  # the scan noise on top of the texture's reach
LOW_ZONE_PERCENTILE = 99.9  # of the heights of the floor ring: the floor texture's own reach, below which floor points are told from object points by their column
ROUGH_MARGIN_REL = 0.02  # of the cameras' distance: clears a rough or slightly tilted floor, far under the height of an object that fills the pictures
FLOOR_NEAR_M = 0.003  # half the width of the stripe of the floor's own points
FLOOR_WINDOW_M = 0.05  # the scan's floor is looked for this far from the declared plane


@dataclass
class ScanObject:
    index: np.ndarray  # indices into the cloud of the object points
    points: np.ndarray  # (n, 3) metres
    height: np.ndarray  # (n,) above the floor plane, metres
    sigma_m: float  # scan noise
    margin_m: float  # floor margin
    centre: np.ndarray  # (3,) metres, on the floor plane below the middle of the object cluster
    height_m: float  # 99th percentile of the object heights
    spacing_m: float  # median distance between neighbouring scan points of the object
    size_m: float  # diagonal of the object cluster's robust bounding box (1st to 99th percentile along the floor axes and the height)
    look: np.ndarray  # (3,) metres: the point the cameras look at
    up: np.ndarray
    problems: list[str]
    floor_fringe: int = 0  # points of the floor's texture just above the margin that were left out of the object
    fringe_height_m: tuple[float, float] = (0.0, 0.0)  # lowest and highest of them above the floor


def look_point(centres: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The point nearest to all optical axes (least squares), from camera centres and unit viewing directions."""
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centres, axes):
        p = np.eye(3) - np.outer(d, d)
        a += p
        b += p @ c
    return np.linalg.lstsq(a, b, rcond=None)[0]


def floor_sigma(h: np.ndarray, start_window: float = 0.05) -> float | None:
    """Robust spread of floor heights: MAD of the heights within `start_window`, re-estimated with a 4-sigma clip."""
    near = h[np.abs(h) < start_window]
    if len(near) < 200:
        return None
    s = 1.4826 * float(np.median(np.abs(near - np.median(near))))
    for _ in range(3):
        sel = near[np.abs(near - np.median(near)) < 4 * max(s, 1e-6)]
        if len(sel) < 100:
            break
        s = 1.4826 * float(np.median(np.abs(sel - np.median(sel))))
    return max(s, 1e-5)


def spacing(points: np.ndarray) -> float:
    """Mean spacing of the points of a surface: sqrt(area / n), the area taken as the occupied voxels (edge: five times the median distance to
    the 8th neighbour) of a surface, which holds about 1.5 times its area in voxel faces. Scan points are clumped, so the nearest
    neighbour distance alone understates it."""
    n = len(points)
    sub = points[:: max(1, n // 30000)]
    k8 = cKDTree(sub).query(sub, 9)[0][:, 8]
    edge = 5 * float(np.median(k8)) * float(np.sqrt(len(sub) / n))
    keys = np.unique(np.floor(points / edge).astype(np.int64), axis=0)
    area = len(keys) * edge ** 2 / 1.5
    return float(np.sqrt(area / n))


def clusters(points: np.ndarray, voxel: float, origin: np.ndarray | None = None):
    """(label per point, number of clusters): 26-connected occupied voxels of size `voxel`, on a lattice that starts at `origin` (default: the lowest corner of the points)."""
    origin = points.min(axis=0) if origin is None else origin
    k = np.floor((points - origin) / voxel).astype(np.int64) + 1
    m = k.max(axis=0) + 2
    key = (k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    rows, cols = [], []
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
    for dx, dy, dz in offs:
        nk = uk + (dx * m[1] + dy) * m[2] + dz
        pos = np.searchsorted(uk, nk)
        pos = np.minimum(pos, len(uk) - 1)
        hit = uk[pos] == nk
        rows.append(np.nonzero(hit)[0])
        cols.append(pos[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(uk), len(uk)))
    n, lab = connected_components(g, directed=False)
    return lab[inv], n


def _nearest_cluster(points: np.ndarray, voxel: float, look: np.ndarray, origin: np.ndarray | None = None):
    lab, n = clusters(points, voxel, origin)
    cnt = np.bincount(lab, minlength=n)
    tree_d = []
    for i in range(n):
        if cnt[i] < MIN_CLUSTER_SHARE * len(points):
            tree_d.append(np.inf)
            continue
        p = points[lab == i]
        tree_d.append(float(cKDTree(p).query(look)[0]))
    best = int(np.argmin(tree_d))
    if not np.isfinite(tree_d[best]):
        best = int(np.argmax(cnt))
    return lab == best


def fit_floor(p: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(unit normal, offset) of the plane most of the points `p` lie on: least squares over a stripe that narrows to `FLOOR_NEAR_M`, from several heights."""
    if len(p) < 500:
        return None
    p = p[:: max(1, len(p) // 50000)]
    best = None
    for start in np.linspace(-FLOOR_WINDOW_M, FLOOR_WINDOW_M, 11):  # the plane with the most points within 3 mm wins
        n, d = up, float(np.median(p @ up)) + start
        for width in np.geomspace(FLOOR_WINDOW_M / 2, FLOOR_NEAR_M, 12):
            k = np.abs(p @ n - d) <= width
            if k.sum() < 100:
                break
            c = p[k].mean(axis=0)
            m = np.linalg.svd(p[k] - c, full_matrices=False)[2][2]
            n = m * np.sign(m @ up)
            d = float(n @ c)
        count = int((np.abs(p @ n - d) <= FLOOR_NEAR_M).sum())
        if best is None or count > best[0]:
            best = count, n, d
    return best[1], best[2]


def extract(cloud_m: np.ndarray, normal: np.ndarray, offset_m: float, look_m: np.ndarray, distance_m: float) -> ScanObject | None:
    """The object cluster of `cloud_m`, or None when the cloud holds no floor or no object. `distance_m` is
    the median distance of the cameras from the point they look at: it sets how far above the declared plane the first look for the object starts."""
    h = cloud_m @ normal - offset_m
    s0 = floor_sigma(h)
    if s0 is None:
        return None
    up = normal / np.linalg.norm(normal)

    lattice = {}  # voxel and origin of the last `pick`

    def pick(margin):
        above = np.nonzero(h > margin)[0]
        if len(above) < MIN_OBJECT_POINTS:
            return None
        p = cloud_m[above]
        lattice["voxel"], lattice["origin"] = VOXEL_SPACINGS * spacing(p), p.min(axis=0)
        sel = _nearest_cluster(p, lattice["voxel"], look_m, lattice["origin"])
        return above[sel]

    rough = max(MARGIN_SIGMAS * s0, ROUGH_MARGIN_REL * distance_m)
    first = pick(rough)
    if first is None or len(first) < MIN_OBJECT_POINTS:
        return None
    pts = cloud_m[first]
    lat0 = pts - np.outer(pts @ up, up)
    c0 = np.median(lat0, axis=0)
    r0 = float(np.percentile(np.linalg.norm(lat0 - c0, axis=1), 90))
    h0 = float(np.percentile(h[first], 99))
    lat_all = cloud_m - np.outer(cloud_m @ up, up)
    rr = np.linalg.norm(lat_all - c0, axis=1)
    around = (rr > RING_INNER * r0) & (rr < RING_OUTER * r0) & ~_under_cluster(cloud_m, up, first, lattice["voxel"])
    problems = []
    plane = fit_floor(cloud_m[around & (np.abs(h) < FLOOR_WINDOW_M)], up)
    if plane is not None:  # the plane of the scan's own floor round the object; the declared one is only where to look for it
        up, offset_m = plane
        h = cloud_m @ up - offset_m
        first = pick(rough)
        if first is None or len(first) < MIN_OBJECT_POINTS:
            return None
        h0 = float(np.percentile(h[first], 99))
    ring = around & (h < RING_MAX_HEIGHT_REL * h0) & (h > -0.05)
    if ring.sum() >= 500:
        hr = h[ring]
        s = floor_sigma(hr, start_window=max(0.05, 6 * s0)) or s0
        margin = max(MARGIN_SIGMAS * s, MARGIN_RING_P90_FACTOR * float(np.percentile(hr, 90)))
    else:
        s, margin = s0, MARGIN_SIGMAS * s0
        problems.append("fewer than 500 floor points surround the object: the floor margin is 5 sigma")
    low_zone = float(np.percentile(hr, LOW_ZONE_PERCENTILE)) + LOW_ZONE_SIGMAS * s if ring.sum() >= 500 else margin
    idx = pick(margin)
    if idx is None or len(idx) < MIN_OBJECT_POINTS:
        return None
    idx, dropped, dropped_heights = _without_floor_fringe(cloud_m, h, up, margin, low_zone, idx, look_m, lattice["voxel"], lattice["origin"])
    if idx is None or len(idx) < MIN_OBJECT_POINTS:
        return None
    pts = cloud_m[idx]
    hh = h[idx]
    lat = pts - np.outer(pts @ up, up)
    centre = np.median(lat, axis=0) + up * offset_m
    e1 = _floor_axis(up)
    e2 = np.cross(up, e1)
    lo = [np.percentile(pts @ e, 1) for e in (e1, e2)] + [np.percentile(hh, 1)]
    hi = [np.percentile(pts @ e, 99) for e in (e1, e2)] + [np.percentile(hh, 99)]
    size = float(np.linalg.norm(np.array(hi) - np.array(lo)))
    return ScanObject(idx, pts, hh, float(s), float(margin), centre, float(np.percentile(hh, 99)), spacing(pts), size, look_m, up, problems, dropped, dropped_heights)


def _under_cluster(cloud_m: np.ndarray, up: np.ndarray, members: np.ndarray, voxel: float) -> np.ndarray:
    """Which points of `cloud_m` stand over, or within one voxel of, the floor-plane footprint of the cluster `members`: a rim of the object that
    reaches beyond the ring's inner radius is part of that footprint, so the floor ring does not hold it."""
    e1 = _floor_axis(up)
    e2 = np.cross(up, e1)
    u = np.stack([cloud_m @ e1, cloud_m @ e2], axis=1)
    cell = np.floor((u - u[members].min(axis=0)) / voxel).astype(np.int64) + 2
    n = cell.max(axis=0) + 3
    key = (cell[:, 0] * n[1] + cell[:, 1]).astype(np.int64)
    taken = np.unique(key[members])
    near = np.concatenate([taken + dx * n[1] + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    return (cell >= 0).all(axis=1) & np.isin(key, near)


def _without_floor_fringe(cloud_m: np.ndarray, h: np.ndarray, up: np.ndarray, margin: float, low_zone: float, idx: np.ndarray, look: np.ndarray, voxel: float, origin: np.ndarray):
    """(object indices without the floor fringe, number dropped, (lowest, highest) height of the dropped points). Floor texture rises a little
    above the margin in places and its points join the object's cluster through chains of neighbouring voxels. A point of the cluster lower
    than `low_zone` is a floor bump, and left out, when its column (a square of `voxel` on the floor plane) holds more floor points (at or
    below the margin) than points above it, and it is joined to the floor or stands alone: the next point below it in the column is within
    `GAP_SPACINGS` spacings of it (a bump rises from the floor without a gap), or fewer than `SUPPORT_MIN` points above the margin stand within
    `SUPPORT_SPACINGS` spacings of it. A low part of the object (a flange, a foot, a cable) that hides the floor under it has columns that hold no floor, and
    one that hovers over visible floor has a gap below its points and neighbours at their own height: both stay, and so does a tie. Higher points stay; the
    cluster nearest the cameras' look point is taken again from what is left, on the same lattice of voxels."""
    spacing_m = voxel / VOXEL_SPACINGS
    e1 = _floor_axis(up)
    e2 = np.cross(up, e1)
    u = np.stack([cloud_m @ e1, cloud_m @ e2], axis=1)
    cell = np.floor((u - u[idx].min(axis=0)) / voxel).astype(np.int64)
    n = cell.max(axis=0) + 3
    ok = (cell >= 0).all(axis=1)
    key = np.where(ok, (cell[:, 0] + 1) * n[1] + cell[:, 1] + 1, -1)
    uk, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    above = np.bincount(inv, weights=(h > margin), minlength=len(uk))
    below = np.bincount(inv, weights=((h <= margin) & (h > -margin)), minlength=len(uk))
    low = h[idx] < low_zone
    cand = low & (below[inv[idx]] > above[inv[idx]])
    fringe = np.zeros(len(idx), bool)
    if cand.any():
        c = idx[cand]
        raised = np.nonzero(h > margin)[0]
        tree = cKDTree(cloud_m[raised])
        stand = np.zeros(len(h), bool)  # a point above the margin with neighbours is part of a surface
        stand[raised] = tree.query_ball_point(cloud_m[raised], SUPPORT_SPACINGS * spacing_m, return_length=True) > SUPPORT_MIN  # the count includes the point itself
        # the column's chain: its floor points and its supported points, by height; a step of more than `GAP_SPACINGS` spacings is a gap
        chain = np.nonzero(((h <= margin) & (h > -margin)) | stand)[0]
        hc = np.where(h <= margin, 0.0, h)  # the floor's own points stand on the plane, whatever their noise
        order = chain[np.lexsort((hc[chain], inv[chain]))]
        col, hs = inv[order], hc[order]
        cut = np.concatenate([[True], (col[1:] != col[:-1]) | (np.diff(hs) > GAP_SPACINGS * spacing_m)])
        piece = np.cumsum(cut)  # pieces of a column that are unbroken
        first_piece = np.zeros(len(uk), np.int64)
        first_piece[col[::-1]] = piece[::-1]  # the lowest piece of each column
        where = np.full(len(h), -1, np.int64)
        where[order] = piece
        joined = where[c] == first_piece[inv[c]]
        fringe[np.nonzero(cand)[0]] = joined | ~stand[c]
    if not fringe.any():
        return idx, 0, (0.0, 0.0)
    kept = idx[~fringe]
    if len(kept) < MIN_OBJECT_POINTS:
        return None, 0, (0.0, 0.0)
    kept = kept[_nearest_cluster(cloud_m[kept], voxel, look, origin)]
    gone = np.setdiff1d(idx, kept)
    return kept, len(gone), (float(h[gone].min()), float(h[gone].max()))


def _floor_axis(up: np.ndarray) -> np.ndarray:
    """A fixed unit vector in the floor plane: the projection of the scan axis that is least aligned with `up`."""
    axis = np.eye(3)[int(np.argmin(np.abs(up)))]
    e = axis - np.dot(axis, up) * up
    return e / np.linalg.norm(e)


def azimuth_deg(camera_centre: np.ndarray, centre: np.ndarray, up: np.ndarray) -> float:
    """Azimuth of a camera about the object, measured in the floor plane from the fixed floor axis."""
    e1 = _floor_axis(up)
    e2 = np.cross(up, e1)
    d = camera_centre - centre
    return float(np.degrees(np.arctan2(d @ e2, d @ e1)))
