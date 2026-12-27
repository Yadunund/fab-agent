"""The surface of the object as two scans prove it, compared both ways with the surface of the model.

`scan_surface` is made from the scans alone; `model_samples` spread the model's opaque surface evenly by area, and the ones seen from
outside are compared. Every element of either must have the other within the error floor `T`; a patch of one cell squared or more
without one is reported. Shares are for information only: no verdict rests on one.
"""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from fab_agent.simasset import dispute, posed, raster

NEIGHBOUR_PERCENTILE = 95.0  # element edge and tube radius: within it 95 % of the scan's points have 8 neighbours; at most half a cell
MIN_POINTS = 5  # scan points of each scan in a tube (8 or more on a surface, half of them at its border)
FACING_COS = 0.5
LAYER_EDGES = 2.0  # how far along the normal, in element edges (and at least 2 T), a scan's layer is looked for about another scan's
LATERAL_EDGES = 2.0  # the scans' surface continues this far (element edges) past its outermost element
MODEL_LATERAL_EDGES = 1.0  # and the model's this far past its outermost sample (the samples are half an edge apart): a wall or a rim explains no more of a hole beside it
SCAN_BIAS = 1.0  # the error both scans share (their spread does not show it), in T: 92 to 98 % of the scanned surface of known objects lies within it
PATCH_CELLS = 1.0  # the smallest patch reported, in cells squared (cell = size / 40)
SLACK_EDGES = 0.1  # a point this far (edges) behind the depth buffer is on the drawn surface; a layer farther behind is hidden
STEP_EDGES = 0.5  # spacing of the model's points, in element edges
DIRECTIONS, VIEW_PX = 64, 640
SIGHT_COS = 0.2
DISTANCE_SIZES = 3.0  # camera distance of the directions the outside is seen from, in object sizes
HALF_WIDTH_SIZES = 0.65  # half the field of view of such a camera, in object sizes at the object's centre
COVER_MIN, COVER_CELLS = 3, 2.6  # elements under a point, and how far under it (cells) they are looked for
SEE_MIN_ELEMENTS, SEE_CORRELATION = 12, 0.7  # elements behind a patch, and how well their grey must agree with the other pictures'
MARGIN_MAX_CELLS = 2.0  # the lowest part of the object that may stay unjudged above the floor
MARGIN_FLOOR = 3.0  # the floor margin is three times the height the floor itself reaches: nothing under a third of it is called extra
REGION = 2.2  # elements closer than this many edges are one patch


def spiral(n: int) -> np.ndarray:
    """`n` unit vectors spread evenly (golden spiral) over the half space above the floor, in a frame whose z is up."""
    k = np.arange(n) + 0.5
    z = k / n
    ph = k * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(np.maximum(1 - z * z, 0))
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)


def _cameras(centre: np.ndarray, size: float, up: np.ndarray, directions: int, px: int) -> list[raster.Camera]:
    axes = posed.floor_axes(up)  # rows: two floor axes and up
    f = px / 2 * DISTANCE_SIZES / HALF_WIDTH_SIZES
    K = np.array([[f, 0, px / 2], [0, f, px / 2], [0, 0, 1.0]])
    cams = []
    for d in spiral(directions):
        direction = d @ axes
        eye = centre + direction * DISTANCE_SIZES * size
        z = -direction
        side = np.cross(z, up)
        if np.linalg.norm(side) < 1e-6:
            side = axes[0]
        x = side / np.linalg.norm(side)
        R = np.stack([x, np.cross(z, x), z])
        cams.append(raster.Camera(K, R, -R @ eye, (px, px)))
    return cams


def _voxels(p, n, edge):
    key = np.floor(p / edge).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    q = np.stack([np.bincount(inv, p[:, d]) for d in range(3)], 1) / cnt[:, None]
    m = np.stack([np.bincount(inv, n[:, d]) for d in range(3)], 1)
    return q, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12), cnt, inv


def _layer(tree, pts, nrm, p, n, radius, reach):
    """Signed distance along `n` from `p` to the nearest layer of a scan that faces the same way: the median of the points in the
    tube that lie within `radius` of the nearest; nan with fewer than MIN_POINTS."""
    out = np.full(len(p), np.nan)
    for i, lst in enumerate(tree.query_ball_point(p, math.hypot(reach, radius))):
        j = np.array(lst, int)
        if len(j) < MIN_POINTS:
            continue
        j = j[nrm[j] @ n[i] > FACING_COS]
        q = pts[j] - p[i]
        h = q @ n[i]
        h = h[((q ** 2).sum(1) - h ** 2 < radius ** 2) & (abs(h) < reach)]
        if len(h) < MIN_POINTS:
            continue
        for _ in range(3):  # the nearest layer that holds enough points
            c = h[abs(h) <= abs(h).min() + radius]
            if len(c) >= MIN_POINTS:
                out[i] = np.median(c)
                break
            h = h[abs(h) > abs(h).min() + radius]
            if len(h) < MIN_POINTS:
                break
    return out


def scan_surface(scans, o, pixel_m):
    """Elements of the surface both scans show: place, normal, area, whether they belong to the object (else floor or room), spread and T."""
    centre = np.median(o.points, axis=0)
    obj = np.zeros(len(scans[0][0]), bool)
    obj[o.index] = True
    pt = []
    for k, (p, n) in enumerate(scans[:2]):
        near = np.linalg.norm(p - centre, axis=1) < 1.0 * o.size_m
        pt.append((p[near], n[near], obj[near] if k == 0 else None))
    near_obj = cKDTree(o.points)
    k8 = []
    for p, _, _ in pt:  # how far a scan's points reach to their 8th neighbour, over the object
        on = p[near_obj.query(p, distance_upper_bound=3 * o.spacing_m)[0] < np.inf]
        k8.append(np.percentile(cKDTree(on).query(on[:: max(1, len(on) // 20000)], 9)[0][:, 8], NEIGHBOUR_PERCENTILE))
    edge = float(min(max(k8), posed.CELL_REL * o.size_m / 2))
    trees = [cKDTree(p) for p, _, _ in pt]
    # elements seeded by the points of both scans, so that neither scan alone decides where the surface is looked for
    P = np.concatenate([pt[0][0], pt[1][0]])
    N = np.concatenate([pt[0][1], pt[1][1]])
    p, n, _, _ = _voxels(P, N, edge)
    reach = LAYER_EDGES * edge
    a = _layer(trees[0], pt[0][0], pt[0][1], p, n, edge, reach)
    b = _layer(trees[1], pt[1][0], pt[1][1], p, n, edge, reach)
    both = np.isfinite(a) & np.isfinite(b)
    diff = (a - b)[both]
    spread = 1.48 * float(np.median(abs(diff - np.median(diff))))
    T = math.hypot(3 * spread, pixel_m)
    ok = both & (abs(a - b) <= T)
    q = p[ok] + ((a + b) / 2)[ok, None] * n[ok]
    m = n[ok]
    isobj = cKDTree(o.points).query(q)[0] < 1.5 * edge
    h = q @ o.up - float(np.median(o.points @ o.up - o.height))
    isobj &= h > o.margin_m
    return SimpleNamespace(p=q, n=m, area=edge ** 2 / abs(m).sum(1), object=isobj, height=h, edge=edge, T=T, spread=spread, agreed=float(ok.sum() / max(both.sum(), 1)),
                           single=int((~both).sum()))


def surface_distance(p, q, n, edge, lateral_edges=LATERAL_EDGES):
    """Distance from every point of `p` to the surface sampled by the points `q` with normals `n`: the smallest distance to the
    plane of a sample that lies within `lateral_edges` edges beside it, else the distance to the nearest sample."""
    d, j = cKDTree(q).query(p, k=min(16, len(q)))
    r = p[:, None] - q[j]
    h = abs(np.einsum("ijk,ijk->ij", r, n[j]))
    lateral = np.sqrt(np.maximum(d ** 2 - h ** 2, 0))
    h = np.where(lateral <= lateral_edges * edge, h, np.inf)
    return np.minimum(h.min(1), d[:, 0])


def model_samples(ps: raster.Scene, step, opaque=True):
    """Points spread evenly by area over the opaque (or the see-through) parts, one per step squared, with normals and part: equal steps
    of the running sum of the triangles' areas, placed in the triangle by a low-discrepancy sequence. No random number."""
    sel = np.nonzero(ps.opaque[ps.part] == opaque)[0]
    if not len(sel):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    v = ps.vertices[ps.triangles[sel]]
    run = np.cumsum(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1))
    count = max(200, int(run[-1] / step ** 2))
    i = np.arange(count)
    pick = np.minimum(np.searchsorted(run, (i + 0.5) / count * run[-1]), len(sel) - 1)
    a, b = (i * 0.7548776662466927) % 1, (i * 0.5698402909980532) % 1
    fold = a + b > 1
    a, b = np.where(fold, 1 - a, a)[:, None], np.where(fold, 1 - b, b)[:, None]
    t = v[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0]), ps.face_normals[sel][pick], ps.part[sel][pick].astype(int)


def visible_from(p, n, cam, z, slack):
    """Whether each point is seen by `cam` against the depth buffer `z`, either side of the surface, and the cosine of the view. The point
    is compared with the farthest of the four pixel centres around it: on a plane, however slanted, that is never nearer than the point."""
    import cv2
    zz = cv2.dilate(np.where(np.isfinite(z), z, 1e3).astype(np.float32), np.ones((2, 2)), anchor=(0, 0))
    u, v, d = cam.project(p)
    w, h = cam.size
    ok = (d > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    ui, vi = np.clip(np.nan_to_num(u), 0, w - 1).astype(int), np.clip(np.nan_to_num(v), 0, h - 1).astype(int)
    r = cam.centre - p
    c = abs((r * n).sum(1)) / np.maximum(np.linalg.norm(r, axis=1), 1e-12)
    u0, v0 = np.clip(np.floor(np.nan_to_num(u) - 0.5), 0, w - 1).astype(int), np.clip(np.floor(np.nan_to_num(v) - 0.5), 0, h - 1).astype(int)
    return ok & (d <= zz[v0, u0] + slack), c, ui, vi, d


def _dir_view(i):
    g = posed._G
    z, _ = raster.render_ids(g.scene, g.cams[i])
    return visible_from(g.p, g.n, g.cams[i], z, g.slack)[0]


def outside(ps, p, n, up, size_m, slack, workers, directions=DIRECTIONS, px=VIEW_PX):
    """Whether each surface point is seen from at least one of `directions` directions spread over the upper half space."""
    lo, hi = ps.vertices.min(0), ps.vertices.max(0)
    cams = _cameras((lo + hi) / 2, max(size_m, float(np.linalg.norm(hi - lo))), up, directions, px)
    posed._G = SimpleNamespace(scene=ps, cams=cams, p=p, n=n, slack=slack)
    return np.any(posed.pmap(_dir_view, range(len(cams)), workers, chunksize=2), axis=0)


def _nearest_element(cam, E, take=None, half=None):
    """Depth buffer of the scans' elements in `cam`: the depth of the nearest element in every pixel, 1e3 where there is none. An element
    covers its own footprint (`half` pixels each way, from the median depth when not given); `take` selects the elements drawn.
    Returns (buffer, half)."""
    import cv2
    w, h = cam.size
    u, v, d = cam.project(E.p)
    with np.errstate(invalid="ignore"):
        ok = (d > 0) & (u >= 1) & (v >= 1) & (u < w - 2) & (v < h - 2)
    if half is None:
        half = int(np.clip(math.ceil(0.75 * E.edge * cam.K[0, 0] / np.median(d[ok])), 1, 12)) if ok.any() else 1
    if take is not None:
        ok &= take
    zb = np.full((h, w), 1e3, np.float32)
    ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
    np.minimum.at(zb, (vi[ok], ui[ok]), d[ok].astype(np.float32))
    return cv2.erode(zb, np.ones((2 * half + 1,) * 2)), half


def _sight(i):
    """Per model point: is it seen by picture i (against the model), and does the scans' surface lie behind it there."""
    g = posed._G
    cam, z, E = g.cams[i], g.depth[i], g.E
    seen, c, ui, vi, d = visible_from(g.p, g.n, cam, z, g.slack)
    seen &= c > SIGHT_COS
    face = ((cam.centre - E.p) * E.n).sum(1) / np.linalg.norm(cam.centre - E.p, axis=1)
    zb, half = _nearest_element(cam, E)
    zb2, _ = _nearest_element(cam, E, take=face < SIGHT_COS, half=half)  # seen from its back or edge-on: a hole of the scan is in front of it
    ze = zb[vi, ui]
    known = (ze < 1e3) & ~(zb2[vi, ui] <= ze)
    through = known & (ze - d > (g.T + E.edge) / np.maximum(c, SIGHT_COS))
    return seen, seen & known, seen & through


def sight(cams, depth, bins, p, n, E, T, slack, workers):
    """Per model point: viewing-direction bins that see it, bins with a scan surface on that line of sight, and the share of those
    bins in which the scans' surface lies behind the point (the sight line passes through it)."""
    posed._G = SimpleNamespace(cams=cams, depth=depth, p=p, n=n, E=E, T=T, slack=slack)
    res = posed.pmap(_sight, range(len(cams)), workers, chunksize=2)
    bins = np.asarray(bins)
    ub = np.unique(bins)
    seen = np.zeros(len(p), int)
    known = np.zeros(len(p), int)
    thr = np.zeros(len(p), int)
    for b in ub:
        k = np.nonzero(bins == b)[0]
        s = np.sum([res[i][0] for i in k], 0)
        kn = np.sum([res[i][1] for i in k], 0)
        t = np.sum([res[i][2] for i in k], 0)
        seen += s > 0
        known += kn > 0
        thr += (kn > 0) & (2 * t > kn)
    return seen, known, thr


def _look(i):
    """What picture i shows of the scans' surface: the grey value of every element that is its nearest there and faces it (nan else), whether the
    model has a surface in front of that element, and per patch the elements behind it."""
    import cv2
    g = posed._G
    cam, z, E = g.cams[i], g.depth[i], g.E
    w, h = cam.size
    u, v, d = cam.project(E.p)
    r = cam.centre - E.p
    with np.errstate(invalid="ignore"):
        ok = (d > 0) & (u >= 1) & (v >= 1) & (u < w - 2) & (v < h - 2)
    ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
    zb, _ = _nearest_element(cam, E)
    ok &= ((r * E.n).sum(1) > SIGHT_COS * np.linalg.norm(r, axis=1)) & (d <= zb[vi, ui] + E.edge)
    val = np.full(len(d), np.nan, np.float32)
    val[ok] = posed.sample(g.gray[i], u[ok], v[ok])
    front = ok & (z[vi, ui] < d - g.T - E.edge)
    behind = []
    for q in g.patches:
        seen, c, x, y, _ = visible_from(g.p[q], g.n[q], cam, z, g.slack)
        seen &= c > SIGHT_COS
        m = np.zeros((h, w), np.uint8)
        m[y[seen], x[seen]] = 1
        behind.append(np.nonzero(front & (cv2.dilate(m, np.ones((3, 3)))[vi, ui] > 0))[0])
    return val, front, behind


def seen_through(cams, gray, depth, bins, p, n, found, E, T, slack, workers):
    """Which patches the pictures look through: in at least `posed.VOTE_SHARE` of the viewing bins that can tell (at least three), the
    picture shows over the patch the grey pattern that the scans' surface behind it has in the pictures the patch does not cover."""
    if not found:
        return []
    posed._G = SimpleNamespace(cams=cams, gray=gray, depth=depth, p=p, n=n, patches=found, E=E, T=T, slack=slack)
    res = posed.pmap(_look, range(len(cams)), workers, chunksize=2)
    val = np.array([np.where(r[1], np.nan, r[0]) for r in res])
    few = np.isfinite(val).sum(0) < 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        own = np.nanmedian(val, axis=0)
    own[few] = np.nan
    out = []
    for k in range(len(found)):
        votes = {}
        for i, (g, _, behind) in enumerate(res):
            q = behind[k][np.isfinite(own[behind[k]])]
            if len(q) < SEE_MIN_ELEMENTS or own[q].std() < posed.CONTRAST_MIN / 2:
                continue
            votes.setdefault(bins[i], []).append(np.corrcoef(own[q], g[q])[0, 1] > SEE_CORRELATION)
        v = [np.mean(x) >= 0.5 for x in votes.values()]
        out.append(len(v) >= 3 and np.mean(v) >= posed.VOTE_SHARE)
    return out


def covers(p, E, T, reach):
    """Which model points stand in front of a surface the scans show right under them: an element whose normal line passes within one edge
    of the point, with the point on its outer side by more than T and at most `reach`."""
    out = np.zeros(len(p), bool)
    for i, near in enumerate(cKDTree(E.p).query_ball_point(p, reach)):
        if near:
            r = p[i] - E.p[near]
            h = (r * E.n[near]).sum(1)
            out[i] = bool(((h > T) & ((r ** 2).sum(1) - h ** 2 < E.edge ** 2)).sum() >= COVER_MIN)
    return out


def patches(p, ids, area, radius, minimum):
    out = [q for q in posed.clusters(p, ids, radius) if area[q].sum() >= minimum]
    return sorted(out, key=lambda q: -area[q].sum())


def settle(E, found, distance, T, ground, up, least, depth, cams, gray, bins, cell, workers):
    """(patches that stand, pieces that do not) of the patches `found` of scan surface that the model lacks, after the pictures have been asked (`dispute`).
    A piece falls when the pictures contradict the scans there. Where they cannot tell, its elements fall that lie
    no farther from the model or the floor plane than the smallest offset a pass excludes, and the farther ones stand."""
    stand, overruled = [], []
    for patch in dispute.judge(found, E, depth, cams, gray, bins, up, ground, cell, workers):
        for q, said in patch:
            off = np.minimum(distance[q], abs(E.p[q] @ up - ground))
            falls = np.full(len(q), bool(said["contradicted"])) | (bool(said["untold"]) & (off <= (1 + SCAN_BIAS) * T))
            if falls.any():
                overruled.append((q[falls], {**said, "distance_mm": float(np.median(off[falls])) * 1e3}))
            if not falls.all():
                stand.append(q[~falls])
    return patches(E.p, np.sort(np.concatenate(stand)) if stand else [], E.area, REGION * E.edge, least), overruled


def compare(ps, scans, o, cams, gray, clear_mm, pixel_m, size_m, workers):
    """Both directions of the comparison. `cams` are the cameras (scan frame) and `gray` the grey values of the usable pictures that made the scans."""
    E = scan_surface(scans, o, pixel_m)
    floor = posed.floor_entry(E.spread * 1e3, pixel_m * 1e3, clear_mm, size_m, "spread of the two scans")
    T = floor["T_mm"] * 1e-3
    E.T = T
    cell = posed.CELL_REL * size_m
    least = PATCH_CELLS * cell ** 2
    out = SimpleNamespace(E=E, floor=floor, T=T, least=least, cell=cell)
    # what a pass proves away from inside corners (the scans round those): T plus the error the scans share, over a patch whose inside, one edge from its border, is a cell wide
    out.smallest = {"offset_mm": (1 + SCAN_BIAS) * T * 1e3, "offset_plain_mm": (1 + 2 * SCAN_BIAS) * T * 1e3, "patch_mm": (cell + 2 * E.edge) * 1e3,
                    "above_floor_mm": o.margin_m * 1e3}
    if o.problems:
        floor.update(usable=False, reason="; ".join(o.problems))
    elif o.margin_m > MARGIN_MAX_CELLS * cell:
        floor.update(usable=False, reason=f"the scan's floor is not flat enough: nothing under {o.margin_m * 1e3:.0f} mm above it could be judged")
    if not floor["usable"]:
        return out
    step = STEP_EDGES * E.edge
    up = o.up
    ground = float(np.median(o.points @ up - o.height))
    # from the scans to the model
    p, n, part = model_samples(ps, step)
    ob = np.nonzero(E.object)[0]
    out.missing_mm = np.zeros(len(E.p))
    out.missing_mm[ob] = surface_distance(E.p[ob], p, n, E.edge, MODEL_LATERAL_EDGES) * 1e3
    lost = out.missing_mm > T * 1e3
    cp, cn, cpart = model_samples(ps, step, False)
    out.on_clear = np.zeros(len(E.p), bool)
    if len(cp):
        out.on_clear[ob] = surface_distance(E.p[ob], cp, cn, E.edge) <= T
    found = patches(E.p, np.nonzero(lost & ~out.on_clear)[0], E.area, REGION * E.edge, least)
    depth = [z for z, _ in posed.render_all(ps, cams, workers)]
    axes = posed.floor_axes(up)
    around = [posed.bin_of(c.centre, E.p[ob].mean(0), axes) for c in cams]
    ask = lambda found, distance: settle(E, found, distance, T, ground, up, least, depth, cams, gray, around, cell, workers)
    out.missing, out.overruled = ask(found, out.missing_mm * 1e-3)
    lost_too = lost & ~out.on_clear
    lost_too[[i for q, _ in out.overruled for i in q]] = False
    out.missing_elements = np.nonzero(lost_too)[0]
    out.missing_part = part[cKDTree(p).query(E.p)[1]]
    # surface both scans show beside the object that is not joined to it
    beside = ~E.object & (E.height > o.margin_m)
    beside_m = np.zeros(len(E.p))
    if beside.any():
        beside &= cKDTree(E.p[ob]).query(E.p)[0] < 2 * cell
        beside_m = surface_distance(E.p, p, n, E.edge, MODEL_LATERAL_EDGES)
        beside &= beside_m > T
    out.beside, more = ask(patches(E.p, np.nonzero(beside)[0], E.area, REGION * E.edge, least), beside_m)
    out.overruled += more
    # from the model to the scans
    slack = SLACK_EDGES * E.edge
    seen_out = outside(ps, p, n, up, size_m, slack, workers)
    h = p @ up - ground
    keep = seen_out & (h > o.margin_m / MARGIN_FLOOR + T)
    p, n, part, h = p[keep], n[keep], part[keep], h[keep]
    above_margin = h > o.margin_m
    out.model_mm = surface_distance(p, E.p, E.n, E.edge) * 1e3
    good = out.model_mm <= T * 1e3
    ctr = p.mean(0)
    bins = [posed.bin_of(c.centre, ctr, axes) for c in cams]
    seen, known, through = sight(cams, depth, bins, p, n, E, T, slack, workers)
    area = np.full(len(p), step ** 2)
    contra = ~good & (known >= posed.MIN_BINS) & (through >= posed.VOTE_SHARE * known)
    found = patches(p, np.nonzero(contra)[0], area, REGION * E.edge, least)
    told = seen_through(cams, gray, depth, bins, p, n, found, E, T, slack, workers)
    out.extra = [q for q, t in zip(found, told) if t]
    # unproven surface with scan surface right under it: where a small wrong addition shows by place; a hint, never a failure
    hint = ~good & above_margin
    hint[hint] = covers(p[hint], E, T, COVER_CELLS * cell)
    unproven = patches(p, np.nonzero(~good & above_margin)[0], area, REGION * E.edge, least)
    out.suspect = [bool(hint[q].sum() * step ** 2 >= least) for q in unproven]
    order = sorted(range(len(unproven)), key=lambda k: (not out.suspect[k], -area[unproven[k]].sum()))
    out.unproven = [unproven[k] for k in order]
    out.suspect = [out.suspect[k] for k in order]
    out.p, out.n, out.part, out.area, out.good, out.seen, out.contra, out.above_margin = p, n, part, area, good, seen, contra, above_margin
    out.model_area = float(area[above_margin].sum())
    out.proven_area = float(area[above_margin & good].sum())
    # the see-through parts: never proven
    out.clear = []
    for k in np.unique(cpart):
        q = cpart == k
        on = out.on_clear & (surface_distance(E.p, cp[q], cn[q], E.edge) <= T)
        out.clear.append({"part": int(k), "area_cm2": float(q.sum() * step ** 2 * 1e4), "scan_surface_cm2": float(E.area[on].sum() * 1e4),
                          "unexplained_scan_surface_cm2": float(E.area[on & lost].sum() * 1e4), "centre": cp[q].mean(0)})
    return out
