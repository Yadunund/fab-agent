"""Rigid alignment of the asset to the scan points of the object: multi-start trimmed point-to-plane ICP, deterministic.

The asset surface is sampled at a fixed seed; the object's scan points (found in the scan frame, see `scan`) are matched to it,
so parts of the asset that the scan does not show (insides, the underside) do not pull, and the worst 20 % of the matches (a
missing or extra part, scan noise) do not either. The asset's frame and the scan's are unrelated and the scan shows only part of the
object, so the starts trust neither the asset's frame nor the middle of the scan points:
- Each of the asset's six axis directions is put along the scan's up, turned about it in `YAW_STEPS` steps, with the asset's lowest
  points on the floor plane (the object stands on the floor of the scan) and its centre at each of 3 x 3 horizontal offsets, in
  fractions of the object's size, from the middle of the scan points.
- Points are matched by position plus a weighted unit normal (the scan's normals against the asset's), so a surface that faces the
  wrong way is not matched. A first pass with few samples and iterations ranks all starts, a second pass refines the best
  `SURVIVORS` share, and the best distinct poses are refined on all samples, by position and normal and then by position alone, which
  gives the reported residual. The pose given in views.json is one more start.
- The pose with the smallest residual of the normal-aware match wins. Another distinct pose with an almost equal residual is a tie;
  `judge` refuses a tie, so an ambiguous pose is never used.
The alignment is judged on its fit (`judge`: no tie, residual within the tolerance, enough points, converged).
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from fab_agent.simasset import meshgeom

SAMPLES = 40000
STAGE_ONE = (1500, 1500, 6)  # samples, scan points, iterations of the first pass over all starts: the cheapest that ranks basins
STAGE_TWO = (6000, 5000, 25)  # the second pass, on the starts that survive the first
SURVIVORS = 0.05  # the share of the starts the second pass refines: a basin of the right pose holds several starts, a few false basins remain as rivals
FINE_POINTS, NORMAL_ITERATIONS, MAX_ITERATIONS = 60000, 80, 250
NORMAL_WEIGHT_REL = 0.1  # of the object's size: a normal turned by 90 degrees costs about 0.14 of the size in position
YAW_STEPS = 12  # 30 degrees: within the pull of an ICP basin
LATERAL_OFFSETS = (-0.12, 0.0, 0.12)  # of the size: the scan's partial view shifts its middle from the object's centre by about a tenth
FLOOR_PERCENTILE = 1.0  # the asset's lowest points, robust to a stray sample, rest on the floor
TRIM = 0.8  # the closest fraction of matches that is used
CONVERGED_M, CONVERGED_RAD = 5e-5, 5e-5
REFINED_STARTS = 3
TIE_RESIDUAL = 1.1  # a second pose is a tie when its residual is within this factor of the best
# Poses closer than both limits lie in one basin (a flat valley of an asset of a slightly wrong size or shape), not in two places.
TIE_ROTATION_DEG = 20.0
TIE_TRANSLATION_REL = 0.1  # of the object's size
MIN_POINTS = 500


def _rot(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx


def asset_samples(meshes: list[tuple[np.ndarray, np.ndarray]], seed: int = 0, count: int = SAMPLES):
    """Points and unit normals spread over the surface of all parts."""
    rng = np.random.default_rng(seed)
    areas = [0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum() for v, t in meshes]
    total = sum(areas)
    pts, nrm = [], []
    for (v, t), a in zip(meshes, areas):
        if not len(t) or a <= 0:
            continue
        p, pick = meshgeom.sample_surface(v, t, max(100, int(count * a / total)), rng)
        n = np.cross(v[t[pick, 1]] - v[t[pick, 0]], v[t[pick, 2]] - v[t[pick, 0]])
        pts.append(p)
        nrm.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30))
    return np.concatenate(pts), np.concatenate(nrm)


def _icp(samples, normals, tree, points, start, iterations, scan_normals=None, weight=0.0):
    """Trimmed point-to-plane ICP from `start` (asset -> scan). With `scan_normals` the match is by position plus `weight` times the
    normal (`tree` is built on the same six-dimensional samples), so a surface of the wrong orientation is not matched."""
    r_a, t_a = start
    converged, resid, count, it = False, float("nan"), 0, 0
    for it in range(1, iterations + 1):
        x = (points - t_a) @ r_a  # scan points in the asset frame
        if scan_normals is None:
            d, idx = tree.query(x)
        else:
            d, idx = tree.query(np.concatenate([x, (scan_normals @ r_a) * weight], axis=1))
        keep = max(6, int(TRIM * len(d)))
        order = np.argpartition(d, keep - 1)[:keep]
        x, q, n = x[order], samples[idx[order]], normals[idx[order]]
        resid = float(np.sqrt(((n * (x - q)).sum(axis=1) ** 2).mean()))
        count = len(x)
        a = np.concatenate([np.cross(x, n), n], axis=1)
        b = (n * (q - x)).sum(axis=1)
        sol = np.linalg.lstsq(a, b, rcond=None)[0]
        w, v = sol[:3], sol[3:6]
        r_new = r_a @ _rot(w).T
        t_new = t_a - r_new @ v
        step_t, step_r = float(np.linalg.norm(t_new - t_a)), float(np.linalg.norm(w))
        r_a, t_a = r_new, t_new
        if step_t < CONVERGED_M and step_r < CONVERGED_RAD:
            converged = True
            break
    return r_a, t_a, resid, count, converged, it


def _pose_gap(a, b):
    rel = a[0] @ b[0].T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
    return ang, float(np.linalg.norm(a[1] - b[1]))


def axis_rotations() -> list[np.ndarray]:
    """The 24 rotations that map the coordinate axes onto themselves (signed permutations with determinant 1), in a fixed order."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                m[row, col] = sign
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def floor_frame(up: np.ndarray) -> np.ndarray:
    """Columns: two unit vectors in the floor plane and `up`, a right-handed frame."""
    up = up / np.linalg.norm(up)
    e1 = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = e1 - (e1 @ up) * up
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1), up], axis=1)


def _toward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation about an axis perpendicular to both that turns the unit vector `a` onto `b`."""
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        if a @ b > 0:
            return np.eye(3)
        axis = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        return _rot(axis / np.linalg.norm(axis) * np.pi)
    return _rot(axis / s * np.arctan2(s, float(a @ b)))


def resting_directions() -> list[np.ndarray]:
    """The directions of the asset's frame that can point up: its six axis directions."""
    return [np.eye(3)[i] * s for i in range(3) for s in (1.0, -1.0)]


def starts(samples: np.ndarray, points_m: np.ndarray, up: np.ndarray, size_m: float, floor_m: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Poses of the asset (asset -> scan). Each puts an up direction of the asset along `up`, turns it about the vertical axis in
    `YAW_STEPS` steps, rests its lowest points on the floor, and puts its centre at one of the `LATERAL_OFFSETS` squared offsets (fractions of
    the size) from the middle of the scan points: the scan shows only part of the object, so the middle of its points is not the
    object's centre."""
    frame = floor_frame(up)
    target = np.median(points_m, axis=0)
    out = []
    offsets = [fx * frame[:, 0] + fy * frame[:, 1] for fx in LATERAL_OFFSETS for fy in LATERAL_OFFSETS]
    for u in resting_directions():
        turn = _toward(u, up)
        for k in range(YAW_STEPS):
            r = _rot(up * (2 * np.pi * k / YAW_STEPS)) @ turn
            placed = samples @ r.T
            lowest = float(np.percentile(placed @ up, FLOOR_PERCENTILE))
            centre = placed.mean(axis=0)
            base = target - centre
            base = base - (base @ up) * up + up * (floor_m - lowest)
            for off in offsets:
                out.append((r, base + off * size_m))
    return out


def rivals(samples: np.ndarray, r: np.ndarray, t: np.ndarray, up: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The pose (r, t) turned about the middle of the asset by every symmetry a box has and in `YAW_STEPS` steps about the vertical: an
    object that is nearly symmetric fits the scan in one of them as well, wherever the floor or the starts were."""
    middle = (samples.min(axis=0) + samples.max(axis=0)) / 2
    centre = r @ middle + t
    turns = [r @ q for q in axis_rotations() if not np.allclose(q, np.eye(3))]
    turns += [_rot(up * (2 * np.pi * k / YAW_STEPS)) @ r for k in range(1, YAW_STEPS)]
    return [(q, centre - q @ middle) for q in turns]


def _distinct_poses(a, b, size_m: float) -> bool:
    ang, dist = _pose_gap(a, b)
    return ang > TIE_ROTATION_DEG or dist > TIE_TRANSLATION_REL * size_m


def _distinct(pool, size_m: float, count: int) -> list:
    """The best entries of `pool` (sorted, entries are (residual, ..., R, t)) that are not near-equal poses of each other."""
    chosen = []
    for e in pool:
        if all(_distinct_poses((e[-2], e[-1]), (c[-2], c[-1]), size_m) for c in chosen):
            chosen.append(e)
            if len(chosen) == count:
                break
    return chosen


def align(samples, normals, points_m: np.ndarray, point_normals: np.ndarray, given, up: np.ndarray, size_m: float, floor_m: float) -> dict:
    """Align the asset (samples in the asset frame, metres) to the object's scan points (scan frame, metres) and their unit normals.

    `given` is the pose from views.json or None; `floor_m` is the height of the floor plane along `up`. Returns the pose (R, t), the
    trimmed point-to-plane residual, whether it converged, the correction from `given` (when there is one) and the near-tied
    distinct poses.
    """
    up = up / np.linalg.norm(up)
    w = NORMAL_WEIGHT_REL * size_m
    begin = starts(samples, points_m, up, size_m, floor_m) + ([given] if given is not None else [])

    def subset(count_s, count_p):
        pick = np.linspace(0, len(samples) - 1, min(len(samples), count_s)).astype(int)
        ps = np.linspace(0, len(points_m) - 1, min(len(points_m), count_p)).astype(int)
        s, n = samples[pick], normals[pick]
        return s, n, cKDTree(np.concatenate([s, n * w], axis=1)), points_m[ps], point_normals[ps]

    def run(group, count_s, count_p, its):
        s, n, tree, p, pn = subset(count_s, count_p)
        out = []
        for k, st in group:
            r, t, res, _, _, _ = _icp(s, n, tree, p, st, its, pn, w)
            out.append((res, k, r, t))
        out.sort(key=lambda e: (e[0], e[1]))
        return out

    first = run(list(enumerate(begin)), *STAGE_ONE)
    second = run([(e[1], (e[2], e[3])) for e in first[: max(1, int(np.ceil(SURVIVORS * len(first))))]], *STAGE_TWO)
    picked = _distinct(second, size_m, REFINED_STARTS)
    fine_pts = np.linspace(0, len(points_m) - 1, min(len(points_m), FINE_POINTS)).astype(int)
    tree6 = cKDTree(np.concatenate([samples, normals * w], axis=1))
    tree3 = cKDTree(samples)
    refined = []

    def refine(k, r, t):
        r, t, res_n, _, _, _ = _icp(samples, normals, tree6, points_m[fine_pts], (r, t), NORMAL_ITERATIONS, point_normals[fine_pts], w)
        r, t, res, cnt, conv, its = _icp(samples, normals, tree3, points_m[fine_pts], (r, t), MAX_ITERATIONS)
        refined.append({"R": r, "t": t, "residual_m": res, "residual_normals_m": res_n, "points": cnt, "converged": conv, "iterations": its, "start": k})

    for _, k, r, t in picked:
        refine(k, r, t)
    refined.sort(key=lambda c: (c["residual_normals_m"], c["start"]))
    top = (refined[0]["R"], refined[0]["t"])
    turned = run([(len(begin) + i, p) for i, p in enumerate(rivals(samples, *top, up))], *STAGE_TWO)
    for _, k, r, t in _distinct([e for e in turned if _distinct_poses((e[2], e[3]), top, size_m)], size_m, 1):
        refine(k, r, t)
    refined.sort(key=lambda c: (c["residual_normals_m"], c["start"]))
    best = dict(refined[0])
    ties = []
    for o in refined[1:]:
        ang, dist = _pose_gap((o["R"], o["t"]), (best["R"], best["t"]))
        if o["residual_normals_m"] <= TIE_RESIDUAL * best["residual_normals_m"] and _distinct_poses((o["R"], o["t"]), (best["R"], best["t"]), size_m):
            ties.append({"residual_m": o["residual_m"], "rotation_deg": ang, "translation_m": dist, "start": o["start"]})
    if given is not None:
        ang, dist = _pose_gap((best["R"], best["t"]), given)
        best["correction"] = {"translation_m": dist, "rotation_deg": ang, "delta_t_m": (best["t"] - given[1]).tolist()}
    best["ties"] = ties
    best["starts_tried"] = len(begin)
    return best


def judge(result: dict, tolerance_m: float) -> list[str]:
    """Reasons the alignment cannot be trusted: no convergence, too few points, or a residual above the scan tolerance."""
    out = []
    if result["ties"]:
        out.append("another pose fits as well as the best one (" + "; ".join(
            f"{t['rotation_deg']:.0f} degrees and {t['translation_m'] * 1000:.0f} mm away" for t in result["ties"]) + "): the pose is ambiguous")
    if not result["converged"]:
        out.append(f"the alignment did not converge in {MAX_ITERATIONS} iterations")
    if result["points"] < MIN_POINTS:
        out.append(f"only {result['points']} scan points of the object were matched")
    if result["residual_m"] > tolerance_m:
        out.append(f"the trimmed residual is {result['residual_m'] * 1000:.1f} mm, over the scan tolerance of {tolerance_m * 1000:.1f} mm")
    return out
