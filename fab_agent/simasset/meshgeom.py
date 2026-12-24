"""Mesh geometry shared by build and check: OBJ reading, outward winding, solid properties, overlap and surface distances.

Needs numpy and scipy only.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of an OBJ (position indices only; polygons are fanned)."""
    v, f = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(v) + i for i in idx]
            f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(v, float).reshape(-1, 3), np.array(f, int).reshape(-1, 3)


def signed_volume(v: np.ndarray, t: np.ndarray) -> float:
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _directed_edges(t: np.ndarray) -> np.ndarray:
    return np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])


def _is_consistent(t: np.ndarray, n: int) -> bool:
    d = _directed_edges(t)
    key = d[:, 0] * n + d[:, 1]
    return len(np.unique(key)) == len(key)


def _flip_set(t: np.ndarray, n: int, ukey: np.ndarray) -> np.ndarray:
    """Boolean per triangle: which to reverse so that neighbouring triangles traverse their shared edge in opposite directions."""
    count = len(t)
    d = _directed_edges(t)
    order = np.argsort(ukey, kind="stable").reshape(-1, 2)
    f1, f2 = order[:, 0] % count, order[:, 1] % count
    differ = (d[order[:, 0]] == d[order[:, 1]]).all(axis=1)  # same direction on both sides: exactly one of the two flips
    adj: list[list[tuple[int, bool]]] = [[] for _ in range(count)]
    for a, b, x in zip(f1.tolist(), f2.tolist(), differ.tolist()):
        if a != b:
            adj[a].append((b, x))
            adj[b].append((a, x))
    state = np.full(count, -1, np.int8)
    for start in range(count):
        if state[start] >= 0:
            continue
        state[start] = 0
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b, x in adj[a]:
                if state[b] < 0:
                    state[b] = state[a] ^ int(x)
                    queue.append(b)
    return state == 1


def orient(v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, dict]:
    """Triangles with consistent, outward winding when the mesh is closed.

    A mesh is closed when every edge belongs to exactly two triangles. Returns (triangles, info) with `closed`,
    `consistent` (after the fix), `flipped` (triangles reversed) and `volume_m3` (positive for a closed mesh).
    """
    t = np.asarray(t, int).copy()
    n = max(len(v), 1)
    info = {"closed": False, "consistent": False, "flipped": 0, "volume_m3": 0.0}
    if len(t) == 0:
        return t, info
    u = np.sort(_directed_edges(t), axis=1)
    ukey = u[:, 0] * n + u[:, 1]
    _, counts = np.unique(ukey, return_counts=True)
    if not (counts == 2).all():
        info["volume_m3"] = abs(signed_volume(v, t))
        return t, info
    info["closed"] = True
    if not _is_consistent(t, n):
        flip = _flip_set(t, n, ukey)
        t[flip] = t[flip][:, [0, 2, 1]]
        info["flipped"] += int(flip.sum())
    info["consistent"] = _is_consistent(t, n)
    vol = signed_volume(v, t)
    if info["consistent"] and vol < 0:
        t = t[:, [0, 2, 1]]
        info["flipped"] = len(t) - info["flipped"]
        vol = -vol
    info["volume_m3"] = abs(vol)
    return t, info


def solid(v: np.ndarray, t: np.ndarray):
    """(volume, centre of mass, inertia about the origin) of a closed, outward-wound triangle mesh at unit density."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    s = a + b + c
    cov = (np.einsum("i,ij,ik->jk", vol, a, a) + np.einsum("i,ij,ik->jk", vol, b, b)
           + np.einsum("i,ij,ik->jk", vol, c, c) + np.einsum("i,ij,ik->jk", vol, s, s)) / 20.0
    first = np.einsum("i,ij->j", vol, s) / 4.0
    total = vol.sum()
    return total, first / total, np.trace(cov) * np.eye(3) - cov


def hull_mesh(v: np.ndarray):
    """(vertices, outward-wound triangles, scipy hull) of the convex hull of the points `v`."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(v)
    t = hull.simplices.copy()
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    flip = np.einsum("ij,ij->i", n, hull.equations[:, :3]) < 0
    t[flip] = t[flip][:, [0, 2, 1]]
    return v, t, hull


def convex_solid(v: np.ndarray):
    v, t, _ = hull_mesh(v)
    return solid(v, t)


def about_com(mass: float, com: np.ndarray, inertia_origin: np.ndarray) -> np.ndarray:
    return inertia_origin - mass * (com @ com * np.eye(3) - np.outer(com, com))


def inertia_valid(i: np.ndarray) -> bool:
    w = np.linalg.eigvalsh(i)
    return bool(w[0] > 0 and w[0] + w[1] >= w[2] * (1 - 1e-9))


OVERLAP_WARN = 0.05  # fraction of the summed volumes that lies in more than one part or hull


def overlap_fraction(meshes: list[tuple[np.ndarray, np.ndarray]], res: int = 40, max_triangles: int = 60000):
    """Share of the summed volume of closed meshes that lies inside more than one of them (None when too large to test).

    Vertical rays on a res x res grid cross each mesh; the lengths inside each mesh are summed and compared with the length
    inside any mesh.
    """
    if len(meshes) < 2:
        return 0.0
    if any(len(t) > max_triangles for _, t in meshes):
        return None
    lo = np.min([v.min(axis=0) for v, _ in meshes], axis=0)
    hi = np.max([v.max(axis=0) for v, _ in meshes], axis=0)
    xs = lo[0] + (np.arange(res) + 0.5 + 0.0137) / res * (hi[0] - lo[0])
    ys = lo[1] + (np.arange(res) + 0.5 + 0.0291) / res * (hi[1] - lo[1])
    prepared = []
    for v, t in meshes:
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        keep = np.abs(d) > 1e-18
        prepared.append((a[keep], b[keep], c[keep], d[keep]))
    total = union = 0.0
    for x in xs:
        for y in ys:
            spans = []
            for a, b, c, d in prepared:
                w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
                w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
                w2 = 1 - w0 - w1
                hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
                z = np.sort(w0[hit] * a[hit, 2] + w1[hit] * b[hit, 2] + w2[hit] * c[hit, 2])
                if len(z) % 2 == 0:
                    spans += list(zip(z[0::2], z[1::2]))
            if not spans:
                continue
            total += sum(e - s for s, e in spans)
            spans.sort()
            end = -np.inf
            for s, e in spans:
                union += max(0.0, e - max(s, end))
                end = max(end, e)
    return float(1.0 - union / total) if total > 0 else 0.0


def body_properties(meshes: Path, mass: float, densities: dict, visual: list[str], collision: list[str],
                    given_com=None, closed_hint: dict | None = None) -> dict:
    """Mass, centre and inertia tensor about the centre for the body, from the OBJ files in `meshes`.

    `parts`: every visual object is a closed solid with a part density; densities are scaled together so the total is
    `mass`. `hull`: the collision meshes are one uniform solid of `mass`. `given_com` replaces the inertial position in
    both; the tensor keeps the shape's orientation. `closed_hint` maps a visual object to whether its source mesh was
    closed (a mesh is also tested here, from its own triangles).
    """
    visual, collision = sorted(visual), sorted(collision)
    loaded = {}
    fixed = []

    def get(name):
        if name not in loaded:
            v, t = read_obj(Path(meshes) / f"{name}.obj")
            t, info = orient(v, t)
            if info["flipped"]:
                fixed.append(name)
            loaded[name] = (v, t, info)
        return loaded[name]

    use_parts = (bool(visual) and all(densities.get(n) for n in visual)
                 and all((closed_hint or {}).get(n, True) and get(n)[2]["closed"] for n in visual))
    total_m, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    volumes = {}
    if use_parts:
        method, solids = "parts", visual
        for n in visual:
            v, t, _ = get(n)
            vol, com, i0 = solid(v, t)
            rho = float(densities[n])
            volumes[n] = float(vol)
            total_m += rho * vol
            first += rho * vol * com
            second += rho * i0
    else:
        method, solids = "hull", collision
        for n in collision:
            v, _, _ = get(n)
            vol, com, i0 = convex_solid(v)
            volumes[n] = float(vol)
            total_m += vol
            first += vol * com
            second += i0
    if total_m <= 0:
        raise ValueError("the meshes enclose no volume, so no inertia can be computed")
    scale = mass / total_m
    com = first / total_m
    inertia = about_com(mass, com, second * scale)
    out_com = np.array(given_com, float) if given_com else com
    parts_for_overlap = [(get(n)[0], get(n)[1]) for n in solids] if method == "parts" else [hull_mesh(get(n)[0])[:2] for n in solids]
    overlap = overlap_fraction(parts_for_overlap)
    warnings = []
    if fixed:
        warnings.append(f"the winding of {', '.join(sorted(set(fixed)))} was not consistently outward; it is corrected for the mass properties")
    if overlap is None:
        warnings.append(f"overlap of the {method} was not tested: a mesh has too many triangles")
    elif overlap > OVERLAP_WARN:
        warnings.append(f"the {method} overlap: {overlap:.1%} of their summed volume lies in more than one of them, "
                        "so that volume counts more than once in the mass split")
    return {"method": method, "mass_kg": mass, "com_m": out_com.tolist(), "computed_com_m": com.tolist(),
            "inertia_kg_m2": inertia.tolist(), "density_scale": scale, "volumes_m3": volumes,
            "overlap_fraction": overlap, "winding_fixed": sorted(set(fixed)), "warnings": warnings,
            "closed_visual": {n: get(n)[2]["closed"] for n in visual}}


def closed_volume(meshes: Path, names: list[str]):
    """(total volume of the closed meshes among `names`, names that are not closed) after fixing the winding."""
    total, open_names = 0.0, []
    for n in names:
        v, t = read_obj(Path(meshes) / f"{n}.obj")
        _, info = orient(v, t)
        if info["closed"]:
            total += info["volume_m3"]
        else:
            open_names.append(n)
    return total, open_names


def sample_surface(v: np.ndarray, t: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """`n` points spread evenly over the area of a triangle mesh, and the triangle each lies on."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = rng.choice(len(t), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - r1) * a[pick] + r1 * (1 - r2) * b[pick] + r1 * r2 * c[pick], pick


def _segment_distance(p, a, b):
    ab = b - a
    k = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-30), 0.0, 1.0)
    return np.linalg.norm(p - (a + k[:, None] * ab), axis=1)


def point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from each point `p[i]` to the triangle (a[i], b[i], c[i]); all arrays are (n, 3)."""
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = (n * n).sum(axis=1)
    safe = np.maximum(nn, 1e-30)
    v = (np.cross(ap, ac) * n).sum(axis=1) / safe
    w = (np.cross(ab, ap) * n).sum(axis=1) / safe
    inside = (v >= 0) & (w >= 0) & (v + w <= 1) & (nn > 1e-30)
    plane = np.abs((ap * n).sum(axis=1)) / np.sqrt(safe)
    edges = np.minimum(np.minimum(_segment_distance(p, a, b), _segment_distance(p, b, c)), _segment_distance(p, c, a))
    return np.where(inside, plane, edges)


class _Surface:
    """Triangles with sample points on them; distances to the surface are exact for the triangles nearest to a point's
    nearest samples."""

    def __init__(self, a, b, c, points, tri):
        from scipy.spatial import cKDTree
        self.a, self.b, self.c, self.points, self.tri = a, b, c, points, tri
        self.tree = cKDTree(points)

    def distance(self, q: np.ndarray, neighbours: int = 24) -> np.ndarray:
        k = min(neighbours, len(self.points))
        idx = self.tree.query(q, k=k)[1].reshape(len(q), k)
        best = np.full(len(q), np.inf)
        for j in range(k):
            t = self.tri[idx[:, j]]
            best = np.minimum(best, point_triangle_distance(q, self.a[t], self.b[t], self.c[t]))
        return best


def surface_distances(visual: list[tuple[np.ndarray, np.ndarray]], hulls: list[np.ndarray], samples: int = 20000, seed: int = 0) -> dict:
    """Distances between the visual surface and the outer surface of the collision hulls, both ways.

    `visual` are (vertices, triangles); `hulls` are the vertex sets of convex collision meshes. Hull surface points that lie
    inside another hull are not part of the outer surface and are left out; visual points inside the hulls are left out of
    the visual-to-collision distances, because the hulls cover them. Returns the largest distance each way with the point
    where it occurs.
    """
    rng = np.random.default_rng(seed)

    def stack(meshes):
        return (np.concatenate([v[t[:, 0]] for v, t in meshes]), np.concatenate([v[t[:, 1]] for v, t in meshes]),
                np.concatenate([v[t[:, 2]] for v, t in meshes]))

    vis_pts, vis_tri, offset = [], [], 0
    for v, t in visual:
        pts, pick = sample_surface(v, t, max(200, samples // len(visual)), rng)
        vis_pts.append(pts)
        vis_tri.append(pick + offset)
        offset += len(t)
    vis_pts, vis_tri = np.concatenate(vis_pts), np.concatenate(vis_tri)
    meshes = [hull_mesh(h) for h in hulls]
    diag = float(np.linalg.norm(np.ptp(np.concatenate([m[0] for m in meshes]), axis=0)))
    eps = 1e-6 + 1e-4 * diag
    col_pts, col_tri, inside_visual, offset = [], [], np.zeros(len(vis_pts), bool), 0
    for k, (v, t, hull) in enumerate(meshes):
        pts, pick = sample_surface(v, t, max(200, samples // len(meshes)), rng)
        covered = np.zeros(len(pts), bool)
        for j, other in enumerate(meshes):
            if j != k:
                covered |= ((pts @ other[2].equations[:, :3].T + other[2].equations[:, 3]).max(axis=1) <= eps)
        col_pts.append(pts[~covered])
        col_tri.append(pick[~covered] + offset)
        offset += len(t)
        inside_visual |= ((vis_pts @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1) <= 0)
    col_pts, col_tri = np.concatenate(col_pts), np.concatenate(col_tri)
    visual_surface = _Surface(*stack(visual), vis_pts, vis_tri)
    collision_surface = _Surface(*stack([(m[0], m[1]) for m in meshes]), col_pts, col_tri)
    d_vc = collision_surface.distance(vis_pts)
    d_vc[inside_visual] = 0.0
    d_cv = visual_surface.distance(col_pts)
    out = {"samples": [int(len(vis_pts)), int(len(col_pts))]}
    for key, d, pts in (("visual_to_collision", d_vc, vis_pts), ("collision_to_visual", d_cv, col_pts)):
        k = int(np.argmax(d))
        out[key] = {"max_m": float(d[k]), "at": pts[k].tolist(), "p99_m": float(np.percentile(d, 99))}
    return out
