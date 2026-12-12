"""Linear-static stiffness of a printed part on a voxel grid, with its shells and infill.

The part is voxelised finely in its print orientation's layers. Each fine voxel is solid shell (within the
wall, top or bottom thickness of the surface) or sparse infill, whose modulus is E * density**2 (open-cell
scaling, on the low side for a grid infill). Fine voxels are averaged into 8-node brick elements.
Layers are normal to z. Use the filament's weakest-direction modulus: the material is treated as isotropic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg

NU = 0.38
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


@dataclass
class Print:
    walls: int = 4
    infill: float = 0.4
    line: float = 0.45          # wall line width, mm
    bed_shell: float = 0.6      # solid thickness on the bed side, mm
    top_shell: float = 1.0      # solid thickness on the far side, mm
    bed_up: bool = False        # the bed face is at the part's highest z


def elasticity(E: float) -> np.ndarray:
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    D = np.diag([2 * mu] * 3 + [mu] * 3)
    D[:3, :3] += lam
    return D


def _b(xi: np.ndarray, h: float) -> np.ndarray:
    s = 2 * CORNERS - 1
    t = 1 + s * xi
    d = np.stack([s[:, 0] * t[:, 1] * t[:, 2], s[:, 1] * t[:, 0] * t[:, 2], s[:, 2] * t[:, 0] * t[:, 1]]) / 8 * 2 / h
    B = np.zeros((6, 24))
    for i in range(3):
        B[i, i::3] = d[i]
    B[3, 0::3], B[3, 1::3] = d[1], d[0]
    B[4, 1::3], B[4, 2::3] = d[2], d[1]
    B[5, 0::3], B[5, 2::3] = d[2], d[0]
    return B


def element_stiffness(h: float) -> np.ndarray:
    """Unit-modulus brick, with the volumetric strain taken at the centre so that bending does not lock."""
    g, D = 1 / np.sqrt(3), elasticity(1.0)
    vol = np.zeros((6, 24))
    vol[:3] = _b(np.zeros(3), h)[:3].sum(0) / 3
    K = np.zeros((24, 24))
    for s in 2 * CORNERS - 1:
        B = _b(s * g, h)
        dil = np.zeros((6, 24))
        dil[:3] = B[:3].sum(0) / 3
        B = B - dil + vol
        K += B.T @ D @ B * (h / 2) ** 3
    return K


def voxelise(mesh, f: float, lo: np.ndarray, shape: tuple) -> np.ndarray:
    """Solid mask at fine-voxel centres by counting surface crossings along z."""
    tri = mesh.triangles
    grid = np.zeros((shape[0], shape[1], shape[2] + 1), np.int32)
    eps = np.array([1.37e-5, 2.11e-5])            # keeps the rays off mesh edges
    for a, b, c in tri:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue
        mn, mx = np.minimum(np.minimum(a, b), c)[:2], np.maximum(np.maximum(a, b), c)[:2]
        i0 = np.maximum(np.ceil((mn - lo[:2] - eps) / f - 0.5).astype(int), 0)
        i1 = np.minimum(np.floor((mx - lo[:2] - eps) / f - 0.5).astype(int), np.array(shape[:2]) - 1)
        if (i1 < i0).any():
            continue
        I, J = np.meshgrid(np.arange(i0[0], i1[0] + 1), np.arange(i0[1], i1[1] + 1), indexing="ij")
        x, y = lo[0] + (I + 0.5) * f + eps[0], lo[1] + (J + 0.5) * f + eps[1]
        u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
        v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
        ok = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        k = np.clip(np.ceil((z - lo[2]) / f - 0.5).astype(int), 0, shape[2])
        np.add.at(grid, (I[ok], J[ok], k[ok]), 1)
    return np.cumsum(grid, axis=2)[:, :, :-1] % 2 == 1


def density(solid: np.ndarray, f: float, p: Print) -> np.ndarray:
    """Relative density of every fine voxel: 1 in shells, the infill fraction inside, 0 outside."""
    pad = np.pad(solid, 1)
    wall = np.stack([ndimage.distance_transform_edt(pad[:, :, k]) for k in range(pad.shape[2])], 2) * f - f / 2
    shell = wall <= p.walls * p.line
    up, down = (p.bed_shell, p.top_shell) if p.bed_up else (p.top_shell, p.bed_shell)
    for thick, sign in ((up, 1), (down, -1)):
        for n in range(1, int(round(thick / f)) + 1):
            shifted = np.zeros_like(pad)
            if sign > 0:
                shifted[:, :, :-n] = pad[:, :, n:]
            else:
                shifted[:, :, n:] = pad[:, :, :-n]
            shell |= ~shifted
    return (np.where(shell, 1.0, p.infill) * pad)[1:-1, 1:-1, 1:-1]


class Model:
    def __init__(self, mesh, h: float, p: Print, E: float, fine: int = 4):
        f = h / fine
        lo, hi = mesh.bounds
        n = np.ceil((hi - lo) / h - 1e-6).astype(int)
        lo = np.array([(lo[0] + hi[0] - n[0] * h) / 2, (lo[1] + hi[1] - n[1] * h) / 2,
                       hi[2] - n[2] * h if p.bed_up else lo[2]])
        self.h, self.lo, self.E = h, lo, E
        rho = density(voxelise(mesh, f, lo, tuple(n * fine)), f, p)
        self.filament_cm3 = float(rho.sum() * f ** 3 / 1000)
        block = lambda a: a.reshape(n[0], fine, n[1], fine, n[2], fine).mean((1, 3, 5))
        scale = block(rho ** 2)
        self.cells = np.argwhere(scale > 0.02)
        self.scale = scale[tuple(self.cells.T)]
        dims = n + 1
        ids = np.ravel_multi_index((self.cells[:, None, :] + CORNERS).reshape(-1, 3).T, dims)
        used, inv = np.unique(ids, return_inverse=True)
        self.conn = inv.reshape(-1, 8)
        self.nodes = lo + np.array(np.unravel_index(used, dims)).T * h
        dof = (self.conn[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
        Ke = element_stiffness(h)
        rows, cols = np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel()
        data = (self.scale[:, None] * E * Ke.ravel()).ravel()
        self.K = sparse.csr_matrix((data, (rows, cols)), shape=(3 * len(used),) * 2)
        self.dof = dof

    def solve(self, fixed: np.ndarray, rigid: np.ndarray, centre: np.ndarray, loads: np.ndarray):
        """Displacements with `fixed` nodes held and `rigid` nodes moving as one body about `centre`.

        `loads` is (cases, 3), forces at `centre`. Returns nodal displacements (cases, nodes, 3) and the rigid
        body's translation and rotation (cases, 6), mm and rad.
        """
        N, L = len(self.nodes), 10.0               # L scales rotations to the size of displacements
        free = np.ones(N, bool)
        free[fixed] = free[rigid] = False
        fi = np.flatnonzero(free)
        m = 3 * len(fi)
        rows, cols, vals = [(fi[:, None] * 3 + np.arange(3)).ravel()], [np.arange(m)], [np.ones(m)]
        r = self.nodes[rigid] - centre
        for a in range(3):
            rows.append(rigid * 3 + a); cols.append(np.full(len(rigid), m + a)); vals.append(np.ones(len(rigid)))
            b, c = (a + 1) % 3, (a + 2) % 3        # rotation about a: u_b = -r_c, u_c = +r_b
            rows += [rigid * 3 + b, rigid * 3 + c]
            cols += [np.full(len(rigid), m + 3 + a)] * 2
            vals += [-r[:, c] / L, r[:, b] / L]
        T = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, m + 6))
        A = (T.T @ self.K @ T).tocsr()
        inv = 1 / A.diagonal()
        M = LinearOperator(A.shape, matvec=lambda x: inv * x)
        us, bodies = [], []
        for F in loads:
            rhs = np.zeros(m + 6)
            rhs[m:m + 3] = F
            q, info = cg(A, rhs, rtol=1e-7, maxiter=40000, M=M)
            if info:
                raise RuntimeError(f"the solver did not converge ({info})")
            us.append((T @ q).reshape(N, 3))
            bodies.append(np.r_[q[m:m + 3], q[m + 3:] / L])
        return np.array(us), np.array(bodies)

    def stress(self, u: np.ndarray) -> np.ndarray:
        """Element-centre stresses (xx, yy, zz, xy, yz, zx) in the solid material, MPa."""
        return (u.reshape(-1)[self.dof] @ _b(np.zeros(3), self.h).T) @ elasticity(self.E)


def von_mises(s: np.ndarray) -> np.ndarray:
    x, y, z, xy, yz, zx = s.T
    return np.sqrt(((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) / 2 + 3 * (xy ** 2 + yz ** 2 + zx ** 2))
