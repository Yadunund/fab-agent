"""The voxel stiffness model against beam theory, and its shell/infill split."""

import numpy as np
import pytest
import trimesh

from fab_agent.voxel_fea import Model, Print, density, voxelise

E = 1540.0


def test_cantilever_matches_beam_theory():
    L, b, t, F = 60.0, 10.0, 6.0, 2.0
    beam = trimesh.creation.box(extents=(L, b, t))
    m = Model(beam, 1.0, Print(infill=1.0), E)
    x = m.nodes[:, 0]
    _, body = m.solve(np.flatnonzero(x < -L / 2 + 0.1), np.flatnonzero(x > L / 2 - 0.1),
                      np.array([L / 2, 0, 0]), np.array([[0, 0, -F]]))
    inertia = b * t ** 3 / 12
    shear = F * L / (5 / 6 * b * t * E / 2.76)
    assert -body[0, 2] == pytest.approx(F * L ** 3 / (3 * E * inertia) + shear, rel=0.03)
    assert body[0, 4] == pytest.approx(F * L ** 2 / (2 * E * inertia), rel=0.03)


def test_shells_are_solid_and_the_core_is_infill():
    block = trimesh.creation.box(extents=(20, 20, 10))
    f = 0.25
    solid = voxelise(block, f, block.bounds[0], (80, 80, 40))
    assert solid.all()
    rho = density(solid, f, Print(walls=2, infill=0.2, line=0.5, bed_shell=0.5, top_shell=1.0))
    assert rho[40, 40, 20] == 0.2 and rho[3, 40, 20] == 1 and rho[4, 40, 20] == 0.2
    assert rho[40, 40, 1] == 1 and rho[40, 40, 2] == 0.2
    assert rho[40, 40, 36] == 1 and rho[40, 40, 35] == 0.2
