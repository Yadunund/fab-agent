"""Stiffness and stress of the D455 mount as printed, for choosing its thicknesses, walls and infill.

  python stiffness.py [--flange 9 7] [--back 6 5 4] [--rib 4 3] [--walls 4 3 2] [--infill 0.4 0.15] [--h 1.0]

The camera is a rigid body and the force acts at the housing centre along each axis. How much of each bolted
face stays in contact decides most of the answer, so every design is solved for both CONTACT areas: "edge",
only the screw's immediate surroundings (a loose joint), and "clamped", the area a tightened screw presses
together. Prints the camera's pitch and the peak stresses at LOAD_G times its weight.
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from build123d import export_stl

import mount
from fab_agent.voxel_fea import Model, Print, von_mises

E_PLA = 2160.0                # MPa, Bambu PLA Basic data sheet, across layers (2680 along them)
LOAD_G = 5.0
CAM_KG = 0.128                # D400 series datasheet 337029-017, table 3-53: 116 g +/- 10%
PITCH_LIMIT_DEG = 0.1
CONTACT = {"edge": (3.0, 4.5), "clamped": (6.0, 7.0)}   # held radius around each M3 and M4 hole, mm


def set_dimensions(flange: float, back: float, rib: float) -> None:
    mount.FLANGE_T, mount.BACK_T, mount.RIB_T = flange, back, rib
    mount.RIB_Y = mount.FLANGE_HALF_W - rib / 2
    mount.M4_CB_DEPTH = back - mount.M4_UNDER_HEAD


def part_mesh(tilt: float):
    with tempfile.TemporaryDirectory() as d:
        export_stl(mount.build(tilt), f"{d}/p.stl", tolerance=0.01, angular_tolerance=0.1)
        return trimesh.load(f"{d}/p.stl")


def evaluate(mesh, tilt: float, p: Print, h: float) -> dict:
    m = Model(mesh, h, p, E_PLA)
    out = {name: solve(m, tilt, h, *radii) for name, radii in CONTACT.items()}
    return out | {"model_cm3": round(m.filament_cm3, 2)}


def solve(m: Model, tilt: float, h: float, screw_r: float, pad_r: float) -> dict:
    n = m.nodes
    top = n[:, 2] > mount.PLATE_UNDERSIDE_Z - 0.01
    held = np.zeros(len(n), bool)
    for y in mount.HOLE_Y:
        held |= top & (np.hypot(n[:, 0] - mount.HOLE_X, n[:, 1] - y) <= screw_r + h / 4)
    t = np.radians(tilt)
    d = n - [mount.ORIGIN_X, mount.ORIGIN_Y, mount.origin_z(tilt)]
    kx, ky, kz = d[:, 0] * np.cos(t) - d[:, 2] * np.sin(t), d[:, 1], d[:, 0] * np.sin(t) + d[:, 2] * np.cos(t)
    pads = [np.abs(kx + mount.BACK_FROM_ORIGIN) < 0.75 * h] * 2
    pads = [q & (np.hypot(ky + mount.LEFT_IR_Y - s * mount.M4_SPACING / 2, kz) <= pad_r) for q, s in zip(pads, (-1, 1))]
    assert all(q.sum() >= 8 for q in pads) and held.sum() >= 12
    cx = (mount.ORIGIN_BEHIND_FRONT - mount.BACK_FROM_ORIGIN) / 2
    cg = np.array([mount.ORIGIN_X + cx * np.cos(t), 0.0, mount.origin_z(tilt) - cx * np.sin(t)])
    F = LOAD_G * CAM_KG * 9.81
    u, body = m.solve(np.flatnonzero(held), np.flatnonzero(pads[0] | pads[1]), cg, F * np.eye(3))
    s = [m.stress(x) for x in u]
    return {"pitch_deg": round(float(np.degrees(np.abs(body[:, 4]).max())), 4),
            "von_mises_mpa": round(max(float(np.percentile(von_mises(x), 99.9)) for x in s), 2),
            "layer_tension_mpa": round(max(float(np.percentile(np.abs(x[:, 2]), 99.9)) for x in s), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    for name, default in (("flange", [mount.FLANGE_T]), ("back", [mount.BACK_T]), ("rib", [mount.RIB_T]),
                          ("walls", [4]), ("infill", [0.4])):
        ap.add_argument(f"--{name}", type=float, nargs="+", default=default)
    ap.add_argument("--h", type=float, default=1.0, help="element size, mm")
    ap.add_argument("--tilt", type=float, default=5.0)
    a = ap.parse_args()
    for fl, bk, rb in itertools.product(a.flange, a.back, a.rib):
        set_dimensions(fl, bk, rb)
        mesh = part_mesh(a.tilt)
        for w, i in itertools.product(a.walls, a.infill):
            r = evaluate(mesh, a.tilt, Print(walls=int(w), infill=i, bed_up=True), a.h)
            ok = [k for k in CONTACT if r[k]["pitch_deg"] < PITCH_LIMIT_DEG]
            print(json.dumps({"flange": fl, "back": bk, "rib": rb, "walls": int(w), "infill": i, "h": a.h, "within_limit": ok} | r),
                  flush=True)


if __name__ == "__main__":
    main()
