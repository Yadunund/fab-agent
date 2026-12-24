"""Run in the simasset environment: normal maps against real normals on a sphere, for one orientation of the mesh.

    python simasset_probe.py WORKDIR RX RY RZ     (euler angles in degrees)

Two assets of the same sphere mesh are rendered from several cameras: one whose vertex normals are an analytic normal field,
and one with smooth vertex normals plus the object-space normal map of that field turned into the Filament map. Prints JSON.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fab_agent.simasset import filament_normals as fn, png, render

RADIUS, CENTRE, SIZE = 0.04, np.array([0.0, 0.0, 0.045]), 512
NLAT, NLON = 48, 96


def field(d):
    """Unit normals for unit directions d (..., 3): a smooth bumpy field."""
    n = d + float(os.environ.get("AMP", "0.45")) * np.stack([np.sin(3 * d[..., 0] + 1), np.sin(2.5 * d[..., 1] - 0.5), np.cos(3 * d[..., 2] + 2)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def sphere(rot):
    lat = np.linspace(0, np.pi, NLAT + 1)
    lon = np.linspace(0, 2 * np.pi, NLON + 1)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    d = np.stack([np.sin(la) * np.cos(lo), np.sin(la) * np.sin(lo), np.cos(la)], axis=-1).reshape(-1, 3)
    uv = np.stack([lo / (2 * np.pi), 1 - la / np.pi], axis=-1).reshape(-1, 2)
    faces = []
    for i in range(NLAT):
        for j in range(NLON):
            a, b = i * (NLON + 1) + j, i * (NLON + 1) + j + 1
            c, e = a + NLON + 1, b + NLON + 1
            if i > 0:
                faces.append((a, c, b))
            if i < NLAT - 1:
                faces.append((b, c, e))
    pos = rot.apply(d) * RADIUS + CENTRE
    return d, uv, np.array(faces), pos


def write_obj(path, pos, uv, faces, normals):
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in pos] + [f"vt {u:.7f} {v:.7f}" for u, v in uv]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals]
    lines += [f"f {a + 1}/{a + 1}/{a + 1} {b + 1}/{b + 1}/{b + 1} {c + 1}/{c + 1}/{c + 1}" for a, b, c in faces]
    Path(path).write_text("\n".join(lines) + "\n")


def write_asset(folder, name, with_map):
    layers = '<layer role="rgb" texture="base"/>' + ('<layer role="normal" texture="nrm"/>' if with_map else "") + '<layer role="orm" texture="orm"/>'
    nrm = f'<texture name="nrm" type="2d" file="textures/{name}_normal_filament.png" colorspace="linear"/>' if with_map else ""
    (folder / "build" / f"{name}.xml").write_text(f"""<mujoco><asset>
<texture name="base" type="2d" file="textures/flat_base.png" colorspace="sRGB"/>
<texture name="orm" type="2d" file="textures/flat_orm.png" colorspace="linear"/>{nrm}
<material name="m">{layers}</material>
<mesh name="{name}" file="meshes/{name}.obj" inertia="shell"/></asset>
<worldbody><geom type="mesh" mesh="{name}" material="m" group="0" contype="0" conaffinity="0" mass="0"/></worldbody></mujoco>""")


def disc(position, fov, size):
    """Mask of the pixels that look at the sphere (97 % of its angular radius) from `position` toward its centre."""
    w, h = size
    f = h / (2 * np.tan(np.radians(fov) / 2))
    forward = CENTRE - np.asarray(position)
    dist = np.linalg.norm(forward)
    forward /= dist
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    ys, xs = np.mgrid[0:h, 0:w]
    ray = forward[None, None] * f + right[None, None] * (xs[..., None] + 0.5 - w / 2) + down[None, None] * (ys[..., None] + 0.5 - h / 2)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    return np.arccos(np.clip(ray @ forward, -1, 1)) < 0.97 * np.arcsin(RADIUS / dist)


def main(work, rx, ry, rz):
    import mujoco
    work = Path(work)
    for sub in ("meshes", "textures"):
        (work / "build" / sub).mkdir(parents=True, exist_ok=True)
    rot = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True)
    d, uv, faces, pos = sphere(rot)
    smooth = rot.apply(d)
    reference = rot.apply(field(d))
    write_obj(work / "build/meshes/ref.obj", pos, uv, faces, reference)
    write_obj(work / "build/meshes/map.obj", pos, uv, faces, smooth)
    png.write_rgb(work / "build/textures/flat_base.png", np.full((8, 8, 3), 150, np.uint8), srgb=True)
    png.write_rgb(work / "build/textures/flat_orm.png", np.tile(np.array([255, 140, 0], np.uint8), (8, 8, 1)))
    write_asset(work, "ref", False)
    write_asset(work, "map", True)
    for name in ("map", "naive"):  # placeholders so that the model compiles; they are rewritten below
        png.write_rgb(work / f"build/textures/{name}_normal_filament.png", np.full((4, 4, 3), 128, np.uint8))
    # object-space normals of the field at each texel of the mapped mesh
    model = mujoco.MjModel.from_xml_path(str(work / "build/map.xml"))
    frames = fn.mesh_frames_for(model, "map")
    tri, w = frames.raster(SIZE)
    mask = tri >= 0
    t = np.where(mask, tri, 0)
    # object-frame positions of the corner vertices: undo the compile transform with the OBJ's own vertex order
    corner_dirs = d[faces]
    dirs = np.einsum("hwk,hwkc->hwc", w, corner_dirs[t])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    n_obj = rot.apply(field(dirs).reshape(-1, 3)).reshape(SIZE, SIZE, 3)
    n_obj = fn.fill_outside(n_obj, mask)
    np.save(work / "build/textures/map_normal_object.npy", np.round(n_obj * 32767).astype(np.int16))
    summary = fn.write_maps(work, work / "build/map.xml")
    model = mujoco.MjModel.from_xml_path(str(work / "build/map.xml"))
    frames = fn.mesh_frames_for(model, "map")
    min_ny = float(frames.corner_normals[..., 1].min())
    # the map without the frame correction: the object-space normal written as if the frame were the identity
    naive = np.round(np.clip(frames.normal_to_mesh_frame(n_obj) * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    png.write_rgb(work / "build/textures/naive_normal_filament.png", naive)
    (work / "build/naive.xml").write_text((work / "build/map.xml").read_text().replace("map_normal_filament", "naive_normal_filament"))
    out = {"mesh_quat": [float(x) for x in model.mesh_quat[0]], "min_corner_ny": min_ny, "write_maps": summary, "cameras": []}
    cams = [((0.16, -0.05, 0.12), 35), ((-0.1, 0.14, 0.2), 35), ((0.02, 0.01, 0.28), 30), ((-0.05, -0.16, 0.0), 35)]
    for name in ("ref", "map", "naive"):
        cam = render.Filament(work / "build" / f"{name}.xml")
        for k, (pos_, fov) in enumerate(cams):
            img = cam.shoot(pos_, CENTRE, fov, (320, 240)).astype(float)
            np.save(work / f"{name}{k}.npy", img)
    for k in range(len(cams)):
        ref, mp, nv = (np.load(work / f"{n}{k}.npy") for n in ("ref", "map", "naive"))
        bg = disc(cams[k][0], cams[k][1], (320, 240))
        diff = np.abs(ref - mp).mean(axis=2)[bg]
        naive_diff = np.abs(ref - nv).mean(axis=2)[bg]
        out["cameras"].append({"pixels": int(bg.sum()), "map_mean": float(diff.mean()), "map_p99": float(np.percentile(diff, 99)),
                               "naive_mean": float(naive_diff.mean()), "ref_contrast": float(ref[bg].std())})
    print("RESULT" + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], *map(float, sys.argv[2:5]))
