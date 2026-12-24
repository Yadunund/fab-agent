"""Normal maps in the frame that MuJoCo's Filament renderer uses. Runs in the simasset environment (mujoco).

Filament lights a mesh with a tangent-space normal map in a frame that MuJoCo builds from the vertex normal alone, in the
compiled mesh frame (the frame after MuJoCo aligns the mesh to its principal axes):

    n.y < -1 + eps:  T = (-1, 0, 0),  B = (0, 0, -1)
    otherwise:       a = 1 / (1 + n.y),  b = -n.z n.x a
                     T = (b, -n.z, 1 - n.z^2 a),  B = (1 - n.x^2 a, -n.x, b)

Normal and tangent are interpolated across a triangle; the bitangent is the cross product of tangent and normal (B = T x N,
the sign that reproduces the rendered shading). The compiled texture coordinate v is 1 - v of the OBJ file and runs down the
image. The shading normal is
the map's vector expressed in that frame. `build` bakes the normal in object space (the frame of the exported OBJ);
this module turns it into the vector that Filament needs at each texel, so the surface is lit with the baked normal.

    python -m fab_agent.simasset.filament_normals FOLDER [XML]   writes textures/<object>_normal_filament.png, prints JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from fab_agent.simasset import png

EPS = float(np.finfo(np.float32).eps)


def tangent_frame(n: np.ndarray) -> np.ndarray:
    """Tangents (..., 3) that MuJoCo's renderer assigns to unit normals (..., 3)."""
    n = np.asarray(n, np.float32)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    singular = y < -1.0 + EPS
    a = 1.0 / np.where(singular, 1.0, 1.0 + y)
    b = -z * x * a
    t = np.stack([b, -z, 1.0 - z * z * a], axis=-1)
    t[singular] = (-1.0, 0.0, 0.0)
    return t


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame_matrices(n: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(..., 3, 3) with columns T, B, N from interpolated normals and tangents, as the fragment shader builds them."""
    n, t = _unit(n), _unit(t)
    return np.stack([t, np.cross(t, n), n], axis=-1)


class MeshFrames:
    """One compiled mesh: per-corner normals, tangents and UVs, and the transform from the OBJ frame."""

    def __init__(self, model, mesh_id: int):
        import mujoco
        self.model, self.id = model, mesh_id
        m = model
        vadr, vnum = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
        fadr, fnum = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
        nadr = m.mesh_normaladr[mesh_id]
        tadr = m.mesh_texcoordadr[mesh_id]
        if tadr < 0:
            raise ValueError("the mesh has no texture coordinates")
        face = np.array(m.mesh_face[fadr:fadr + fnum])
        self.vertices = np.array(m.mesh_vert[vadr:vadr + vnum], np.float64)
        self.corner_normals = np.array(m.mesh_normal[nadr:], np.float64).reshape(-1, 3)[
            np.array(m.mesh_facenormal[fadr:fadr + fnum])]
        self.uv = np.array(m.mesh_texcoord[tadr:], np.float64).reshape(-1, 2)[np.array(m.mesh_facetexcoord[fadr:fadr + fnum])]
        self.corner_tangents = tangent_frame(self.corner_normals).astype(np.float64)
        self.face = face
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.array(m.mesh_quat[mesh_id], np.float64))
        self.rotation = rot.reshape(3, 3)
        self.position = np.array(m.mesh_pos[mesh_id], np.float64)

    def to_mesh_frame(self, v_obj: np.ndarray) -> np.ndarray:
        """Row vectors in the OBJ frame to the compiled mesh frame: (v - pos) R, where R is the matrix of mesh_quat."""
        return (v_obj - self.position) @ self.rotation

    def normal_to_mesh_frame(self, n_obj: np.ndarray) -> np.ndarray:
        return n_obj @ self.rotation

    def normal_to_object_frame(self, n_mesh: np.ndarray) -> np.ndarray:
        return n_mesh @ self.rotation.T

    def raster(self, size: int):
        """Per texel: covering triangle index (-1 outside islands) and barycentric weights, for a size x size map."""
        tri = np.full((size, size), -1, np.int64)
        w = np.zeros((size, size, 3))
        uv = self.uv * size  # the compiled v runs down the image: v = 0 is the top row
        for k, p in enumerate(uv):
            lo = np.maximum(np.floor(p.min(axis=0) - 1).astype(int), 0)
            hi = np.minimum(np.ceil(p.max(axis=0) + 1).astype(int), size)
            if hi[0] <= lo[0] or hi[1] <= lo[1]:
                continue
            d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
            if abs(d) < 1e-12:
                continue
            cols = np.arange(lo[0], hi[0]) + 0.5
            vrows = np.arange(lo[1], hi[1]) + 0.5
            xs, ys = np.meshgrid(cols, vrows)
            w0 = ((p[1, 1] - p[2, 1]) * (xs - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys - p[2, 1])) / d
            w1 = ((p[2, 1] - p[0, 1]) * (xs - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys - p[2, 1])) / d
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            rows = np.arange(lo[1], hi[1])
            block = np.ix_(rows, np.arange(lo[0], hi[0]))
            tri[block] = np.where(inside, k, tri[block])
            w[block] = np.where(inside[..., None], np.stack([w0, w1, w2], axis=-1), w[block])
        return tri, w

    def texel_frames(self, size: int):
        """(mask, frames (size, size, 3, 3)) with the interpolated frame at each covered texel; filled elsewhere with identity."""
        tri, w = self.raster(size)
        mask = tri >= 0
        t = np.where(mask, tri, 0)
        n = np.einsum("hwk,hwkc->hwc", w, self.corner_normals[t])
        tg = np.einsum("hwk,hwkc->hwc", w, self.corner_tangents[t])
        frames = frame_matrices(n, tg)
        frames[~mask] = np.eye(3)
        return mask, frames


def fill_outside(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Copy the nearest covered texel into every texel outside the islands."""
    if mask.all() or not mask.any():
        return img
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]


def filament_map(frames: MeshFrames, n_obj: np.ndarray):
    """(uint8 (H, W, 3) map, coverage mask) that makes Filament light the mesh with the object-space normals `n_obj`."""
    size = n_obj.shape[0]
    mask, m = frames.texel_frames(size)
    target = frames.normal_to_mesh_frame(n_obj.astype(np.float64))
    local = np.linalg.solve(m, target[..., None])[..., 0]
    local /= np.maximum(np.linalg.norm(local, axis=-1, keepdims=True), 1e-12)
    local = fill_outside(local, mask)
    return np.round(np.clip(local * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8), mask


def decode_map(frames: MeshFrames, pixels: np.ndarray):
    """(object-space normals (H, W, 3), coverage mask) that Filament lights the mesh with for the map `pixels`."""
    size = pixels.shape[0]
    mask, m = frames.texel_frames(size)
    local = pixels.astype(np.float64) / 255.0 * 2 - 1
    n_mesh = _unit(np.einsum("hwij,hwj->hwi", m, local))
    return frames.normal_to_object_frame(n_mesh), mask


def load_object_normals(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float64) / 32767.0


def angular_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.einsum("...i,...i->...", _unit(a), _unit(b)), -1, 1)))


def mesh_frames_for(model, name: str) -> MeshFrames:
    import mujoco
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, name)
    if mid < 0:
        raise ValueError(f"mesh {name!r} is not in the model")
    return MeshFrames(model, mid)


def write_maps(folder: Path, xml: Path) -> dict:
    """Write textures/<object>_normal_filament.png for every visual object of `xml`; returns a summary."""
    import mujoco
    import xml.etree.ElementTree as ET
    model = mujoco.MjModel.from_xml_path(str(xml))
    names = sorted(g.get("mesh") for g in ET.parse(xml).getroot().iter("geom") if g.get("group") == "0")
    out = {}
    for name in names:
        n_obj = load_object_normals(folder / "build" / "textures" / f"{name}_normal_object.npy")
        frames = mesh_frames_for(model, name)
        pixels, mask = filament_map(frames, n_obj)
        png.write_rgb(folder / "build" / "textures" / f"{name}_normal_filament.png", pixels)
        n_back, _ = decode_map(frames, pixels)
        err = angular_error_deg(n_back, n_obj)[mask]
        out[name] = {"covered_fraction": float(mask.mean()), "roundtrip_deg_mean": float(err.mean()) if err.size else None,
                     "roundtrip_deg_p99": float(np.percentile(err, 99)) if err.size else None}
    return {"mujoco": mujoco.__version__, "objects": out}


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m fab_agent.simasset.filament_normals FOLDER [XML]", file=sys.stderr)
        return 2
    folder = Path(argv[0]).resolve()
    xml = Path(argv[1]) if len(argv) > 1 else folder / "build" / "asset.xml"
    print(json.dumps(write_maps(folder, xml)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
