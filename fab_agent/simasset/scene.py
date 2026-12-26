"""The visible geometry of build/asset.xml as triangle meshes in the asset frame (metres), read completely or refused.

A geom is visible when its group is 0, 1 or 2 (MuJoCo's default visible groups). Mesh geoms (with the mesh's `scale`),
box, sphere, ellipsoid, cylinder and capsule geoms are triangulated; body and geom `pos` and `quat` are applied along the body
tree. Anything else that would change what is seen raises `SceneError` naming the element: plane, hfield, sdf, `fromto`, euler,
axisangle, xyaxes, zaxis, mesh refpos/refquat, a mesh with no file, and the elements that move or multiply geoms before the compiler
sees them (`frame`, `include`, `replicate`, `attach`, `composite`, `flexcomp`, `model`), or defaults that set a mesh's `scale`, `refpos` or
`refquat`.

A part is see-through when the alpha of its colour (geom `rgba`, else its material's) is below `SEE_THROUGH_ALPHA`: a part that
lets more than half of the light through does not hide what is behind it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fab_agent.simasset import raster

SEE_THROUGH_ALPHA = 0.5
VISIBLE_GROUPS = (0, 1, 2)
_UNSUPPORTED_ROT = ("euler", "axisangle", "xyaxes", "zaxis")
_UNSUPPORTED_TYPES = ("plane", "hfield", "sdf")
SEGMENTS = 48
_UNSUPPORTED_ELEMENTS = ("frame", "include", "replicate", "attach", "composite", "flexcomp", "model")
_UNSUPPORTED_MESH_DEFAULTS = ("scale", "refpos", "refquat")


class SceneError(ValueError):
    pass


def _named(el: ET.Element) -> str:
    return f" name={el.get('name')!r}" if el.get("name") else ""


def _vec(text: str | None, n: int, default: float = 0.0) -> np.ndarray:
    return np.array(text.split(), float) if text else np.full(n, default)


def _finite(x: np.ndarray, what: str) -> np.ndarray:
    """`x` itself; a NaN or infinity in it is refused with `what` named."""
    if not np.isfinite(x).all():
        raise SceneError(f"{what} is not a finite number")
    return x


def _quat_matrix(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise SceneError("quat: zero quaternion")
    w, x, y, z = q / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _frame(el: ET.Element, attrs) -> tuple[np.ndarray, np.ndarray]:
    for a in _UNSUPPORTED_ROT:
        if el.get(a) is not None:
            raise SceneError(f"<{el.tag} name={el.get('name')!r}> uses {a}: write the orientation as quat")
    pos = _vec(attrs("pos"), 3)
    quat = _vec(attrs("quat"), 4) if attrs("quat") else np.array([1.0, 0, 0, 0])
    what = f"<{el.tag}{_named(el)}>"
    return _quat_matrix(_finite(quat, f"{what} quat")), _finite(pos, f"{what} pos")


def _uv_sphere(radii: np.ndarray, n: int = SEGMENTS):
    th = np.linspace(0, np.pi, n // 2 + 1)
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [[0, 0, 1.0]] + [[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)] for a in th[1:-1] for b in ph] + [[0, 0, -1.0]]
    v = np.array(v) * radii
    rings = len(th) - 2
    t = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    for r in range(rings - 1):
        for i in range(n):
            a, b = 1 + r * n + i, 1 + r * n + (i + 1) % n
            c, d = a + n, b + n
            t += [[a, c, b], [b, c, d]]
    last = 1 + (rings - 1) * n
    t += [[len(v) - 1, last + (i + 1) % n, last + i] for i in range(n)]
    return v, np.array(t)


def _cylinder(r: float, h: float, caps: str = "flat", n: int = SEGMENTS):
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(ph), r * np.sin(ph)], axis=1)
    v = np.concatenate([np.c_[ring, np.full(n, -h)], np.c_[ring, np.full(n, h)], [[0, 0, -h], [0, 0, h]]])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return v, np.array(t)


def _box(h: np.ndarray):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
    t = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(t)


def _capsule(r: float, h: float, n: int = SEGMENTS):
    v, t = _uv_sphere(np.array([r, r, r]), n)
    v = v.copy()
    v[:, 2] += np.where(v[:, 2] >= 0, h, -h)
    return v, t


def _primitive(kind: str, size: np.ndarray, name: str):
    if kind == "box":
        return _box(size[:3])
    if kind == "sphere":
        return _uv_sphere(np.full(3, size[0]))
    if kind == "ellipsoid":
        return _uv_sphere(size[:3])
    if kind == "cylinder":
        return _cylinder(size[0], size[1])
    if kind == "capsule":
        return _capsule(size[0], size[1])
    raise SceneError(f"geom {name!r}: type {kind!r} is not supported")


def _read_obj_uv(path: Path):
    """(vertices, triangles, texture coordinates, texture-coordinate index of each triangle corner); polygons are fanned."""
    v, vt, f, ft = [], [], [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [tok.split("/") for tok in line.split()[1:]]
            pos = [int(c[0]) for c in corners]
            pos = [i - 1 if i > 0 else len(v) + i for i in pos]
            tex = [(int(c[1]) - 1 if int(c[1]) > 0 else len(vt) + int(c[1])) if len(c) > 1 and c[1] else 0 for c in corners]
            for k in range(1, len(corners) - 1):
                f.append([pos[0], pos[k], pos[k + 1]])
                ft.append([tex[0], tex[k], tex[k + 1]])
    return (np.array(v, float).reshape(-1, 3), np.array(f, int).reshape(-1, 3), np.array(vt, float).reshape(-1, 2) if vt else np.zeros((1, 2)),
            np.array(ft, int).reshape(-1, 3))


def _texture_rgb(path: Path) -> np.ndarray:
    """An RGB texture as floats in [0, 1]; a file that cannot be read is a `SceneError`."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SceneError(f"texture {path.name}: the file is missing or cannot be decoded")
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=2)
    if img.shape[2] < 3:
        raise SceneError(f"texture {path.name}: {img.shape[2]} channels, an RGB image is needed")
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img[..., 2::-1].astype(np.float32) / scale


def _triangle_colours(xml_path: Path, textures: dict, mat, rgba: np.ndarray, tex_cache: dict, uv_of, ntri: int) -> np.ndarray:
    """The base colour of every triangle: the material's texture at the triangle's mean texture coordinate times `rgba`, else `rgba`."""
    name = None
    if mat is not None:
        name = mat.get("texture")
        for layer in mat.iter("layer"):
            if layer.get("role") in ("rgb", "rgba"):
                name = layer.get("texture")
    tex = None
    if name and name in textures:
        if name not in tex_cache:
            tex_cache[name] = _texture_rgb(xml_path.parent / textures[name])
        tex = tex_cache[name]
    if tex is None or uv_of is None:
        return np.tile(rgba[:3], (ntri, 1))
    uv = uv_of()
    h, w = tex.shape[:2]
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((1 - uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    return tex[y, x] * rgba[:3]


def load(folder: Path) -> raster.Scene:
    """The visible meshes of `folder`/build/asset.xml as a `raster.Scene` (one part per geom, named by the geom, else its mesh)."""
    xml_path = Path(folder) / "build" / "asset.xml"
    root = ET.parse(xml_path).getroot()
    for el in root.iter():
        if el.tag in _UNSUPPORTED_ELEMENTS:
            raise SceneError(f"<{el.tag}{_named(el)}> is not supported: it moves or multiplies geoms before the compiler sees them")
        if el.tag == "default":
            for mesh in el.findall("mesh"):
                for a in _UNSUPPORTED_MESH_DEFAULTS:
                    if mesh.get(a) is not None:
                        raise SceneError(f"<default class={el.get('class', 'main')!r}> sets {a} of a mesh, which is not supported: set it on the <mesh>")
    comp = root.find("compiler")
    meshdir = (comp.get("meshdir") if comp is not None else None) or ""
    materials = {m.get("name"): m for m in root.iter("material")}
    textures = {t.get("name"): t.get("file") for t in root.iter("texture") if t.get("file")}
    tex_cache: dict = {}
    meshes = {}
    for m in root.iter("mesh"):
        for a in ("refpos", "refquat"):
            if m.get(a) is not None:
                raise SceneError(f"<mesh name={m.get('name')!r}> uses {a}, which is not supported")
        meshes[m.get("name")] = m
    defaults: dict[str, dict] = {"main": {}}

    def read_defaults(el, cls, inherited):
        cur = dict(inherited)
        g = el.find("geom")
        if g is not None:
            cur.update({k: v for k, v in g.attrib.items()})
        defaults[cls] = cur
        for ch in el.findall("default"):
            read_defaults(ch, ch.get("class", "?"), cur)

    d = root.find("default")
    if d is not None:
        read_defaults(d, d.get("class", "main"), {})
    parts = []
    used = set()

    def walk(body, R, t, childclass):
        for el in body:
            if el.tag == "geom":
                cls = el.get("class") or childclass or "main"
                base = defaults.get(cls, defaults.get("main", {}))

                def attr(k, el=el, base=base):
                    return el.get(k) if el.get(k) is not None else base.get(k)
                group = int(attr("group") or 0)
                if group not in VISIBLE_GROUPS:
                    continue
                kind = attr("type") or "sphere"
                name = el.get("name") or el.get("mesh") or f"geom{len(parts)}"
                if attr("fromto"):
                    raise SceneError(f"geom {name!r}: fromto is not supported")
                if kind in _UNSUPPORTED_TYPES:
                    raise SceneError(f"geom {name!r}: type {kind!r} is not supported")
                gr, gp = _frame(el, attr)
                if kind == "mesh":
                    mname = attr("mesh")
                    if mname not in meshes:
                        raise SceneError(f"geom {name!r}: mesh {mname!r} is not an asset")
                    me = meshes[mname]
                    f = me.get("file")
                    path = (xml_path.parent / meshdir / f) if f else xml_path.parent / "meshes" / f"{mname}.obj"
                    if not path.is_file():
                        raise SceneError(f"mesh {mname!r}: file {path.name} is missing")
                    v, tri, vt, ft = _read_obj_uv(path)
                    _finite(v, f"mesh {mname!r}: a vertex of {path.name}")
                    _finite(vt, f"mesh {mname!r}: a texture coordinate of {path.name}")
                    scale = _finite(_vec(me.get("scale"), 3, 1.0), f"<mesh name={mname!r}> scale")
                    v = v * scale
                    if np.linalg.det(np.diag(scale)) < 0:
                        tri = tri[:, ::-1]
                        ft = ft[:, ::-1]
                    uv_of = (lambda vt=vt, ft=ft: vt[ft].mean(axis=1))
                else:
                    v, tri = _primitive(kind, _finite(_vec(attr("size"), 3), f"geom {name!r} size"), name)
                    uv_of = None
                v = v @ gr.T + gp
                v = v @ R.T + t
                label = name
                while label in used:
                    label += "_"
                used.add(label)
                mat = materials.get(attr("material"))
                rgba = _finite(np.array((attr("rgba") or (mat.get("rgba") if mat is not None else None) or "1 1 1 1").split(), float), f"geom {name!r} rgba")
                colour = _triangle_colours(xml_path, textures, mat, rgba, tex_cache, uv_of, len(tri))
                parts.append((label, v, tri, rgba[3] < SEE_THROUGH_ALPHA, colour))
            elif el.tag == "body":
                br, bp = _frame(el, el.get)
                walk(el, R @ br, R @ bp + t, el.get("childclass") or childclass)

    wb = root.find("worldbody")
    if wb is None:
        raise SceneError("asset.xml has no worldbody")
    walk(wb, np.eye(3), np.zeros(3), None)
    if not parts:
        raise SceneError("asset.xml has no visible geoms (groups 0 to 2)")
    return raster.Scene.from_parts(sorted(parts, key=lambda p: p[0]))
