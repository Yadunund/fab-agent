"""The visible geometry of build/asset.xml as triangle meshes in the asset frame (metres), read completely or refused.

A geom is visible when its group is 0, 1 or 2 (MuJoCo's default visible groups). Mesh geoms (with the mesh's `scale`),
box, sphere, ellipsoid, cylinder and capsule geoms are triangulated; body and geom `pos` and `quat` are applied along the body
tree. Anything else that would change what is seen raises `SceneError` naming the element: plane, hfield, sdf, `fromto`, euler,
axisangle, xyaxes, zaxis, mesh refpos/refquat, a mesh with no file, and the elements that move or multiply geoms before the compiler
sees them (`frame`, `include`, `replicate`, `attach`, `composite`, `flexcomp`, `model`), or defaults that set a mesh's `scale`, `refpos` or
`refquat`.

A part is see-through when the alpha of its colour (geom `rgba`, else its material's) is below `SEE_THROUGH_ALPHA`: a part that
lets more than half of the light through does not hide what is behind it.

Colour. Every triangle carries one colour, so a textured triangle that is large against what a picture resolves would show as a flat patch.
Textured triangles are therefore cut (uniform barycentric split, geometry unchanged) until no edge is longer than `PIECE_CELLS` of the
cell the picture checks work at (`posed.CELL_REL` of the object's size), and each piece carries the mean of its texture over the piece:
the texture is not sampled at a point, which aliases, and texels outside the mesh's texture-coordinate islands do not count, so the empty
space between islands does not bleed in. Untextured parts keep their triangles.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fab_agent.simasset import posed, raster

SEE_THROUGH_ALPHA = 0.5
VISIBLE_GROUPS = (0, 1, 2)
_UNSUPPORTED_ROT = ("euler", "axisangle", "xyaxes", "zaxis")
_UNSUPPORTED_TYPES = ("plane", "hfield", "sdf")
SEGMENTS = 48
# A piece is a quarter of a cell: a correlation window of 2.6 cells holds ten pieces along each side, and a piece is two to five picture pixels
# (a cell is 9 to 20 pixels of a 1280 pixel picture in which the object fills a quarter to half of the width). Coarser pieces blur a faint pattern
# until the correlation takes a neighbouring blob for the right one. The time and memory of the checks grow with the square of the number of
# pieces along a cell.
PIECE_CELLS = 0.25
MAX_PIECES = 2_000_000  # pieces of all textured parts together; above this the piece edge grows, which bounds time and memory
MAX_TEXTURE_PX = 4096  # a larger texture is averaged down to this side before pieces take their mean from it
_UNSUPPORTED_ELEMENTS = ("frame", "include", "replicate", "attach", "composite", "flexcomp", "model")
_UNSUPPORTED_MESH_DEFAULTS = ("scale", "refpos", "refquat")


class SceneError(ValueError):
    pass


@dataclass
class _Textured:
    """What a textured mesh part still needs to be coloured: its texture, the texture coordinates of every triangle corner (m, 3, 2) and `rgba`."""
    tex: np.ndarray
    uv: np.ndarray
    rgba: np.ndarray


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


def _texture_of(xml_path: Path, textures: dict, mat, tex_cache: dict) -> np.ndarray | None:
    """The base-colour texture of a material (RGB floats in [0, 1], at most `MAX_TEXTURE_PX` a side), or None for a material without one."""
    name = None
    if mat is not None:
        name = mat.get("texture")
        for layer in mat.iter("layer"):
            if layer.get("role") in ("rgb", "rgba"):
                name = layer.get("texture")
    if not name or name not in textures:
        return None
    if name not in tex_cache:
        tex = _texture_rgb(xml_path.parent / textures[name])
        h, w = tex.shape[:2]
        if max(h, w) > MAX_TEXTURE_PX:
            import cv2
            f = MAX_TEXTURE_PX / max(h, w)
            tex = cv2.resize(tex, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        tex_cache[name] = tex
    return tex_cache[name]


def _piece_counts(v: np.ndarray, tri: np.ndarray, edge: float) -> np.ndarray:
    """The number of pieces along each edge of every triangle: the fewest that bring its longest edge to `edge` or less."""
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    longest = np.maximum.reduce([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    return np.maximum(1, np.ceil(longest / edge - 1e-9)).astype(np.int64)


def _lattice(k: int):
    """(barycentric weights of the (k+1)(k+2)/2 lattice points, the k*k pieces as lattice indices, wound like the corners A, B, C)."""
    ij = [(i, j) for i in range(k + 1) for j in range(k + 1 - i)]
    index = {p: n for n, p in enumerate(ij)}
    w = np.array([(1 - (i + j) / k, i / k, j / k) for i, j in ij])
    pieces = []
    for i in range(k):
        for j in range(k - i):
            pieces.append((index[i, j], index[i + 1, j], index[i, j + 1]))
            if i + j < k - 1:
                pieces.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
    return w, np.array(pieces)


def _split(v: np.ndarray, tri: np.ndarray, uv: np.ndarray, n: np.ndarray):
    """Triangle t cut into n[t]^2 equal pieces: (vertices, triangles, texture coordinates of every piece corner (pieces, 3, 2)).
    The pieces of a triangle follow each other in the order of the triangles, so a mesh that needs no cut comes out as it went in."""
    pieces, points = n * n, (n + 1) * (n + 2) // 2
    first_piece, first_point = np.cumsum(pieces) - pieces, np.cumsum(points) - points
    out_v = np.empty((int(points.sum()), 3))
    out_uv = np.empty((len(out_v), 2))
    out_t = np.empty((int(pieces.sum()), 3), np.int64)
    corners, corner_uv = v[tri], uv
    for k in np.unique(n):
        idx = np.flatnonzero(n == k)
        w, local = _lattice(int(k))
        rows = first_point[idx][:, None] + np.arange(len(w))
        out_v[rows] = np.einsum("pw,gwc->gpc", w, corners[idx])
        out_uv[rows] = np.einsum("pw,gwc->gpc", w, corner_uv[idx])
        out_t[first_piece[idx][:, None] + np.arange(len(local))] = first_point[idx][:, None, None] + local[None]
    return out_v, out_t, out_uv[out_t]


def _island_mask(uv_px: np.ndarray, w: int, h: int) -> np.ndarray:
    """The texels that a mesh's texture coordinates cover (float 0/1, h x w); `uv_px` are the corners in texel units, (triangles, 3, 2)."""
    import cv2
    mask = np.zeros((h, w), np.uint8)
    pts = np.round((np.clip(uv_px, -2 * max(w, h), 3 * max(w, h)) - 0.5) * 16).astype(np.int32)
    polys = list(pts)
    cv2.fillPoly(mask, polys, 1, shift=4)
    cv2.polylines(mask, polys, True, 1, 1, shift=4)
    return mask.astype(np.float64)


def _summed(tex: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Summed-area table (h+1, w+1, 4) of the covered texels' colours and of the coverage itself: the integral of the piecewise-constant
    texture over any box follows from four bilinear lookups, exactly."""
    h, w = mask.shape
    s = np.zeros((h + 1, w + 1, 4))
    s[1:, 1:, :3] = tex * mask[..., None]
    s[1:, 1:, 3] = mask
    np.cumsum(s, axis=0, out=s)
    np.cumsum(s, axis=1, out=s)
    return s


def _lookup(s: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The summed-area table at fractional texel coordinates (bilinear, which is exact for a piecewise-constant texture)."""
    h, w = s.shape[0] - 1, s.shape[1] - 1
    i, j = np.minimum(np.floor(x).astype(np.int64), w - 1), np.minimum(np.floor(y).astype(np.int64), h - 1)
    fx, fy = (x - i)[:, None], (y - j)[:, None]
    return (s[j, i] * (1 - fx) * (1 - fy) + s[j, i + 1] * fx * (1 - fy) + s[j + 1, i] * (1 - fx) * fy + s[j + 1, i + 1] * fx * fy)


def _piece_means(tex: np.ndarray, mask: np.ndarray, uv_px: np.ndarray) -> np.ndarray:
    """The mean colour of the texture over each piece (`uv_px`: corners in texel units, (pieces, 3, 2)), over covered texels only. The
    mean is taken over the box that has the piece's proportions and area (at least one texel, so that a piece smaller than a texel
    still averages the texels it touches); a box that covers no texel takes the texel at the piece's middle."""
    h, w = mask.shape
    s = _summed(tex, mask)
    out = np.empty((len(uv_px), 3))
    for lo in range(0, len(uv_px), 500_000):
        q = uv_px[lo:lo + 500_000]
        c = np.clip(q.mean(axis=1), 0.5, [w - 0.5, h - 0.5])
        half = 0.5 * (q.max(axis=1) - q.min(axis=1))
        d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        box = 4 * half[:, 0] * half[:, 1]
        shrink = np.sqrt(np.where(box > 0, area / np.maximum(box, 1e-30), 0.0))
        half = np.maximum(half * shrink[:, None], 0.5)
        x0, x1 = np.maximum(c[:, 0] - half[:, 0], 0), np.minimum(c[:, 0] + half[:, 0], w)
        y0, y1 = np.maximum(c[:, 1] - half[:, 1], 0), np.minimum(c[:, 1] + half[:, 1], h)
        tot = _lookup(s, x1, y1) - _lookup(s, x0, y1) - _lookup(s, x1, y0) + _lookup(s, x0, y0)
        got = tot[:, 3] > 1e-6
        nearest = tex[np.minimum(c[:, 1].astype(int), h - 1), np.minimum(c[:, 0].astype(int), w - 1)]
        out[lo:lo + 500_000] = np.where(got[:, None], tot[:, :3] / np.maximum(tot[:, 3:], 1e-6), nearest)
    return np.clip(out, 0.0, 1.0)


def _textured_part(v: np.ndarray, tri: np.ndarray, t: _Textured, n: np.ndarray):
    """(vertices, triangles, colour per triangle) of a textured mesh with triangle t cut into n[t]^2 pieces, each with its texture mean times `rgba`."""
    tex, uv = t.tex, t.uv
    h, w = tex.shape[:2]
    uv = uv - np.floor(uv.mean(axis=1, keepdims=True))  # a triangle that lies in another repeat of the texture is read in the first
    uv = np.stack([uv[..., 0] * w, (1 - uv[..., 1]) * h], axis=-1)
    mask = _island_mask(uv, w, h)
    v2, tri2, uv2 = (v, tri, uv) if (n == 1).all() else _split(v, tri, uv, n)
    return v2, tri2, _piece_means(tex, mask, uv2) * t.rgba[:3]


def _colour_parts(parts: list) -> list[tuple]:
    """`parts` as (name, vertices, triangles, see_through, colour per triangle): a part whose colour slot is `_Textured` is cut into pieces
    and coloured, the others are as they are."""
    textured = [p for p in parts if isinstance(p[4], _Textured)]
    if not textured:
        return parts
    every = np.concatenate([p[1] for p in parts])
    size = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
    edge = max(size * posed.CELL_REL * PIECE_CELLS, 1e-9)
    while True:
        counts = {p[0]: _piece_counts(p[1], p[2], edge) for p in textured}
        total = sum(int((n * n).sum()) for n in counts.values())
        if total <= MAX_PIECES or all((n == 1).all() for n in counts.values()):  # a mesh with more triangles than that is left uncut
            break
        edge *= 1.05 * np.sqrt(total / MAX_PIECES)
    out = []
    for p in parts:
        if isinstance(p[4], _Textured):
            v, tri, colour = _textured_part(p[1], p[2], p[4], counts[p[0]])
            p = (p[0], v, tri, p[3], colour)
        out.append(p)
    return out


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
                    uvc = vt[ft]
                else:
                    v, tri = _primitive(kind, _finite(_vec(attr("size"), 3), f"geom {name!r} size"), name)
                    uvc = None
                v = v @ gr.T + gp
                v = v @ R.T + t
                label = name
                while label in used:
                    label += "_"
                used.add(label)
                mat = materials.get(attr("material"))
                rgba = _finite(np.array((attr("rgba") or (mat.get("rgba") if mat is not None else None) or "1 1 1 1").split(), float), f"geom {name!r} rgba")
                tex = _texture_of(xml_path, textures, mat, tex_cache)
                if tex is None or uvc is None:
                    parts.append((label, v, tri, rgba[3] < SEE_THROUGH_ALPHA, np.tile(rgba[:3], (len(tri), 1))))
                else:
                    parts.append((label, v, tri, rgba[3] < SEE_THROUGH_ALPHA, _Textured(tex, uvc, rgba)))
            elif el.tag == "body":
                br, bp = _frame(el, el.get)
                walk(el, R @ br, R @ bp + t, el.get("childclass") or childclass)

    wb = root.find("worldbody")
    if wb is None:
        raise SceneError("asset.xml has no worldbody")
    walk(wb, np.eye(3), np.zeros(3), None)
    if not parts:
        raise SceneError("asset.xml has no visible geoms (groups 0 to 2)")
    return raster.Scene.from_parts(sorted(_colour_parts(parts), key=lambda p: p[0]))
