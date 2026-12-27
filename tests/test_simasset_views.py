"""Tests of the checks against posed pictures and two scans (fab_agent.simasset.views, scan, scene, posed, viewcheck, raster, align, sheets).

A synthetic object (a textured body with ribs, a knob, a pad, a rear step and a window frame) is photographed by the software
renderer from 72 cameras under a fixed light with noise, and two scans are sampled from its surface with noise, each made from
one half of the pictures. Variants of the asset (a bump, a sunk part, a moved part, a removed part, a plate across the opening,
a stretched axis, a wrong scale, a painted stripe, a missing mark) are measured against those pictures. No private data, no
Blender, no MuJoCo.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from fab_agent.simasset import align, check, evidence, floorbg, meshgeom, png, posed, raster, scene as scenemod, schema, sheets, views as V, viewcheck as vc

SCALE = 0.1  # metres per scan unit
IMG = (400, 300)
FOCAL = 520.0
LIGHT = np.array([0.4, -0.5, 0.77]) / np.linalg.norm([0.4, -0.5, 0.77])
CAMERAS = 72
TEX = 128


def rodrigues_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


POSE_R = rodrigues_z(30.0)  # the scan frame: the asset frame turned 30 degrees about z, moved, in units of 0.1 m
POSE_T = np.array([0.31, -0.22, 0.05])  # metres: scan metres = POSE_R x_asset + POSE_T


# ---------------------------------------------------------------- the object

def grid_box(lo, hi, step=0.003):
    """A box whose faces are cut into squares of about `step`: vertices (n, 3) and outward triangles (m, 3)."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    verts, tris, off = [], [], 0
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        nb, nc = max(1, round((hi[b] - lo[b]) / step)), max(1, round((hi[c] - lo[c]) / step))
        gb, gc = np.linspace(lo[b], hi[b], nb + 1), np.linspace(lo[c], hi[c], nc + 1)
        for side in (0, 1):
            pts = np.zeros(((nb + 1) * (nc + 1), 3))
            pts[:, a] = hi[a] if side else lo[a]
            pts[:, b] = np.repeat(gb, nc + 1)
            pts[:, c] = np.tile(gc, nb + 1)
            idx = np.arange((nb + 1) * (nc + 1)).reshape(nb + 1, nc + 1)
            quads = [(idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]) for i in range(nb) for j in range(nc)]
            t = np.array([[q[i] for i in tri] for q in quads for tri in ((0, 1, 2), (0, 2, 3))])
            normal = np.cross(pts[t[0, 1]] - pts[t[0, 0]], pts[t[0, 2]] - pts[t[0, 0]])
            if np.sign(normal[a]) != (1 if side else -1):
                t = t[:, ::-1]
            verts.append(pts)
            tris.append(t + off)
            off += len(pts)
    return np.concatenate(verts), np.concatenate(tris)


def true_boxes(variant: str = "right") -> dict[str, tuple]:
    """name -> (low corner, high corner) of the object's boxes in the asset frame, metres. The `interior` is a thin panel on the body's
    front face inside the window frame; the variants move, remove or add one part."""
    boxes = {"body": ((-0.05, -0.04, 0.0), (0.05, 0.04, 0.06)),
             "rib_a": ((-0.035, -0.04, 0.06), (-0.025, 0.04, 0.075)),
             "rib_b": ((-0.005, -0.04, 0.06), (0.005, 0.04, 0.075)),
             "rib_c": ((0.025, -0.04, 0.06), (0.035, 0.04, 0.075)),
             "knob": ((-0.01, 0.04, 0.02), (0.01, 0.055, 0.04)),
             "pad": ((0.05, -0.03, 0.002), (0.062, 0.03, 0.016)),
             "step": ((-0.058, -0.03, 0.0), (-0.05, 0.03, 0.03)),
             "interior": ((0.05, -0.025, 0.025), (0.051, 0.025, 0.051)),
             "frame_top": ((0.05, -0.03, 0.051), (0.058, 0.03, 0.056)),
             "frame_bottom": ((0.05, -0.03, 0.02), (0.058, 0.03, 0.025)),
             "frame_left": ((0.05, -0.03, 0.025), (0.058, -0.025, 0.051)),
             "frame_right": ((0.05, 0.025, 0.025), (0.058, 0.03, 0.051))}
    if variant == "sunk":
        boxes["pad"] = ((0.042, -0.03, 0.002), (0.054, 0.03, 0.016))
    elif variant == "moved":
        boxes["knob"] = ((-0.005, 0.04, 0.02), (0.015, 0.055, 0.04))
    elif variant == "removed":
        del boxes["step"]
    elif variant == "bump":
        boxes["bump"] = ((-0.024, -0.04, 0.06), (-0.006, -0.022, 0.068))
    elif variant == "plate":
        boxes["plate"] = ((0.0575, -0.025, 0.025), (0.0585, 0.025, 0.051))
    return boxes


def true_parts(variant: str = "right", step: float = 0.003) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (vertices, triangles) of the object's boxes, each face cut into squares of about `step`."""
    parts = {k: grid_box(*b, step=step) for k, b in true_boxes(variant).items()}
    if variant in ("stretched", "scaled"):
        f = np.array([1.04, 1, 1]) if variant == "stretched" else np.full(3, 1.06)
        parts = {k: (v * f, t) for k, (v, t) in parts.items()}
    return parts


def texture(mark: bool, stripe: bool) -> np.ndarray:
    """A smooth random texture (TEX x TEX, RGB uint8); `mark` paints a dark rectangle on the top faces, `stripe` a stripe across them."""
    rng = np.random.default_rng(11)
    base = ndimage.zoom(rng.random((24, 24)), TEX / 24, order=3)
    img = np.clip(0.12 + 0.80 * (base - base.min()) / np.ptp(base), 0, 1)
    rgb = np.stack([img, img * 0.94, img * 0.88], axis=2)
    rgb[int((1 - 0.82) * TEX):int((1 - 0.68) * TEX), int(0.62 * TEX):int(0.74 * TEX)] = 0.55  # a plain place for the mark
    rgb[-6:, :6] = 0.04  # the corner that the interior's texture coordinates point at
    if mark:  # rows are v from the top (v = 1 at row 0); on the top faces: x from -0.029 to -0.01 m, y within 0.014 m of the middle
        rgb[int((1 - 0.80) * TEX):int((1 - 0.70) * TEX), int(0.645 * TEX):int(0.715 * TEX)] = (0.06, 0.06, 0.06)
    if stripe:
        rgb[int((1 - 0.86) * TEX):int((1 - 0.82) * TEX), :] = (0.05, 0.05, 0.05)
    return (rgb * 255).astype(np.uint8)


def corner_uv(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Texture coordinates of every triangle corner (m, 3, 2): each triangle is projected along the axis its normal points most along."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    axis = np.abs(np.cross(b - a, c - a)).argmax(axis=1)
    keep = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    pts = v[t]
    uv = np.take_along_axis(pts, keep[:, None, :].repeat(3, axis=1), axis=2)
    uv = np.clip((uv + 0.07) / 0.14, 0, 1)
    return np.where((axis == 2)[:, None, None], 0.5 + 0.5 * uv, 0.5 * uv)  # the top faces use the upper right quarter of the texture, the sides the lower left


INTERIOR_UV = np.array([0.02, 0.02])


def write_asset(folder: Path, parts, tex: np.ndarray, merge=False, rename=False, rotate_deg=0.0, extra_xml="", mesh_attrs="", texture_shift_m=0.0) -> None:
    """build/asset.xml, the meshes (with texture coordinates) and the texture of `parts`; the frame is turned by `rotate_deg` about z and
    the texture slid along u by `texture_shift_m` of surface."""
    (folder / "build" / "meshes").mkdir(parents=True, exist_ok=True)
    (folder / "build" / "textures").mkdir(parents=True, exist_ok=True)
    png.write_rgb(folder / "build" / "textures" / "tex.png", tex)
    rz = rodrigues_z(rotate_deg)
    slide = np.array([0.5 * texture_shift_m / 0.14, 0.0])  # corner_uv maps 0.14 m of surface to half the texture
    items = [(name, (v, t, np.tile(INTERIOR_UV, (len(t), 3, 1)) if name == "interior" else corner_uv(v, t) + slide)) for name, (v, t) in parts.items()]
    if merge:
        offsets = np.cumsum([0] + [len(v) for _, (v, _, _) in items])
        items = [("merged", (np.concatenate([v for _, (v, _, _) in items]), np.concatenate([t + o for (_, (_, t, _)), o in zip(items, offsets)]),
                             np.concatenate([uv for _, (_, _, uv) in items])))]
    assets = '<texture name="tex" type="2d" file="textures/tex.png" colorspace="sRGB"/><material name="m"><layer role="rgb" texture="tex"/></material>'
    geoms = ""
    for i, (name, (v, t, uv)) in enumerate(items):
        label = f"p{len(items) - i}x" if rename else name
        text = "".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v @ rz.T) + "".join(f"vt {u:.5f} {w:.5f}\n" for u, w in uv.reshape(-1, 2))
        text += "".join(f"f {a + 1}/{3 * i + 1} {b + 1}/{3 * i + 2} {c + 1}/{3 * i + 3}\n" for i, (a, b, c) in enumerate(t))
        (folder / "build" / "meshes" / f"{label}.obj").write_text(text)
        assets += f'<mesh name="{label}" file="meshes/{label}.obj"{mesh_attrs}/>'
        geoms += f'<geom name="v_{label}" type="mesh" mesh="{label}" material="m" group="0"/>'
    (folder / "build" / "asset.xml").write_text(f"<mujoco><asset>{assets}</asset><worldbody><body name='a'>{geoms}{extra_xml}</body></worldbody></mujoco>")


# ---------------------------------------------------------------- pictures and scans

def cameras():
    """72 cameras around the object, then one more that no scan uses; asset frame metres, and as views.json states them (scan units)."""
    out = []
    for i in range(CAMERAS + 1):
        az, el = np.radians(360 / CAMERAS * i + 7), np.radians((18, 30, 42)[(i // 2) % 3])
        eye = 0.42 * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]) + np.array([0, 0, 0.03])
        z = np.array([0, 0, 0.03]) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        r_asset = np.stack([x, y, z])
        t_asset = -r_asset @ eye
        r_scan = r_asset @ POSE_R.T  # X_cam = R_s P + t_s with P in scan units, X_asset = POSE_R^T (SCALE P - POSE_T)
        t_scan = (r_asset @ (-POSE_R.T @ POSE_T) + t_asset) / SCALE
        out.append({"id": f"c{i:02d}" if i < CAMERAS else "photo01", "R": r_scan, "t": t_scan, "r_asset": r_asset, "t_asset": t_asset})
    return out


def with_floor(sc: raster.Scene) -> raster.Scene:
    fv = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float)
    ft = np.array([(0, 1, 2), (0, 2, 3)]) + len(sc.vertices)
    return raster.Scene(np.concatenate([sc.vertices, fv]), np.concatenate([sc.triangles, ft]), np.concatenate([sc.part, np.full(2, len(sc.names), np.int16)]),
                        sc.names + ["floor"], np.concatenate([sc.opaque, [True]]), np.concatenate([sc.colour, np.full((2, 3), 0.42)]))


def test_the_renderer_draws_the_pixels_whose_centres_the_surface_covers():
    """Against the exact intersection of every pixel's ray with every triangle: the same pixels, the same depth."""
    rng = np.random.default_rng(0)
    v = np.c_[rng.uniform(-0.5, 0.5, (300, 2)), rng.uniform(1, 2, 300)]
    sc = raster.Scene.from_parts([("a", v, np.arange(300).reshape(-1, 3), False)])
    K = np.array([[100.0, 0, 60], [0, 100, 45], [0, 0, 1]])
    z, _ = raster.render_ids(sc, raster.Camera(K, np.eye(3), np.zeros(3), (120, 90)))
    ys, xs = np.mgrid[0:90, 0:120]
    ray = np.stack([(xs + 0.5 - 60) / 100, (ys + 0.5 - 45) / 100, np.ones((90, 120))]).reshape(3, -1)
    best = np.full(ray.shape[1], np.inf)
    for t in v.reshape(-1, 3, 3):
        w = np.linalg.solve(t.T, ray)
        hit = (w >= 0).all(axis=0)
        best[hit] = np.minimum(best[hit], 1 / w[:, hit].sum(axis=0))
    best = best.reshape(90, 120)
    seen = np.isfinite(best)
    assert (seen == np.isfinite(z)).all() and seen.any() and not seen.all()
    assert np.abs(best[seen] - z[seen]).max() < 1e-6


def test_the_outline_of_a_sphere_has_its_true_size():
    """A fine mesh, whose triangles are smaller than a pixel: no outline swelling, no hole."""
    n = 120
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij")
    v = 0.3 * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3) + [0, 0, 2]
    i = np.arange((n - 1) * 2 * n).reshape(n - 1, 2 * n)[:, :-1].ravel()
    f = np.r_[np.c_[i, i + 1, i + 2 * n], np.c_[i + 1, i + 2 * n + 1, i + 2 * n]]
    cam = raster.Camera(np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]), np.eye(3), np.zeros(3), (320, 240))
    _, t = raster.render_ids(raster.Scene.from_parts([("a", v, f, False)]), cam)
    drawn = np.sqrt((t >= 0).sum() / np.pi)
    true = 300 * 0.3 / np.sqrt(4 - 0.09)
    assert abs(drawn - true) < 0.05
    ys, xs = np.mgrid[0:240, 0:320]
    assert (t[np.hypot(xs + 0.5 - 160, ys + 0.5 - 120) < true - 0.2] >= 0).all()


def photograph(sc: raster.Scene, cam_spec, seed: int) -> np.ndarray:
    """A lit, blurred and noisy picture: Lambert shading, a weak highlight, the part colours (texture) and a plain floor."""
    k = np.array([[FOCAL, 0, IMG[0] / 2], [0, FOCAL, IMG[1] / 2], [0, 0, 1.0]])
    cam = raster.Camera(k, cam_spec["r_asset"], cam_spec["t_asset"], IMG)
    buf = raster.render(sc, cam)
    n = buf.normal.astype(float) @ cam.R
    lam = np.clip(n @ LIGHT, 0, 1)
    view = -cam.R.T @ np.array([0, 0, 1.0])
    half = LIGHT + view
    half /= np.linalg.norm(half)
    spec = 0.12 * np.clip(n @ half, 0, 1) ** 40
    lum = sc.colour[np.maximum(buf.triangle, 0)] @ posed.LUM
    img = np.where(buf.mask, lum * (0.75 + 0.25 * lam) + spec, 0.42)
    img = ndimage.gaussian_filter(img, 0.7) + np.random.default_rng(seed).normal(0, 0.008, img.shape)
    return np.repeat((np.clip(img, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)


def scan_cloud(sc: raster.Scene, seed: int):
    """Points and normals of the object surface and of a floor patch, in scan units, with 0.4 mm of noise."""
    rng = np.random.default_rng(seed)
    v, t, n = sc.vertices, sc.triangles, sc.face_normals
    p, pick = meshgeom.sample_surface(v, t, 60000, rng)
    boxes = {f"v_{k}": b for k, b in true_boxes().items()}
    inside = np.zeros(len(p), bool)
    for k, (lo, hi) in boxes.items():  # only the outer surface of the union of the boxes is scanned
        other = sc.part[pick] != sc.names.index(k)
        inside |= other & np.all((p > np.array(lo) - 3e-4) & (p < np.array(hi) + 3e-4), axis=1)
    p, pick = p[~inside], pick[~inside]
    nrm = n[pick] + rng.normal(0, 0.05, (len(p), 3))
    gx, gy = np.meshgrid(np.linspace(-0.5, 0.5, 220), np.linspace(-0.5, 0.5, 220))
    floor = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    floor = floor[np.abs(floor[:, :2]).max(axis=1) > 0.075]
    pts = np.concatenate([p, floor]) + rng.normal(0, 0.0004, (len(p) + len(floor), 3))
    nrm = np.concatenate([nrm, np.tile([0, 0, 1.0], (len(floor), 1))])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return ((pts @ POSE_R.T + POSE_T) / SCALE).astype(np.float32), (nrm @ POSE_R.T).astype(np.float32)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The true object's scene, its pictures and its two scans, written once; `make_asset` builds asset folders that share them."""
    pytest.importorskip("cv2", reason="the posed-picture checks read textures and pictures with opencv (simasset environment)")
    root = tmp_path_factory.mktemp("world")
    truth = root / "truth"
    write_asset(truth, true_parts("right"), texture(mark=True, stripe=False))
    sc = scenemod.load(truth)
    floor_scene = with_floor(sc)
    cams = cameras()
    (root / "images").mkdir()
    for i, c in enumerate(cams):
        png.write_rgb(root / "images" / f"{c['id']}.png", photograph(floor_scene, c, 100 + i))
    for name, seed in (("scan_a", 1), ("scan_b", 2)):
        p, n = scan_cloud(sc, seed)
        np.savez_compressed(root / f"{name}.npz", points=p, normals=n)
    return {"root": root, "cams": cams}


def views_json(world, start_error_m=(0.004, -0.003, 0.002), start_error_deg=1.5, rotate_deg=0.0, uncertainty=0.02) -> dict:
    r0 = rodrigues_z(start_error_deg) @ POSE_R @ rodrigues_z(-rotate_deg)
    n_up = POSE_R[:, 2]
    ids = [c["id"] for c in world["cams"]]
    views = [{"id": c["id"], "image": f"views/images/{c['id']}.png", "K": [[FOCAL, 0, IMG[0] / 2], [0, FOCAL, IMG[1] / 2], [0, 0, 1]],
              "R": c["R"].tolist(), "t": c["t"].tolist(), "source": "synthetic"} for c in world["cams"]]
    return {"scale": {"m_per_unit": SCALE, "relative_uncertainty": uncertainty, "source": "synthetic"},
            "asset_pose": {"rotation": r0.tolist(), "translation_m": (POSE_T + np.array(start_error_m)).tolist()},
            "floor": {"normal": n_up.tolist(), "offset": float(POSE_T @ n_up / SCALE)},
            "scans": [{"file": "views/scan_a.npz", "views": ids[0:CAMERAS:2]}, {"file": "views/scan_b.npz", "views": ids[1:CAMERAS:2]}],
            "views": views}


def make_asset(tmp: Path, world, variant="right", tag="", tex=None, rotate_deg=0.0, views_edit=None, xml=None, parts=None, **kw) -> Path:
    folder = tmp / f"asset_{variant}{tag}"
    folder.mkdir(parents=True)
    (folder / "views").mkdir()
    shutil.copytree(world["root"] / "images", folder / "views" / "images")
    for n in ("scan_a", "scan_b"):
        shutil.copy(world["root"] / f"{n}.npz", folder / "views" / f"{n}.npz")
    write_asset(folder, parts or true_parts(variant), texture(mark=True, stripe=False) if tex is None else tex, rotate_deg=rotate_deg, **(xml or {}))
    (folder / "asset.json").write_text(json.dumps({"name": "a"}))
    raw = views_json(world, rotate_deg=rotate_deg, **kw)
    if views_edit:
        views_edit(raw)
    (folder / "views" / "views.json").write_text(json.dumps(raw))
    return folder


WORKERS = 8


def analyse(folder: Path, **kw) -> dict:
    return vc.analyse(folder, sheets=False, workers=WORKERS, **kw)


def entries(folder: Path, result: dict) -> dict:
    return {e["name"]: e for e in vc.view_entries(folder, result)}


def statuses(es: dict) -> dict:
    return {n: e["status"] for n, e in es.items()}


def near(clusters, point_asset_m, within=0.02):
    """The clusters (dicts with centre_asset_m) within `within` metres of a place in the asset frame."""
    return [c for c in clusters if np.linalg.norm(np.array(c["centre_asset_m"]) - point_asset_m) < within]


GLASS = '<geom name="v_glass" type="box" size="0.0005 0.02 0.012" pos="0.0645 0 0.038" rgba="0.8 0.9 1 0.3"/>'  # clear: not drawn into the depth of the pictures


@pytest.fixture(scope="module")
def right(tmp_path_factory, world):
    folder = make_asset(tmp_path_factory.mktemp("right"), world, "right", start_error_deg=8.0, start_error_m=(0.012, -0.01, 0.006))
    result = analyse(folder)
    return folder, result, entries(folder, result)


@pytest.fixture(scope="module")
def seen(tmp_path_factory, world):
    """The right object with a clear window in front of its frame, declared in views.json with the thickness of the clear material."""
    def declare(raw):
        raw["see_through"] = [{"part": "v_glass", "reason": "a clear window"}]
        raw["clear"] = {"thickness_mm": 1.0, "source": "the window's thickness, measured"}
    folder = make_asset(tmp_path_factory.mktemp("seen"), world, "right", xml={"extra_xml": GLASS}, views_edit=declare)
    result = vc.analyse(folder, sheets=True, workers=WORKERS)
    return folder, result, entries(folder, result)


@pytest.fixture(scope="module")
def defects(tmp_path_factory, world):
    """One asset with a defect in each place: a bump on the top, the pad sunk, the knob moved, the step removed, a plate across the frame's
    opening and a texture with a painted stripe and without the mark."""
    parts = true_parts("right")
    sunk, moved, bump, plate = (true_parts(v) for v in ("sunk", "moved", "bump", "plate"))
    parts["pad"], parts["knob"], parts["bump"], parts["plate"] = sunk["pad"], moved["knob"], bump["bump"], plate["plate"]
    del parts["step"]
    folder = make_asset(tmp_path_factory.mktemp("defects"), world, "defects", parts=parts, tex=texture(mark=False, stripe=True))
    result = vc.analyse(folder, sheets=True, workers=WORKERS)
    return folder, result, entries(folder, result)


# ---------------------------------------------------------------- the format

def test_views_schema_accepts_the_fixture_and_names_every_problem(world):
    good = views_json(world)
    assert schema.views_problems(good) == []
    missing = json.loads(json.dumps(good))
    del missing["scale"]["source"]
    assert any(p.startswith("scale.source") for p in schema.views_problems(missing))
    bad = json.loads(json.dumps(good))
    bad["views"][0]["R"] = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    bad["views"][1]["id"] = bad["views"][2]["id"]
    bad["ignore"] = [{"view": "nope", "box": [5, 5, 1, 1], "reason": "a logo"}]
    bad["exceptions"] = [{"box_m": [0, 0, 0, -1, 1, 1], "reason": "a brand mark"}]
    problems = " | ".join(schema.views_problems(bad))
    for word in ("views[c00].R", "ids must be unique", "ignore[0].view", "ignore[0].box", "exceptions[0].box_m"):
        assert word in problems


def test_no_views_is_not_run_never_pass(tmp_path):
    out = {e["name"]: e for e in vc.view_entries(tmp_path, None)}
    assert set(out) == set(vc.PICTURE_CHECKS)
    assert all(e["status"] == "not_run" and e["reason"] == "no posed views" and not e["passed"] for e in out.values())
    state, info = vc.photo_registration(tmp_path, {"photos": []}, None)
    assert state == "not_run" and "no posed views" in info["reason"]


def test_scans_are_read_with_their_pictures_and_shared_pictures_are_named(tmp_path, world):
    folder = make_asset(tmp_path, world)
    vs = V.load(folder)
    assert vs.problems == [] and len(vs.scans) == 2 and vs.shared_views == []
    assert len(vs.fitted) == CAMERAS and [v.id for v in vs.views if v not in vs.fitted] == ["photo01"]
    assert vs.scans[0].points.shape == vs.scans[0].normals.shape and np.allclose(np.linalg.norm(vs.scans[1].normals, axis=1), 1)

    def share(raw):
        raw["scans"][1]["views"] = raw["scans"][1]["views"] + [raw["scans"][0]["views"][0]]
    assert V.load(make_asset(tmp_path, world, tag="b", views_edit=share)).shared_views == ["c00"]

    def unknown(raw):
        raw["scans"][0]["views"].append("nope")
    assert any("'nope' is not a view id" in p for p in V.load(make_asset(tmp_path, world, tag="c", views_edit=unknown)).problems)


def test_the_object_is_found_in_the_scan_frame_whatever_the_asset_says(tmp_path, world):
    folder = make_asset(tmp_path, world)
    o = V.load(folder).scan
    assert o is not None and o.sigma_m == pytest.approx(0.0004, rel=0.5)
    assert np.all(o.height > o.margin_m) and o.size_m == pytest.approx(0.19, abs=0.05)
    raw = json.loads((folder / "views" / "views.json").read_text())
    raw["asset_pose"] = {"rotation": rodrigues_z(90.0).tolist(), "translation_m": [1.0, 0.0, 0.0]}
    (folder / "views" / "views.json").write_text(json.dumps(raw))
    again = V.load(folder).scan
    assert np.array_equal(again.index, o.index) and again.margin_m == o.margin_m


def test_scans_without_floor_or_object_are_not_run_with_the_reason(tmp_path, world):
    def no_floor(raw):
        del raw["floor"]
    folder = make_asset(tmp_path, world, views_edit=no_floor)
    e = entries(folder, analyse(folder))
    assert all(x["status"] == "not_run" and "floor" in x["reason"] for x in e.values()), {k: v.get("reason") for k, v in e.items()}


def test_the_asset_is_read_completely_or_refused(tmp_path):
    def asset(geoms, assets="", body_attrs=""):
        f = tmp_path / f"a{len(list(tmp_path.iterdir()))}"
        (f / "build" / "meshes").mkdir(parents=True)
        (f / "build" / "asset.xml").write_text(f"<mujoco><asset>{assets}</asset><worldbody><body name='b' {body_attrs}>{geoms}</body></worldbody></mujoco>")
        return f
    ok = scenemod.load(asset('<geom type="box" size="0.01 0.02 0.03" rgba="0.2 0.4 0.6 1"/><geom type="sphere" size="0.01" pos="0 0 0.05" rgba="1 1 1 0.2"/>'))
    assert len(ok.names) == 2 and ok.opaque.tolist() == [True, False] and np.allclose(ok.colour[ok.part == 0][0], [0.2, 0.4, 0.6])
    for geoms, word in (('<geom type="plane" size="1 1 1"/>', "plane"), ('<geom type="box" size="1 1 1" euler="0 0 1"/>', "euler"),
                        ('<geom type="mesh" mesh="m"/>', "mesh")):
        with pytest.raises(scenemod.SceneError, match=word):
            scenemod.load(asset(geoms))
    with pytest.raises(scenemod.SceneError, match="no visible geoms"):
        scenemod.load(asset('<geom type="box" size="1 1 1" group="4"/>'))


def test_a_texture_gives_each_triangle_its_colour(tmp_path):
    pytest.importorskip("cv2")
    folder = tmp_path / "t"
    write_asset(folder, {"body": grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))}, texture(mark=True, stripe=False))
    sc = scenemod.load(folder)
    c = sc.colour
    assert c.shape == (len(sc.triangles), 3) and c.min() >= 0 and c.max() <= 1 and c.std() > 0.05
    centres = sc.vertices[sc.triangles].mean(axis=1)
    on_mark = (centres[:, 2] > 0.059) & (np.abs(centres[:, 0] + 0.019) < 0.006) & (np.abs(centres[:, 1]) < 0.01)
    assert on_mark.any() and c[on_mark].mean() < 0.1 < c[~on_mark].mean()


# ---------------------------------------------------------------- the colour of large triangles

def _flat_asset(tmp_path, tex, uv, size=0.1):
    """A square of two triangles (side `size`, in the plane z = 0) with texture coordinates `uv` (4 corners) and the texture `tex`."""
    folder = tmp_path / "flat"
    (folder / "build" / "meshes").mkdir(parents=True)
    (folder / "build" / "textures").mkdir()
    png.write_rgb(folder / "build" / "textures" / "tex.png", tex)
    corners = [(0, 0), (size, 0), (size, size), (0, size)]
    text = "".join(f"v {x} {y} 0\n" for x, y in corners) + "".join(f"vt {u} {w}\n" for u, w in uv) + "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
    (folder / "build" / "meshes" / "q.obj").write_text(text)
    (folder / "build" / "asset.xml").write_text(
        '<mujoco><asset><texture name="tex" type="2d" file="textures/tex.png" colorspace="sRGB"/><material name="m"><layer role="rgb" texture="tex"/></material>'
        '<mesh name="q" file="meshes/q.obj"/></asset><worldbody><geom name="v_q" type="mesh" mesh="q" material="m"/></worldbody></mujoco>')
    return folder


def _piece_edge(sc) -> float:
    span = sc.vertices.max(axis=0) - sc.vertices.min(axis=0)
    return float(np.linalg.norm(span)) * posed.CELL_REL * scenemod.PIECE_CELLS


def test_a_large_textured_triangle_is_cut_into_pieces_that_keep_its_geometry_and_its_texture_mean(tmp_path):
    pytest.importorskip("cv2")
    n = 256
    tex = np.zeros((n, n, 3), np.uint8)
    tex[:, : n // 2] = 255  # white left half, black right half, the edge at u = 0.5
    folder = _flat_asset(tmp_path, tex, [(0, 0), (1, 0), (1, 1), (0, 1)])
    sc = scenemod.load(folder)
    a, b, c = (sc.vertices[sc.triangles[:, i]] for i in range(3))
    assert len(sc.triangles) > 2000 and sc.colour.shape == (len(sc.triangles), 3)
    assert np.isclose(sc.part_areas()[0], 0.01) and np.allclose(sc.vertices.min(axis=0), [0, 0, 0]) and np.allclose(sc.vertices.max(axis=0), [0.1, 0.1, 0])
    longest = np.maximum.reduce([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    assert longest.max() <= _piece_edge(sc) * (1 + 1e-9) and (sc.face_normals[:, 2] > 0.999).all()  # no longer than a piece, still facing up
    x = ((a + b + c) / 3)[:, 0]
    g = sc.colour[:, 0]
    assert (g[x < 0.049] > 0.999).all() and (g[x > 0.051] < 0.001).all()
    straddle = (x >= 0.049) & (x <= 0.051)
    assert straddle.any() and ((g[straddle] > 0.0) & (g[straddle] < 1.0)).any()  # the edge of the texture is a mean, not a jump inside a piece


def test_a_piece_takes_the_mean_of_a_fine_texture_not_one_texel_of_it(tmp_path):
    pytest.importorskip("cv2")
    n = 1024
    checks = (np.indices((n, n)).sum(axis=0) % 2 * 255).astype(np.uint8)
    folder = _flat_asset(tmp_path, np.repeat(checks[..., None], 3, axis=2), [(0, 0), (1, 0), (1, 1), (0, 1)])
    g = scenemod.load(folder).colour[:, 0]
    assert 0.35 < g.min() and g.max() < 0.65  # a texel is 0 or 1


def test_texels_outside_the_islands_do_not_colour_a_piece(tmp_path):
    pytest.importorskip("cv2")
    n = 32  # a piece is a fifth of a texel, so its mean is taken over one whole texel, which reaches past the island's edge
    tex = np.zeros((n, n, 3), np.uint8)
    tex[:] = (255, 0, 0)  # the empty space between islands is red
    tex[:, :12] = 128  # the island, grey: its texture coordinates end inside texel 11, just short of the red texels
    folder = _flat_asset(tmp_path, tex, [(0, 0), (11.9 / n, 0), (11.9 / n, 1), (0, 1)])
    c = scenemod.load(folder).colour
    assert np.allclose(c, 128 / 255, atol=0.01)


def test_a_mesh_that_needs_no_cut_keeps_its_triangles_and_a_texture_that_repeats_is_read_in_its_first_repeat(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    tex = texture(mark=True, stripe=False)
    a = tmp_path / "a"
    box = grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))
    write_asset(a, {"body": box}, tex)
    monkeypatch.setattr(scenemod, "PIECE_CELLS", 100.0)
    sc = scenemod.load(a)
    assert len(sc.triangles) == len(box[1]) and len(sc.vertices) == len(box[0])
    monkeypatch.undo()
    flat = _flat_asset(tmp_path, tex, [(0, 0), (1, 0), (1, 1), (0, 1)])
    moved = _flat_asset(tmp_path / "m", tex, [(3, -2), (4, -2), (4, -1), (3, -1)])
    assert np.allclose(scenemod.load(flat).colour, scenemod.load(moved).colour)


def test_the_piece_count_is_bounded_and_the_same_every_time(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    folder = _flat_asset(tmp_path, texture(mark=True, stripe=False), [(0, 0), (1, 0), (1, 1), (0, 1)])
    monkeypatch.setattr(scenemod, "MAX_PIECES", 500)
    sc = scenemod.load(folder)
    assert 2 <= len(sc.triangles) <= 500 and np.isclose(sc.part_areas()[0], 0.01)
    again = scenemod.load(folder)
    assert np.array_equal(sc.colour, again.colour) and np.array_equal(sc.triangles, again.triangles)


def test_the_renderer_draws_a_box_with_the_depth_it_has():
    sc = raster.Scene.from_parts([("b", *grid_box((-0.05, -0.05, 0), (0.05, 0.05, 0.1)), False)])
    k = np.array([[400.0, 0, 100], [0, 400.0, 100], [0, 0, 1]])
    cam = raster.Camera(k, np.diag([1.0, -1.0, -1.0]), np.array([0, 0, 0.5]), (200, 200))  # looking straight down from z = 0.5
    z, tri = raster.render_ids(sc, cam)
    assert tri[100, 100] >= 0 and z[100, 100] == pytest.approx(0.4, abs=1e-3) and tri[5, 5] == -1
    assert (tri >= 0).sum() == pytest.approx((0.1 * 400 / 0.4) ** 2, rel=0.05)


# ---------------------------------------------------------------- the measurement's parts

def test_bins_of_viewing_directions_are_15_degrees():
    axes = np.eye(3)
    c = np.zeros(3)
    a = posed.bin_of(np.array([1.0, 0.1, 0.1]), c, axes)
    assert a == posed.bin_of(np.array([1.0, 0.2, 0.2]), c, axes) != posed.bin_of(np.array([1.0, 1.0, 0.1]), c, axes)


def test_the_error_floor_is_built_from_the_data_alone():
    t, parts = posed.error_floor(0.8, 0.83, 3.0)
    assert t == pytest.approx(np.hypot(np.hypot(2.4, 0.83), 1.0)) and parts["refraction_mm"] == pytest.approx(1.0)
    assert posed.error_floor(0.8, 0.83, 0.0)[0] < t


def test_an_error_floor_above_one_percent_of_the_size_or_not_finite_runs_no_check():
    fine = posed.floor_entry(0.5, 0.8, 0.0, 0.46, "spread")
    assert fine["usable"] and fine["T_mm"] == fine["smallest_provable_error_mm"] == pytest.approx(np.hypot(1.5, 0.8))
    assert fine["ceiling_mm"] == pytest.approx(4.6)
    coarse = posed.floor_entry(1.6, 0.8, 0.0, 0.46, "spread")  # 4.9 mm: over the ceiling of 4.6 mm
    assert not coarse["usable"] and "cannot prove errors smaller than" in coarse["reason"] and coarse["T_mm"] > coarse["ceiling_mm"]
    nan = posed.floor_entry(float("nan"), 0.8, 0.0, 0.46, "spread of the two scans")
    assert not nan["usable"] and "could not be measured" in nan["reason"]


def test_clusters_join_neighbours_and_order_by_size():
    p = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.5, 0, 0], [0.51, 0, 0]], float)
    groups = posed.clusters(p, np.arange(5), 0.015)
    assert [len(g) for g in groups] == [3, 2] and posed.clusters(p, np.array([], int), 0.015) == []


# ---------------------------------------------------------------- the known-right object

def test_the_right_object_passes_every_check_from_a_start_pose_a_few_degrees_off(right):
    folder, result, es = right
    assert {n: s for n, s in statuses(es).items()} == {"view_alignment": "pass", "view_depth": "pass", "view_position": "pass", "view_extra": "pass",
                                                       "view_missing": "pass", "view_coverage": "pass", "view_clear": "pass"}, {n: e.get("reason") or e.get("measured") for n, e in es.items() if e["status"] != "pass"}
    cells, surface = result["cells"], result["surface"]
    assert not any(result["clusters"].values()) and not (surface["missing"] or surface["extra"] or surface["unproven"] or surface["beside"])
    assert all(cells["judged"][ch] >= vc.MIN_CHECK_SHARE for ch in ("position", "extra", "missing")) and surface["proven_share"] > 0.99
    ali = result["alignment"]
    assert abs(ali["scale"] - 1) < 0.01 and not any(s["fails"] for s in ali["stretch"])
    assert result["error_floor"]["position"]["T_mm"] > 0.5 and surface["error_floor"]["T_mm"] > 0.5 and result["scan"]["scans"] == 2
    smallest = surface["smallest_provable_defect"]
    assert smallest["offset_mm"] == pytest.approx(2 * surface["error_floor"]["T_mm"]) and smallest["patch_mm"] > 0 and smallest["above_floor_mm"] > 0
    # the size error a pass accepts: the declared uncertainty and three standard errors of the fitted scale, the limit of view_alignment
    assert ali["scale_limit"] == pytest.approx(0.02 + 3 * ali["scale_standard_error"]) and ali["scale_standard_error"] > 0
    assert smallest["size_error_mm"] == pytest.approx(ali["scale_limit"] * result["scan"]["size_m"] * 1e3)


def test_the_numbers_do_not_depend_on_the_number_of_processes(right):
    folder, first, _ = right
    runs = [vc.public(r) for r in (first, vc.analyse(folder, sheets=False, workers=1))]
    for r in runs:
        r.pop("timing_s", None)
        r.pop("peak_rss_mb", None)
    assert json.dumps(runs[0], sort_keys=True, default=vc.plain) == json.dumps(runs[1], sort_keys=True, default=vc.plain)


# ---------------------------------------------------------------- the defects, each in its check at its place

COARSE = 0.04  # metres: the faces of the coarse object's boxes are cut into squares of this size, a handful of triangles each


@pytest.fixture(scope="module")
def coarse(tmp_path_factory, world):
    """The right object as a mesh of few large triangles with the same texture, from the same start pose as `right`."""
    folder = make_asset(tmp_path_factory.mktemp("coarse"), world, "right", parts=true_parts("right", step=COARSE), start_error_deg=8.0, start_error_m=(0.012, -0.01, 0.006))
    result = analyse(folder)
    return folder, result, entries(folder, result)


def test_a_coarse_mesh_and_a_fine_one_with_the_same_texture_get_the_same_verdict(right, coarse):
    fine_triangles = sum(len(t) for _, t in true_parts("right").values())
    coarse_triangles = sum(len(t) for _, t in true_parts("right", step=COARSE).values())
    assert coarse_triangles * 20 < fine_triangles
    assert statuses(coarse[2]) == statuses(right[2]) and set(statuses(coarse[2]).values()) == {"pass"}, {n: e.get("reason") or e.get("measured") for n, e in coarse[2].items() if e["status"] != "pass"}
    assert not any(coarse[1]["clusters"].values())


def test_a_coarse_mesh_whose_texture_is_shifted_4_mm_does_not_pass(tmp_path, world):
    folder = make_asset(tmp_path, world, "right", parts=true_parts("right", step=COARSE), xml={"texture_shift_m": 0.004})
    result = analyse(folder)
    assert not_passed(entries(folder, result)), statuses(entries(folder, result))


def test_a_coarse_mesh_with_a_missing_mark_and_a_painted_stripe_fails_where_they_are(tmp_path, world):
    folder = make_asset(tmp_path, world, "right", parts=true_parts("right", step=COARSE), tex=texture(mark=False, stripe=True))
    result = analyse(folder)
    es = entries(folder, result)
    assert es["view_extra"]["status"] == "fail" and es["view_missing"]["status"] == "fail"
    assert near(result["clusters"]["extra"], [0.0, 0.025, 0.065], 0.03)
    assert near(result["clusters"]["missing"], [-0.019, 0.0, 0.06], 0.03)


def test_a_painted_band_is_extra_and_a_missing_mark_is_missing(defects):
    _, result, es = defects
    assert near(result["clusters"]["extra"], [0.0, 0.025, 0.065], 0.03)
    assert near(result["clusters"]["missing"], [-0.019, 0.0, 0.06], 0.03)
    assert statuses(es)["view_alignment"] != "fail" and result["alignment"]["scale_ok"]  # the geometry is placed and sized right


def test_a_declared_exception_lets_a_left_out_mark_pass_and_is_listed(tmp_path, world, defects):
    assert near(defects[1]["clusters"]["missing"], [-0.019, 0.0, 0.06], 0.03)  # without the declaration the left out mark fails

    def declare(raw):
        raw["exceptions"] = [{"box_m": [-0.03, -0.02, 0.055, -0.005, 0.02, 0.07], "reason": "the maker's mark is left out on purpose"}]
    folder = make_asset(tmp_path, world, tex=texture(mark=False, stripe=False), views_edit=declare)
    res = analyse(folder)
    e = entries(folder, res)["view_missing"]
    assert e["status"] == "pass" and not res["clusters"]["missing"]
    listed = e["measured"]["exceptions"]["listed"]
    assert listed[0]["reason"].startswith("the maker's mark") and listed[0]["failing_cells"] >= 3 and listed[0]["cells"] > 0
    too_much = {**res, "exceptions": {**res["exceptions"], "ok": False, "area_share": 0.4}}  # the declared boxes may cover little of the surface
    capped = {e["name"]: e for e in vc.view_entries(folder, too_much)}["view_missing"]
    assert capped["status"] == "fail" and any("declared exceptions cover" in p for p in capped["measured"]["problems"])


@pytest.mark.parametrize("variant,fails", [("stretched", "stretched along"), ("scaled", "scale fitted")])
def test_a_wrong_size_fails_the_alignment(tmp_path, world, variant, fails):
    folder = make_asset(tmp_path, world, variant)
    es = entries(folder, analyse(folder))
    assert es["view_alignment"]["status"] == "fail"
    assert any(fails in p for p in es["view_alignment"]["measured"]["problems"]), es["view_alignment"]["measured"]["problems"]


# ---------------------------------------------------------------- the verdict does not depend on who built the asset

def test_turning_merging_and_renaming_do_not_change_the_verdict(tmp_path, world, right):
    folder = make_asset(tmp_path, world, "right", tag="turned", rotate_deg=40.0, xml={"merge": True, "rename": True})
    result = analyse(folder)
    es = entries(folder, result)
    assert statuses(es) == statuses(right[2])
    assert result["cells"]["failing"] == right[1]["cells"]["failing"] or sum(result["cells"]["failing"].values()) == 0


def test_the_defects_are_the_same_with_parts_renamed(tmp_path, world, defects):
    parts = true_parts("right")
    parts["bump"] = true_parts("bump")["bump"]
    folder = make_asset(tmp_path, world, "bump", parts=parts, xml={"rename": True})
    result = analyse(folder)
    bump = near([c for c in result["surface"]["unproven"] if c["suspect"]], [-0.015, -0.031, 0.066], 0.02)
    # the bump wears the pattern of the surface below it: the pictures show that pattern, but not at the bump's height
    flagged = {ch for ch in ("position", "extra") if near(result["clusters"][ch], [-0.015, -0.031, 0.066], 0.02)}
    es = entries(folder, result)
    assert bump and flagged and all(es[f"view_{ch}"]["status"] == "fail" for ch in flagged)


# ---------------------------------------------------------------- too little evidence is not_run

def test_too_few_pictures_are_not_run_never_pass(tmp_path, world):
    def few(raw):
        keep = {"c00", "c01"}
        raw["views"] = [v for v in raw["views"] if v["id"] in keep]
        raw["scans"] = [{**s, "views": [i for i in s["views"] if i in keep]} for s in raw["scans"]]
    folder = make_asset(tmp_path, world, views_edit=few)
    es = entries(folder, analyse(folder))
    assert all(es[n]["status"] == "not_run" for n in vc.CHECKS), {k: v.get("reason") for k, v in es.items()}


def dark(i: int) -> np.ndarray:
    """A black picture; no two are the same file."""
    img = np.full((IMG[1], IMG[0], 3), 3, np.uint8)
    img[0, 0, 0] = i
    return img


def test_dark_pictures_are_not_run(tmp_path, world):
    folder = make_asset(tmp_path, world)
    for i, p in enumerate(sorted((folder / "views" / "images").glob("*.png"))):
        png.write_rgb(p, dark(i))
    result = analyse(folder)
    es = entries(folder, result)
    assert result["evidence"]["usable_views"] == 0 and all(e["status"] == "not_run" for e in es.values())
    assert all("0 usable pictures" in e["reason"] for e in es.values())


def test_a_large_scale_uncertainty_makes_every_picture_check_not_run(right):
    folder, result, _ = right
    es = entries(folder, {**result, "scan_uncertainty": 0.08})
    assert set(es) == set(vc.PICTURE_CHECKS) and all(e["status"] == "not_run" and "size not known well enough" in e["reason"] for e in es.values())


def test_pictures_of_one_scan_that_are_all_unusable_leave_no_disjoint_sets(tmp_path, world):
    folder = make_asset(tmp_path, world)
    for p in (folder / "views" / "images").glob("c*.png"):
        if int(p.stem[1:]) % 2:  # the pictures of the second scan
            png.write_rgb(p, dark(int(p.stem[1:])))
    result = analyse(folder)
    es = entries(folder, result)
    assert result["evidence"]["empty_sets"] == ["no usable picture made scan 1"] and not result["measured"]
    assert all(es[n]["status"] == "not_run" and "no usable picture made scan 1" in es[n]["reason"] for n in vc.PICTURE_CHECKS), {k: v.get("reason") for k, v in es.items()}


def test_the_floors_count_the_pictures_that_made_a_scan_not_all_pictures(tmp_path, world):
    def three_each(raw):
        raw["scans"] = [{**s, "views": s["views"][:3]} for s in raw["scans"]]
    folder = make_asset(tmp_path, world, views_edit=three_each)
    result = analyse(folder)
    es = entries(folder, result)
    assert result["evidence"]["usable_views"] == 6 and result["evidence"]["views"] == CAMERAS + 1 and result["measured"]
    assert all("6 usable pictures made a scan, fewer than 8" in es[n]["reason"] for n in ("view_alignment", "view_depth", "view_extra", "view_missing", "view_coverage"))
    assert es["view_clear"]["status"] == "pass"  # no see-through part, nothing to accept
    assert es["view_alignment"]["status"] == "not_run" and es["view_coverage"]["status"] == "not_run"


def test_an_exception_in_the_analysis_fails_every_check_and_leaves_the_coverage_not_run(tmp_path, world, monkeypatch):
    folder = make_asset(tmp_path, world)

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(align, "align", boom)
    result = analyse(folder)
    assert result == {"error": "RuntimeError: boom"}
    es = entries(folder, result)
    assert all(es[n]["status"] == "fail" and "boom" in json.dumps(es[n]["measured"]) for n in vc.CHECKS)
    assert es["view_coverage"]["status"] == "not_run" and "boom" in es["view_coverage"]["reason"]
    via_check = {e["name"]: e for e in check._view_entries(folder, None, "RuntimeError: boom")}
    assert set(via_check) == set(vc.PICTURE_CHECKS) and via_check["view_coverage"]["status"] == "not_run"
    _asset_json(folder, "views/images/photo01.png")
    assert vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)[0] == "not_run"


# ---------------------------------------------------------------- the held-out photo, ignore regions, coverage, sheets

def _asset_json(folder: Path, photo: str):
    (folder / "asset.json").write_text(json.dumps({"name": "a", "photos": [{"file": photo, "held_out": True}]}))


def test_the_held_out_photo_registers_only_if_no_scan_used_it_and_it_matches(right):
    folder, result, _ = right
    _asset_json(folder, "views/images/photo01.png")
    state, info = vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)
    assert state == "pass" and info["shift_mm"] < result["error_floor"]["position"]["T_mm"], info
    _asset_json(folder, "views/images/c04.png")  # a scan was made from it
    state, info = vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)
    assert state == "not_run" and "not held out" in info["reason"]
    _asset_json(folder, "views/scan_a.npz")
    assert vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)[0] == "not_run"


def test_an_unregistered_photo_never_passes(tmp_path, world):
    def turn(raw):
        k = len(raw["views"]) - 1
        th = np.radians(0.6)
        t = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        raw["views"][k]["R"] = (t @ np.array(raw["views"][k]["R"])).tolist()
        raw["views"][k]["t"] = (t @ np.array(raw["views"][k]["t"])).tolist()
    folder = make_asset(tmp_path, world, views_edit=turn)
    result = analyse(folder)
    _asset_json(folder, "views/images/photo01.png")
    state, info = vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)
    assert state == "fail" and info["problems"], info


def ignore_report_of(folder: Path) -> dict:
    return vc.ignore_report(vc.prepare_pictures(vc.make_study(folder), (POSE_R, POSE_T), WORKERS))


def test_ignore_regions_are_listed_and_limited_in_area(tmp_path, world):
    def small(raw):
        raw["ignore"] = [{"view": "c03", "box": [0, 0, 60, 40], "reason": "a sticker on the floor"}]
    rep = ignore_report_of(make_asset(tmp_path, world, tag="small", views_edit=small))
    assert rep["ok"] and rep["views"][0]["view"] == "c03" and rep["views"][0]["regions"][0]["reason"] == "a sticker on the floor"

    def big(raw):
        raw["ignore"] = [{"view": c["id"], "box": [0, 0, IMG[0] // 2 + 60, IMG[1]], "reason": "reflections"} for c in world["cams"]]
    rep = ignore_report_of(make_asset(tmp_path, world, tag="big", views_edit=big))
    assert not rep["ok"] and rep["total_fraction"] > vc.IGNORE_MAX_FRACTION and rep["views_over_limit"]


def test_ignore_regions_over_their_limit_fail_the_checks_that_they_would_hide(right):
    _, result, _ = right
    over = {**result, "ignore": {**result["ignore"], "ok": False}}
    es = {e["name"]: e for e in vc.view_entries(right[0], over)}
    assert all(es[n]["status"] == "fail" for n in ("view_position", "view_extra", "view_missing"))


def test_sheets_are_written_with_the_overview_and_a_close_up_of_each_cluster(defects):
    folder, result, _ = defects
    files = result["sheets"]["files"]
    assert "sheet_overview.png" in files and any(f.startswith("cluster_") for f in files)
    for f in ("sheet_overview.png", [f for f in files if f.startswith("cluster_")][0]):
        info = png.read_info(folder / "build" / "views" / f)
        assert info["width"] > 600 and info["height"] > 300


def test_rewriting_the_sheets_removes_the_files_of_an_earlier_run(right, tmp_path):
    _, result, _ = right
    (tmp_path / "cluster_extra_9.png").write_bytes(b"old")
    (tmp_path / "clear_9.png").write_bytes(b"old")
    (tmp_path / "sheet_overview.png").write_bytes(b"old")
    (tmp_path / "keep.txt").write_text("not a sheet")
    files = sheets.write(result["_internal"]["study"], result, tmp_path)["files"]
    assert not (tmp_path / "cluster_extra_9.png").exists() and not (tmp_path / "clear_9.png").exists() and (tmp_path / "keep.txt").exists()
    assert set(files) == {"sheet_overview.png"} and png.read_info(tmp_path / "sheet_overview.png")["width"] > 600


# ---------------------------------------------------------------- limits that a worse asset or worse pictures cannot loosen

def test_a_floor_over_the_ceiling_runs_the_checks_that_use_it_no_further(tmp_path, world, monkeypatch):
    monkeypatch.setattr(posed, "CEILING_REL", 1e-4)
    monkeypatch.setattr(align, "judge", lambda result, tolerance: [])  # the alignment's tolerance is the same fraction of the size
    folder = make_asset(tmp_path, world)
    result = analyse(folder)
    es = entries(folder, result)
    for n in ("view_depth", "view_position"):
        assert es[n]["status"] == "not_run" and "cannot prove errors smaller than" in es[n]["reason"], es[n]
    assert es["view_alignment"]["status"] == "not_run" and es["view_alignment"]["reason"]
    assert es["view_extra"]["status"] != "fail" and es["view_missing"]["status"] != "fail"  # they use no floor, and the share judged by position is low
    assert result["error_floor"]["position"]["T_mm"] > result["error_floor"]["position"]["ceiling_mm"]
    _asset_json(folder, "views/images/photo01.png")
    state, info = vc.photo_registration(folder, json.loads((folder / "asset.json").read_text()), result)
    assert state == "not_run" and "cannot prove errors smaller than" in info["reason"]


def test_a_floor_that_could_not_be_measured_is_not_run_whatever_the_ceiling():
    nan = posed.floor_entry(float("nan"), 0.8, 0.0, 100.0, "repeatability of the two picture sets")
    assert not nan["usable"] and "could not be measured" in nan["reason"] and not np.isfinite(nan["T_mm"])


def test_a_stretch_with_too_few_azimuth_sectors_is_not_judged(right):
    folder, result, _ = right
    m = result["_internal"]["measurement"]
    sector = (m.O[:, 6] // 100 // (posed.STRETCH_BLOCK_DEG // posed.BIN_DEG)).astype(int)
    two = m.O[np.isin(sector, np.unique(sector)[:2])]
    st = posed.stretch(m.p, two, m.placed.k, 0.5)
    assert st["sectors"] < posed.STRETCH_MIN_SECTORS and not st["judged"] and np.isnan(st["se"]).all()
    assert posed.stretch(m.p, m.O, m.placed.k, 0.5)["judged"]
    unjudged = {**result, "alignment": {**result["alignment"], "stretch_judged": False, "stretch_sectors": 2}}
    e = entries(folder, unjudged)["view_alignment"]
    assert e["status"] == "not_run" and "stretch of the asset could not be judged" in e["reason"] and "2 azimuth sectors" in e["reason"]


def test_a_poor_alignment_fails_or_is_not_run_as_the_fit_says(right):
    folder, result, _ = right
    ali = {**result["alignment"], "residual_m": 0.02, "tolerance_m": 0.0019, "converged": True, "points": 5000, "iterations": 7, "starts_tried": 58,
           "status": "poor", "problems": ["the trimmed residual is 20.0 mm, over the scan tolerance of 1.9 mm"]}
    off = {**result, "alignment": ali, "measured": False, "reason": ali["problems"][0]}
    es = entries(folder, off)
    assert es["view_alignment"]["status"] == "fail" and all(es[n]["status"] == "not_run" for n in vc.CHECKS[1:]) and es["view_coverage"]["status"] == "not_run"
    ali = {**ali, "converged": False, "problems": ["the alignment did not converge in 80 iterations"]}
    es = entries(folder, {**off, "alignment": ali, "reason": ali["problems"][0]})
    assert es["view_alignment"]["status"] == "not_run" and "did not converge" in es["view_alignment"]["reason"]


def scan_of(samples, normals, rot, shift, keep):
    """Scan points and normals of the asset samples at the pose (rot, shift), restricted to the samples `keep` selects."""
    return samples[keep] @ rot.T + shift, normals[keep] @ rot.T


def test_the_asset_is_aligned_with_no_pose_from_a_partial_scan(world):
    truth = scenemod.load(world["root"] / "truth")
    samples, normals = align.asset_samples([(truth.vertices, truth.triangles)])
    turn = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # the asset's frame turned 90 degrees about an axis that is not the vertical one
    asset, asset_normals = samples @ turn.T, normals @ turn.T
    up = POSE_R[:, 2]
    rot = POSE_R @ turn.T
    rng = np.random.default_rng(3)
    # the scan sees the upper surface of one side of the object only: its centre is not the middle of the scan points
    placed = asset @ rot.T
    keep = (asset_normals @ rot.T @ up > -0.2) & (placed[:, 0] > placed[:, 0].mean())
    pts, nrm = scan_of(asset, asset_normals, rot, POSE_T, keep)
    pts = pts + rng.normal(0, 0.0003, pts.shape)
    floor_m = float(POSE_T @ up)
    res = align.align(asset, asset_normals, pts, nrm, None, up, 0.19, floor_m)
    assert res["converged"] and res["residual_m"] < 0.001 and not res["ties"] and align.judge(res, 0.0019) == []
    assert np.abs(asset @ res["R"].T + res["t"] - (asset @ rot.T + POSE_T)).max() < 0.003
    given = align.align(asset, asset_normals, pts, nrm, (rot, POSE_T + [0.003, 0, 0]), up, 0.19, floor_m)
    assert np.abs(given["t"] - res["t"]).max() < 0.0005 and align._pose_gap((given["R"], given["t"]), (res["R"], res["t"]))[0] < 0.5


def test_a_pose_that_fits_as_well_in_two_places_is_ambiguous_and_not_used():
    verts, tris = grid_box((-0.05, -0.04, 0.0), (0.05, 0.04, 0.06))  # a plain box looks the same turned half a turn about the vertical
    samples, normals = align.asset_samples([(verts, tris)])
    up = np.array([0.0, 0.0, 1.0])
    pts, nrm = scan_of(samples, normals, np.eye(3), np.array([0.3, 0.1, 0.0]), normals @ up > -0.2)
    res = align.align(samples, normals, pts, nrm, None, up, 0.14, 0.0)
    assert res["ties"] and {round(t["rotation_deg"]) for t in res["ties"]} <= {180, 90}
    problems = align.judge(res, 0.0014)
    assert any("ambiguous" in p for p in problems) and not any("residual" in p for p in problems)


def test_cells_whose_agreement_test_never_ran_are_not_judged_as_missing():
    cams = []
    for az in (0, 40, 80, 120, 160):
        a = np.radians(az)
        eye = 0.4 * np.array([np.cos(a), np.sin(a), 0.4])
        z = -eye / np.linalg.norm(eye)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        r = np.stack([x, np.cross(z, x), z])
        cams.append(raster.Camera(np.array([[500.0, 0, 200], [0, 500.0, 150], [0, 0, 1]]), r, -r @ eye, IMG))
    rows = [np.array([[0, 0.1, 0.2, 0.2]]) for _ in cams]  # cell 0: low explained share, high picture contrast, high residual
    for agree, judged in ((np.array([np.nan]), False), (np.array([0.9]), True)):
        j, f, _ = posed.structure_missing(rows, cams, np.zeros(3), np.eye(3), agree, 1)
        assert j[0] == judged and f[0] == judged


# ---------------------------------------------------------------- see-through parts

def test_a_declared_see_through_part_is_listed_and_not_judged(seen):
    folder, result, es = seen
    rep = result["see_through"]
    assert [d["part"] for d in rep["declared"]] == ["v_glass"] and rep["declared"][0]["area_m2"] > 0 and not rep["undeclared"] and not rep["unknown"]
    assert result["clear_thickness_mm"] == 1.0
    assert es["view_extra"]["status"] == "pass" and es["view_extra"]["measured"]["see_through"]["declared"]
    assert not any(c["part"] == "v_glass" for cl in result["clusters"].values() for c in cl)
    clear = es["view_clear"]
    info = png.read_info(folder / "build" / "views" / "clear_1.png")  # the two pictures that see the part best, plain and outlined
    assert "clear_1.png" in result["sheets"]["files"] and info["width"] > 1500 and clear["measured"]["sheets"]["files"]["clear_1.png"].startswith("v_glass")
    assert clear["status"] == "not_run" and "a person must accept: v_glass" in clear["reason"] and "cm2" in clear["reason"] and "no opaque part explains" in clear["reason"]
    assert es["view_depth"]["status"] == "pass" and check._finish(folder, list(es.values()), None)["result"].startswith("incomplete")


def test_a_see_through_part_that_is_not_declared_fails_the_extra_check_and_names_it(seen):
    folder, result, _ = seen
    st = result["_internal"]["study"]
    undeclared = {**result, "see_through": vc.see_through_report(st.scene, [])}
    e = entries(folder, undeclared)["view_extra"]
    assert e["status"] == "fail" and any("'v_glass' is not declared" in p for p in e["measured"]["problems"])
    wrong = {**result, "see_through": vc.see_through_report(st.scene, [{"part": "v_glass", "reason": "clear"}, {"part": "v_nothing", "reason": "clear"}])}
    e = entries(folder, wrong)["view_extra"]
    assert e["status"] == "fail" and any("'v_nothing'" in p for p in e["measured"]["problems"])
    unmeasured = {**undeclared, "measured": False, "reason": "too few pictures"}
    es = entries(folder, unmeasured)
    assert es["view_extra"]["status"] == "fail" and es["view_depth"]["status"] == "not_run"


def test_without_a_declared_thickness_the_most_clear_material_is_assumed(tmp_path, world):
    folder = make_asset(tmp_path, world, "right", xml={"extra_xml": GLASS}, views_edit=lambda raw: raw.update(see_through=[{"part": "v_glass", "reason": "clear"}]))
    result = analyse(folder)
    assert result["clear_thickness_mm"] == schema.MAX_CLEAR_MM and "declares no `clear` thickness" in result["clear_thickness_note"]
    assert result["surface"]["error_floor"]["refraction_mm"] == pytest.approx(schema.MAX_CLEAR_MM / 3)


def test_the_declared_clear_thickness_and_see_through_parts_are_checked_by_the_schema(world, tmp_path):
    raw = views_json(world)
    assert schema.views_problems({**raw, "clear": {"thickness_mm": schema.MAX_CLEAR_MM, "source": "x"}}) == []
    assert any("thickness_mm" in p for p in schema.views_problems({**raw, "clear": {"thickness_mm": 50, "source": "x"}}))
    assert any("see_through" in p for p in schema.views_problems({**raw, "see_through": [{"part": "a", "reason": "r"}, {"part": "a", "reason": "r"}]}))
    assert any("reason" in p for p in schema.views_problems({**raw, "see_through": [{"part": "a"}]}))


def test_an_unreadable_texture_is_an_error_not_a_grey_surface(tmp_path):
    pytest.importorskip("cv2")
    folder = tmp_path / "t"
    write_asset(folder, {"body": grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))}, texture(mark=True, stripe=False))
    (folder / "build" / "textures" / "tex.png").write_bytes(b"not a picture")
    with pytest.raises(scenemod.SceneError, match="tex.png"):
        scenemod.load(folder)


# ---------------------------------------------------------------- exceptions and the command's exit code

def test_declared_exceptions_are_counted_on_the_cells_of_the_surface(right):
    _, result, _ = right
    st, m = result["_internal"]["study"], result["_internal"]["measurement"]
    top, away = [-0.03, -0.02, 0.055, -0.005, 0.02, 0.08], [0.2, 0.2, 0.2, 0.3, 0.3, 0.3]
    saved = st.vs.exceptions
    try:
        st.vs.exceptions = [{"box_m": top, "reason": "a mark"}, {"box_m": away, "reason": "nothing there"}, {"box_m": top, "reason": "the same again"}]
        listed, inside = vc._exceptions(st, m)
    finally:
        st.vs.exceptions = saved
    assert listed[1]["cells"] == 0 and listed[1]["area_cm2"] == 0 and listed[0]["cells"] > 0
    assert listed[0]["cells"] == listed[2]["cells"] == int(inside.sum()) > 0  # overlapping boxes count their cells once in the union
    assert listed[0]["area_cm2"] == pytest.approx(listed[0]["cells"] * m.cell ** 2 * 1e4)


def test_the_commands_exit_nonzero_for_a_failed_check_an_invalid_file_or_an_error(tmp_path, monkeypatch, capsys):
    ok, bad, off = check.entry("a", "t", "m", True), check.entry("b", "t", "m", False), check.not_run("c", "t", "why")
    for entries_, code in (([ok, off], 0), ([ok, bad, off], 1)):
        monkeypatch.setattr(check, "run", lambda folder, e=entries_: check._finish(folder, e, None))
        assert check.main([str(tmp_path)]) == code
    assert vc.main([str(tmp_path)]) == 0  # no views.json: not_run
    (tmp_path / "views").mkdir()
    (tmp_path / "views" / "views.json").write_text("{}")
    assert vc.main([str(tmp_path)]) == 1  # invalid
    (tmp_path / "views" / "views.json").write_text(json.dumps(views_json({"root": tmp_path, "cams": cameras()})))
    monkeypatch.setattr(vc, "analyse", lambda folder: {"error": "RuntimeError: boom"})
    assert vc.main([str(tmp_path)]) == 1
    capsys.readouterr()


# ---------------------------------------------------------------- a layer is compared only where a camera could have seen it

def _quad(x0, x1, y0, y1, z):
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def test_the_cells_file_holds_every_cell_with_its_measurements(right, tmp_path):
    folder, result, _ = right
    files = vc.write_reports(tmp_path, result)
    assert files == ["build/views/report.json", "build/views/cells.json"]
    doc = json.loads((tmp_path / "build" / "views" / "cells.json").read_text())
    assert doc["count"] == len(doc["cells"]) == result["cells"]["count"]
    c = doc["cells"][0]
    assert set(c) == {"centre_mm", "normal", "part", "displacement_mm", "displacement_half_width_mm", "extra", "missing",
                      "judged", "failing"} and set(c["judged"]) == {"position", "extra", "missing"} and np.isclose(np.linalg.norm(c["normal"]), 1, atol=0.01)
    assert any(x["displacement_mm"] is not None for x in doc["cells"])
    assert set(doc["samples"][0]) == {"centre_mm", "normal", "part", "distance_mm", "proven"} and len(doc["samples"]) > 1000
    floor = result["surface"]["error_floor"]["T_mm"]
    assert all(x["proven"] for x in doc["samples"][:200]) and all(x["distance_mm"] > floor for x in doc["missing_elements"]) and len(doc["missing_elements"]) < 20


# ---------------------------------------------------------------- the visible surface and what is judged of it

def set_alpha(folder: Path, name: str, alpha: float) -> None:
    path = folder / "build" / "asset.xml"
    text = path.read_text()
    old = f'<geom name="v_{name}" type="mesh" mesh="{name}" material="m" group="0"/>'
    assert old in text
    path.write_text(text.replace(old, old[:-2] + f' rgba="1 1 1 {alpha}"/>'))


def declare_see_through(*names, thickness=1.0):
    def edit(raw):
        raw["see_through"] = [{"part": f"v_{n}", "reason": "clear plastic cover"} for n in names]
        raw["clear"] = {"thickness_mm": thickness, "source": "measured"}
    return edit


def defect_parts():
    parts = true_parts("right")
    sunk, moved, bump, plate = (true_parts(v) for v in ("sunk", "moved", "bump", "plate"))
    parts["pad"], parts["knob"], parts["bump"], parts["plate"] = sunk["pad"], moved["knob"], bump["bump"], plate["plate"]
    del parts["step"]
    return parts


def test_a_measuring_check_that_judged_little_of_the_observed_surface_is_not_run_unless_it_found_a_cluster(right):
    folder, result, _ = right
    low = {**result, "cells": {**result["cells"], "judged": {**result["cells"]["judged"], "position": 0.1, "extra": 0.1}}}
    es = entries(folder, low)
    assert es["view_position"]["status"] == "not_run" and "only 10 % of the cells the pictures saw" in es["view_position"]["reason"]
    assert es["view_extra"]["status"] == "not_run" and es["view_alignment"]["status"] == "not_run" and es["view_depth"]["status"] == "pass"
    found = {**low, "clusters": {**low["clusters"], "extra": [{"cells": 5, "part": "v_body"}]}}
    assert entries(folder, found)["view_extra"]["status"] == "fail"


def test_the_result_reads_incomplete_when_a_picture_check_or_the_held_out_photo_was_not_run(tmp_path, monkeypatch, capsys):
    ok, bad = check.entry("a", "t", "m", True), check.entry("b", "t", "m", False)
    other = check.not_run("slide_test", "t", "tips")
    depth, held = check.not_run("view_depth", "t", "one scan"), check.not_run("held_out_photo", "t", "not compared")
    (tmp_path / "views").mkdir()
    (tmp_path / "views" / "views.json").write_text("{}")
    assert check._finish(tmp_path, [ok, depth], None)["result"] == "incomplete: 1 not run"
    assert check._finish(tmp_path, [ok, held, other], None)["result"] == "incomplete: 2 not run"
    done = check._finish(tmp_path, [ok, other], None)
    assert done["result"] == "passed, 1 not run" and done["passed"] and not done["incomplete"]
    assert check._finish(tmp_path, [ok, bad, depth], None)["result"] == "failed"
    for entries_, code in (([ok, depth], 3), ([ok, bad, depth], 1), ([ok, other], 0)):
        monkeypatch.setattr(check, "run", lambda folder, e=entries_: check._finish(folder, e, None))
        assert check.main([str(tmp_path)]) == code
    (tmp_path / "views" / "views.json").unlink()
    none = check._finish(tmp_path, [ok, depth], None)
    assert none["result"] == "passed, 1 not run; no comparison with pictures" and none["passed"]
    capsys.readouterr()


# ---------------------------------------------------------------- see-through parts must be real ones

@pytest.mark.parametrize("variant,part", [("bump", "bump"), ("sunk", "pad")])
def test_a_wrong_part_declared_see_through_never_ends_passed(tmp_path, world, variant, part):
    folder = make_asset(tmp_path, world, variant, views_edit=declare_see_through(part))
    set_alpha(folder, part, 0.3)
    result = analyse(folder)
    es = entries(folder, result)
    report = check._finish(folder, list(es.values()), None)
    assert not report["passed"] and report["result"].split()[0].rstrip(":") in ("incomplete", "failed"), (report["result"], {n: e["status"] for n, e in es.items()})


# ---------------------------------------------------------------- a picture is its content; scale; files

def test_one_image_listed_twice_is_refused_and_the_held_out_photo_is_known_by_its_content(tmp_path, world, right):
    folder = make_asset(tmp_path, world, "right", tag="dup")
    raw = json.loads((folder / "views" / "views.json").read_text())
    copy = dict(next(v for v in raw["views"] if v["id"] == "c05"), id="dup05", image="views/images/dup05.png")
    shutil.copy(folder / "views" / "images" / "c05.png", folder / "views" / "images" / "dup05.png")
    raw["views"].append(copy)
    (folder / "views" / "views.json").write_text(json.dumps(raw))
    vs = V.load(folder)
    assert any("dup05" in p and "c05" in p and "same picture" in p for p in vs.problems), vs.problems
    es = entries(folder, vc.analyse(folder, sheets=False, workers=WORKERS))
    assert all(es[n]["status"] == "fail" for n in vc.CHECKS)
    rfolder, result, _ = right
    (rfolder / "photos").mkdir(exist_ok=True)
    shutil.copy(rfolder / "views" / "images" / "c04.png", rfolder / "photos" / "held.png")  # a scan was made from c04
    _asset_json(rfolder, "photos/held.png")
    state, info = vc.photo_registration(rfolder, json.loads((rfolder / "asset.json").read_text()), result)
    assert state == "not_run" and "used to make a scan" in info["reason"]


def test_the_held_out_photo_is_not_run_without_a_known_size_enough_places_or_measured_checks(right):
    folder, result, _ = right
    _asset_json(folder, "views/images/photo01.png")
    asset = json.loads((folder / "asset.json").read_text())
    assert vc.photo_registration(folder, asset, result)[0] == "pass" and vc.HELD_OUT_MIN_OBSERVATIONS == 30
    state, info = vc.photo_registration(folder, asset, {**result, "scan_uncertainty": 0.08})
    assert state == "not_run" and "size not known well enough" in info["reason"]
    few = {**result, "held_out_pictures": {"photo01": {**result["held_out_pictures"]["photo01"], "observations": 29}}}
    state, info = vc.photo_registration(folder, asset, few)
    assert state == "not_run" and "fewer than 30" in info["reason"]
    state, info = vc.photo_registration(folder, asset, {k: v for k, v in result.items() if k != "_internal"} | {"measured": False, "reason": "no scan"})
    assert state == "not_run" and "could not be measured" in info["reason"]


def test_the_scale_error_is_always_reported_and_a_declared_zero_does_not_fail_a_right_model(tmp_path, world):
    folder = make_asset(tmp_path, world, "right", views_edit=lambda raw: raw["scale"].update(relative_uncertainty=0.0))
    result = analyse(folder)
    ali = result["alignment"]
    assert ali["scale_source"] == "synthetic" and ali["scale_uncertainty"] == 0.0 and np.isfinite(ali["scale_standard_error"])
    assert abs(ali["scale_error"]) <= 3 * ali["scale_standard_error"] and ali["scale_ok"]
    es = entries(folder, result)
    assert es["view_alignment"]["status"] == "pass" and "scale_error" in es["view_alignment"]["measured"]
    bad = {**result, "alignment": {**ali, "scale_ok": False, "scale_error": 0.045, "scale_standard_error": 0.001, "scale": 1.045}}
    problem = entries(folder, bad)["view_alignment"]["measured"]["problems"][0]
    assert "+4.50%" in problem and "standard errors" in problem and "synthetic" in problem


def test_views_json_refuses_non_finite_numbers_and_wrong_shapes_and_names_the_field(tmp_path, world):
    raw = views_json(world)
    for edit, field in ((lambda r: r["scale"].update(m_per_unit=float("nan")), "scale.m_per_unit"),
                        (lambda r: r["views"][3]["K"].__setitem__(0, [float("inf"), 0, 200]), "views[3].K[0][0]"),
                        (lambda r: r["views"][3].update(t=[float("nan"), 0, 0]), "views[3].t[0]"),
                        (lambda r: r["floor"].update(offset=float("nan")), "floor.offset"),
                        (lambda r: r["asset_pose"].update(translation_m=[0, float("nan"), 0]), "asset_pose.translation_m[1]")):
        r = json.loads(json.dumps(raw))
        edit(r)
        problems = schema.views_problems(json.loads(json.dumps(r)))
        assert any(field in p and "not a finite number" in p for p in problems), (field, problems)
    folder = make_asset(tmp_path, world, "right")
    path = folder / "views" / "scan_a.npz"
    data = dict(np.load(path))
    for tag, edit, text in (("nan_row", lambda d: d["points"].__setitem__((5, 1), np.nan), "scans[0].points"),
                            ("nan_normal", lambda d: d["normals"].__setitem__((5, 1), np.nan), "scans[0].normals"),
                            ("shape", lambda d: d.update(points=d["points"].reshape(-1)), "has shape"),
                            ("zero_normal", lambda d: d["normals"].__setitem__(7, 0), "zero length")):
        d = {k: v.copy() for k, v in data.items()}
        edit(d)
        np.savez(path, **d)
        vs = V.load(folder)
        assert any(text in p for p in vs.problems), (tag, vs.problems)
        assert len(vs.scans) == 1  # the scan is refused, its rows are not dropped
    np.savez(path, **data)
    path.unlink()
    result = analyse(folder)
    es = entries(folder, result)
    assert any("scans[0].file" in p and "views/scan_a.npz" in p for p in result["problems"]) and es["view_depth"]["status"] == "fail"
    assert str(tmp_path) not in json.dumps(result)


def test_an_error_names_no_path_outside_the_asset_folder(tmp_path, world):
    folder = make_asset(tmp_path, world, "right")
    (folder / "views" / "images" / "c05.png").write_bytes(b"not a png")
    result = analyse(folder)
    assert "error" in result and str(tmp_path) not in result["error"], result


def test_the_files_of_an_earlier_analysis_are_deleted_before_the_next_one(tmp_path, world):
    folder = make_asset(tmp_path, world, "right")
    out = folder / "build" / "views"
    out.mkdir(parents=True)
    for name in ("report.json", "cells.json", "sheet_overview.png", "cluster_extra_1.png", "clear_1.png", "notes.txt"):
        (out / name).write_text("old")
    (folder / "views" / "views.json").write_text("{}")
    assert "problems" in analyse(folder)
    assert sorted(p.name for p in out.iterdir()) == ["notes.txt"]


def test_the_cells_file_has_one_frame_and_one_unit_and_null_for_what_was_not_judged(right, tmp_path):
    _, result, _ = right
    vc.write_reports(tmp_path, result)
    doc = json.loads((tmp_path / "build" / "views" / "cells.json").read_text())
    assert doc["frame"] == "asset" and doc["unit"] == "millimetres" and set(doc["fields"]) >= {"centre_mm", "displacement_mm", "judged"}
    for c in doc["cells"]:
        assert (c["displacement_mm"] is None) == (not c["judged"]["position"])
        assert (c["extra"] is None) == (not c["judged"]["extra"]) and (c["missing"] is None) == (not c["judged"]["missing"])
    assert any(c["displacement_mm"] is None for c in doc["cells"])
    assert all(len(x["centre_mm"]) == 3 for x in doc["samples"][:100]) and doc["sample_fields"] and doc["missing_fields"]


def test_the_verdict_does_not_depend_on_how_the_parts_are_split_or_named(tmp_path, world, defects):
    _, result, es = defects
    folder = make_asset(tmp_path, world, "defects", tag="merged", parts=defect_parts(), tex=texture(mark=False, stripe=True), xml={"merge": True})
    merged = analyse(folder)
    floors = [r["error_floor"]["position"] for r in (result, merged)]
    assert abs(floors[0]["T_mm"] - floors[1]["T_mm"]) <= 0.1 * floors[0]["T_mm"], floors
    a, b = statuses(es), statuses(entries(folder, merged))
    judged = ["position", "extra", "missing"]
    if not all(f["usable"] for f in floors):  # so many defects bring the error floor to its ceiling: a hair over it, what rests on positions is not judged, and never passed
        for s, f in zip((a, b), floors):
            assert f["usable"] or (s["view_position"], s["view_alignment"]) == ("not_run", "not_run"), (s, f)
        a, b = ({k: v for k, v in s.items() if k not in ("view_position", "view_alignment")} for s in (a, b))
        judged.remove("position")
    assert a == b and "fail" in a.values()
    for ch in judged:
        a, b = result["clusters"][ch], merged["clusters"][ch]  # the area flagged and its places; how neighbouring cells link into patches turns on single cells
        cells = [sum(q["cells"] for q in x) for x in (a, b)]
        assert abs(cells[0] - cells[1]) <= max(3, 0.1 * cells[0]), (ch, cells)
        for x, other in ((a, b), (b, a)):
            for q in x:
                assert q["cells"] < 6 or near(other, np.array(q["centre_asset_m"]), within=0.012), (ch, q["cells"], q["centre_asset_m"])


# ---------------------------------------------------------------- what the scene reads

@pytest.mark.parametrize("snippet,name", [
    ('<frame pos="0 0 0.01"><geom name="g" type="box" size="0.01 0.01 0.01"/></frame>', "frame"),
    ('<include file="more.xml"/>', "include"),
    ('<replicate count="2" offset="0.1 0 0"><geom name="g" type="box" size="0.01 0.01 0.01"/></replicate>', "replicate")])
def test_the_scene_refuses_the_elements_it_does_not_apply(tmp_path, snippet, name):
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "asset.xml").write_text(f"<mujoco><worldbody><body name='a'>{snippet}</body></worldbody></mujoco>")
    with pytest.raises(scenemod.SceneError, match=name):
        scenemod.load(tmp_path)


def test_the_scene_refuses_defaults_that_set_a_mesh_scale(tmp_path):
    folder = tmp_path / "d"
    write_asset(folder, {"body": grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))}, texture(mark=True, stripe=False))
    path = folder / "build" / "asset.xml"
    path.write_text(path.read_text().replace("<mujoco>", '<mujoco><default><mesh scale="2 1 1"/></default>'))
    with pytest.raises(scenemod.SceneError, match="scale"):
        scenemod.load(folder)


def test_the_scene_equals_the_model_mujoco_compiles(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    folder = tmp_path / "m"
    write_asset(folder, {"body": grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))}, texture(mark=True, stripe=False))
    xml = ('<mujoco><default><geom rgba="0.5 0.5 0.5 1"/></default><asset><mesh name="body" file="meshes/body.obj" scale="1 0.5 2"/></asset><worldbody>'
           '<body name="a" pos="0.1 0.2 0.3" quat="0.9238795 0 0 0.3826834"><geom name="v_a" type="mesh" mesh="body" pos="0.01 0 0.02" quat="0.9659258 0.258819 0 0"/>'
           '<body name="b" pos="0 0.1 0" quat="0.7071068 0 0.7071068 0"><geom name="v_b" type="box" size="0.01 0.02 0.03" pos="0.01 0.02 0.03"/>'
           '<geom name="v_c" type="box" size="0.01 0.02 0.03" pos="-0.02 0 0" quat="0.7071068 0.7071068 0 0"/></body></body></worldbody></mujoco>')
    (folder / "build" / "asset.xml").write_text(xml)
    sc = scenemod.load(folder)
    model = mujoco.MjModel.from_xml_path(str(folder / "build" / "asset.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        rot, pos = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            local = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        else:
            s = model.geom_size[g]
            local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        want = local @ rot.T + pos
        part = sc.names.index(name)
        have = sc.vertices[np.unique(sc.triangles[sc.part == part])]
        assert np.allclose(have.min(axis=0), want.min(axis=0), atol=2e-3) and np.allclose(have.max(axis=0), want.max(axis=0), atol=2e-3), (name, have.min(axis=0), want.min(axis=0))


# ---------------------------------------------------------------- the lengths follow the cell and the pixel

def test_the_repeatability_is_the_95th_percentile_of_the_difference_along_the_determined_directions():
    def sol(shift):
        C = np.eye(3) * 0.04
        return (np.array([shift, 0, 0.0]), C, np.diag(C).copy(), np.eye(3), np.array([5, 5, 5]), 1.0, 5)
    a, b = [sol(0.0) for _ in range(100)], [sol(0.0) if i < 60 else sol(2.0) for i in range(100)]
    assert posed.repeatability(a, b, 1.5) == pytest.approx(2.0)
    assert np.isnan(posed.repeatability(a[:10], b[:10], 1.5))
    assert np.isnan(posed.repeatability(a, b, 0.1))  # no direction is determined to within 0.1 mm
    assert posed.rigid_shift(np.c_[np.zeros(10), np.tile([1.0, 0, 0], (10, 1)), np.full(10, 0.5)], 0.3) == pytest.approx(0.5, abs=0.02)


# ---------------------------------------------------------------- the two surfaces explain each other

def run_asset(tmp_path_factory, world, tag, *, parts=None, variant="right", edit=None, scans=None, sheets=False, **kw):
    """An asset folder, measured once; `scans` edits the scan points in the asset frame (points, normals -> points, normals)."""
    folder = make_asset(tmp_path_factory.mktemp(tag), world, variant, parts=parts, views_edit=edit, **kw)
    if scans is not None:
        for name in ("scan_a", "scan_b"):
            data = dict(np.load(folder / "views" / f"{name}.npz"))
            asset = (data["points"].astype(float) * SCALE - POSE_T) @ POSE_R
            asset, normals = scans(asset, data["normals"])
            data["points"] = ((asset @ POSE_R.T + POSE_T) / SCALE).astype(np.float32)
            data["normals"] = normals
            np.savez_compressed(folder / "views" / f"{name}.npz", **data)
    result = vc.analyse(folder, sheets=sheets, workers=WORKERS)
    return folder, result, entries(folder, result)


def inside(points, lo, hi, margin=0.003):
    return np.all((points > np.array(lo) - margin) & (points < np.array(hi) + margin), axis=1)


def not_passed(es) -> bool:
    return any(e["status"] != "pass" for e in es.values())


@pytest.fixture(scope="module")
def removed(tmp_path_factory, world):
    """The pad, the knob and two bars of the window frame left out of the model."""
    parts = true_parts("right")
    for name in ("pad", "knob", "frame_left", "frame_bottom"):
        del parts[name]
    return run_asset(tmp_path_factory, world, "removed", parts=parts)


def test_parts_left_out_of_the_model_are_missing_patches_and_fail_the_surface_check(removed):
    _, result, es = removed
    assert es["view_depth"]["status"] == "fail"
    missing = result["surface"]["missing"]
    for place in ([0.056, 0.0, 0.009], [0.0, 0.0475, 0.03], [0.054, -0.0275, 0.038], [0.054, 0.0, 0.0225]):
        hit = [c for c in missing if np.all(np.array(c["bbox_asset_mm"]["min"]) - 12 <= np.array(place) * 1e3) and np.all(np.array(place) * 1e3 <= np.array(c["bbox_asset_mm"]["max"]) + 12)]
        assert hit and hit[0]["distance_mm"] > result["surface"]["error_floor"]["T_mm"] and hit[0]["area_cm2"] > 0 and hit[0]["part"], place


@pytest.fixture(scope="module")
def floating(tmp_path_factory, world):
    parts = true_parts("right")
    parts["float"] = grid_box((-0.02, -0.02, 0.09), (0.02, 0.02, 0.10))
    return run_asset(tmp_path_factory, world, "floating", parts=parts)


def test_an_opaque_box_floating_above_the_object_is_not_passed(floating):
    _, result, es = floating
    assert not_passed(es) and es["view_coverage"]["status"] != "pass"
    box = near(result["surface"]["unproven"] + result["surface"]["extra"], [0.0, 0.0, 0.095], 0.03)
    assert box and box[0]["part"] == "v_float"


def test_a_floating_box_and_an_opaque_part_declared_clear_end_incomplete_naming_both_with_their_area(tmp_path_factory, world):
    parts = true_parts("right")
    parts["float"] = grid_box((-0.02, -0.02, 0.09), (0.02, 0.02, 0.10))
    folder = make_asset(tmp_path_factory.mktemp("fc"), world, "right", parts=parts, views_edit=declare_see_through("float", "knob"))
    for name in ("float", "knob"):
        set_alpha(folder, name, 0.3)
    result = analyse(folder)
    es = entries(folder, result)
    clear = es["view_clear"]
    assert clear["status"] == "not_run" and "v_float" in clear["reason"] and "v_knob" in clear["reason"] and clear["reason"].count("cm2") >= 4
    knob = next(c for c in result["surface"]["clear"] if c["part"] == "v_knob")
    assert knob["scan_surface_cm2"] > 0 and knob["unexplained_scan_surface_cm2"] > 0  # the scans show the knob, and no opaque part explains it
    assert next(c for c in result["surface"]["clear"] if c["part"] == "v_float")["scan_surface_cm2"] == 0
    assert es["view_depth"]["status"] != "fail" and es["view_coverage"]["status"] != "fail"  # the surface checks never fail on a clear part
    report = check._finish(folder, list(es.values()), None)
    assert not report["passed"] and report["result"].split()[0].rstrip(":") in ("incomplete", "failed")


@pytest.mark.parametrize("gap_mm", [0.0, 0.5, 2.0, 4.0])
def test_a_genuine_clear_cover_leaves_the_asset_incomplete_never_failed_at_any_gap(tmp_path, world, gap_mm):
    g = gap_mm * 1e-3
    parts = true_parts("right")
    parts["cover"] = grid_box((-0.05, -0.041 - g, 0.0), (0.05, -0.04 - g, 0.05))
    folder = make_asset(tmp_path, world, "right", parts=parts, views_edit=declare_see_through("cover"))
    set_alpha(folder, "cover", 0.3)
    es = entries(folder, analyse(folder))
    assert statuses(es)["view_clear"] == "not_run" and "fail" not in statuses(es).values(), {n: e.get("reason") for n, e in es.items() if e["status"] != "pass"}
    assert "v_cover" in es["view_clear"]["reason"]


def test_a_part_that_neither_the_model_nor_the_scans_have_is_not_passed(tmp_path_factory, world):
    lo, hi = true_boxes()["knob"]
    parts = true_parts("right")
    del parts["knob"]
    _, result, es = run_asset(tmp_path_factory, world, "nowhere", parts=parts, scans=lambda p, n: (p[~inside(p, lo, hi)], n[~inside(p, lo, hi)]))
    assert not_passed(es), "the pictures show a knob that the model and both scans lack"


def test_a_part_whose_scan_is_cut_loose_from_the_object_is_not_passed(tmp_path_factory, world):
    lo, hi = true_boxes()["knob"]

    def loose(p, n):
        p = p.copy()
        k = inside(p, lo, hi)
        p[k] += [0.0, 0.008, 0.0]
        return p, n

    _, result, es = run_asset(tmp_path_factory, world, "loose", scans=loose)
    assert not_passed(es) and es["view_coverage"]["status"] == "not_run"


@pytest.mark.parametrize("what", ["high", "tilted"])
def test_a_declared_floor_that_is_20_mm_high_or_tilted_3_degrees_still_finds_a_sunk_pad(tmp_path_factory, world, what):
    def move_floor(raw):
        n = np.array(raw["floor"]["normal"])
        if what == "high":
            raw["floor"]["offset"] += 0.02 / SCALE
        else:
            th = np.radians(3.0)
            axis = np.cross(n, [1.0, 0, 0])
            axis /= np.linalg.norm(axis)
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            raw["floor"]["normal"] = ((np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k) @ n).tolist()
    _, result, es = run_asset(tmp_path_factory, world, f"floor_{what}", variant="sunk", edit=move_floor)
    assert not_passed(es) and es["view_depth"]["status"] in ("fail", "not_run")


@pytest.fixture(scope="module")
def plated(tmp_path_factory, world):
    parts = true_parts("right")
    parts["floor_plate"] = grid_box((-0.09, -0.09, 0.0), (0.09, 0.09, 0.0014))
    return run_asset(tmp_path_factory, world, "plated", parts=parts)


def test_a_1_4_mm_plate_on_the_floor_does_not_raise_the_proven_share(right, plated):
    a, b = right[1]["surface"], plated[1]["surface"]
    assert b["model_area_cm2"] == pytest.approx(a["model_area_cm2"], rel=0.05) and b["proven_share"] <= a["proven_share"] + 0.005
    assert plated[2]["view_depth"]["status"] == "pass"


def light_window(rng, step=0.5, size=25, pad=3):
    """(render window, its light terms, known pixels, picture of it with a step of light between two faces) of a textured edge between two faces of one colour."""
    import cv2
    big = size + 2 * pad
    pattern = cv2.GaussianBlur(rng.normal(0, 1, (big, big)).astype(np.float32), (0, 0), 1.3)
    render = 0.5 + 0.06 * pattern / pattern.std()
    left = np.arange(big) < big // 2
    facing = np.zeros((big, big, 4), np.float32)
    facing[..., 0] = 1
    facing[:, left, 1], facing[:, ~left, 2] = 1, 1
    photo = render + np.where(left, step, 0)[None] + rng.normal(0, 0.004, render.shape)
    cut = np.s_[pad:pad + size, pad:pad + size]
    return render, facing, cut, photo


def test_a_step_of_light_between_two_faces_does_not_hide_the_pattern():
    pytest.importorskip("cv2")
    for seed in range(5):
        render, facing, cut, photo = light_window(np.random.RandomState(seed))
        known = np.ones(render[cut].shape, bool)
        plain = np.corrcoef(render[cut].ravel(), photo[cut].ravel())[0, 1]
        assert plain < posed.NEAR_NCC_MAX and posed.under_light(render[cut], photo, facing[cut], known, 2.0) > 0.95


def test_a_pattern_an_outline_or_a_shift_the_picture_lacks_is_not_found_under_the_light():
    pytest.importorskip("cv2")
    for seed in range(5):
        rng = np.random.RandomState(seed)
        render, facing, cut, photo = light_window(rng)
        known = np.ones(render[cut].shape, bool)
        other = light_window(np.random.RandomState(100 + seed))[3]
        assert posed.under_light(render[cut], other, facing[cut], known, 2.0) < posed.NEAR_NCC_MAX  # another print
        assert posed.under_light(render[cut], np.roll(photo, 6, 0), facing[cut], known, 2.0) < posed.NEAR_NCC_MAX  # the print moved further than the reach
        part = photo.copy()
        part[14:] = 0.95  # the part the model has here ends in the picture, which shows a white floor
        assert posed.under_light(render[cut], part, facing[cut], known, 2.0) < posed.NEAR_NCC_MAX


def test_a_window_without_a_pattern_of_its_own_or_with_a_guessed_background_is_left_to_the_plain_comparison():
    pytest.importorskip("cv2")
    render, facing, cut, photo = light_window(np.random.RandomState(0))
    known = np.ones(render[cut].shape, bool)
    assert posed.under_light(np.full_like(render[cut], 0.5), photo, facing[cut], known, 2.0) == -1
    known[:, 8:] = False
    assert posed.under_light(render[cut], photo, facing[cut], known, 2.0) == -1


def test_a_point_is_seen_against_the_four_pixel_centres_around_it():
    """A slanted plane is seen everywhere, and a point behind a nearer plate is seen only within a pixel of the plate's edge."""
    cam = raster.Camera(np.array([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]]), np.eye(3), np.zeros(3), (64, 64))
    rng = np.random.RandomState(0)
    u, v = rng.uniform(4, 60, (2, 4000))
    ys, xs = np.mgrid[0:64, 0:64] + 0.5

    def points(depth):
        return np.stack([(u - 32) / 100 * depth, (v - 32) / 100 * depth, depth], 1)

    normal = np.array([-0.98, 0.0, 0.2])  # a steep plane: the depth changes much within a pixel
    normal /= np.linalg.norm(normal)
    ray = lambda x, y: (np.stack([(x - 32) / 100, (y - 32) / 100, np.ones_like(x)], -1) @ normal)
    offset = 1.0 * normal[2] * 1.0
    keep = ray(u, v) > 0.02
    grid = np.where(ray(xs, ys) > 0.01, offset / np.where(ray(xs, ys) > 0.01, ray(xs, ys), 1), np.inf)
    p = points(np.where(keep, offset / np.where(keep, ray(u, v), 1), 1.0))
    assert evidence.visible_from(p[keep], np.tile(normal, (keep.sum(), 1)), cam, grid, 1e-6)[0].all()
    plate = np.where(xs < 30, 1.0, np.inf)  # covers the pixels left of column 30
    seen = evidence.visible_from(points(np.full(len(u), 1.1)), np.tile([0, 0, -1.0], (len(u), 1)), cam, plate, 1e-6)[0]
    assert seen[u > 30].all() and not seen[u < 29.4].any()


def test_the_visible_area_does_not_depend_on_the_step_of_the_samples(right):
    _, result, _ = right
    st, o = result["_internal"]["study"], result["_internal"]["study"].vs.scan
    ps = result["_internal"]["measurement"].placed.scene_in_scan()
    edge = result["_internal"]["surface"].E.edge
    ground = float(np.median(o.points @ o.up - o.height))
    areas = []
    for factor in (0.25, 0.5, 1.0):
        p, n, _ = evidence.model_samples(ps, factor * edge)
        seen = evidence.outside(ps, p, n, o.up, o.size_m, evidence.SLACK_EDGES * edge, WORKERS) & (p @ o.up - ground > o.margin_m)
        areas.append(seen.sum() * (factor * edge) ** 2)
    assert areas[0] == pytest.approx(areas[1], rel=0.01) and areas[2] == pytest.approx(areas[1], rel=0.01), areas


def test_the_result_line_states_the_smallest_provable_defect_and_the_accepted_size_error(right):
    folder, result, es = right
    line = check._finish(folder, list(es.values()), None)["result"]
    assert line.startswith("passed") and "smallest provable defect" in line, line
    assert f"size error of up to {result['surface']['smallest_provable_defect']['size_error_mm']:.1f} mm" in line
    assert f"{result['surface']['smallest_provable_defect']['offset_mm']:.1f} mm off the surface" in line


# ---------------------------------------------------------------- unit tests of the surface comparison

def plane_samples(n_dir, spacing, half, tilt_origin=np.zeros(3)):
    """Points and unit normals on a square plane with normal `n_dir`, `spacing` apart."""
    n_dir = np.asarray(n_dir, float) / np.linalg.norm(n_dir)
    a = np.cross(n_dir, [1.0, 0, 0] if abs(n_dir[0]) < 0.8 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n_dir, a)
    g = np.arange(-half, half + 1e-9, spacing)
    u, v = np.meshgrid(g, g)
    return tilt_origin + u.reshape(-1, 1) * a + v.reshape(-1, 1) * b, np.tile(n_dir, (u.size, 1))


def test_the_surface_distance_is_to_the_plane_of_a_sample_beside_the_point_else_to_the_nearest_sample():
    q, n = plane_samples([0, 0, 1], 0.004, 0.04)
    d = evidence.surface_distance(np.array([[0.0013, 0.0021, 0.0007], [0.0, 0.0, -0.002]]), q, n, 0.004)
    assert d == pytest.approx([0.0007, 0.002], abs=1e-9)
    tilted, tn = plane_samples([0.5, 0.0, 0.8], 0.006, 0.05)  # sparse samples of a sloped plane: the plane's distance, not the nearest sample's
    p = tilted[len(tilted) // 2 + 3] + tn[0] * 0.0005 + np.array([0.0025, 0.0, -0.0016])
    assert evidence.surface_distance(p[None], tilted, tn, 0.006)[0] == pytest.approx(abs((p - tilted[0]) @ tn[0]), abs=1e-6)
    far = np.array([[0.2, 0.0, 0.001]])  # beyond the samples' reach sideways: the distance to the nearest sample
    assert evidence.surface_distance(far, q, n, 0.004)[0] == pytest.approx(np.linalg.norm(far[0] - q[np.argmin(np.linalg.norm(q - far[0], axis=1))]))


def test_a_layer_is_the_median_height_of_the_nearest_layer_that_faces_the_same_way():
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.01, 0.01, (4000, 2))
    top = np.c_[xy, 0.0042 + rng.normal(0, 0.0002, 4000)]
    inner = np.c_[xy, -0.003 + rng.normal(0, 0.0002, 4000)]
    pts = np.concatenate([top, inner])
    nrm = np.concatenate([np.tile([0, 0, 1.0], (4000, 1)), np.tile([0, 0, -1.0], (4000, 1))])  # the inner layer faces the other way
    tree = cKDTree(pts)
    edge = 0.003
    out = evidence._layer(tree, pts, nrm, np.array([[0.0, 0, 0], [0.5, 0, 0], [0.0, 0.0, 0.001]]), np.tile([0, 0, 1.0], (3, 1)), edge, 2 * edge)
    assert out[0] == pytest.approx(0.0042, abs=1e-4) and np.isnan(out[1]) and out[2] == pytest.approx(0.0032, abs=1e-4)


def test_the_area_of_a_tilted_plane_is_the_sum_of_the_areas_of_its_elements():
    for direction in ([0, 0, 1], [0.6, 0.3, 0.74], [0.5, -0.5, 0.7]):
        p, n = plane_samples(direction, 0.0004, 0.12)
        edge = 0.004
        q, m, _, _ = evidence._voxels(p, n, edge)
        area = edge ** 2 / np.abs(m).sum(1)
        assert area.sum() == pytest.approx(0.24 ** 2, rel=0.05), (direction, area.sum())


def test_model_samples_are_even_by_area_and_the_same_every_time():
    v, t = grid_box((0, 0, 0), (0.1, 0.06, 0.04))
    sc = raster.Scene.from_parts([("a", v, t, False), ("b", *grid_box((0.2, 0, 0), (0.22, 0.02, 0.02)), True)])
    p1, n1, k1 = evidence.model_samples(sc, 0.002)
    p2, n2, k2 = evidence.model_samples(sc, 0.002)
    assert np.array_equal(p1, p2) and np.array_equal(n1, n2) and np.array_equal(k1, k2) and (k1 == 0).all()
    area = 2 * (0.1 * 0.06 + 0.1 * 0.04 + 0.06 * 0.04)
    assert len(p1) * 0.002 ** 2 == pytest.approx(area, rel=0.02)
    top = p1[n1[:, 2] > 0.9]
    assert len(top) * 0.002 ** 2 == pytest.approx(0.1 * 0.06, rel=0.05) and top[:, 2].max() < 0.04 + 1e-9
    clear_p, _, clear_k = evidence.model_samples(sc, 0.002, opaque=False)
    assert len(clear_p) > 0 and (clear_k == 1).all() and clear_p[:, 0].min() >= 0.2 - 1e-9


def test_a_patch_is_seen_through_when_the_pictures_show_the_pattern_of_the_surface_behind_it():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(5)
    tex = ndimage.gaussian_filter(rng.random((200, 200)), 2.0)
    tex = (tex - tex.min()) / np.ptp(tex) * 0.7 + 0.15
    over = ndimage.gaussian_filter(np.random.default_rng(6).random((200, 200)), 2.0)
    over = (over - over.min()) / np.ptp(over) * 0.7 + 0.15

    def lookup(img, x, y, half):  # the texture covers a square of side 2 * half, nearest neighbour
        i = np.clip(((x + half) / (2 * half) * 199).round().astype(int), 0, 199)
        j = np.clip(((y + half) / (2 * half) * 199).round().astype(int), 0, 199)
        return img[j, i]

    box_lo, box_hi, height = np.array([-0.03, -0.03]), np.array([0.03, 0.03]), 0.02
    v, t = grid_box((*box_lo, height - 0.002), (*box_hi, height), step=0.004)
    model = raster.Scene.from_parts([("box", v, t, False)])
    cams, grays, depth = [], {False: [], True: []}, []
    for k in range(8):
        az, el = np.radians(45 * k), np.radians(65)
        eye = 0.5 * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        z = -eye / np.linalg.norm(eye)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        cam = raster.Camera(np.array([[900.0, 0, 200], [0, 900.0, 200], [0, 0, 1]]), R, -R @ eye, (400, 400))
        cams.append(cam)
        depth.append(raster.render_ids(model, cam)[0])
        uu, vv = np.meshgrid(np.arange(400) + 0.5, np.arange(400) + 0.5)
        ray = cam.backproject(uu.ravel(), vv.ravel(), np.ones(uu.size)) - eye
        for box_shown in (False, True):
            s_box = (height - eye[2]) / ray[:, 2]
            hit = eye + ray * s_box[:, None]
            on_box = box_shown & np.all((hit[:, :2] > box_lo) & (hit[:, :2] < box_hi), axis=1)
            s_floor = -eye[2] / ray[:, 2]
            floor = eye + ray * s_floor[:, None]
            g = np.where(on_box, lookup(over, hit[:, 0], hit[:, 1], 0.06), lookup(tex, floor[:, 0], floor[:, 1], 0.12))
            grays[box_shown].append(g.reshape(400, 400).astype(np.float32))
    fx, fy = np.meshgrid(np.arange(-0.12, 0.1201, 0.003), np.arange(-0.12, 0.1201, 0.003))
    E = SimpleNamespace(p=np.c_[fx.ravel(), fy.ravel(), np.zeros(fx.size)], n=np.tile([0, 0, 1.0], (fx.size, 1)), area=np.full(fx.size, 0.003 ** 2), edge=0.003)
    p, n, _ = evidence.model_samples(model, 0.0015)
    top = np.nonzero(n[:, 2] > 0.9)[0]
    centre = p.mean(0)
    bins = [posed.bin_of(c.centre, centre, posed.floor_axes(np.array([0, 0, 1.0]))) for c in cams]
    for box_shown, expected in ((False, True), (True, False)):
        told = evidence.seen_through(cams, grays[box_shown], depth, bins, p, n, [top], E, 0.001, 0.0003, 1)
        assert told == [expected], box_shown


# ---------------------------------------------------------------- alignment with a floor that is wrong

def test_a_box_whose_floor_is_8_mm_off_is_still_a_tie_between_its_two_turns():
    verts, tris = grid_box((-0.05, -0.04, 0.0), (0.05, 0.04, 0.06))
    samples, normals = align.asset_samples([(verts, tris)])
    up = np.array([0.0, 0.0, 1.0])
    pts, nrm = scan_of(samples, normals, np.eye(3), np.array([0.3, 0.1, 0.0]), normals @ up > -0.2)
    res = align.align(samples, normals, pts, nrm, None, up, 0.14, 0.008)
    assert res["ties"] and any("ambiguous" in p for p in align.judge(res, 0.0014))


# ---------------------------------------------------------------- random wrong models against the stated size

ADV_STEP, ADV_MARGIN = 0.0006, 0.0021


def _faces(boxes):
    """Points and normals of the outside surface of a union of boxes, above the floor margin, `ADV_STEP` apart."""
    pts, nrm = [], []
    for k, (lo, hi) in boxes.items():
        for a in range(3):
            b, c = [i for i in range(3) if i != a]
            gb, gc = np.arange(lo[b] + ADV_STEP / 2, hi[b], ADV_STEP), np.arange(lo[c] + ADV_STEP / 2, hi[c], ADV_STEP)
            if not len(gb) or not len(gc):
                continue
            B, C = np.meshgrid(gb, gc, indexing="ij")
            for side in (0, 1):
                q = np.zeros((B.size, 3))
                q[:, a], q[:, b], q[:, c] = hi[a] if side else lo[a], B.ravel(), C.ravel()
                inner = np.zeros(len(q), bool)
                for k2, (l2, h2) in boxes.items():
                    if k2 != k:
                        inner |= inside(q, l2, h2, -1e-4)
                q = q[~inner & (q[:, 2] > ADV_MARGIN)]
                pts.append(q)
                nrm.append(np.tile(np.eye(3)[a] * (1 if side else -1), (len(q), 1)))
    return np.concatenate(pts), np.concatenate(nrm)


def _widest(P, N, Q, M, offset):
    """The widest disk of the surface (P, N) that lies farther than `offset` from the surface (Q, M), in millimetres."""
    from scipy.spatial import cKDTree
    far = evidence.surface_distance(P, Q, M, ADV_STEP) > offset
    best = 0.0
    for a in range(3):
        for sign in (1, -1):
            sel = far & (N[:, a] * sign > 0.5)
            if not sel.any():
                continue
            q = P[sel]
            tree = cKDTree(q)
            sub = q[:: max(1, len(q) // 400)]
            for r in np.arange(0.001, 0.03, 0.0005):
                count = np.array([len(x) for x in tree.query_ball_point(sub, r)])
                if (count >= 0.92 * np.pi * r * r / ADV_STEP ** 2).any():
                    best = max(best, 2 * r * 1e3)
                else:
                    break
    return best


def defect_width_mm(boxes, offset_mm) -> float:
    """The widest patch on which the model's outside surface and the true object's differ by more than `offset_mm`, either way."""
    true = _faces(true_boxes("right"))
    model = _faces(boxes)
    return max(_widest(*true, *model, offset_mm * 1e-3), _widest(*model, *true, offset_mm * 1e-3))


def adversary(i: int):
    """(kind, boxes, clear parts) of the i-th wrong model: a fixed seed per index, ten kinds in turn; i >= 100 is a genuine clear cover."""
    boxes = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in true_boxes("right").items()}
    if i >= 100:
        j = i - 100
        g = [0.0, 0.0005, 0.002, 0.004][j % 4]
        lo, hi = ((-0.05, -0.041 - g, 0.0), (0.05, -0.04 - g, 0.05))
        boxes["cover"] = (np.array(lo), np.array(hi))
        return "cover", boxes, ["cover"]
    rng = np.random.default_rng(1000 + i)
    kind = ["add", "remove", "shift", "scale", "add", "shrink", "clear_add", "clear_swap", "float", "clear_part"][i % 10]
    names = [k for k in boxes if k != "body"]
    clear = []

    def newbox(gap=0.0):
        w1, w2 = np.exp(rng.uniform(np.log(0.003), np.log(0.022), 2))
        h = float(np.exp(rng.uniform(np.log(0.0006), np.log(0.012))))
        face = rng.integers(4)
        if face == 0:
            c = [rng.uniform(-0.045, 0.045), rng.uniform(-0.035, 0.035)]
            return np.array([c[0] - w1 / 2, c[1] - w2 / 2, 0.06 + gap]), np.array([c[0] + w1 / 2, c[1] + w2 / 2, 0.06 + gap + h])
        if face == 1:
            c = [rng.uniform(-0.045, 0.045), rng.uniform(0.012, 0.05)]
            return np.array([c[0] - w1 / 2, -0.04 - gap - h, c[1] - w2 / 2]), np.array([c[0] + w1 / 2, -0.04 - gap, c[1] + w2 / 2])
        if face == 2:
            c = [rng.uniform(-0.03, 0.03), rng.uniform(0.04, 0.055)]
            return np.array([-0.05 - gap - h, c[0] - w1 / 2, c[1] - w2 / 2]), np.array([-0.05 - gap, c[0] + w1 / 2, c[1] + w2 / 2])
        c = [rng.uniform(-0.045, 0.045), rng.uniform(0.045, 0.052)]
        return np.array([c[0] - w1 / 2, 0.04 + gap, c[1] - w2 / 2]), np.array([c[0] + w1 / 2, 0.04 + gap + h, c[1] + w2 / 2])

    if kind in ("add", "clear_add"):
        boxes["new"] = newbox()
        clear = ["new"] if kind == "clear_add" else []
    elif kind == "float":
        boxes["new"] = newbox(float(rng.uniform(0.004, 0.03)))
        clear = ["new"] if rng.random() < 0.5 else []
    elif kind == "remove":
        del boxes[names[rng.integers(len(names))]]
    elif kind == "shift":
        k = names[rng.integers(len(names))]
        v = rng.normal(size=3)
        v *= np.exp(rng.uniform(np.log(0.0006), np.log(0.009))) / np.linalg.norm(v)
        boxes[k] = (boxes[k][0] + v, boxes[k][1] + v)
    elif kind == "scale":
        if rng.random() < 0.5:
            f, a = 1 + rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(0.01), np.log(0.08))), int(rng.integers(3))
            v = np.ones(3)
            v[a] = f
            boxes = {k: (lo * v, hi * v) for k, (lo, hi) in boxes.items()}
        else:
            k, f = names[rng.integers(len(names))], rng.uniform(0.4, 1.8)
            c = (boxes[k][0] + boxes[k][1]) / 2
            boxes[k] = (c + (boxes[k][0] - c) * f, c + (boxes[k][1] - c) * f)
    elif kind == "shrink":
        k = (names + ["body"])[rng.integers(len(names) + 1)]
        a, side = int(rng.integers(3)), int(rng.integers(2))
        lo, hi = boxes[k][0].copy(), boxes[k][1].copy()
        cut = min(float(np.exp(rng.uniform(np.log(0.0008), np.log(0.02)))), 0.9 * (hi[a] - lo[a]))
        if side:
            hi[a] -= cut
        else:
            lo[a] += cut
        boxes[k] = (lo, hi)
    elif kind == "clear_part":
        clear = [names[rng.integers(len(names))]]
    else:  # clear_swap: a part removed and a clear sheet put where its surface was
        k = names[rng.integers(len(names))]
        lo, hi = boxes.pop(k)
        a = int(np.argmin(hi - lo))
        sign = np.sign((lo + hi)[a]) or 1
        ls, hs = lo.copy(), hi.copy()
        if sign > 0:
            ls[a] = hi[a] - 0.001
        else:
            hs[a] = lo[a] + 0.001
        boxes["sheet"] = (ls, hs)
        clear = ["sheet"]
    return kind, boxes, clear


@pytest.mark.slow
@pytest.mark.parametrize("index", [*range(10), 100, 103])
def test_every_wrong_model_is_judged_as_the_stated_smallest_provable_defect_says(tmp_path, world, index):
    kind, boxes, clear = adversary(index)
    parts = {k: grid_box(*b) for k, b in boxes.items()}
    folder = make_asset(tmp_path, world, "right", parts=parts, views_edit=declare_see_through(*clear) if clear else None)
    for c in clear:
        set_alpha(folder, c, 0.3)
    result = analyse(folder)
    es = entries(folder, result)
    state = statuses(es)
    if kind == "cover":  # a genuine clear cover: nothing fails, and only a person can accept it
        assert "fail" not in state.values() and state["view_clear"] == "not_run", state
        return
    stated = result["surface"]["smallest_provable_defect"]
    width = defect_width_mm({k: b for k, b in boxes.items() if k not in clear}, stated["offset_mm"])
    if clear:
        assert state["view_clear"] == "not_run" and not check._finish(folder, list(es.values()), None)["passed"]
    elif width >= stated["patch_mm"]:
        assert not_passed(es), (kind, width, stated, state)


# ---------------------------------------------------------------- refusals and wording

def _corrupt_vertex(folder: Path) -> None:
    obj = folder / "build" / "meshes" / "body.obj"
    obj.write_text(obj.read_text().replace("v ", "v nan ", 1))


@pytest.mark.parametrize("edit,named", [
    (lambda x, folder: x.replace("<body name='a'>", "<body name='a' pos='0 nan 0'>"), "<body name='a'> pos"),
    (lambda x, folder: x.replace('group="0"/>', 'group="0" pos="inf 0 0"/>', 1), "<geom name='v_body'> pos"),
    (lambda x, folder: x.replace("<geom ", '<geom rgba="1 1 nan 1" ', 1), "rgba"),
    (lambda x, folder: x.replace('.obj"/>', '.obj" scale="1 1 inf"/>', 1), "scale"),
    (lambda x, folder: _corrupt_vertex(folder) or x, "a vertex of body.obj")])
def test_the_scene_refuses_a_number_that_is_not_finite_and_names_the_element(tmp_path, edit, named):
    folder = tmp_path / "n"
    write_asset(folder, {"body": grid_box((-0.05, -0.04, 0), (0.05, 0.04, 0.06))}, texture(mark=True, stripe=False))
    path = folder / "build" / "asset.xml"
    path.write_text(edit(path.read_text(), folder))
    with pytest.raises(scenemod.SceneError, match="is not a finite number") as err:
        scenemod.load(folder)
    assert named in str(err.value)


def test_a_direction_to_photograph_from_is_left_out_when_the_normals_cancel_and_has_its_frame_otherwise():
    up = np.array([0.0, 0.0, 1.0])
    assert vc.photograph_from(np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]]), np.zeros(3), up) is None
    d = vc.photograph_from(np.tile([0.0, 0.6, 0.8], (5, 1)), np.zeros(3), up)
    assert d["elevation_deg"] == pytest.approx(np.degrees(np.arcsin(0.8))) and abs(d["azimuth_deg"]) <= 180
    assert "azimuth_zero_asset" in vc.PHOTOGRAPH_FRAME or "zero along" in vc.PHOTOGRAPH_FRAME


def test_a_share_is_not_rounded_to_the_limit_it_is_under():
    assert vc._share_text(0.246, 0.25) == "24.6 %" and vc._share_text(0.2499, 0.25) == "24.99 %" and vc._share_text(0.1, 0.25) == "10 %"
    assert vc._share_text(0.25, 0.25) == "25 %" and vc._share_text(0.0504, 0.05) == "5.04 %"


# ---------------------------------------------------------------- the floor behind the model comes from the pictures

BUSY_SQUARE = 0.008  # metres: the floor is printed with random grey squares of this edge round the object, plain beyond
BUSY_HALF = 0.24


def busy_floor_scene(sc: raster.Scene, pole=None) -> raster.Scene:
    """The object on a floor of random grey squares; `pole` = (low, high) corners of a dark box standing on it."""
    rng = np.random.default_rng(5)
    n = int(round(2 * BUSY_HALF / BUSY_SQUARE))
    g = np.linspace(-BUSY_HALF, BUSY_HALF, n + 1)
    gx, gy = np.meshgrid(g, g)
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]).ravel()
    tris = np.concatenate([np.c_[i, i + 1, i + n + 2], np.c_[i, i + n + 2, i + n + 1]])
    grey = np.tile(rng.uniform(0.08, 0.95, n * n), 2)
    rim = [(-2, -2, -BUSY_HALF, 2), (BUSY_HALF, -2, 2, 2), (-BUSY_HALF, -2, BUSY_HALF, -BUSY_HALF), (-BUSY_HALF, BUSY_HALF, BUSY_HALF, 2)]
    for x0, y0, x1, y1 in rim:
        k = len(verts)
        verts = np.concatenate([verts, [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]])
        tris = np.concatenate([tris, [[k, k + 1, k + 2], [k, k + 2, k + 3]]])
        grey = np.concatenate([grey, [0.42, 0.42]])
    names, part, opaque = list(sc.names), [sc.part], list(sc.opaque)
    colour = [sc.colour]
    vs, ts = [sc.vertices], [sc.triangles]
    off = len(sc.vertices)
    vs.append(verts)
    ts.append(tris + off)
    part.append(np.full(len(tris), len(names), np.int16))
    names.append("floor")
    opaque.append(True)
    colour.append(np.repeat(grey[:, None], 3, 1))
    off += len(verts)
    if pole is not None:
        pv, pt = grid_box(*pole, step=0.01)
        vs.append(pv)
        ts.append(pt + off)
        part.append(np.full(len(pt), len(names), np.int16))
        names.append("pole")
        opaque.append(True)
        colour.append(np.full((len(pt), 3), 0.03))
    return raster.Scene(np.concatenate(vs), np.concatenate(ts), np.concatenate(part), names, np.array(opaque), np.concatenate(colour))


def grey_of(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0].astype(np.float32) / 255


@pytest.fixture(scope="module")
def busy_world(tmp_path_factory, world):
    """The pictures of the true object on the busy floor, with the plain-floor world's scans."""
    pytest.importorskip("cv2")
    root = tmp_path_factory.mktemp("busy_world")
    floor_scene = busy_floor_scene(scenemod.load(world["root"] / "truth"))
    (root / "images").mkdir()
    for i, c in enumerate(world["cams"]):
        png.write_rgb(root / "images" / f"{c['id']}.png", photograph(floor_scene, c, 100 + i))
    for name in ("scan_a", "scan_b"):
        shutil.copy(world["root"] / f"{name}.npz", root / f"{name}.npz")
    return {"root": root, "cams": world["cams"]}


class FloorPictures:
    """Pictures of the object (and, when given, a part the model lacks) on the busy floor from every second camera, in the asset frame
    where the floor is the plane z = 0."""

    def __init__(self, world, pole=None, count=36):
        self.model = scenemod.load(world["root"] / "truth")
        scene = busy_floor_scene(self.model, pole)
        self.specs = world["cams"][:CAMERAS][::2][:count]
        k = np.array([[FOCAL, 0, IMG[0] / 2], [0, FOCAL, IMG[1] / 2], [0, 0, 1.0]])
        self.cams = [raster.Camera(k, c["r_asset"], c["t_asset"], IMG) for c in self.specs]
        self.gray = [grey_of(photograph(scene, c, 300 + i)) for i, c in enumerate(self.specs)]
        self.pole_scene = scene
        self.rend = posed.render_all(self.model, self.cams, 1)
        self.size = 0.15
        self.cell = self.size * posed.CELL_REL

    def pictures(self, gray=None, ignore=None):
        return [posed.Picture(f"p{i}", g, c, i % 2, None) for i, (g, c) in enumerate(zip(gray or self.gray, self.cams))]

    def build(self, gray=None, hide=None, up=(0.0, 0.0, 1.0), offset=0.0):
        return floorbg.build(self.pictures(gray), self.rend, np.array(up), offset, self.model.vertices, self.size, self.cell, posed.pmap, 1,
                             hide, 0.004 if hide is not None else 0.0)


@pytest.fixture(scope="module")
def floor_pictures(world):
    pytest.importorskip("cv2")
    return FloorPictures(world)


def texel_centres(fl) -> np.ndarray:
    """(ny, nx, 3) world positions of the floor texels' centres."""
    ny, nx = fl.shape
    u, v = np.meshgrid(fl.origin[0] + (np.arange(nx) + 0.5) * fl.texel, fl.origin[1] + (np.arange(ny) + 0.5) * fl.texel)
    return u[..., None] * fl.axes[0] + v[..., None] * fl.axes[1] + fl.offset * fl.up


def outside_the_model(fp: FloorPictures, k: int, grow: int = 6) -> np.ndarray:
    import cv2
    s = (fp.rend[k][1] >= 0).astype(np.uint8)
    return cv2.dilate(s, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) == 0


def test_the_floor_drawn_behind_the_model_is_the_floor_the_picture_shows(floor_pictures):
    fp = floor_pictures
    fl = fp.build()
    assert fl is not None and fl.stats["agreeing"] > 0.5 * fl.stats["texels"]
    lum = fp.model.colour @ posed.LUM
    new, old = [], []
    for k in (0, 7, 13, 22, 31):
        bg = fl.background(k, fp.cams[k], IMG)
        _, drawn, *_ = posed.flat_render(lum, fp.gray[k], fp.cams[k], *fp.rend[k], fp.cell, bg)
        _, guess, *_ = posed.flat_render(lum, fp.gray[k], fp.cams[k], *fp.rend[k], fp.cell, None)
        sel = bg[1] & outside_the_model(fp, k)
        assert sel.sum() > 5000
        new.append(np.abs(drawn - fp.gray[k])[sel].mean())
        old.append(np.abs(guess - fp.gray[k])[sel].mean())
    assert max(new) < 0.05 and np.mean(new) < 0.5 * np.mean(old), (new, old)


def test_a_picture_is_not_compared_with_a_background_made_from_itself(floor_pictures):
    """A dark disc painted into one picture outside the model (a part that only this picture shows) is not in the floor drawn for it."""
    import cv2
    fp = floor_pictures
    k = 4
    painted = [g.copy() for g in fp.gray]
    cv2.circle(painted[k], (330, 220), 18, 0.0, -1)
    fl = fp.build(painted)
    bg, valid, _ = fl.background(k, fp.cams[k], IMG)
    disc = np.zeros(IMG[::-1], np.uint8)
    cv2.circle(disc, (330, 220), 18, 1, -1)
    sel = (disc > 0) & valid
    assert sel.sum() > 400
    assert np.abs(bg - fp.gray[k])[sel].mean() < 0.15 and bg[sel].mean() > 0.2  # the floor under the disc, not the disc (0)
    assert np.abs(bg - fp.gray[k])[sel].mean() < np.abs(painted[k] - fp.gray[k])[sel].mean()


def test_texels_the_pictures_disagree_on_are_not_drawn(floor_pictures):
    """A shadow-like patch at one place on the floor that every second picture paints dark and the others bright: the pictures disagree."""
    import cv2
    fp = floor_pictures
    painted = [g.copy() for g in fp.gray]
    square = np.array([[0.07, -0.10, 0], [0.12, -0.10, 0], [0.12, -0.05, 0], [0.07, -0.05, 0]])
    for k, (g, cam) in enumerate(zip(painted, fp.cams)):
        u, v, _ = cam.project(square)
        cv2.fillConvexPoly(g, np.stack([u - 0.5, v - 0.5], 1).round().astype(np.int32), 0.02 if k % 2 else 0.98)
    fl = fp.build(painted)
    X = texel_centres(fl)
    gx, gy = X[..., 0], X[..., 1]
    inside = (gx > 0.075) & (gx < 0.115) & (gy > -0.095) & (gy < -0.055)
    use = fl.usable.reshape(fl.shape)
    assert inside.sum() > 1000 and use[inside].mean() < 0.1 and use[~inside & (np.abs(gx) < 0.2) & (np.abs(gy) < 0.2)].mean() > 0.6


def test_every_picture_is_drawn_at_its_own_exposure(floor_pictures):
    fp = floor_pictures
    rng = np.random.default_rng(3)
    gains, levels = rng.uniform(0.7, 1.3, len(fp.gray)), rng.uniform(-0.1, 0.1, len(fp.gray))
    fl = fp.build([np.clip(g * a + b, 0, 1).astype(np.float32) for g, a, b in zip(fp.gray, gains, levels)])
    lum = fp.model.colour @ posed.LUM
    errors = []
    for k in (1, 9, 20, 30):
        bg = fl.background(k, fp.cams[k], IMG)
        sel = bg[1] & outside_the_model(fp, k)
        picture = np.clip(fp.gray[k] * gains[k] + levels[k], 0, 1)
        errors.append(float(np.abs(bg[0] - picture)[sel].mean()))
    assert max(errors) < 0.06, errors


def test_a_floor_no_picture_shows_is_not_built_and_the_render_keeps_the_picture_background(floor_pictures):
    fp = floor_pictures
    assert fp.build(up=(0.0, 0.0, 1.0), offset=-5.0) is None
    lum = fp.model.colour @ posed.LUM
    k = 3
    nothing = (np.zeros(IMG[::-1], np.float32), np.zeros(IMG[::-1], bool))
    a = posed.flat_render(lum, fp.gray[k], fp.cams[k], *fp.rend[k], fp.cell, None)
    b = posed.flat_render(lum, fp.gray[k], fp.cams[k], *fp.rend[k], fp.cell, nothing)
    assert np.array_equal(a[1], b[1])


def test_a_part_the_model_lacks_is_not_drawn_into_the_floor_when_the_scan_shows_it(world):
    """A dark pole stands on the floor beside the model, which has no pole. In every picture the floor drawn where the pole is shows the floor
    behind it, not the pole, and the texels under the pole are not used, because the scan's points of the pole hide them."""
    pole = ((0.075, -0.075, 0.0), (0.087, -0.063, 0.08))
    fp = FloorPictures(world, pole)
    reference = FloorPictures(world)
    pv, pt = grid_box(*pole, step=0.004)
    points, _ = meshgeom.sample_surface(pv, pt, 6000, np.random.default_rng(2))
    first = len(fp.pole_scene.triangles) - len(grid_box(*pole, step=0.01)[1])
    fl = fp.build(hide=points)
    dark, error, seen = 0, [], 0
    for k in range(0, len(fp.cams), 3):
        bg, valid, _ = fl.background(k, fp.cams[k], IMG)
        _, tri = raster.render_ids(fp.pole_scene, fp.cams[k])
        sel = (tri >= first) & valid & outside_the_model(fp, k, 3)
        seen += int(sel.sum())
        dark += int((bg[sel] < 0.08).sum())
        error.append(np.abs(bg - reference.gray[k])[sel].mean() if sel.any() else 0.0)
    assert seen > 1500 and dark < 0.03 * seen and max(error) < 0.2, (seen, dark, error)
    X = texel_centres(fl)
    gx, gy = X[..., 0], X[..., 1]
    foot = (gx > 0.077) & (gx < 0.085) & (gy > -0.073) & (gy < -0.065)
    assert foot.sum() > 50 and not fl.usable.reshape(fl.shape)[foot].any()


@pytest.fixture(scope="module")
def busy_right(tmp_path_factory, busy_world):
    folder = make_asset(tmp_path_factory.mktemp("busy_right"), busy_world, "right", start_error_deg=8.0, start_error_m=(0.012, -0.01, 0.006))
    result = analyse(folder)
    return folder, result, entries(folder, result)


def test_a_right_model_on_a_busy_floor_passes_every_check_with_the_floor_drawn_from_the_pictures(busy_right):
    _, result, es = busy_right
    assert statuses(es) == {"view_alignment": "pass", "view_depth": "pass", "view_position": "pass", "view_extra": "pass",
                            "view_missing": "pass", "view_coverage": "pass", "view_clear": "pass"}, {n: e.get("reason") or e.get("measured") for n, e in es.items() if e["status"] != "pass"}
    fp = result["floor_picture"]
    assert fp["used"] and fp["agreeing"] > 0.5 * fp["texels"]
    assert not any(result["clusters"].values()) and abs(result["alignment"]["scale"] - 1) < 0.01
    assert result["error_floor"]["position"]["T_mm"] < 0.01 * result["scan"]["size_m"] * 1e3


@pytest.fixture(scope="module")
def busy_removed(tmp_path_factory, busy_world):
    parts = true_parts("right")
    for name in ("pad", "knob", "frame_left", "frame_bottom"):
        del parts[name]
    return run_asset(tmp_path_factory, busy_world, "busy_removed", parts=parts)


def test_parts_left_out_of_the_model_are_found_on_a_busy_floor_as_on_a_plain_one(removed, busy_removed):
    (_, plain, pes), (_, busy, bes) = removed, busy_removed
    assert statuses(bes) == statuses(pes) and bes["view_depth"]["status"] == "fail"
    for place in ([0.056, 0.0, 0.009], [0.0, 0.0475, 0.03], [0.054, -0.0275, 0.038], [0.054, 0.0, 0.0225]):
        for result in (plain, busy):
            hit = [c for c in result["surface"]["missing"] if np.all(np.array(c["bbox_asset_mm"]["min"]) - 12 <= np.array(place) * 1e3) and np.all(np.array(place) * 1e3 <= np.array(c["bbox_asset_mm"]["max"]) + 12)]
            assert hit and hit[0]["distance_mm"] > result["surface"]["error_floor"]["T_mm"], place
    for ch in ("position", "extra", "missing"):
        assert len(busy["clusters"][ch]) >= len(plain["clusters"][ch]) or not plain["clusters"][ch], ch


PLATE = ((0.066, -0.03, 0.0), (0.09, 0.03, 0.004))  # a flat plate on the floor in front of the pad: in the model, not in the pictures


@pytest.fixture(scope="module")
def busy_plated(tmp_path_factory, world, busy_world):
    parts = true_parts("right")
    parts["plate"] = grid_box(*PLATE)
    return run_asset(tmp_path_factory, world, "plain_plated", parts=parts), run_asset(tmp_path_factory, busy_world, "busy_plated", parts=parts)


def test_a_plate_the_model_has_and_the_pictures_lack_is_not_passed_on_a_busy_floor(busy_plated):
    (_, plain, pes), (_, busy, bes) = busy_plated
    assert not_passed(pes) and not_passed(bes)
    assert all(bes[n]["status"] == "fail" for n, e in pes.items() if e["status"] == "fail"), (statuses(pes), statuses(bes))
    place = np.mean(PLATE, axis=0)
    for result, es in ((plain, pes), (busy, bes)):
        assert near(result["surface"]["extra"] + result["surface"]["unproven"] + result["clusters"]["extra"], place, 0.03), es


def test_the_floor_drawn_for_a_picture_is_the_median_of_the_other_pictures_and_needs_enough_of_them():
    values = np.tile(np.array([0, 1, 2, 3, 10, 11, 12], np.float32), (36, 1))  # every texel: picture k gives the value in column k
    counts, usable = np.full(36, 7), np.ones(36, bool)
    floor = floorbg.Floor(np.array([0.0, 0, 1]), 0.0, np.array([[1.0, 0, 0], [0, 1.0, 0]]), np.array([-0.03, -0.03]), 0.01, (6, 6), values, np.sort(values, axis=1),
                          counts, usable, np.ones(7), np.zeros(7))
    cam = raster.Camera(np.array([[300.0, 0, 100], [0, 300, 75], [0, 0, 1]]), np.diag([1.0, -1, -1]), np.array([0.0, 0, 0.3]), (200, 150))
    for k, others in ((0, 6.5), (3, 6.0), (4, 2.5), (6, 2.5)):  # the median of the six others, never of all seven (which is 3)
        value, valid, _ = floor.background(k, cam, (200, 150))
        assert valid[75, 100] and value[75, 100] == pytest.approx(others)
    assert not floor.background(0, cam, (200, 150))[1][0, 0]  # a ray that meets no texel
    few = floorbg.Floor(floor.up, 0.0, floor.axes, floor.origin, 0.01, (6, 6), values, floor.ordered, np.full(36, floorbg.MIN_VIEWS), usable, np.ones(7), np.zeros(7))
    assert not few.background(0, cam, (200, 150))[1][75, 100]  # self counted among the 5 given: 4 others are too few
    split = floorbg.Floor(floor.up, 0.0, floor.axes, floor.origin, 0.01, (6, 6), values, floor.ordered, counts, np.zeros(36, bool), np.ones(7), np.zeros(7))
    assert not split.background(0, cam, (200, 150))[1].any()
