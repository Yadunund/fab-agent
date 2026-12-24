"""Runs inside Blender: builds the asset from asset.py, validates the contract, bakes textures, exports meshes and a GLB.

    blender --background --factory-startup --python blender_run.py -- ASSET_DIR

Reads ASSET_DIR/asset.json and ASSET_DIR/asset.py (which defines `build(asset)`), writes ASSET_DIR/build/ (the contract is in
docs/sim-assets.md) and `build/blender_report.json`. Exits 0 when the contract holds and 2 when it does not, including when
any step raises: the traceback is then in the report's `errors`.
Cycles runs with at most FAB_BLENDER_THREADS (default 3, at most 6) threads, on the CPU or, with FAB_BLENDER_DEVICE=gpu, on
the GPU through OptiX or else CUDA. The report's `device` names what was used.
"""

import contextlib
import importlib.util
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
NAME_OK = re.compile(r"[A-Za-z0-9_.-]+")
MAX_TEXTURE_PX = 4096
DEFAULT_TEXTURE_PX = 2048
MARGIN_PX = 16
UV_TOL = 1e-4
UV_OVERLAP_MAX = 0.01
UV_OVERLAP_MAX_TRIS = 30000
CONVEX_TOL = 1e-4  # m
GROUND_TOL = 1e-3  # m
SAMPLES = {"emit": 4, "normal": 8, "ao": 64}
MAX_COLLISION_OBJECTS = 64

_spec = importlib.util.spec_from_file_location("fab_simasset_png", HERE / "png.py")
png = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(png)


class ContractError(Exception):
    pass


def threads() -> int:
    try:
        n = int(os.environ.get("FAB_BLENDER_THREADS", "3"))
    except ValueError:
        n = 3
    return max(1, min(6, n))


def select_device(scene, wanted: str) -> dict:
    """Point Cycles at the CPU or at a GPU (OptiX, else CUDA); raises ContractError when `gpu` is asked for and none is there."""
    if wanted == "cpu":
        scene.cycles.device = "CPU"
        return {"requested": "cpu", "type": "CPU", "devices": []}
    if wanted != "gpu":
        raise ContractError(f"FAB_BLENDER_DEVICE must be cpu or gpu, not {wanted!r}")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    tried = []
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
        except (TypeError, RuntimeError) as err:
            tried.append(f"{kind}: {err}")
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if not gpus:
            tried.append(f"{kind}: no device")
            continue
        for d in prefs.devices:
            d.use = d in gpus
        scene.cycles.device = "GPU"
        return {"requested": "gpu", "type": kind, "devices": [d.name for d in gpus]}
    raise ContractError("FAB_BLENDER_DEVICE=gpu, but Blender finds neither an OptiX nor a CUDA device (" + "; ".join(tried)
                        + "); use FAB_BLENDER_DEVICE=cpu or leave it unset")


def world_vertices(obj) -> np.ndarray:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    try:
        v = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        m = np.array(obj.matrix_world)
        return v @ m[:3, :3].T + m[:3, 3]
    finally:
        ev.to_mesh_clear()


def world_mesh(obj):
    """(vertices (n,3), triangles (m,3)) of the evaluated object in world coordinates."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        v = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", v)
        t = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", t)
        m = np.array(obj.matrix_world)
        return v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], t.reshape(-1, 3)
    finally:
        ev.to_mesh_clear()


def volume_and_closed(v: np.ndarray, t: np.ndarray):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return abs(vol), bool(len(counts) and (counts == 2).all())


def is_convex(v: np.ndarray, t: np.ndarray) -> bool:
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-12
    n, a = n[keep] / ln[keep, None], a[keep]
    centre = v.mean(axis=0)
    flip = np.einsum("ij,ij->i", n, a - centre) < 0
    n[flip] *= -1
    worst = -np.inf
    for k in range(0, len(n), 256):
        worst = max(worst, float(np.einsum("fvc,fc->fv", v[None] - a[k:k + 256, None], n[k:k + 256]).max()))
    return worst <= CONVEX_TOL


def uv_overlap_fraction(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    layer = mesh.uv_layers[0]
    uv = np.empty(len(mesh.loops) * 2)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("loops", tris)
    tris = tris.reshape(-1, 3)
    if len(tris) > UV_OVERLAP_MAX_TRIS:
        return None
    n = 512
    count = np.zeros((n, n), np.int16)
    for tri in tris:
        p = uv[tri] * n
        lo = np.maximum(np.floor(p.min(axis=0)).astype(int), 0)
        hi = np.minimum(np.ceil(p.max(axis=0)).astype(int) + 1, n)
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-12:
            continue
        w0 = ((p[1, 1] - p[2, 1]) * (xs - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys - p[2, 1])) / d
        w1 = ((p[2, 1] - p[0, 1]) * (xs - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys - p[2, 1])) / d
        inside = (w0 > 1e-9) & (w1 > 1e-9) & (1 - w0 - w1 > 1e-9)
        count[lo[1]:hi[1], lo[0]:hi[0]] += inside
    covered = int((count >= 1).sum())
    return float((count >= 2).sum()) / covered if covered else 0.0


def principled(mat):
    if not mat or not mat.use_nodes:
        return None
    nodes = [n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
    return nodes[0] if len(nodes) == 1 else None


def alpha_of(mat) -> float:
    """The constant Alpha of the material's Principled BSDF (1.0 without one)."""
    pb = principled(mat)
    return 1.0 if pb is None else round(float(pb.inputs["Alpha"].default_value), 6)


def alpha_problem(name, mat):
    """Why the Alpha of the material of visual object `name` cannot be used, or None."""
    sock = principled(mat).inputs["Alpha"]
    if sock.is_linked:
        return (f"{name}: the Principled BSDF's Alpha is linked to a texture or another node; a see-through part takes one "
                "constant: unlink it and set the Alpha value (0 < alpha <= 1)")
    a = alpha_of(mat)
    if not math.isfinite(a) or a <= 0 or a > 1:
        return (f"{name}: Alpha is {a}; it must be greater than 0 and at most 1 (use 1 for an opaque part, and leave a part "
                "that must not be drawn out of the visual collection)")
    return None


def validate(visual, collision, highres, errors, warnings, report):
    scene_objs = [o.name for o in bpy.context.scene.collection.objects]
    if scene_objs:
        errors.append(f"objects outside the collections: {scene_objs}")
    known = {"visual", "collision", "highres"}
    for c in bpy.data.collections:
        if c.name not in known:
            errors.append(f"unknown collection {c.name!r}: only visual, collision and highres are allowed")
    names = [o.name for o in list(visual) + list(collision) + list(highres)]
    if len(set(names)) != len(names):
        errors.append("object names are not unique")
    for o in list(visual) + list(collision) + list(highres):
        if o.type != "MESH":
            errors.append(f"{o.name}: not a mesh")
        if not NAME_OK.fullmatch(o.name):
            errors.append(f"{o.name}: names use letters, digits, '_', '.', '-'")
    if not visual:
        errors.append("the visual collection is empty")
    if not collision:
        errors.append("the collision collection is empty")
    if len(collision) > MAX_COLLISION_OBJECTS:
        errors.append(f"{len(collision)} collision objects: use few and simple ones (at most {MAX_COLLISION_OBJECTS})")
    vis_names = {o.name for o in visual}
    for h in highres:
        if not h.name.endswith("__high") or h.name[:-6] not in vis_names:
            errors.append(f"{h.name}: a highres object is named <visual object>__high")
    for o in visual:
        if o.name.endswith("__high"):
            errors.append(f"{o.name}: names ending in __high belong in highres")
        if o.type != "MESH":
            continue
        if len(o.data.polygons) == 0:
            errors.append(f"{o.name}: no faces")
            continue
        if len(o.data.uv_layers) != 1:
            errors.append(f"{o.name}: needs exactly one UV map, has {len(o.data.uv_layers)}")
        else:
            uv = np.empty(len(o.data.loops) * 2)
            o.data.uv_layers[0].data.foreach_get("uv", uv)
            if uv.min() < -UV_TOL or uv.max() > 1 + UV_TOL:
                errors.append(f"{o.name}: UVs span {uv.min():.3f}..{uv.max():.3f}, they must lie in 0..1")
            frac = uv_overlap_fraction(o)
            if frac is None:
                warnings.append(f"{o.name}: UV overlap not checked (more than {UV_OVERLAP_MAX_TRIS} triangles)")
            elif frac > UV_OVERLAP_MAX:
                errors.append(f"{o.name}: {frac:.1%} of the UV area is covered twice; UV islands must not overlap")
            report["objects"].setdefault(o.name, {})["uv_overlap"] = frac
        slots = [s for s in o.material_slots]
        if len(slots) != 1 or slots[0].material is None:
            errors.append(f"{o.name}: needs exactly one material, has {len(slots)}")
        elif principled(slots[0].material) is None:
            errors.append(f"{o.name}: the material needs nodes and exactly one Principled BSDF")
        else:
            problem = alpha_problem(o.name, slots[0].material)
            if problem:
                errors.append(problem)
            else:
                report["objects"].setdefault(o.name, {})["alpha"] = alpha_of(slots[0].material)
        if "bake_extrusion" in o:
            ext = o["bake_extrusion"]
            if isinstance(ext, bool) or not isinstance(ext, (int, float)) or not math.isfinite(ext) or ext <= 0:
                errors.append(f"{o.name}: bake_extrusion must be a number of metres greater than 0, not {ext!r}")
        px = o.get("texture_px", DEFAULT_TEXTURE_PX)
        if not isinstance(px, (int, float)) or int(px) != px or not 4 <= px <= MAX_TEXTURE_PX:
            errors.append(f"{o.name}: texture_px must be an integer from 4 to {MAX_TEXTURE_PX}")
    for o in collision:
        if o.type != "MESH" or len(o.data.polygons) == 0:
            continue
        v, t = world_mesh(o)
        if not is_convex(v, t):
            errors.append(f"{o.name}: collision meshes must be convex")
    for h in highres:
        if h.type == "MESH" and principled(h.active_material) is None and h.active_material is not None:
            warnings.append(f"{h.name}: material without exactly one Principled BSDF: its colour is baked as given")
        for slot in h.material_slots if h.type == "MESH" else ():
            pb = principled(slot.material)
            if pb is not None and pb.inputs["Alpha"].is_linked:
                errors.append(f"{h.name}: the Alpha of {slot.material.name!r} is linked to a texture or another node, which would "
                              "darken the baked occlusion: unlink it")


def geometry_report(visual, collision, report):
    for group, key in ((visual, "objects"), (collision, "collision")):
        for o in group:
            v, t = world_mesh(o)
            vol, closed = volume_and_closed(v, t)
            report[key].setdefault(o.name, {}).update({
                "min": v.min(axis=0).tolist(), "max": v.max(axis=0).tolist(), "triangles": int(len(t)),
                "volume_m3": vol, "closed": closed})


def select_only(*objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[-1]


@contextlib.contextmanager
def emission_of(materials, input_name):
    """Temporarily route one Principled input into the material output, so a bake reads it unlit."""
    saved = []
    for mat in materials:
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        pb = principled(mat)
        outs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
        if pb is None or not outs:
            continue
        out = next((n for n in outs if n.is_active_output), outs[0])
        em = nt.nodes.new("ShaderNodeEmission")
        sock = pb.inputs[input_name]
        if sock.is_linked:
            nt.links.new(sock.links[0].from_socket, em.inputs["Color"])
        else:
            v = sock.default_value
            em.inputs["Color"].default_value = tuple(v)[:3] + (1.0,) if hasattr(v, "__len__") else (v, v, v, 1.0)
        old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].is_linked else None
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        saved.append((nt, out, em, old))
    try:
        yield
    finally:
        for nt, out, em, old in saved:
            nt.nodes.remove(em)
            if old is not None:
                nt.links.new(old, out.inputs["Surface"])


@contextlib.contextmanager
def opaque_during_bake(materials):
    """Set the constant Alpha of the materials to 1: the ambient occlusion bake weights its result by the surface's alpha, so
    a see-through surface would bake dark. A material may be listed more than once."""
    saved = []
    for mat in dict.fromkeys(materials):
        pb = principled(mat)
        if pb is not None and not pb.inputs["Alpha"].is_linked:
            saved.append((pb.inputs["Alpha"], pb.inputs["Alpha"].default_value))
            pb.inputs["Alpha"].default_value = 1.0
    try:
        yield
    finally:
        for sock, value in saved:
            sock.default_value = value


AO_SCENE_DIAGONAL = 2.0  # m: Cycles' ambient occlusion reads zero on objects a few centimetres across, so it bakes at this size


def ao_scale(target, source) -> float:
    return max(1.0, AO_SCENE_DIAGONAL / max(float(np.linalg.norm(np.array(target.dimensions))), 1e-6))


@contextlib.contextmanager
def ao_scene(target, source, on_self, see_through):
    """Scale the scene up for an AO bake; collision meshes and other bake sources do not occlude; the visual surface
    does not occlude its own bake source; the other visual objects named in `see_through` do not occlude either."""
    k = ao_scale(target, source)
    saved = []
    for o in bpy.data.objects:
        saved.append((o, o.location.copy(), o.scale.copy(), o.hide_render, o.visible_shadow, o.visible_diffuse,
                      o.visible_glossy, o.visible_transmission, o.visible_volume_scatter))
        o.location *= k
        o.scale *= k
        coll = o.users_collection[0].name if o.users_collection else ""
        if coll == "collision" or (coll == "highres" and o is not source):
            o.hide_render = True
        elif o is not target and o.name in see_through:
            o.hide_render = True
    if not on_self:
        for f in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
            setattr(target, f, False)
    bpy.context.view_layer.update()
    try:
        yield
    finally:
        for o, loc, scale, hide, *flags in saved:
            o.location, o.scale, o.hide_render = loc, scale, hide
            (o.visible_shadow, o.visible_diffuse, o.visible_glossy, o.visible_transmission, o.visible_volume_scatter) = flags
        bpy.context.view_layer.update()


def bake(target, source, kind, px, extrusion):
    """Bake one pass of `source` onto the UVs of `target`; returns an (px, px, 3) float array, bottom row first."""
    scene = bpy.context.scene
    img = bpy.data.images.new(f"bake_{target.name}_{kind}", px, px, alpha=False, float_buffer=True, is_data=True)
    mat = target.material_slots[0].material
    nt = mat.node_tree
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    nt.nodes.active = node
    for n in nt.nodes:
        n.select = n is node
    scene.cycles.samples = SAMPLES["ao" if kind == "ao" else "normal" if kind.startswith("normal") else "emit"]
    on_self = source is target
    if on_self:
        select_only(target)
    else:
        select_only(source, target)
    common = dict(margin=MARGIN_PX, margin_type="EXTEND", use_selected_to_active=not on_self, use_clear=True,
                  cage_extrusion=extrusion, max_ray_distance=0.0)
    try:
        see_through = {o.name for o in bpy.data.collections["visual"].all_objects if alpha_of(o.active_material) < 1.0}
        with opaque_during_bake([s.material for s in source.material_slots] + [mat]):
            if kind in ("normal", "normal_object"):
                space = "TANGENT" if kind == "normal" else "OBJECT"
                bpy.ops.object.bake(type="NORMAL", normal_space=space, normal_r="POS_X", normal_g="POS_Y",
                                    normal_b="POS_Z", **common)
            elif kind == "ao":
                with ao_scene(target, source, on_self, see_through):
                    bpy.ops.object.bake(type="AO", **{**common, "cage_extrusion": extrusion * ao_scale(target, source)})
            else:
                with emission_of([s.material for s in source.material_slots], kind):
                    bpy.ops.object.bake(type="EMIT", **common)
            data = np.empty(px * px * 4, dtype=np.float32)
            img.pixels.foreach_get(data)
            return data.reshape(px, px, 4)[:, :, :3].copy()
    finally:
        nt.nodes.remove(node)
        bpy.data.images.remove(img)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_u8(x):
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def bake_extrusion(obj, source) -> float:
    """Ray start distance above the visual surface: 1 % of its diagonal plus how far the bake source rises above it."""
    lo, hi = world_vertices(obj).min(axis=0), world_vertices(obj).max(axis=0)
    slo, shi = world_vertices(source).min(axis=0), world_vertices(source).max(axis=0)
    over = float(max((shi - hi).max(), (lo - slo).max(), 0.0))
    return max(0.01 * float(np.linalg.norm(hi - lo)), 1e-4) + over


def bake_object(obj, highres_by_name, out_dir, report):
    px = int(obj.get("texture_px", DEFAULT_TEXTURE_PX))
    source = highres_by_name.get(obj.name + "__high", obj)
    extrusion = float(obj.get("bake_extrusion", bake_extrusion(obj, source)))
    base = bake(obj, source, "Base Color", px, extrusion)
    normal = bake(obj, source, "normal", px, extrusion)
    normal_object = bake(obj, source, "normal_object", px, extrusion)
    rough = bake(obj, source, "Roughness", px, extrusion)
    metal = bake(obj, source, "Metallic", px, extrusion)
    ao = bake(obj, source, "ao", px, extrusion)
    flip = lambda a: a[::-1]  # Blender stores the bottom row first
    tex = out_dir / "textures"
    png.write_rgb(tex / f"{obj.name}_basecolor.png", to_u8(srgb_encode(flip(base))), srgb=True)
    png.write_rgb(tex / f"{obj.name}_normal.png", to_u8(flip(normal)))
    np.save(tex / f"{obj.name}_normal_object.npy", object_normals(obj, flip(normal_object)))
    orm = np.stack([ao[:, :, 0], rough[:, :, 0], metal[:, :, 0]], axis=2)
    png.write_rgb(tex / f"{obj.name}_orm.png", to_u8(flip(orm)))
    report["objects"].setdefault(obj.name, {}).update({
        "texture_px": px, "bake_source": source.name,
        "mean_basecolor_linear": base.reshape(-1, 3).mean(axis=0).tolist(),
        "mean_normal": normal.reshape(-1, 3).mean(axis=0).tolist(),
        "mean_orm": orm.reshape(-1, 3).mean(axis=0).tolist()})


def object_normals(obj, encoded) -> np.ndarray:
    """int16 (H, W, 3) unit normals in the frame of the exported OBJ (world axes) from a baked object-space map, 32767 = 1."""
    n = encoded * 2.0 - 1.0
    m = np.array(obj.matrix_world.to_3x3())
    n = n @ np.linalg.inv(m)  # the inverse-transpose of M, written for row vectors
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    return np.round(n * 32767).astype(np.int16)


def export_obj(obj, path, with_uv):
    select_only(obj)
    bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, apply_modifiers=True,
                          export_triangulated_mesh=True, export_uv=with_uv, export_normals=with_uv,
                          export_materials=False, forward_axis="Y", up_axis="Z", global_scale=1.0)


def glb_materials(visual, out_dir, alphas):
    """Give each visual object a material that reads the baked PNGs, in the layout the glTF exporter understands.

    `alphas` maps an object's name to its constant alpha; below 1 the material is exported with the glTF alpha mode BLEND."""
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    for o in visual:
        mat = bpy.data.materials.new(f"{o.name}_baked")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(pb.outputs["BSDF"], out.inputs["Surface"])
        alpha = alphas.get(o.name, 1.0)
        if alpha < 1.0:
            pb.inputs["Alpha"].default_value = alpha
            mat.blend_method = "BLEND"  # the glTF exporters of some Blender 4 versions take the alpha mode from this

        def tex(role, space):
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(str(out_dir / "textures" / f"{o.name}_{role}.png"))
            node.image.colorspace_settings.name = space
            return node
        base, norm, orm = tex("basecolor", "sRGB"), tex("normal", "Non-Color"), tex("orm", "Non-Color")
        nt.links.new(base.outputs["Color"], pb.inputs["Base Color"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(norm.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], pb.inputs["Normal"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], pb.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], pb.inputs["Metallic"])
        occ = nt.nodes.new("ShaderNodeGroup")
        occ.node_tree = group
        nt.links.new(sep.outputs["Red"], occ.inputs["Occlusion"])
        o.data.materials.clear()
        o.data.materials.append(mat)


def run(asset_dir: Path, report: dict, finish):
    out_dir = asset_dir / "build"
    for sub in ("meshes", "textures", "renders"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    errors, warnings = report["errors"], report["warnings"]

    asset = json.loads((asset_dir / "asset.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    try:
        report["device"] = select_device(scene, os.environ.get("FAB_BLENDER_DEVICE", "cpu"))
    except ContractError as err:
        errors.append(str(err))
        finish(2)
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads()
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    sys.path.insert(0, str(asset_dir))
    spec = importlib.util.spec_from_file_location("asset_script", asset_dir / "asset.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        module.build(asset)
    except (Exception, SystemExit):
        errors.append("asset.py failed:\n" + traceback.format_exc())
        finish(2)
    bpy.context.view_layer.update()

    colls = {c.name: c for c in bpy.data.collections}
    for need in ("visual", "collision"):
        if need not in colls:
            errors.append(f"collection {need!r} is missing")
    if errors:
        finish(2)
    visual = sorted(colls["visual"].all_objects, key=lambda o: o.name)
    collision = sorted(colls["collision"].all_objects, key=lambda o: o.name)
    highres = sorted(colls["highres"].all_objects, key=lambda o: o.name) if "highres" in colls else []
    validate(visual, collision, highres, errors, warnings, report)
    if errors:
        finish(2)
    geometry_report(visual, collision, report)
    cmin = min(v["min"][2] for v in report["collision"].values())
    if abs(cmin) > GROUND_TOL:
        errors.append(f"the lowest collision point is at z = {cmin:.4f} m: the origin sits on the resting surface")
        finish(2)
    vmin = min(v["min"][2] for v in report["objects"].values())
    if abs(vmin) > 2 * GROUND_TOL:
        warnings.append(f"the lowest visual point is at z = {vmin:.4f} m, not on the resting surface")

    high_by_name = {h.name: h for h in highres}
    for h in highres:
        if not h.material_slots:  # a bake source without a material takes the colour, roughness and metallic of its visual object
            h.data.materials.append(next(o for o in visual if o.name + "__high" == h.name).material_slots[0].material)
    for o in visual:
        bake_object(o, high_by_name, out_dir, report)
    for o in visual:
        export_obj(o, out_dir / "meshes" / f"{o.name}.obj", True)
    for o in collision:
        export_obj(o, out_dir / "meshes" / f"{o.name}.obj", False)

    glb_materials(visual, out_dir, {o.name: report["objects"][o.name].get("alpha", 1.0) for o in visual})
    select_only(*visual)
    bpy.ops.export_scene.gltf(filepath=str(out_dir / "asset.glb"), export_format="GLB", use_selection=True,
                              export_apply=True, export_image_format="AUTO")
    finish(0)


def main(asset_dir: Path):
    out_dir = asset_dir / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"errors": [], "warnings": [], "objects": {}, "collision": {}, "blender": bpy.app.version_string}

    def finish(code):
        (out_dir / "blender_report.json").write_text(json.dumps(report, indent=2))
        for e in report["errors"]:
            print("ERROR:", e, file=sys.stderr)
        sys.exit(code)

    try:
        run(asset_dir, report, finish)
    except Exception:
        report["errors"].append("blender_run.py failed:\n" + traceback.format_exc())
        finish(2)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    main(Path(args[0]).resolve())
