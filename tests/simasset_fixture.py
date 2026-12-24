"""A tiny asset for the simasset tests: a box with a procedural material, a bevelled high-detail twin and one collision box."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fab_agent.simasset import png

SIZE = (0.10, 0.06, 0.04)  # m
MASS = 0.25  # kg
FRICTION = (0.3, 0.4, 0.5)

HELPERS = '''
import bmesh
import bpy


def _box(name, collection, size, bevel=0.0):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z = (v.co.z + 0.5) * size[2]
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    return obj


def _unwrap(obj):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.03)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)


def _material():
    mat = bpy.data.materials.new("painted")
    mat.use_nodes = True
    nt = mat.node_tree
    pb = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 8
    checker.inputs["Color1"].default_value = (0.8, 0.1, 0.05, 1)
    checker.inputs["Color2"].default_value = (0.1, 0.2, 0.7, 1)
    nt.links.new(coord.outputs["Generated"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], pb.inputs["Base Color"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 40
    nt.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.3
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], pb.inputs["Normal"])
    pb.inputs["Roughness"].default_value = 0.4
    pb.inputs["Metallic"].default_value = 0.0
    return mat
'''

BUILD = '''
def build(asset):
    size = (asset["size_m"]["x"], asset["size_m"]["y"], asset["size_m"]["z"])
    scene = bpy.context.scene
    colls = {}
    for name in ("visual", "collision", "highres"):
        colls[name] = bpy.data.collections.new(name)
        scene.collection.children.link(colls[name])
    box = _box("box", colls["visual"], size)
    box["texture_px"] = 64
    _unwrap(box)
    box.data.materials.append(_material())
    _box("box__high", colls["highres"], size, bevel=0.004)
    _box("box_hull", colls["collision"], size)
'''

ASSET_PY = HELPERS + BUILD


def write(folder: Path, asset_py: str | None = None, **overrides) -> Path:
    """Write asset.json and asset.py into `folder`. Keyword arguments replace top-level keys of asset.json."""
    folder.mkdir(parents=True, exist_ok=True)
    asset = {
        "name": "testbox",
        "summary": "a box with a checker pattern",
        "size_m": {"x": SIZE[0], "y": SIZE[1], "z": SIZE[2], "source": "test fixture"},
        "mass_kg": {"value": MASS, "source": "test fixture"},
        "friction": {"slide": list(FRICTION), "source": "test fixture"},
        "photos": [{"file": "photos/held.png", "held_out": True, "shows": "the box from the front"}],
        "assumed": [],
        "unseen": ["none: every side of the fixture is a plain face that the test describes"],
        "parts": [{"name": "box", "material": "ABS", "density_kg_m3": 1050, "source": "test fixture"}],
    }
    asset.update(overrides)
    (folder / "asset.json").write_text(json.dumps(asset, indent=2))
    (folder / "asset.py").write_text(ASSET_PY if asset_py is None else asset_py)
    (folder / "photos").mkdir(exist_ok=True)
    png.write_rgb(folder / "photos" / "held.png", np.full((8, 8, 3), 120, np.uint8))
    return folder
