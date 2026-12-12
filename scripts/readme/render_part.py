"""Render STL files for the README: one part on a plain floor, soft studio light.

  blender -b -t 8 -P scripts/readme/render_part.py -- PART.stl OUT.png [--azimuth 35] [--elevation 28] [--size 900x700]
          [--rotate X,Y,Z] [--frames N]      N > 1: a full turn as OUT0001.png, OUT0002.png, ...
"""

import argparse
import math
import sys

import bpy
from mathutils import Vector

ap = argparse.ArgumentParser()
ap.add_argument("stl")
ap.add_argument("out")
ap.add_argument("--azimuth", type=float, default=35)
ap.add_argument("--elevation", type=float, default=28)
ap.add_argument("--size", default="900x700")
ap.add_argument("--rotate", default="0,0,0")
ap.add_argument("--frames", type=int, default=1)
ap.add_argument("--transparent", action="store_true", help="no floor, only the shadow on it")
ap.add_argument("--with-stl", help="a second mesh in the same frame, drawn dark: what the part holds")
ap.add_argument("--samples", type=int, default=400)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def load(path):
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=path)
    else:
        bpy.ops.preferences.addon_enable(module="io_mesh_stl")
        bpy.ops.import_mesh.stl(filepath=path)
    obj = bpy.context.selected_objects[0]
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = False
    bpy.ops.object.shade_flat()
    return obj


part = load(a.stl)
held = load(a.with_stl) if a.with_stl else None
part.rotation_euler = [math.radians(float(v)) for v in a.rotate.split(",")]
bpy.context.view_layer.update()
local = [v.co for o in (part, held) if o for v in o.data.vertices]
pts = [part.matrix_world @ v for v in local]
lo, hi = (Vector(f(p[i] for p in pts) for i in range(3)) for f in (min, max))
part.location -= Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
size = hi - lo
k = 1 / max(size)                                     # the longest side is one unit, so the light fits every part
part.scale = (k, k, k)
part.location *= k
size *= k


def material(name, colour, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    return m


plastic = material("plastic", (0.80, 0.16, 0.03), 0.42)
bevel = plastic.node_tree.nodes.new("ShaderNodeBevel")                 # catches light on edges like a real part
bevel.inputs["Radius"].default_value = 0.0025
plastic.node_tree.links.new(bevel.outputs[0], plastic.node_tree.nodes["Principled BSDF"].inputs["Normal"])
part.data.materials.clear()
part.data.materials.append(plastic)
if held:
    bpy.context.view_layer.update()
    held.matrix_world = part.matrix_world
    held.data.materials.clear()
    held.data.materials.append(material("held", (0.045, 0.05, 0.06), 0.35))
bpy.ops.mesh.primitive_plane_add(size=60)
bpy.context.object.is_shadow_catcher = a.transparent
bpy.context.object.data.materials.append(material("floor", (0.86, 0.86, 0.85), 0.9))

world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.55

target = Vector((0, 0, size.z / 2))
rig = bpy.data.objects.new("rig", None)               # camera and lights turn together
scene.collection.objects.link(rig)
rig.location = target


def light(pos, energy, width):
    d = bpy.data.lights.new("l", "AREA")
    d.energy, d.size = energy, width
    o = bpy.data.objects.new("l", d)
    scene.collection.objects.link(o)
    o.parent = rig
    o.location = pos
    o.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()


light((-1.6, -1.2, 2.2), 70, 1.2)
light((2.2, -0.6, 1.0), 18, 1.6)

cam = bpy.data.cameras.new("c")
cam.lens = 70
cam_o = bpy.data.objects.new("c", cam)
scene.collection.objects.link(cam_o)
cam_o.parent = rig
e = math.radians(a.elevation)
w, h = map(int, a.size.split("x"))
half = math.atan(18 / 70) * min(1, h / w)
radius = size.length / 2
cam_o.location = Vector((0, -math.cos(e), math.sin(e))) * (radius / math.sin(half) * (0.8 if a.frames == 1 else 0.95))
cam_o.rotation_euler = (-cam_o.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_o
if a.frames == 1:                                     # fill the frame, then step back for a margin
    rig.rotation_euler = (0, 0, math.radians(a.azimuth))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    bpy.context.view_layer.update()
    corners = [c for v in local for c in part.matrix_world @ v]
    spot, _ = cam_o.camera_fit_coords(bpy.context.evaluated_depsgraph_get(), corners)
    back = cam_o.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    cam_o.matrix_world.translation = spot + back * (spot - target).length * 0.16

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = a.samples
scene.cycles.use_denoising = False
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = w, h
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = a.transparent
for f in range(a.frames):
    rig.rotation_euler = (0, 0, math.radians(a.azimuth + 360 * f / a.frames))
    scene.render.filepath = a.out if a.frames == 1 else a.out.replace(".png", f"{f + 1:04d}.png")
    bpy.ops.render.render(write_still=True)
