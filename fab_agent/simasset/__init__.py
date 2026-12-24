"""Simulation assets: a Blender script plus facts become a MuJoCo asset drawn with Filament.

`build` and the file helpers need numpy, scipy and jsonschema (the `cad` environment) and Blender 4.x as a separate program.
`check`, `render` and the camera fit run in the `simasset` pixi environment (mujoco 4.2 with mujoco-studio, opencv,
scipy, jsonschema). Importing this package imports neither mujoco nor bpy.
"""
