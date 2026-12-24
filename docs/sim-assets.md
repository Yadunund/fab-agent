# Simulation assets

`fab simasset` turns a Blender script and a file of facts into a MuJoCo 4.2 model of a real object that is physically accurate
(size, mass, inertia, collision, friction) and drawn with physically based materials by MuJoCo's Filament renderer. It checks the
result against the facts and against photos.

## Folder

One folder per asset, for example `out/sim-assets/NAME/` (keep it out of git: photos can show a person's home).

| File | Written by | Content |
|---|---|---|
| `asset.json` | you | the facts, each with a source or `"assumed"` |
| `asset.py` | you | runs inside Blender; defines `build(asset)` |
| `photos/` | you | reference photos; one is held out |
| `build/meshes/<object>.obj` | build | triangulated meshes with normals and UVs (visual) and convex hulls (collision) |
| `build/textures/<object>_{basecolor,normal,orm}.png` | build | 8-bit RGB PNGs; `normal` is the standard tangent-space map (used by the GLB) |
| `build/textures/<object>_normal_object.npy` | build | the baked object-space normals, int16 (32767 = 1), in the frame of the OBJ files |
| `build/textures/<object>_normal_filament.png` | build | the normal map `asset.xml` uses (see Normal maps) |
| `build/textures/studio_env.ktx` | build | the grey studio environment of the default lighting (see Lighting) |
| `build/asset.xml` | build | the MuJoCo model: one body with a free joint |
| `build/scene.xml` | build | `asset.xml` on a floor with the studio lights and Filament settings |
| `build/asset.glb` | build | the visual meshes with the textures, for viewers |
| `build/report.json` | check (and `compare --final`) | one entry per check, the overall result, and a record of the held-out photo's use |
| `build/renders/` | render, compare | pictures |

The folder holds only relative paths, so it can be moved.

## asset.json

```json
{"name": "...", "summary": "...",
 "size_m": {"x": 0, "y": 0, "z": 0, "source": "..."},
 "mass_kg": {"value": 0, "source": "..."},
 "com_m": {"value": [0, 0, 0], "source": "..."},
 "friction": {"slide": [low, nominal, high], "source": "..."},
 "photos": [{"file": "photos/a.jpg", "held_out": false, "shows": "..."}],
 "assumed": ["..."], "unseen": ["..."],
 "parts": [{"name": "<visual object>", "material": "...", "density_kg_m3": 0, "source": "..."}]}
```

`size_m` is the overall size along X (front to back), Y (width) and Z (height). `com_m` and `parts` are optional.
`build` validates the file against a JSON schema and names each field that breaks it: `name` and part names use letters, digits,
`_`, `.` and `-`; sizes, the mass, densities and friction values are numbers greater than 0; `friction.slide` is
`[low, nominal, high]` with `0 < low <= nominal <= high`.

Every `source` is a document, a measurement or `"assumed"` (any case, optionally followed by a colon and the reason). A
placeholder (`TODO`, `x`, `?`, `unknown`, a single character) is not a source. An assumed item is also named in the `assumed`
list: an entry that contains the item's id as a word, where the ids are `size_m`, `mass_kg`, `com_m`, `friction` and
`parts.NAME`, for example `"mass_kg: no data sheet found"`. `unseen` lists everything the photos do not show; it is never empty:
when every side was seen, write the one entry `"none: <why every side was seen>"`.

`friction.slide` is a sourced range for the sliding coefficient against a typical resting surface. The nominal value goes into
the model. `low` and `high` go into `asset.xml` as the numeric `friction_slide_range` (`data="low high"`), for a
randomisation that draws the sliding coefficient of the collision geoms between them.

`asset.py` is arbitrary Python that runs inside Blender with the rights of the user who runs `fab simasset build`: it can read
and write any file that user can and start programs. Build only scripts you wrote or read.

## asset.py

`build(asset)` runs in an empty Blender scene (metres, Z up). The origin is the centre of the footprint on the resting surface and
the front faces +X. It fills two collections and nothing else:

- `visual`: mesh objects, each with one UV map whose islands do not overlap and lie in 0..1, and exactly one material with exactly
  one Principled BSDF. Materials may be procedural. A custom property `texture_px` sets the texture size (default 2048, at most
  4096). A name uses letters, digits, `_`, `.` and `-`. See-through parts: see Transparency.
- `collision`: a few convex meshes whose lowest point is at z = 0. Meshes that overlap or touch may share inner faces; `check`
  compares only the outer surface of their union with the visual surface.
- `highres` (optional): `<visual object>__high` is a high-detail twin that the textures are baked from. Without its own material it
  takes the visual object's material, so give procedural materials Generated or Object texture coordinates, not UV.
  A custom property `bake_extrusion` (a number of metres greater than 0) on the visual object overrides how far above the
  surface the bake rays start.

`build` refuses a script that breaks these rules and says which rule. Any other failure inside Blender (an exception in the
script or in the baking, a timeout) fails the build with the traceback or the last lines of Blender's output. Each build first
deletes the outputs of the one before it (`asset.xml`, `scene.xml`, `build.json`, `manifest.json`, `asset.glb`, `report.json`,
the meshes and textures), so a failed build never leaves an earlier result that looks current.

## Build

`fab simasset build FOLDER` runs Blender with Cycles on the CPU (at most `FAB_BLENDER_THREADS`, default 3, at most 6 threads).
`FAB_BLENDER_DEVICE=gpu` bakes on the GPU instead: OptiX when Blender finds an OptiX device, else CUDA. When neither is there the
build fails with a message that says so, and the CPU is switched off as a device. The report names the device that was selected. `FAB_BLENDER_DEVICE=cpu` (the default) is the CPU, and
any other value is refused. `blender_report.json` and `build.json` record the device in `device` (`requested`, `type`, and the
GPU names). The textures of a GPU and a CPU bake of the same asset differ only by sampling noise. Blender
is found through `$FAB_BLENDER`, then `blender` on `PATH`; it must be 4.x. It bakes, from the high-detail twin when there is one:

- base colour without lighting, stored as sRGB;
- a tangent-space normal map, OpenGL convention (+Y up);
- roughness and metallic, and ambient occlusion, packed as ORM (R occlusion, G roughness, B metallic), linear.

Texture memory: a baked texture of `texture_px` pixels a side is held as 4 float channels while it bakes (`16 * px^2` bytes:
67 MB at 2048, 268 MB at 4096), and each object bakes six of them one after the other. The finished PNGs decode to `3 * px^2`
bytes each (12.6 MB at 2048, 50 MB at 4096), three per object plus the Filament normal map and the int16 object-space normals
(`6 * px^2` bytes), and MuJoCo and Filament hold the decoded textures again, in the GPU memory when rendering. Many objects at
4096 add up: size each object's `texture_px` to its visible area.

Textures are written with an own PNG writer (8-bit RGB). `asset.xml` declares the base colour texture `colorspace="sRGB"` and the others
`linear`; MuJoCo assumes linear for a PNG without a colour-space chunk, so the attribute is always written.

### Transparency

A see-through visual part (a visor, a lens, a window) sets the Principled BSDF's **Alpha** to one constant, `0 < alpha <= 1`; 1 is
opaque and gives the same output as an asset that never sets it. `build` refuses an Alpha that is linked to a texture or another
node, or outside the range, and says to unlink it and set the value. The Alpha does not enter the baked layers: while a layer bakes,
the material of the object and of its bake source is set to alpha 1, because ambient occlusion would come out darkened by it. A
linked Alpha on a `highres` twin is refused too. Other visual objects with an alpha below 1 do not occlude the ambient occlusion
bake of the parts under them. The alpha is reported per object (`blender_report.json`, `objects.NAME.alpha`), listed in `build.json`
under `alpha` for the see-through ones, written to `asset.xml` as `rgba="1 1 1 ALPHA"` on that object's material (next to the rgb,
normal and orm layers), and carried by the GLB as a material with alpha mode BLEND and the alpha in its base colour factor. The geoms
carry no colour of their own, which would override the material's alpha.

Filament draws such a part blended over what lies behind it, and keeps the specular highlights of the material's roughness. Limits:

- There is no refraction: what lies behind a thick or curved part is drawn straight, not bent.
- The part casts a full, opaque shadow whatever its alpha.
- The material takes one alpha for the whole part; a texture of opacity is not written (the `opacity` layer role exists in MuJoCo, but
  a constant covers a clear part, and the `rgba` layer role is drawn opaque).
- Filament orders overlapping see-through parts itself; look at the render when several lie behind one another.

### Normal maps

MuJoCo's Filament renderer lights a mesh with a normal map in a tangent frame that it builds from the vertex normal alone, in
the compiled mesh frame (after MuJoCo aligns the mesh to its principal axes), not from the UV layout. A standard tangent-space map
is therefore lit wrongly. `build` also bakes the normal in object space, then, in the `simasset` environment, rasterises each
visual mesh in UV space, interpolates the frame Filament uses at every texel and writes the vector that makes Filament light
the surface with the baked normal: `<object>_normal_filament.png`. Texels outside the UV islands take the nearest island texel.
The frame is an internal detail of one MuJoCo version: `build/build.json` records the version (`mujoco_version`), and `check` fails
when another version runs. Run `build` again after a MuJoCo upgrade.

Mass and inertia: the body has an explicit `<inertial>` with the sourced mass.
- With `parts` densities for every visual object and closed visual meshes, the inertia comes from the parts' densities, all scaled by
  one factor so the total is the sourced mass.
- Otherwise it comes from the collision hulls as one uniform solid of the sourced mass.

Closed meshes are given consistent outward winding before the volumes are computed (an inverted or partly inverted mesh is
corrected, with a warning), so winding cannot change the mass split. `build` warns when more than 5 % of the summed volume of the
parts (or hulls) lies inside more than one of them: that volume counts more than once in the split.

`build/build.json` records which method was used and the warnings. A `com_m` in `asset.json` is the inertial position; the tensor
keeps the shape's orientation. Visual geoms are massless, without contact, group 0.

Collision geoms are group 3 (hidden), `condim` 3, with the nominal sliding friction and `priority="1"`. MuJoCo combines the
friction of two touching geoms by taking the larger value, unless one has the higher priority: then only that geom's friction
(and contact parameters) are used. The priority makes the asset's friction decide on any floor, including one with friction 1.0.
Only the sliding coefficient acts with `condim` 3; the torsional (0.005) and rolling (0.0001) values written are MuJoCo's defaults,
are not measured and are not used unless a model raises `condim` to 4 or 6.

`asset.xml` has no `<option>`, so including or attaching it never overrides the scene's time step. `scene.xml` sets the time step
to 2 ms. The contact stiffness (`solref` 0.005 s time constant, damping ratio 1) assumes a time step of at most 2.5 ms: MuJoCo raises
a time constant shorter than twice the time step to that value, which makes the contact softer, and a resting asset sinks deeper.

## Check

`fab simasset check FOLDER` writes `build/report.json`: for every check `name`, `target`, `measured`, `passed` and `status` (`pass`,
`fail` or `not_run`). A check that cannot run is `not_run` and has `passed: false`; it is counted apart from failures. The
report's `passed` is true when no check failed, `result` reads `passed`, `passed, N not run` or `failed`, and `not_run` lists the
checks and why. The command exits 0 when `passed` is true. `pixi run test` skips the tests that need Blender or the `simasset`
environment (MuJoCo 4.2 with Filament) when those are missing and says so.

| Check | Passes when |
|---|---|
| `asset_loads` | `asset.json` is valid and `asset.xml` compiles in MuJoCo |
| `files_match_manifest` | every file `build` wrote (meshes, textures, `asset.xml`, `scene.xml`, `build.json`, `asset.glb`, `blender_report.json`, `blender.log`) has the SHA-256 that `build` recorded. Renders, `report.json` and the manifest itself are not hashed. The hashes sit next to the files, so this detects accidental change only, not tampering |
| `size_x/y/z` | the visual bounds are within 1 mm or 1 %, whichever is larger, of `size_m` |
| `model_mass_is_sourced_value` | the model's mass equals `mass_kg` within 2 %. This is bookkeeping: the model is written from that value. It says nothing about the real object |
| `mass_plausible_from_part_densities` | with a density for every visual object and closed visual meshes: part densities times volumes are within a factor 2 of the sourced mass (the ratio is reported) |
| `mass_plausible_bulk_density` | without them: the implied bulk density (sourced mass over the closed visual volume, or the collision hull volume) is between 20 and 20000 kg/m3 |
| `inertia_valid` | principal moments are positive and obey the triangle inequality |
| `inertia_matches_geometry` | the tensor in `asset.xml` is within 1 % (Frobenius norm) of one recomputed here from the OBJ meshes (parts or hulls), not from `build.json` |
| `com_inside_collision_bounds` | the centre of mass lies in the collision bounds |
| `collision_matches_visual` | each side of the collision bounds is within 2 mm or 2 % of the visual bounds, and every sampled point of the visual surface is within `max(2 mm, 4 % of the visual bounding-box diagonal)` of the outer surface of the collision hulls and the other way round; the worst place and distance are reported. A wedge in a box's bounding box fails; a body of few convex pieces that follow its surface passes |
| `textures_<object>` | the three layers exist with the right colour spaces, the PNGs are 8-bit RGB that MuJoCo decodes at the header's size, and the normal map, decoded in Filament's frame, is within 0.5 degrees (mean) and 2 degrees (99th percentile) of the baked normals |
| `normal_map_mujoco_version` | the running MuJoCo version is the one `build.json` says the normal maps were made for |
| `drop_test` | from 5 cm with a 3.3 degree tilt about each of 8 horizontal axes (45 degrees apart) the asset rests with its up axis within 1 degree of vertical, moves less than 1 mm and turns less than 0.5 degrees in the last second, and penetrates the floor less than 1 mm at rest |
| `slide_test` | on a slope with tan = 1.5 times the nominal friction the acceleration matches g(sin - mu cos) within 10 %, and on a slope at 0.7 times it the asset stays within 5 mm |
| `sources` | size, mass, friction (and centre of mass and densities when given) each have a real source (no placeholders); `"assumed"` ones are named in `assumed`; `unseen` is present and says what no photo shows (or `"none: <reason>"`) |
| `held_out_photo` | exactly one photo is marked `held_out`; it is a file inside the asset folder, listed once, and decodes. The report says whether `compare --final` has used it |

The slide test measures friction with a plane of zero friction, so the asset's own value is what is tested. An asset that tips
before it slides gets `not_run`: report it as such.

## Render and compare

`fab simasset render FOLDER [--file scene.xml|asset.xml] [--pos X Y Z] [--target X Y Z] [--fov DEG] [--up X Y Z] [--size W H] [--light studio|room] [--exposure STOPS] [--out PNG]`
renders with Filament over Vulkan, at most 1280x960. It stops with an error unless the renderer reports itself as Filament over Vulkan.
`--file asset.xml` adds a floor; the lights come from `--light` (see Lighting) for either file. Keep visible surfaces at least 1 mm above the floor: coplanar surfaces flicker.

`fab simasset compare FOLDER PAIRS.json [--file ...] [--light studio|room] [--exposure STOPS] [--final]` fits a camera to a photo and renders from it. `PAIRS.json`:

```json
{"photo": "photos/a.jpg", "pairs": [{"xyz": [x, y, z], "uv": [u, v], "label": "front left foot"}],
 "mask": [[u, v], [u, v], [u, v]], "focal_px": 3100}
```

`xyz` is in the asset frame in metres, `uv` in pixels of the photo as displayed (EXIF rotation applied; portrait photos work). At least six
pairs, not all in one plane (four with `focal_px`). `mask` is optional: a polygon around the object in the photo, in the same pixels.

`focal_px` is optional: the focal length in pixels of the full photo as displayed (the same number for a portrait and a landscape
photo of one camera; a number greater than 0 that makes a vertical field of view between 1 and 170 degrees). Photos taken with one
phone share a focal length, and views that are nearly flat-on cannot determine it, so give it when you know it. Then only the pose
is fitted, with that focal length fixed, from at least four pairs not all in one plane, and the result has `"focal_given": true` (it is
`false` when the focal length was fitted); a `focal_px` that is not a finite number in range is refused. The fit is a pinhole camera with the principal point at the image centre and no lens distortion: pose and focal length by least
squares. The output is `build/renders/compare_<name>.png` (photo | render, with the photo's points in green and their projections
in red) and a JSON file next to it with the focal length, camera, the reprojection error in photo pixels and `match`.

**The reprojection error measures the camera fit, not realism.** It is small when the point pairs agree with one camera, whatever
the model looks like. A cropped photo or lens distortion raises it without any fault in the model, and a wrong model with
well-placed points keeps it low. Judge realism from the picture and from `match`.

With a `mask`, `match` has numbers that do measure how the render matches the photo; they have no pass mark and the person
judges them: `silhouette_iou` (overlap of the render's silhouette, drawn without the floor, with the mask polygon, 1 is a
perfect overlap) and `mean_colour_difference_0_255` (mean absolute difference per colour channel inside both, after one gain
matches the render's overall exposure to the photo's; the gain is `exposure_gain`).

The held-out photo is fitted only with `--final`; without it `compare` refuses. A final run is noted in `build/report.json` under
`held_out_photo_used`, and a later `check` keeps the note. The next `build` removes the report and with it the note.

## Lighting

`render` and `compare` light the model with the `--light` choice, for `scene.xml` and `asset.xml` alike; `scene.xml` is written with the
studio lighting.

- `studio` (the default) is neutral: dark grey, grey and white materials keep their colour. It has an image light, a grey
  room with a large soft box above, a strip light at upper left and a weaker fill panel, and two spots that cast soft
  shadows. Every light has a physical intensity (spots in candela, the image light in lux), so MuJoCo's built-in warm environment
  is off. A matt surface of reflectance r that faces up shows about r in linear light: an 18 % patch comes out near sRGB 118
  and a 90 % patch near 243 without clipping. Surfaces that face sideways get about 0.71 of that, and the bottom the least.
  The tone mapper is `linear`: values above 1 clip to white, so the strongest highlights of glossy parts lose their detail.
  PBR Neutral subtracts the reflection of a bright white environment from every colour and darkens dark ones strongly (a
  reflectance of 4.4 % shows as about 1.5 % in linear light).
- `room` is MuJoCo's own light: no light has an intensity, so MuJoCo adds its built-in indoor environment, which is warm, and
  shares the fallback intensities among four spots. Dark neutral materials get a colour cast from it. The tone mapper is PBR Neutral.

`--exposure STOPS` (default 0, a finite number) adds a colour-grading exposure on top of the fixed camera exposure. In the studio
light, whose tone mapper is linear, +1 stop doubles the linear light in the picture (and clips more of it); in the room light
the tone mapper is PBR Neutral, so the factor is not 2.

Lighting a model replaces the lights and the `filament.*` settings it has, for `scene.xml` and `asset.xml` alike: `--light` decides
the lighting, whatever the file holds.

The studio environment is a generated file, `build/textures/studio_env.ktx` (4 MB, deterministic, made by `fab_agent.simasset.envlight`
with numpy; no download and no file in the repository). It is made once per user, in `$XDG_CACHE_HOME/fab-agent/simasset` (else
`~/.cache/fab-agent/simasset`), in a file named by a hash of its parameters and of the generator; the SHA-256 of the file is checked
whenever it is read, and `build` copies it into the folder. Making it takes about 14 s and 150 MB of memory. It is a KTX1 cube map as Filament's `cmgen` writes it: 256 px faces in
half floats, five levels down to 16 px, each level the environment filtered with a GGX lobe at the roughness Filament
looks it up with, and in its `sh` key the irradiance as second-order spherical harmonics (cosine-convolved, divided by pi, in the shader's polynomial form).
Filament reads the levels for reflections and the `sh` for diffuse light. MuJoCo takes the file as a `type="2d"` texture and turns the
light so that cube +Y is world +Z. A render of a folder that has no such file takes it from the cache.

To change the environment, edit `envlight.studio` (a function from world directions, Z up, to grey radiance) and the
intensities in `stage.py`; the tests check the neutrality, the 18 % and 90 % patch levels, the orientation of the light on all three
axes, the top-to-bottom lighting, the roughness of reflections and the SH against a numerical integral.

## Environments

`build` runs in the `cad` environment (numpy, scipy, jsonschema) and needs Blender 4.x. `check`, `render` and `compare` need mujoco 4.2
with `mujoco-studio` (Filament) and run in the `simasset` pixi environment; `fab simasset` dispatches to it
(`pixi run --frozen -e simasset`), to the interpreter in `$FAB_SIMASSET_PYTHON`, or stays in the running interpreter when that has
mujoco 4.2 with `mujoco.rendering.filament`; an older mujoco is not used.
Rendering needs a Vulkan device.

## Limits

- Textures are baked at one scale; very thin features need `bake_extrusion` or a higher `texture_px`.
- The slide test fixes friction against a flat surface. It says nothing about rolling or torsional friction, which stay at MuJoCo's
  defaults and are inactive at `condim` 3.
- `check` compares the model with its own source facts and with geometry. It cannot tell whether a sourced mass or size is right.
