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
| `views/views.json`, `views/*` | `fab simasset scan` or you | posed pictures of the real object, and optionally two scans of it (see Views) |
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
| `build/views/` | check, views | `report.json` and the contact sheets of the posed views |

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
report's `passed` is true when no check failed and, with `views/views.json`, every picture check and the held-out photo ran; `result` reads
`passed`, `passed, N not run`, `incomplete: N not run` or `failed` (see below), and `not_run` lists the checks and why. The command exits
0 when `passed` is true, 1 when a check failed and 3 when the result is incomplete. `pixi run test` runs the tests in the `cad` environment without the posed-view tests (`test-cad`), then the posed-view tests in the `simasset`
environment (`test-views`); both run even when the first fails, and the command fails when either does. It skips the tests that need Blender or MuJoCo 4.2 with Filament when those are missing and says so.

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
| `held_out_photo` | exactly one photo is marked `held_out`; it is a file inside the asset folder, listed once, and decodes; and its content is that of a posed view (see Views) outside both scans that registers within the error floor at 30 or more places. `not_run` until it has been compared: without views, with a scale uncertainty over 5 %, when the picture checks could not be measured or lack evidence, when fewer than 30 places registered, or when a scan used the picture (never `pass`); `fail` when it did not register. The report says whether `compare --final` has used it |
| `view_alignment`, `view_depth`, `view_position`, `view_extra`, `view_missing`, `view_coverage`, `view_clear` | the asset agrees with the posed pictures and the two scans (see Views). Without `views/views.json` each is `not_run` with the reason `no posed views`, never `pass` |

**The result.** `failed` when a check failed (exit code 1). With `views/views.json`, nothing failed and a picture check or `held_out_photo` is `not_run`: `incomplete: N not run`, `passed` false in the report, exit code 3; the asset has not been compared with all of its outside surface. Nothing failed and every picture check and the held-out photo ran: `passed` (with `, N not run` for any other check that could not run), exit code 0. Without `views/views.json`: `passed, N not run; no comparison with pictures`, exit code 0. When the surfaces were compared, the result line ends with what a pass proves: the smallest provable defect (`offset`, `patch`, height above the floor, see `view_depth`) and the uniform size error, in millimetres over the object's size, that a pass accepts.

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

## Views

`views/views.json` holds posed pictures of the real object and two scans of it, so that `check` compares the built asset with them by
geometry and not by anyone's judgement. A verdict does not depend on who built the asset: the object, the floor and the pictures are
found in the scan frame, and the asset's frame, mesh and part names, bounding box and stated pose do not change it. Without the file
the picture checks and `held_out_photo` are `not_run: no posed views`.

```json
{"scale": {"m_per_unit": 0.1, "relative_uncertainty": 0.02, "source": "..."},
 "asset_pose": {"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation_m": [0, 0, 0]},
 "floor": {"normal": [0, 0, 1], "offset": 0},
 "scans": [{"file": "views/scan_a.npz", "key": "points", "normals": "normals", "views": ["a01", "a03"]},
           {"file": "views/scan_b.npz", "views": ["a02", "a04"]}],
 "views": [{"id": "a01", "image": "views/a01.jpg", "K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "radial": [k1, k2],
            "R": [[...]], "t": [x, y, z], "source": "..."}],
 "see_through": [{"part": "v_visor", "reason": "clear plastic visor"}],
 "clear": {"thickness_mm": 3.0, "source": "..."},
 "exceptions": [{"box_m": [x0, y0, z0, x1, y1, z1], "reason": "a brand mark left out on purpose"}],
 "ignore": [{"view": "a01", "box": [u0, v0, u1, v1], "reason": "a logo"}]}
```

- Where the numbers come from: the camera poses (`R`, `t`), the floor plane and the two scans come from one reconstruction of the
  pictures (structure from motion and dense stereo, or the scan of a depth camera tracked with them), so that they share one frame;
  the floor plane is fitted to the floor points of that scan, not typed in (the check fits the plane to the scan's floor points round the
  object and uses the declared plane only as the place to look, within 50 mm of it); `scale.m_per_unit` comes from a length measured on the real
  object or beside it, and `relative_uncertainty` is that measurement's uncertainty (over 5 % every picture check is not run); `scale.source`
  says what was measured and with which tool. Nothing in the file comes from the asset. The held-out photo is a posed picture with its pose from the same reconstruction, and it appears in
  neither scan's `views`.
- Cameras are in the scan frame, whose unit `scale.m_per_unit` turns into metres: `X_cam = R X + t` (x right, y down, z forward;
  principal point in pixels with the pixel centre at +0.5, as in `compare`). `radial` is the optional distortion
  `x_d = x (1 + k1 r^2 + k2 r^4)` of normalised coordinates; the picture is undistorted before use. `asset_pose` maps asset
  metres to scan metres (`X_scan = rotation X_asset + translation_m`); it is one start of the alignment, and the alignment also starts
  from the asset standing on the floor in each of its axis directions, so the file may omit it.
- `floor` is the plane `normal . x = offset` (normal up, scan units). `scans` are two `npz` files of dense points (n x 3, scan
  units) and their unit normals (n x 3), each with the ids of the pictures it was made from. The two sets of pictures must be
  disjoint: scans that share a picture are refused (`view_depth`, `view_coverage` and `view_clear` are `not_run` and name the shared pictures), because their
  difference would not measure the scan's own uncertainty. A picture is identified by the content of its file: `views.json` that lists one
  image twice (under two ids or two names) is refused. Pictures in neither scan are the held-out photos. The object is the
  connected cluster of points above the floor nearest the point the cameras look at (the first look starts 2 % of the cameras' distance
  above the plane, so that a rough floor does not take the lowest part of the object out); the floor margin is the larger of five scan
  noises and three times the 90th percentile of the floor heights around the object. Floor bumps just above the margin that would chain into the object are left out; a low part that hovers over visible floor (a rim, a cable, a foot) stays, because its points have a gap below them in their column and neighbours at their own height. A missing floor, scan, normals or object is
  `not_run` with the reason; so is no floor point round the object, or a floor margin of more than two cells (the surfaces cannot be
  compared down to the floor then).
- A see-through part is one whose `rgba` alpha (geom, else material) is below 0.5. It cannot be judged: it does not occlude, and the
  pictures and scans see what lies behind it. Each one must be declared in `see_through` with its part (the geom's name) and a reason;
  a see-through part that is not declared, or a declared name that is no part, fails `view_extra` and names the part. Declared parts
  are listed with their area. Clear parts are never proven by the scans: `view_clear` lists them for a person (see below).
- `clear.thickness_mm` (at most 5 mm) is the thickness of see-through material that the pictures look through. Only when the asset has a
  see-through part, its refraction, `thickness x (1 - 1/1.5)`, is part of both error floors; without a declared thickness the 5 mm
  maximum is used. The thickness used is in the report.
- `exceptions` declare places on the real object that the asset leaves out on purpose (a brand mark): a box in the asset frame, in
  metres, and a reason. The failing `view_missing` cells inside the boxes are not counted, but every exception is listed in the
  report with its reason and the number of cells it absorbed, and the boxes together may cover at most 5 % of the measured cells (the surface the pictures saw); more
  fails `view_missing`. The cells inside the boxes are not judged by `view_missing`.
- `ignore` regions (pixel boxes of the full picture, each with a reason) leave logos, reflections, people and clip-on accessories
  out of every comparison. They are listed in the report and may cover at most 10 % of the object's picture area (the asset's
  silhouette at the start pose of the alignment), per view and in total; more fails `view_position`, `view_extra`, `view_missing` and `held_out_photo`.
  Exceptions and ignore regions touch only these picture checks, never the comparison of the two surfaces.
- The asset is read from `build/asset.xml`: geoms in groups 0 to 2, meshes with their `scale`, box, sphere, ellipsoid, cylinder and
  capsule geoms, body and geom `pos` and `quat`, and geom and mesh defaults. Plane, hfield and sdf geoms, `fromto`, `euler`, `axisangle`,
  `xyaxes`, `zaxis`, mesh `refpos`/`refquat`, defaults that set a mesh's `scale`, `refpos` or `refquat`, and the elements `frame`, `include`,
  `replicate`, `attach`, `composite`, `flexcomp` and `model` are refused with the element named. Each triangle carries one colour: the mean of the
  material's texture over the triangle, times the `rgba`; that is the asset's colour in every comparison. A textured triangle whose longest edge is over
  a quarter of a cell (the diagonal of the model's bounding box over 160) is first cut into equal pieces by a uniform barycentric split, which leaves the geometry
  as it is, so that large triangles show the detail of their texture. A piece takes the
  mean of the texture over its own area (never a single texel, which aliases) and counts only the texels that the mesh's texture
  coordinates cover, so the empty space between islands does not bleed in. A triangle that lies in another repeat of the texture is read in
  the first. The cut is capped at two million pieces in all, above which the pieces grow. A texture file that is missing or cannot be
  decoded is an error, not a grey surface.

- `views.json` is refused, naming the field, for a number that is NaN or infinite, a scan array that is not (n, 3), has NaN or infinite rows
  (they are not dropped) or normals of zero length, and a scan file that is missing or unreadable (the declaration is wrong: the checks
  fail with the problem listed). Messages name paths relative to the asset folder.

**The two surfaces.** The scans and the model are two surfaces, and a pass needs each to explain the other, everywhere:

1. every patch of surface that both scans show on the object lies on an opaque surface of the model (else it is *missing*, a failure);
2. every patch of the model's opaque surface that can be seen from outside lies on a surface both scans show (else it is *unproven*, never
   a pass, and *extra*, a failure, when the pictures look through it).

A patch counts from one cell squared (the cell is 1/40 of the object's size). A model that passes therefore differs from the scanned
surface nowhere by more than the size the report states. What lies under a part that neither scan shows leaves its footprint on the model
unproven. Clear parts are never proven: they are listed for a person. Shares (proven share of the outside surface, the share of the
cells the pictures judged) are printed for information; no verdict uses one.

**Method.** The asset is placed in the scan frame by a rigid ICP start and then refined from the pictures. The asset's frame and the scan's
are unrelated, and the scan shows only part of the object, so the middle of its points is not the object's centre. The starts put each of
the asset's six axis directions along the scan's up, turn it about the vertical in 30 degree steps, rest the asset's lowest points on the
floor plane, and put its centre at nine horizontal offsets of up to 0.12 of the object's size from the middle of the scan points (and
in `asset_pose`, when given). Points are matched by position plus a weighted scan normal (0.1 of the size per unit normal), so a surface that
faces the wrong way does not match; the best 5 % of the starts are refined, and the best distinct poses are refined on all points, by
position and normal and then by position alone. The pose with the smallest normal-aware residual wins. The best pose is then turned about the middle of the asset by the 23 turns that map a box
onto itself and by 11 yaws about the vertical, and the best distinct pose of those is refined as well, so that a tie is found wherever the
floor or the starts were. A second distinct pose with a residual within 1.1 times the best makes the pose ambiguous, which is `not_run`.
A nearly symmetric object (a round one with a small rib) can become a tie when the model is wrong elsewhere; that ends `not_run` too, and the reason gives the turns that fit as well: such a model is not passed, but the report does not say where it is wrong. Its quality is judged: an ambiguous pose, not converged or too few matched points is `not_run`, a trimmed
residual above `CEILING_REL` (1 %) of the object's size fails `view_alignment`, and in both cases the other checks are `not_run`. The surface is cut into cells: a grid in the scan frame with an edge of
1/40 of the object's size. Each picture is compared with a flat-lit coloured render of the asset (the part colours without shading,
the floor behind it) by normalised cross-correlation of a window of 2.6 cells searched over 1.4
cells. The floor is the plane the scan found round the object; its picture is rebuilt from all pictures, whenever the model has moved by more than half the silhouette's margin since it was built (the left-out silhouettes move with the pose), in texels about as large as the
finest picture's pixel on it. A picture gives a texel when neither the model's silhouette (grown by a tenth of a cell and 1.5 pixels) nor the scan's points of the real object (so that a part the model lacks is not taken for floor) hide it, it is not in an ignored
region and the pixel does not smear over more than 3 texels (oblique views); each picture's exposure is mapped to the median's by a robust gain and offset. The floor drawn behind the
model in a picture is the median of the other pictures (leave one out, so a picture is never compared with a background made from itself, and a real part
the model lacks is outvoted by the viewing directions that do not see it through that texel). A texel is drawn only when at least 5 other pictures give it and
their inter-quartile spread is at most a quarter of the floor's contrast, and never under 3 times the typical spread; elsewhere (a pixel
whose ray misses the rebuilt area, a texel seen by too few pictures or that they disagree on) the render's background is the picture's own surroundings, as taken
from the nearest pixel at least 1.3 cells from the silhouette. A strip of floor that the object hides in every picture (beside its foot) is a gap: its pixels take no part in the match. Nor do the guessed pixels of a window where the picture beside the object is not plain (contrast over 0.02 within the search, more than 0.35 cells from the silhouette): against a plain wall the outline tells the position, but an edge or a pattern behind the object that the guess does not know would be taken for the outline. These pixels are taken with a margin of 2 pixels. A picture whose window is more than 40 % such pixels says nothing about the cell, nor does one in which the known rest is plain (contrast under 0.02). A step of light between faces takes no part either (`posed.light_map`). The `missing` check regresses the picture on the model's own colours and normals inside the silhouette and needs no background. The analysis result records `floor_picture`: whether the floor was rebuilt, its texel size, and the texels given by enough pictures and those they agree on. A match counts when the model's own pattern in the window (without the light's terms and the pixels that take no part) has a contrast of at least 0.03 and the correlation is over 0.8. Only the directions in which the picture's structure tensor is informative are used, and the unit of evidence is a 15 degree
bin of viewing direction, never a single picture. All numbers below come from the data at hand; nothing is a constant of one object.

**Error floor.** For position and for the surfaces, `T = hypot(3 s, p, f)`: three times a spread `s`, the size `p` of a pixel on the object,
and the refraction `f` of see-through material (zero when the asset has none). For position `s` is the repeatability: the 95th
percentile of the difference between the displacements of the same place measured from the two disjoint picture sets, at the asset's
cells, along the directions both sets determine to within 2 pixels. For the surfaces `s` is 1.48 times the median absolute deviation of the difference
of the heights of the two scans' surfaces along the same normals, measured from the scans alone, so no asset changes it. A displacement or
a surface error counts only above `T`. The smallest error the pictures can prove is `T`: it is in the report with its three terms and the
ceiling. The ceiling, `CEILING_REL` = 1 % of the object's size: a `T` above it, or one that cannot be measured,
makes the checks that use it `not_run` ("the pictures cannot prove errors smaller than X mm"): `view_position`, the stretch
part of `view_alignment` and `held_out_photo` (position), and `view_depth`, `view_coverage` and `view_clear` (surfaces). A declared clear
thickness widens `T`, which cannot buy a pass because a clear part never passes by itself. A worse set of pictures or scans can therefore not loosen a
limit: it only gets the check not run.
A very wrong model raises its own `T`, because the two picture sets disagree where it is wrong. Near the ceiling `view_position` and `view_alignment` can then turn from `fail` to
`not_run` on a small change such as joining two parts; neither is a pass, and the other checks do not depend on this `T`.

**`view_alignment`.** The pose and the scale are refined from the pictures (robust, seven parameters). It fails when the fitted
scale differs from 1 by more than the declared `relative_uncertainty` plus three standard errors of the fitted scale (a jackknife over
the azimuth sectors; the report always prints the fitted scale error, its standard error and the uncertainty with its source), or when an axis is stretched: a symmetric 3x3 stretch is fitted to the
observations, its principal sizes (relative to their mean) are the axis ratios, and a jackknife over 45 degree azimuth sectors
gives their standard errors. An axis fails when `|ratio - 1| - 3 se` exceeds `T / half the diagonal`, where `T` is the position error
floor and the diagonal is that of the object's robust box in the scan (first to 99th percentile along the floor axes and the height):
the limit is the floor expressed as a fraction of the axis, not a separate number. The axes are the stretch's own principal axes, so the
verdict does not depend on the asset's frame. With fewer than 4 azimuth sectors left for the jackknife, or a position floor that is not
run, the stretch is not judged and `view_alignment` is `not_run` (a scale failure still fails). The standard error of the fitted scale is never taken below 0.25 pixel over half the object's size. With a `relative_uncertainty` over 5 % the
scan's size is not known well enough and every picture check is `not_run`. Like `view_position`, it is `not_run` when under 25 % of the cells the pictures saw were judged by position.

**`view_depth`.** The surface of the scans is made from the scans alone. Seeds are the voxel means of the points of both scans within one
object size of the object (voxel edge: the 95th percentile of the distance to the 8th neighbour on the object, at most half a cell). At each
seed, for each scan, the median height along the normal of the nearest layer in a tube of that radius, reaching two edges, with at least 5 points
whose normals are within 60 degrees of the seed's, gives an element where the two scans' heights agree within `T`; the element's area is
`edge^2 / (|nx| + |ny| + |nz|)`. An element is on the object when it lies within 1.5 edges of the object's points and above the floor margin.
The model's opaque surface is sampled evenly by area (no random number, a sample per half edge squared) and the samples that are seen from at least one of 64 directions
over the upper half space (a 640 pixel depth buffer each, either side of a triangle) and above the floor margin are the outside surface. The distance of a
point to a surface is the distance to the plane of the nearest of 16 samples within two edges beside it (one edge where it is the model's), else to the nearest sample.

- *missing*: elements on the object farther than `T` from every opaque sample of the model (whose surface reaches one edge past a sample here, so that the
  surface beside a hole does not explain the hole) and not on a clear part. A patch (elements linked
  within 2.2 edges, from one cell squared) that the pictures do not overrule (below) fails `view_depth` with its place, area, distance, nearest part and bounding box.
- *extra*: outside samples farther than `T` from every element, linked in patches, that the pictures look through. Sight lines cross the patch
  (in three quarters of at least 4 viewing bins the first scan surface on the line faces the camera and lies behind the patch by more than
  `(T + edge) / cos`), and the pictures show over the patch the grey pattern that the scan surface behind it has in the pictures the patch does not
  cover (correlation above 0.7 over at least 12 elements, in three quarters of at least 3 bins). The second condition is needed: a hole of the scan in a plain shell
  looks like the first. Such a patch fails `view_depth`.
- *unproven*: outside samples above the floor margin that are farther than `T` from every element (floor elements included, so a plate on
  the floor pads nothing). The patches are listed in `view_coverage`; those with at least 3 scan elements right under them (more than `T` and up to
  2.6 cells below the sample) are marked `suspect` and listed first, because that is where a small wrong addition shows by place; they are not failures,
  since a real object has overhangs over scanned surface too.
- *beside*: scan surface above the margin within two cells of the object that is not joined to it and not on the model; it blocks the pass.

**Where the scans are wrong together.** Dense stereo compares windows of pixels, so it has errors that two scans made from different pictures share and their spread `T`
does not show: it rounds an inside corner, it lets a plain spot (a grey tile, a shadow) swell by a millimetre or more, and it hangs a curtain under an overhang.
So the pictures are asked about every missing or beside patch, in pieces of 1.5 cells radius (`dispute`). There are two claims: the scans' surface over the piece, and the model
with the floor plane. Each says where a pixel of one picture is found in another. For every two pictures 8 to 40 degrees apart that show the piece, the residual of one picture on the
other (best gain and offset, over the piece and one cell round it, without the pixels at a jump of the model's depth, where a small error of the pose swaps two surfaces) is taken
under both claims. The logarithm of the ratio of the residuals, its median per 15 degree bin, is the bin's vote: it counts from 0.02 and weighs at most 0.3. The piece is
*contradicted* when at least 4 bins vote and three quarters of the weight is for the model, *untold* when fewer than 4 bins vote (nothing there to see), and else it stands. A contradicted
piece is dropped; of an untold one, so are the elements no farther from the model or the floor than `offset_mm` below. What stands is linked into patches again. Dropped pieces are in the report under
`overruled`, with place, distance, votes and reason, and the result line states their area. A wrong model gains nothing from this: where the scans are right, the pictures agree with them.

`view_depth` fails for any missing or extra patch and otherwise passes. What a pass proves is in the report as `smallest_provable_defect`: an offset (`offset_mm`) of
2 `T`, which is `T` and as much again for the error that the scans share, over a patch one cell and two edges wide each way, above the floor margin (printed, with the accepted uniform size error in millimetres
over the object's size, `size_error_mm`, in the report and in the result line); on a plain spot, where the pictures cannot tell two surfaces apart, it is 3 `T` (`offset_plain_mm`).
A smaller defect, or one on a narrower patch, may or may not show; nor may a larger one (seen up to 3 `T`) whose patch reaches into an inside corner, where the scans are rounded by 1 to 2 `T` and few elements lie on the true faces. A uniform size
error passes up to the declared uncertainty plus three standard errors of the fitted scale (the limit of `view_alignment`; an error of 4.5 % with
5 % declared passes): the builder writes the declared number.

**`view_position`.** The displacement of each cell in 3D, solved from its registrations to every picture with a robust
(Student-t) covariance, needs at least 3 direction bins that inform the direction and a consistency of 0.6. A cell fails when the
displacement exceeds `T` and its uncertainty.

**`view_extra`.** Structure the model has and the pictures do not: a cell where the model's contrast is at least 0.03 and its best
correlation near its place is under 0.5 in at least three quarters of at least four bins (a painted stripe, a plate across an
opening). The render has no shading and knows the background only where the floor was rebuilt, so before a picture counts against a cell the two windows are
compared once more (`posed.under_light`) without the guessed background and freed of a brightness for the object and for every direction its surface faces: a step of light between
two faces of one colour does not count as structure, while a pattern or an outline that the picture lacks still does.
A pattern fainter than that is not judged. The report gives the share of the surface that carries one (contrast 0.02 to 0.03) and its parts as `faint_pattern`, and the
result line states it from 1 % of the surface up. The absolute colour of a plain part is not judged by any check. In a regular print (stripes, a grid) with a period under 1.4 cells the position check can take one period for the next: a print shifted by a whole period may pass, and a right one may fail.
It also fails for a see-through part that `see_through` does not declare. Its share is the part of the cells the pictures saw that
it judged.

**`view_missing`.** Structure the pictures have that the model's colour and normals cannot explain: the picture's patch is regressed
on the model's colour and normals; a cell is unexplained when the explained share is under 0.5 and the residual over 0.04 in three
quarters of at least four bins, and the unexplained structure is fixed to the surface (photo-consistent over depths of 1.2 cells
each way along the normal), which rejects reflections and moving things. A cell whose agreement test could not run is not judged. Declared `exceptions`
are subtracted as above.

**Clusters.** A picture check fails when it has a connected cluster of at least 3 failing cells (radius 1.57 cells). A defect is found when
it spans at least three neighbouring cells: about 3 x (size / 40)^2 of surface; anything smaller is not found by position, extra and missing. Each of those checks reports its
judged share of the cells the pictures saw. A failing cluster always fails its check; a check without one is `not_run` when it judged under 25 %
(`MIN_CHECK_SHARE`) of those cells, and otherwise passes. For each cluster the report gives its place (scan and asset frame), the number of cells
and area, the displacement vector (position), the part and the pictures that show it. Percentages in messages carry as many digits as it takes
not to read equal to a limit they are under.

**`view_coverage`.** Passes only with no unproven and no beside patch; otherwise it is `not_run`, the largest patches first (those marked
`suspect` before them), each with its part, area, place, why (no picture shows it, or no scan surface lies on it) and the direction to photograph it from:
`photograph_from` has `azimuth_deg` and `elevation_deg` of the camera about the patch, with the frame in `photograph_frame` (azimuth counterclockwise seen from above, zero along
`azimuth_zero_asset`, the scan frame's floor axis in the asset frame; elevation above the floor plane); it is left out when the patch's normals cancel. The empty
direction bins are in the report. What was not proven never counts as passed.

**`view_clear`.** Passes without see-through parts. Otherwise it is `not_run`: "a person must accept: NAME, AREA; the scans show a surface on X cm2
of it, Y cm2 of which no opaque part explains". It never fails: the rim of a real clear part is in the scans. The result can then not read `passed`.
For each part `build/views/clear_<n>.png` shows the two pictures that see it best, each plain and with the part's outline, with its area and X and Y,
so that a person can say "that is glass" or "that is not there". No file in the asset folder can turn the check to `pass`, and there is no approval
mechanism: a person's word is given outside the folder.

**Evidence floors.** `not_run`, with the reason, for fewer than 8 usable pictures that made a scan, or fewer than 6 viewing-direction
bins (12 azimuth sectors of 30 degrees x 5 elevation tiers, edges -90, -10, 15, 40, 65 and 90 degrees) holding such a picture, or no
usable picture for one of the scans; a picture is usable when at most half of the object's pixels are black (8/255 or below) or
saturated (247/255 or above), its contrast over the object is at least 30 grey levels and the object covers at least 2 500 pixels.
Pictures that made no scan are registered but neither fit the asset nor count towards the floors. Also `not_run`: fewer than 3 such
pictures, a scale uncertainty over 5 %, a single scan or overlapping picture sets (`view_depth`, `view_coverage`, `view_clear`), and an error floor that is
unknown or over the ceiling. An exception inside the analysis is an error: every picture check from `view_alignment` to `view_missing` fails with it, and `view_coverage` and `view_clear` are
`not_run`.

**`held_out_photo`.** The held-out photo must be a posed view, identified by the content of its file, that no scan used. It passes when it
registers at 30 or more places and the one translation of the asset that best explains its observations (robust, in mm) is within the
position error floor. It is `not_run`, never `pass`, without views, when the scale uncertainty is over 5 %, when the picture checks could not be
measured or lack the evidence floors, when the position floor is unknown or over the ceiling, when fewer than 30 places registered, and when
it is not a posed picture outside the scans.

**Contact sheets.** `fab simasset views FOLDER` and `check` write `build/views/sheet_overview.png` (five pictures, each a column of
the photograph, the asset's coloured render and the picture with the failing cells marked, with a legend), `cluster_<check>_<n>.png` for the largest
clusters (the photograph, the photograph with the asset's edges in green, and the render, enlarged at the cluster), `clear_<n>.png` for each
see-through part, `report.json` and `cells.json`. `cells.json` holds every measured surface cell, in one frame and one unit (`frame`, `unit`: the asset frame, millimetres of the asset's scale;
`fields` says what each field is): its centre, normal, part, displacement with its half width, the extra and missing
values (null where that check did not judge the cell), and per check whether the cell was judged and whether it failed. It also holds one
list of the model's outside samples (place, normal, part, distance to the scans' surface, whether proven) and one of the missing elements (place, normal, distance).
`check` and `views` print the files they wrote.

**Lengths.** Every length is a multiple of the cell edge (1/40 of the object's size) or of the size `p` of a pixel on the object; none is
fixed in millimetres. The cell: the registration window (2.6), the search (1.4), the cluster radius (1.57), the background taken from the picture at least 1.3 cells from the silhouette, the margin by which the silhouette hides the floor (0.1, and 1.5 pixels for the blur of the outline), the rebuilt floor's reach beyond the model (4 cells and half the object's size), and the depths along the normal at which
the pictures' agreement is tried (up to 1.215 cells each way). The pixel: the agreement depth step (1.355), the directions that count
for the repeatability (determined to within 2), the floor of the held-out photo's spread (0.4) and the observations that count (standard
deviation under 1.8).

**Cost.** The checks work on the pictures at up to 1280 pixels a side, the size the scan step writes, because what they can prove goes with the size of a pixel.
Seventy pictures take about 6 minutes on 4 processes and 5 GB of memory. The work is spread over up to 8 processes and is deterministic: the numbers do not depend on the number of processes.

The comparison does not find: a defect under the stated size (`smallest_provable_defect`); anything under the floor margin; a part that
neither scan shows and that touches the model on less than one patch (a wire); a model that repeats an error common to both scans (an inside corner rounded as they round it); a size error up to `size_error_mm`;
colours beyond what the picture checks judge (position, extra, missing, and the declared `ignore` regions and `exceptions`).
The scans, the pictures and the cameras are taken as true: whoever can write them can make any model pass, so they must come from the person or
from the reconstruction pipeline, never from the builder of the asset.

Plain, glossy surfaces give no scan points: such an object ends incomplete with those patches listed (unproven, no scan surface). That is the
intended answer. Texture on the surface (matt spray, projected or stuck-on marks) closes it.

## Scanning a capture

`fab simasset scan CAPTURE_DIR ASSET_DIR` turns a person's video, photos and one known length into everything `check` reads from
`ASSET_DIR/views/`: `views.json`, `images/`, `scan_a.npz`, `scan_b.npz` and `scan-report.json`. Nothing in it is chosen by a model or by hand
(no frame, object position, floor, start pose or tuned number), so the same capture gives the same views whoever runs it on the same graphics card: every step but the dense stereo runs on the CPU with fixed seeds and repeats to the bit, and the GPU stereo may differ in the last digits between graphics cards. It runs in the
`scan` pixi environment (COLMAP with CUDA, opencv, scipy; `pixi install -e scan`) and needs ffmpeg on `PATH` and an NVIDIA GPU; without one
of them it says so before doing any work, and it checks in seconds that the COLMAP in use is a CUDA build and that the disk has 6 GB free (a scan wrote about 3 GB). It refuses to overwrite an existing `views/` without `--force`. `--work DIR` names a work folder that does not exist yet or is empty; the scan never deletes what it did not make, and refuses a work folder that is, holds or lies inside the capture folder, or lies inside the asset's `views/` or the scan's own work folders.

`CAPTURE_DIR/capture.json` (unknown fields are refused, every message names its field):

```json
{"videos": ["orbit.mp4"], "photos": ["front.jpg", "tape.jpg"],
 "scale": {"type": "markers", "bar_mm": 238.6}}
```

- `scale.type: "markers"`: the printed sheet (`fab simasset sheet -o sheet.pdf --paper a4|letter`) lies flat beside or under the object.
  Print it at 100 % and measure its control bar (the line up the left edge, nominal 240 mm, end tick to end tick; printers rescale) with a ruler; `bar_mm` is that length; one more than 20 % from the nominal is refused as mistyped. Nobody reads pixels. The scan fits both paper layouts (A4 and letter) to the triangulated markers and uses the one with the smaller residual; it refuses, saying the sheet was bent, moved or is another print, when even that residual is more than the larger of 0.5 mm and five times the corner noise. The paper and the residual are in the report. A length (`mm` of a mark or the height) is between 1 mm and 5000 mm, and every number must be finite: a unit slip is refused naming the field.
- `scale.type: "height"`: `{"type": "height", "mm": 142, "reading_mm": 1}`: the height of the object's highest point above the floor, measured with a
  ruler stood on the floor and a book laid flat on top (read the ruler at the book's underside). The scale is that length over the height of the top in the scan above the scan's own
  floor plane. The top is the highest surface, not the highest point: a point counts when each of the two scans holds at least 6 of its own points within two point spacings of it (so a stray point or a floating speck is not
  surface), its local height is the median height of the points of both scans within that radius, and the top is the highest local height. The median takes out the noise a maximum would add; a crest or a knob narrower than
  about four spacings reads lower, by up to about a spacing, and a floating cluster of six points in both scans counts as surface. When no surface supports the top, or no object stands above the floor, the scan fails and says so.
  A top that is plain or glossy has no scan points: the highest surface that is scanned counts, and the scale comes out too large by the height of what is missing. `reading_mm` (default 1) is how far the person's reading may be off,
  as one standard deviation: the ruler is read at the floor and at the book, half a millimetre each, and a book on a domed or knobbed top is not quite level. It dominates for small objects: 1 mm on a 56 mm object is 1.8 % (3.6 % at the stated
  confidence), and on an object under about 40 mm the interval passes the 5 % limit, so use the printed sheet.
- `scale` may be a list of these sources (each type at most once): `[{"type": "markers", "bar_mm": 238.6}, {"type": "height", "mm": 142}]`. The scan then compares them: if two disagree by more than their uncertainties
  allow (their relative uncertainties added in quadrature), it fails and names both values and the lengths that gave them, which catches a mistyped number. Sources that agree are combined by inverse variance, and the result is never stated
  tighter than half the smallest uncertainty among them, because they share one reconstruction.
- The scale's `relative_uncertainty` is computed, never typed: two standard deviations of the combined terms (markers: the corner noise
  propagated through the similarity fit (checked against a bootstrap over markers), a floor of 0.1 % for errors that scatter does not show, the reading of the bar, 0.5 mm over 240 mm; marks: pixel reading, surface patch, the difference between
  the two scans, the reading of the length; height: the reading, half the difference between the tops of the two scans, the floor's noise, half the point spacing at the top and the noise of the top patch). It is in `scan-report.json` with the terms.
  The height needs the object in metres to be found (`scan.extract` has limits in metres), so the scan starts from a first guess of the scale and repeats the object search and the top at the new scale until the scale changes by less than 0.2 %.

Steps, all with fixed seeds and limits: ffmpeg frames (the camera's path, measured by the change between neighbouring frames, is cut into 100 equal stretches and the sharpest frame of each is kept, so a pause adds no pictures; near-duplicates dropped),
photos with their EXIF turn, all at most 2000 px; COLMAP SIFT, exhaustive matching and incremental mapping on one thread (the same pictures give the same reconstruction; more threads do not) with one lens model per video and one
per photo camera, the largest model kept; the registered pictures are split into two scans by rule (a few evenly spaced in azimuth are held out;
the rest are cut into three rings by height and dealt alternately to scan A and scan B in azimuth order, so both scans see all round the object at every height);
each scan gets undistorted pictures of at most 1280 px, CUDA patch-match stereo and fusion with normals (on cameras whose principal point is moved to the stereo's pixel centres, half a pixel from COLMAP's cameras); the floor is the largest plane facing up
(seeded RANSAC, then least squares, normal towards the cameras). With the printed sheet the floor is the scan's plane at the sheet, which must agree with the sheet's plane within 3 degrees and twice the plane tolerance, else the scan fails; without it, it is the nearest plane below the point the cameras look at among the planes that carry a strong share of the support there (a table under the object, not the room's floor), and a weaker plane nearer the object makes it unclear what the object stands on and fails the scan. The object is found by `scan.extract`, as `check` finds it. After the scale, the median distance of the cameras from the object must be between 3 cm and 15 m (a hand-held camera), else the scan names the likely unit slip.
`views.json` has no `asset_pose`: `check` finds the pose itself. The pictures in the file are the undistorted ones, so it has no `radial`.

Result: exit 0 only when `check` can use `views/`; 1 when the capture cannot give usable views (nothing is written to `views/`; the reasons, in plain words
with what to film again, are printed and written to `ASSET_DIR/scan-report.json`); 2 when it refused to start; 3 when it stopped on an unexpected error of the program (the report says so and holds the details). The printed summary gives the object's size and the cameras' distance, and warns when more than 1 % of the object's points were left out as floor texture (the count, the share and their height range are in the report). `scan-report.json` holds the
pictures used and refused with the reason, the reprojection error, the scale and its terms, the floor, the two scans' difference on the object (median and 95 %, mm),
the directions round the object with no picture within 30 degrees (azimuth from the first picture, elevation), the share of the object's convex outline in the pictures that has no scan point near it
(little texture, or a hollow; the mean over up to 24 pictures and the worst picture) and the ids of the held-out pictures. To use a held-out picture, copy `views/images/ID.jpg` into the asset folder and list it
in `asset.json` as the held-out photo: `check` identifies it by the content of the file. Reasons for exit 1 include too few registered pictures, a scale uncertain
to over 5 % (over which every picture check is not run), no floor or no object in the scan, scans that share no surface, and more than 50 % of the outline without depth (a warning from 15 %).

## Filming an object

- **One known length, in this order of preference**: (1) the printed sheet (`fab simasset sheet`) laid flat on the floor under or beside the object, with its control bar
  measured; it needs no reading of pixels and gives the floor the texture the reconstruction needs. (2) The object's height: a ruler on the floor and a book laid flat on the highest point,
  read to the millimetre; it needs no printer, but the top must be textured so that the scan shows it. (3) Tape marks of a known length on the object's surface, photographed from the front. Give two sources when you can: a
  mistyped number then fails the scan instead of scaling the object wrongly. Do not move the sheet or the object while filming.
- **Light**: even, soft and constant (daylight in the shade, or lamps all round); no flash, no moving shadows, no glare on shiny parts.
- **Camera**: lock focus and exposure (tap and hold on a phone), keep one zoom, film in sharp, high resolution (1080p or better), steady.
- **Loops**: three slow loops round the object at low, medium and high camera height, the object about as large in the picture as it
  can be while staying whole. A loop takes 30 to 60 seconds; every part must be seen in consecutive frames from slightly different positions (overlap).
  Add photos of every side you can, and of any tape marks.
- **Texture**: plain or shiny surfaces (white plastic, gloss paint, glass) give no depth. Put patterned tape or removable matt spray with speckles on them, or
  film a spare coated copy; the report says how much of the outline has no depth. A tape mark is placed on the scan, so
  both of its ends must lie on a textured surface that the scan shows (within a few pixels of each end in the photo); a tape stretched across an opening has no surface under it and does not work.
- **Underside and hidden sides**: the scan shows what the cameras see. Turn the object (and film again with a new sheet position) for an underside you want
  proven; sides never filmed stay unproven.
- **Do not**: move the object, change the zoom, touch the object, let people or pets walk through the picture, or use video from a stabilising
  camera mode that crops differently over time.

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

- Limits an author runs into: at most 64 collision objects in the `collision` collection; declared `exceptions` cover at most 5 % of
  the surface and `ignore` regions at most 10 % of the object's picture area; the picture checks find a defect only when it spans at
  least 3 neighbouring cells (cells are 1/40 of the object's size across), and `view_depth` only above the smallest provable defect it reports; a `clear` thickness is at most 5 mm.
- Textures are baked at one scale; very thin features need `bake_extrusion` or a higher `texture_px`.
- The slide test fixes friction against a flat surface. It says nothing about rolling or torsional friction, which stay at MuJoCo's
  defaults and are inactive at `condim` 3.
- `check` compares the model with its own source facts, with geometry and, when `views/views.json` exists, with posed pictures and a scan. It cannot tell whether a sourced mass or size is right.
