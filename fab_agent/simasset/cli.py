"""`fab simasset ...`: build, check, render and compare a simulation asset folder.

  fab simasset build FOLDER
      run FOLDER/asset.py in Blender, bake textures, export meshes and a GLB, write build/asset.xml and build/scene.xml
  fab simasset check FOLDER
      measure the built asset against asset.json (size, mass plausibility, inertia, collision shape, textures, drop and slide
      tests, sources, the posed views and the held-out photo); writes build/report.json. Exit code 0: nothing failed
      and, when FOLDER has views/views.json, every picture check and the held-out photo ran ("passed"); 1: a check failed; 3: nothing failed but a
      picture check or the held-out photo was not run ("incomplete: N not run"). Without views.json the result says "no comparison with pictures"
  fab simasset views FOLDER
      write the contact sheets (overview, a close-up per cluster: picture, coloured render, marked cells, and a sheet per see-through part) of the posed views in
      FOLDER/views/views.json to FOLDER/build/views/, the measurements to build/views/report.json and every cell's measurements to
      build/views/cells.json (place, normal, part, displacement, flags, and the surface samples); `check` runs the same measurements
      and judges them
  fab simasset scan CAPTURE_DIR ASSET_DIR [--force] [--keep-work] [--work DIR]
      CAPTURE_DIR/capture.json (videos, photos, one known length) becomes ASSET_DIR/views/ (views.json, images/, scan_a.npz, scan_b.npz,
      scan-report.json) with no judgement by a person or a model: frames, the two disjoint sets of pictures, floor, object and scale all come
      from fixed rules (see fab_agent/simasset/scanner.py and docs/sim-assets.md, Filming an object). Needs COLMAP with CUDA, ffmpeg and an
      NVIDIA GPU; says so before doing any work when one is missing. Exit 0 only when `check` can use the result; 1: the capture cannot
      be used (reasons and what to film again are printed and written to ASSET_DIR/scan-report.json); 2: refused before any work; 3: stopped by an unexpected error of the program (the report has the details)
  fab simasset sheet -o FILE.pdf [--paper a4|letter]
      the printable sheet of square markers with a control bar and a patterned area for the object (scale for `scan`)
  fab simasset render FOLDER [--file scene.xml|asset.xml] [--pos X Y Z] [--target X Y Z] [--fov DEG] [--up X Y Z] [--size W H]
                              [--light studio|room] [--exposure STOPS] [--out PNG]
      a Filament render from a camera, in the grey studio light (default) or MuJoCo's own (room)
  fab simasset compare FOLDER PAIRS.json [--file scene.xml|asset.xml] [--light studio|room] [--exposure STOPS] [--out PNG] [--final]
      fit a camera to a photo from 2D-3D point pairs, render from it, write photo | render and print the reprojection error
      (how well the camera fits the pairs, not how realistic the model is); with a "mask" polygon in PAIRS.json also the
      silhouette overlap and colour difference; with a "focal_px" number (pixels of the full photo) only the pose is fitted
      and the result says so. The held-out photo needs --final

`build` runs in the cad environment (it needs Blender, found through $FAB_BLENDER, then PATH); `scan` and `sheet` run in the `scan`
pixi environment (or the interpreter in $FAB_SCAN_PYTHON); `check`, `views`, `render` and
`compare` need mujoco 4.2 with Filament and run in the `simasset` pixi environment; from another environment they are dispatched to it with
`pixi run --frozen -e simasset`, or to the interpreter in $FAB_SIMASSET_PYTHON. `build` itself dispatches the
normal-map step to the same environment.
"""

from __future__ import annotations

import sys

from fab_agent.simasset import dispatch
MODULES = {"check": "fab_agent.simasset.check", "views": "fab_agent.simasset.viewcheck", "render": "fab_agent.simasset.render", "compare": "fab_agent.simasset.render",
           "scan": "fab_agent.simasset.scanner", "sheet": "fab_agent.simasset.sheet"}
SCAN_ENVIRONMENT = ("scan", "sheet")  # these run in the `scan` environment


def _dispatch(command: str, args: list[str]) -> int:
    module = MODULES[command]
    argv = ([command] if module.endswith("render") else []) + args
    try:
        return dispatch.run_module(module, argv, env="scan" if command in SCAN_ENVIRONMENT else "simasset").returncode
    except EnvironmentError as err:
        print(f"fab simasset {command}: {err}", file=sys.stderr)
        return 2


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in ("build", *MODULES):
        print(__doc__)
        return 0 if argv[:1] in ([], ["-h"], ["--help"]) else 2
    if argv[0] == "build":
        from fab_agent.simasset import build
        return build.main(argv[1:])
    return _dispatch(argv[0], argv[1:])
