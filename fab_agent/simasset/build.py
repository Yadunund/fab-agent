"""`fab simasset build FOLDER`: Blender bakes and exports, then asset.xml and scene.xml are written.

Runs in the cad environment (numpy, scipy, jsonschema); only Blender runs the script that needs bpy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from fab_agent.simasset import dispatch, envlight, meshgeom, schema, stage
from fab_agent.simasset.meshgeom import about_com, convex_solid, inertia_valid, read_obj, solid  # noqa: F401

BLENDER_RUN = Path(__file__).with_name("blender_run.py")
TORSIONAL, ROLLING = 0.005, 0.0001  # MuJoCo's default torsional and rolling coefficients; condim 3 does not use them
# The contact time constant is at least twice the 2 ms timestep that scene.xml sets (MuJoCo raises a shorter one to that
# value), and stiff enough that a resting asset sinks by well under a millimetre.
CONTACT_SOLREF = "0.005 1"
# The collision geoms outrank the floor (priority 0), so MuJoCo uses their friction alone instead of the larger of the two.
CONTACT_PRIORITY = 1
MAX_BLENDER_SECONDS = 3600
# Files and folders `build` writes; the manifest hashes exactly these.
BUILT_FILES = ("asset.xml", "scene.xml", "build.json", "asset.glb", "blender_report.json", "blender.log")
BUILT_DIRS = ("meshes", "textures")
# Outputs of an earlier build or check that must not survive into a new build.
STALE_FILES = ("blender_report.json", "asset.xml", "scene.xml", "build.json", "manifest.json", "asset.glb", "report.json")


FILE_SUFFIX = {"normal": "normal_filament"}  # the normal layer reads the map in the frame Filament uses


class BuildError(Exception):
    pass


def find_blender() -> str:
    """The Blender binary: $FAB_BLENDER, else `blender` on PATH. Needs Blender 4.x."""
    candidates = []
    if os.environ.get("FAB_BLENDER"):
        candidates.append(os.environ["FAB_BLENDER"])
    elif shutil.which("blender"):
        candidates.append(shutil.which("blender"))
    if not candidates:
        raise BuildError("Blender 4.x not found: set FAB_BLENDER to the binary or put `blender` on PATH")
    path = candidates[0]
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60, env=_blender_env(None)).stdout
    except (OSError, subprocess.SubprocessError) as err:
        raise BuildError(f"cannot run Blender at {path}: {err}") from err
    m = re.search(r"Blender (\d+)\.(\d+)", out)
    if not m or int(m.group(1)) < 4:
        raise BuildError(f"{path} is {m.group(0) if m else 'not Blender'}; Blender 4.x is needed")
    return path


def _blender_env(home: Path | None) -> dict:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(home or tempfile.gettempdir())}
    for k in ("FAB_BLENDER_THREADS", "FAB_BLENDER_DEVICE"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def load_asset(folder: Path) -> dict:
    path = folder / "asset.json"
    if not path.is_file():
        raise BuildError(f"{path} is missing")
    try:
        asset = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise BuildError(f"{path} is not valid JSON: {err}") from err
    problems = schema.problems(asset)
    if problems:
        raise BuildError("asset.json is not valid:\n" + "\n".join(problems))
    return asset


def _tail(text: str, lines: int = 15) -> str:
    kept = [l for l in text.splitlines() if l.strip()]
    return "\n".join(kept[-lines:])


def run_blender(folder: Path) -> dict:
    """Run blender_run.py on the folder; the report of this run, or a BuildError that names what went wrong."""
    blender = find_blender()
    if os.environ.get("FAB_BLENDER_DEVICE", "cpu") not in ("cpu", "gpu"):
        raise BuildError(f"FAB_BLENDER_DEVICE must be cpu or gpu, not {os.environ['FAB_BLENDER_DEVICE']!r}")
    out = folder / "build"
    for old in ("meshes", "textures"):
        shutil.rmtree(out / old, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    for name in STALE_FILES:
        (out / name).unlink(missing_ok=True)
    home = out / ".blender_home"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir()
    cmd = [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(BLENDER_RUN), "--", str(folder)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_blender_env(home), timeout=MAX_BLENDER_SECONDS)
    except subprocess.TimeoutExpired as err:
        raise BuildError(f"Blender did not finish within {MAX_BLENDER_SECONDS} s and was stopped; "
                         "reduce texture_px or the geometry of asset.py") from err
    finally:
        shutil.rmtree(home, ignore_errors=True)
    (out / "blender.log").write_text(proc.stdout + "\n" + proc.stderr)
    report_path = out / "blender_report.json"
    report = None
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            report = None
    errors = list((report or {}).get("errors") or [])
    if proc.returncode != 0 or report is None or errors:
        if not errors:
            why = "wrote no report" if report is None else "reported no error"
            errors = [f"Blender exited with {proc.returncode} and {why}; the end of its output:\n{_tail(proc.stderr + chr(10) + proc.stdout)}"]
        raise BuildError("\n".join(errors))
    return report


def mass_properties(folder: Path, asset: dict, report: dict) -> dict:
    """Mass, centre and inertia tensor about the centre for the body (see meshgeom.body_properties)."""
    densities = {p["name"]: p.get("density_kg_m3") for p in asset.get("parts", [])}
    try:
        out = meshgeom.body_properties(
            folder / "build" / "meshes", float(asset["mass_kg"]["value"]), densities, list(report["objects"]),
            list(report["collision"]), asset.get("com_m", {}).get("value"),
            closed_hint={n: o["closed"] for n, o in report["objects"].items()})
    except ValueError as err:
        raise BuildError(str(err)) from err
    if not inertia_valid(np.array(out["inertia_kg_m2"])):
        raise BuildError(f"the inertia of the {out['method']} method is not physically valid: {out['inertia_kg_m2']}")
    return out


def _fmt(values) -> str:
    return " ".join(f"{float(x):.9g}" for x in values)


def asset_xml(asset: dict, report: dict, props: dict, normal_layer: bool = True) -> str:
    q = quoteattr
    name = asset["name"]
    low, mu, high = (float(x) for x in asset["friction"]["slide"])
    vis, col = sorted(report["objects"]), sorted(report["collision"])
    roles = [("basecolor", "sRGB", "rgb"), ("normal", "linear", "normal"), ("orm", "linear", "orm")]
    if not normal_layer:
        roles = [r for r in roles if r[0] != "normal"]
    tex, mats, meshes, vgeoms, cgeoms = [], [], [], [], []
    for n in vis:
        for role, space, _ in roles:
            tex.append(f'    <texture name={q(f"{n}_{role}")} type="2d" file={q(f"textures/{n}_{FILE_SUFFIX.get(role, role)}.png")} colorspace="{space}"/>')
        layers = "\n".join(f'      <layer role="{xml_role}" texture={q(f"{n}_{role}")}/>' for role, _, xml_role in roles)
        alpha = float(report["objects"][n].get("alpha", 1.0))
        rgba = f' rgba="1 1 1 {alpha:.9g}"' if alpha < 1.0 else ""
        mats.append(f'    <material name={q(n + "_mat")}{rgba}>\n{layers}\n    </material>')
        meshes.append(f'    <mesh name={q(n)} file={q(f"meshes/{n}.obj")} inertia="shell"/>')
        vgeoms.append(f'      <geom name={q("v_" + n)} type="mesh" mesh={q(n)} material={q(n + "_mat")} '
                      f'contype="0" conaffinity="0" group="0" mass="0"/>')
    for n in col:
        meshes.append(f'    <mesh name={q(n)} file={q(f"meshes/{n}.obj")}/>')
        cgeoms.append(f'      <geom name={q("c_" + n)} type="mesh" mesh={q(n)} group="3" rgba="0.9 0.3 0.3 0.3" condim="3" '
                      f'friction="{mu:g} {TORSIONAL} {ROLLING}" solref="{CONTACT_SOLREF}" priority="{CONTACT_PRIORITY}" mass="0"/>')
    i = np.array(props["inertia_kg_m2"])
    full = _fmt([i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]])
    return f"""<mujoco model={q(name)}>
  <custom>
    <numeric name="friction_slide_range" data="{low:g} {high:g}"/>
  </custom>
  <asset>
{chr(10).join(tex)}
{chr(10).join(mats)}
{chr(10).join(meshes)}
  </asset>
  <worldbody>
    <body name={q(name)} pos="0 0 0">
      <freejoint name={q(name + "_free")}/>
      <inertial pos="{_fmt(props['com_m'])}" mass="{props['mass_kg']:.9g}" fullinertia="{full}"/>
{chr(10).join(vgeoms)}
{chr(10).join(cgeoms)}
    </body>
  </worldbody>
</mujoco>
"""


def filament_maps(folder: Path, xml: str) -> dict:
    """Write the normal maps in Filament's frame (see filament_normals) in the simasset environment; returns its summary."""
    probe = folder / "build" / "frames.xml"
    probe.write_text(xml)
    try:
        done = dispatch.run_module("fab_agent.simasset.filament_normals", [str(folder), str(probe)], capture=True)
    finally:
        probe.unlink()
    if done.returncode != 0:
        raise BuildError(f"the normal-map step failed in the simasset environment:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def hash_tree(root: Path) -> dict:
    """SHA-256 of every file `build` writes under `root` (not renders, report.json or the manifest itself)."""
    files = [root / f for f in BUILT_FILES if (root / f).is_file()]
    for d in BUILT_DIRS:
        files += [p for p in sorted((root / d).rglob("*")) if p.is_file()]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def build(folder: Path) -> dict:
    folder = folder.resolve()
    asset = load_asset(folder)
    report = run_blender(folder)
    props = mass_properties(folder, asset, report)
    out = folder / "build"
    frames = filament_maps(folder, asset_xml(asset, report, props, normal_layer=False))
    (out / "asset.xml").write_text(asset_xml(asset, report, props))
    envlight.studio_file(out / stage.ENV_TEXTURE)
    (out / "scene.xml").write_text(stage.scene_xml(asset["name"], float(asset["friction"]["slide"][1])))
    summary = {"name": asset["name"], "mujoco_version": frames["mujoco"], "normal_maps": frames["objects"], "inertia": props, "warnings": report.get("warnings", []) + props.get("warnings", []),
               "objects": sorted(report["objects"]), "collision": sorted(report["collision"]), "device": report.get("device")}
    see_through = {n: o["alpha"] for n, o in sorted(report["objects"].items()) if o.get("alpha", 1.0) < 1.0}
    if see_through:
        summary["alpha"] = see_through
    (out / "build.json").write_text(json.dumps(summary, indent=2))
    (out / "manifest.json").write_text(json.dumps(hash_tree(out), indent=2))
    return summary


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: fab simasset build FOLDER", file=sys.stderr)
        return 2
    try:
        summary = build(Path(argv[0]))
    except BuildError as err:
        print(f"build failed:\n{err}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0
