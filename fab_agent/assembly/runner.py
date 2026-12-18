"""Run a design folder's assembly.py and write assembly.step.

assembly.py defines `build()` returning the bodies: a list of build123d solids, each with a `label` (its name), or a
dict {name: solid}. A module-level `parts` or `bodies` of the same kind is accepted instead of `build`.

    python -m fab_agent.assembly.runner FOLDER
"""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

from fab_agent.assembly.io import export_assembly, load_assembly

TIMEOUT_S = 900


def _run(folder: Path) -> None:
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    ns = runpy.run_path(str(folder / "assembly.py"), run_name="assembly")
    if callable(ns.get("build")):
        bodies = ns["build"]()
    elif "parts" in ns or "bodies" in ns:
        bodies = ns.get("parts", ns.get("bodies"))
    else:
        raise SystemExit("assembly.py must define build() returning the bodies (or a list `parts`)")
    export_assembly(bodies, folder / "assembly.step")


def build_folder(folder: Path) -> tuple[dict, str]:
    """Run assembly.py in a subprocess and load the resulting assembly.step back. Returns (bodies, error text);
    the error text is empty on success."""
    folder = Path(folder).resolve()
    if not (folder / "assembly.py").is_file():
        return {}, f"{folder}/assembly.py does not exist"
    step = folder / "assembly.step"
    step.unlink(missing_ok=True)
    try:
        run = subprocess.run([sys.executable, "-m", "fab_agent.assembly.runner", str(folder)], capture_output=True,
                             text=True, timeout=TIMEOUT_S, cwd=Path(__file__).resolve().parents[2])
    except subprocess.TimeoutExpired:
        return {}, f"assembly.py took longer than {TIMEOUT_S} s"
    if run.returncode != 0 or not step.is_file():
        return {}, (run.stderr or run.stdout).strip()[-3000:]
    return load_assembly(step), ""


def ensure_step(folder: Path) -> tuple[dict, str]:
    """The bodies of the folder's assembly.step; it is rebuilt when assembly.py is newer or the step file is missing."""
    folder = Path(folder).resolve()
    step, script = folder / "assembly.step", folder / "assembly.py"
    if step.is_file() and (not script.is_file() or step.stat().st_mtime >= script.stat().st_mtime):
        return load_assembly(step), ""
    return build_folder(folder)


if __name__ == "__main__":
    _run(Path(sys.argv[1]).resolve())
