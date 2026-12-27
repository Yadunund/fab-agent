"""Run a module of this package in the interpreter that has mujoco 4.2 with the Filament renderer.

The interpreter is $FAB_SIMASSET_PYTHON, else the running one when it has mujoco 4.2 and mujoco.rendering.filament, else the
`simasset` pixi environment.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def has_mujoco_4_2_with_filament() -> bool:
    """Whether this interpreter has mujoco 4.2 and its Filament renderer (the `mujoco-studio` package)."""
    try:
        if not importlib.metadata.version("mujoco").startswith("4.2"):
            return False
        return importlib.util.find_spec("mujoco.rendering.filament") is not None
    except (importlib.metadata.PackageNotFoundError, ImportError, ValueError):
        return False


def python_command() -> list[str]:
    if os.environ.get("FAB_SIMASSET_PYTHON"):
        return [os.environ["FAB_SIMASSET_PYTHON"]]
    if has_mujoco_4_2_with_filament():
        return [sys.executable]
    return ["pixi", "run", "--frozen", "-e", "simasset", "python"]


def scan_python_command() -> list[str] | None:
    """The interpreter of the `scan` environment (COLMAP, opencv, scipy): $FAB_SCAN_PYTHON, else the running one when `colmap` is on its PATH and
    it has opencv, else the `scan` pixi environment when it is installed; None when there is none."""
    if os.environ.get("FAB_SCAN_PYTHON"):
        return [os.environ["FAB_SCAN_PYTHON"]]
    if shutil.which("colmap") and importlib.util.find_spec("cv2") is not None:
        return [sys.executable]
    if (ROOT / ".pixi" / "envs" / "scan" / "bin" / "colmap").is_file():
        return ["pixi", "run", "--frozen", "-e", "scan", "python"]
    return None


def run_module(module: str, argv: list[str], capture: bool = False, env: str = "simasset") -> subprocess.CompletedProcess:
    if env == "scan":
        cmd = scan_python_command()
        if cmd is None:
            raise EnvironmentError("the `scan` environment is not installed: run `pixi install -e scan` (COLMAP with CUDA, about 2 GB)")
    else:
        cmd = python_command()
    try:
        return subprocess.run([*cmd, "-m", module, *argv], cwd=ROOT, capture_output=capture, text=True)
    except FileNotFoundError as err:
        raise EnvironmentError(f"`{cmd[0]}` was not found (the environment itself may be installed): "
                               + ("put pixi on PATH, see https://pixi.sh" if cmd[0] == "pixi" else "check the interpreter path you gave in the environment variable")) from err
