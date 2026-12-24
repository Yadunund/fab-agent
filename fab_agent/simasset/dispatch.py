"""Run a module of this package in the interpreter that has mujoco 4.2 with the Filament renderer.

The interpreter is $FAB_SIMASSET_PYTHON, else the running one when it has mujoco 4.2 and mujoco.rendering.filament, else the
`simasset` pixi environment.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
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


def run_module(module: str, argv: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([*python_command(), "-m", module, *argv], cwd=ROOT, capture_output=capture, text=True)
