"""Headless slicing with OrcaSlicer, for any machine that has profiles for it.

The part is placed at the bed centre here and the slicer is run with arrange and auto-orient off, so the orientation
chosen when modelling is the orientation printed.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import trimesh

from fab_agent import shape
from fab_agent.job import Job
from fab_agent.printers.base import Machine

ROOT = Path(__file__).resolve().parents[1]
ORCA = ROOT / ".tools/orca/squashfs-root/AppRun"
STRENGTH = {"light": ["--wall-loops", "2", "--sparse-infill-density", "10%"],
            "standard": [],
            "strong": ["--wall-loops", "4", "--sparse-infill-density", "40%"]}

BRIM_NOTE = "brim: the print has a thin flat border on the bed to hold it down; peel or trim it off afterwards"
BRIM = ["--brim-type", "outer_only", "--brim-width", "5"]
NO_BRIM = ["--brim-type", "no_brim"]        # the profiles leave it to the slicer, which adds one to long, flat parts too


class SliceError(RuntimeError):
    pass


@dataclass
class PrintPreferences:
    material: str = "PLA"
    strength: str = "standard"
    fineness: str = "standard"

    def validate(self, machine: Machine) -> None:
        if self.material not in machine.materials:
            raise ValueError(f"material {self.material!r} on {machine.name}: one of {sorted(machine.materials)}")
        if self.strength not in STRENGTH:
            raise ValueError(f"strength {self.strength!r}: one of {sorted(STRENGTH)}")
        if self.fineness not in machine.processes:
            raise ValueError(f"fineness {self.fineness!r} on {machine.name}: one of {sorted(machine.processes)}")


def place_on_bed(stl: Path, out: Path, centre: tuple[float, float]) -> Path:
    mesh = trimesh.load(stl)
    lo, hi = mesh.bounds
    mesh.apply_translation([centre[0] - (lo[0] + hi[0]) / 2, centre[1] - (lo[1] + hi[1]) / 2, -lo[2]])
    mesh.export(out)
    return out


def _reasons(result: Path) -> list[str]:
    """The slicer's own words about the part, such as a piece that would print in mid-air."""
    try:
        return [w["text"] for w in json.loads(result.read_text())["warnings"] if w.get("text")]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def slice_part(stl: Path, out_dir: Path, machine: Machine, prefs: PrintPreferences = PrintPreferences(),
               extra: list[str] | None = None, timeout_s: int = 600, notes: list[str] | None = None) -> Path:
    """Slice one part, with a brim when it needs one; returns the `.gcode.3mf`. What a person should know about the
    print is added to `notes`. Raises SliceError when the slicer refuses, or when the sliced file would not print as the part."""
    prefs.validate(machine)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    placed = place_on_bed(stl, out_dir / f"{stl.stem}.onbed.stl", machine.bed_centre)
    job = out_dir / f"{stl.stem}.gcode.3mf"
    mesh = trimesh.load(placed)
    brim = shape.needs_brim(mesh)
    cmd = ["xvfb-run", "-a", str(ORCA), "--slice", "0", "--strict", "--orient", "0", "--arrange", "0",
           "--curr-bed-type", machine.materials[prefs.material].plate,
           "--load-settings", f"{machine.profile};{machine.processes[prefs.fineness]}",
           "--load-filaments", str(machine.materials[prefs.material].profile),
           *STRENGTH[prefs.strength], *machine.slicer_args, *(BRIM if brim else NO_BRIM), *(extra or []),
           "--outputdir", str(out_dir), "--export-3mf", job.name, str(placed)]
    run = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=timeout_s)
    (out_dir / "slice.log").write_text(run.stdout + run.stderr)
    if run.returncode != 0 or not job.exists():
        said = _reasons(out_dir / "result.json") or [l.strip() for l in (run.stdout + run.stderr).splitlines() if "error" in l.lower()]
        raise SliceError(f"the slicer refused this part on {machine.name}: {' | '.join(said[:3]) or f'exit {run.returncode}'}")
    has_brim = Job.load(job).has_brim()
    if brim and not has_brim:
        raise SliceError("this part stands on too little of the bed to hold without a brim, and the slicer added none; stand it on a wider face")
    refuse, warn = shape.print_problems(mesh, Job.load(job), machine.nozzle_mm, machine.nozzle_offset)
    if refuse:
        raise SliceError("; ".join(refuse))
    if notes is not None:
        notes += ([BRIM_NOTE] if has_brim else []) + warn
    return job
