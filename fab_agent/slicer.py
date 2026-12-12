"""Headless slicing for the Bambu Lab A1 with OrcaSlicer.

The part is placed at the bed centre here and the slicer is run with arrange and auto-orient off,
so the orientation chosen when modelling is the orientation printed (Arrange would otherwise turn
long parts to the Y axis on this printer whose bed moves). The build plate is always named: the CLI default
is the Cool Plate, which heats the bed for the wrong surface.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
ORCA = ROOT / ".tools/orca/squashfs-root/AppRun"
PROFILES = ROOT / "external/orca-profiles/resources/profiles/BBL"
BED_CENTRE = (128.0, 128.0)
BED_TYPE = "Textured PEI Plate"

MACHINE = "machine/Bambu Lab A1 0.4 nozzle.json"
FILAMENTS = {"PLA": "filament/Bambu PLA Basic @BBL A1.json",
             "PETG": "filament/Bambu PETG HF @BBL A1.json",
             "TPU": "filament/Bambu TPU 95A HF @BBL A1.json"}
PROCESSES = {"draft": "process/0.28mm Extra Draft @BBL A1.json",
             "standard": "process/0.20mm Standard @BBL A1.json",
             "fine": "process/0.12mm Fine @BBL A1.json"}
STRENGTH = {"light": ["--wall-loops", "2", "--sparse-infill-density", "10%"],
            "standard": [],
            "strong": ["--wall-loops", "4", "--sparse-infill-density", "40%"]}


@dataclass
class PrintPreferences:
    material: str = "PLA"
    strength: str = "standard"
    fineness: str = "standard"

    def validate(self) -> None:
        if self.material not in FILAMENTS:
            raise ValueError(f"material {self.material!r}: one of {sorted(FILAMENTS)}")
        if self.strength not in STRENGTH:
            raise ValueError(f"strength {self.strength!r}: one of {sorted(STRENGTH)}")
        if self.fineness not in PROCESSES:
            raise ValueError(f"fineness {self.fineness!r}: one of {sorted(PROCESSES)}")


def place_on_bed(stl: Path, out: Path) -> Path:
    mesh = trimesh.load(stl)
    lo, hi = mesh.bounds
    mesh.apply_translation([BED_CENTRE[0] - (lo[0] + hi[0]) / 2, BED_CENTRE[1] - (lo[1] + hi[1]) / 2, -lo[2]])
    mesh.export(out)
    return out


def slice_part(stl: Path, out_dir: Path, prefs: PrintPreferences = PrintPreferences(),
               extra: list[str] | None = None, timeout_s: int = 600) -> Path:
    """Slice one part; returns the `.gcode.3mf`. Raises CalledProcessError with the slicer log on failure."""
    prefs.validate()
    out_dir.mkdir(parents=True, exist_ok=True)
    placed = place_on_bed(stl, out_dir / f"{stl.stem}.onbed.stl")
    job = out_dir / f"{stl.stem}.gcode.3mf"
    cmd = ["xvfb-run", "-a", str(ORCA), "--slice", "0", "--strict", "--orient", "0", "--arrange", "0",
           "--curr-bed-type", BED_TYPE,
           "--load-settings", f"{PROFILES / MACHINE};{PROFILES / PROCESSES[prefs.fineness]}",
           "--load-filaments", str(PROFILES / FILAMENTS[prefs.material]),
           *STRENGTH[prefs.strength], *(extra or []),
           "--outputdir", str(out_dir), "--export-3mf", job.name, str(placed)]
    run = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=timeout_s)
    (out_dir / "slice.log").write_text(run.stdout + run.stderr)
    if run.returncode != 0 or not job.exists():
        raise subprocess.CalledProcessError(run.returncode, cmd, run.stdout, run.stderr)
    return job
