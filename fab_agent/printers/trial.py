"""Try a machine without touching it: slice test parts in every material and quality, and check the print files."""

from __future__ import annotations

import tempfile
from pathlib import Path

import trimesh

from fab_agent.gcode_check import check
from fab_agent.job import Job
from fab_agent.printers.base import Machine
from fab_agent.slicer import PrintPreferences, slice_part


def try_machine(machine: Machine) -> dict:
    w, d, _ = machine.build_volume
    reach = 0.6 if machine.round else 0.85                          # a square this wide still fits a round bed
    parts = {"small box": (30, 20, 3), "wide plate": (round(w * reach), round(d * reach), 1)}
    runs = [("small box", m, f) for m in machine.materials for f in machine.processes]
    runs.append(("wide plate", next(iter(machine.materials)), "standard"))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (part, material, fineness) in enumerate(runs):
            row = {"part": part, "material": material, "fineness": fineness}
            stl = Path(tmp) / f"{k}.stl"
            trimesh.creation.box(parts[part]).export(stl)
            try:
                report = check(Job.load(slice_part(stl, Path(tmp) / str(k), machine, PrintPreferences(material, "standard", fineness))),
                               material, machine)
                row |= {"passed": report["passed"], "nozzle_c": report["max_nozzle_c"], "bed_c": report["max_bed_c"],
                        "failures": report["failures"]}
            except RuntimeError as err:
                row |= {"passed": False, "failures": [str(err)]}
            results.append(row)
    return {"passed": all(r["passed"] for r in results), "machine": machine.describe(),
            "origin": "centre of the bed" if machine.bounds[0] < 0 else "corner of the bed",
            "travel_mm": machine.travel, "limits_c": {k: [m.nozzle_max_c, m.bed_max_c] for k, m in machine.materials.items()},
            "compare_with_maker": "bed size, origin and limits_c; lower a limit that is above the maker's rating",
            "results": results}
