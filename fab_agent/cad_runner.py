"""Run one build123d script in a separate process and report the part it builds.

The script must assign the finished solid, placed as it will be printed (resting on z = 0), to a
variable named `part`, and declare what it meant in `intent` (fab_agent.intent). The runner exports
STEP and STL and reports validity, size, volume, the printability findings from augura and every way
the part differs from its declared intent. Usage: python -m fab_agent.cad_runner SCRIPT OUT_DIR X Y Z NOZZLE
(build volume and nozzle diameter in mm)
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

MESH_TOLERANCES_MM = (0.01, 0.005, 0.002, 0.02)


def _joined(mesh, volume: float):
    """The mesh with corners within a micrometre made one, which closes the seams some CAD files have; None when it stays open
    or is no longer the part."""
    mesh.merge_vertices(digits_vertex=3)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    return mesh if mesh.is_watertight and abs(mesh.volume - volume) < 0.005 * volume else None


def export_mesh(part, path: Path) -> bool:
    """Export the STL; True when it is closed. The mesher can skip tiny faces at one tolerance and not at another."""
    import build123d as bd
    import trimesh
    from fab_agent import existing
    for tolerance in MESH_TOLERANCES_MM:
        bd.export_stl(part, str(path), tolerance=tolerance, angular_tolerance=0.1)
        mesh = trimesh.load(path)
        if mesh.is_watertight:
            return True
        if isinstance(mesh, trimesh.Trimesh) and (mesh := _joined(mesh, part.volume)):
            mesh.export(path)
            return bool(trimesh.load(path).is_watertight)
    try:
        corners, faces = existing._triangles(part)
    except existing.Unusable:
        return False
    if mesh := _joined(trimesh.Trimesh([(c.X, c.Y, c.Z) for c in corners], faces), part.volume):
        mesh.export(path)
        return bool(trimesh.load(path).is_watertight)
    return False


def run(script: Path, out_dir: Path, build_volume: tuple[float, float, float], nozzle_mm: float) -> dict:
    import augura
    import build123d as bd
    namespace: dict = {"__name__": "fab_part"}
    try:
        exec(compile(script.read_text(), str(script), "exec"), namespace)
    except (Exception, SystemExit):
        return {"ok": False, "error": traceback.format_exc(limit=6)[-3000:]}
    part = namespace.get("part")
    if part is None:
        return {"ok": False, "error": "the script must assign the finished solid to a variable named `part`"}
    if hasattr(part, "part"):
        part = part.part
    solids = part.solids()
    bb = part.bounding_box()
    out_dir.mkdir(parents=True, exist_ok=True)
    bd.export_step(part, str(out_dir / "part.step"))
    watertight = export_mesh(part, out_dir / "part.stl")
    from fab_agent.intent import check as check_intent
    intent_failures = check_intent(part, namespace.get("intent"))
    report = augura.analyze(part, build_volume=build_volume, nozzle=nozzle_mm, min_perimeters=2)
    findings = report.to_dict()["findings"]
    from fab_agent import existing
    changes = (existing.compare(part, script.parent, namespace.get("placement"), namespace.get("changes"))
               if any((script.parent / n).exists() for n in (existing.ORIGINAL, existing.SEAL)) else None)
    if changes and changes["areas"] and not changes["problems"]:
        existing.export_placed(script.parent, namespace.get("placement"), out_dir / existing.PLACED)
    return {
        "ok": True,
        "valid": bool(part.is_valid),
        "watertight_mesh": watertight,
        "solids": len(solids),
        "bbox_min_mm": [round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)],
        "bbox_size_mm": [round(bb.size.X, 3), round(bb.size.Y, 3), round(bb.size.Z, 3)],
        "volume_mm3": round(part.volume, 2),
        "intent_failures": intent_failures,
        **({"changes": changes} if changes else {}),
        "tool_paths": len((namespace.get("intent") or {}).get("tool_access", {})),
        "printability_errors": [f for f in findings if f["severity"] == "error"],
        "printability_warnings": [f for f in findings if f["severity"] == "warning"][:10],
        "stdout_hint": "print() output from your script is returned in `stdout`",
    }


def main() -> None:
    script, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    *volume, nozzle = map(float, sys.argv[3:7])
    import contextlib
    import io
    import os
    os.chdir(script.parent)             # files the script opens by name are the ones beside it
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            result = run(script, out_dir, tuple(volume), nozzle)
        except Exception:
            result = {"ok": False, "error": traceback.format_exc(limit=6)[-3000:]}
    result["stdout"] = buf.getvalue()[-4000:]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
