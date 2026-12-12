"""Slicing keeps the part, the printer and the filament it was given, and toolpaths reproduce hole sizes."""

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ORCA = ROOT / ".tools/orca/squashfs-root/AppRun"
PROFILES = ROOT / "external/orca-profiles/resources/profiles/BBL"
sys.path.insert(0, str(ROOT / "probes"))

pytestmark = pytest.mark.skipif(not ORCA.exists() or not PROFILES.exists() or shutil.which("xvfb-run") is None,
                                reason="OrcaSlicer, its profiles or xvfb-run not installed")


def slice_probe(tmp: Path, extra: list[str]) -> Path:
    import hole_plate
    hole_plate.main(str(tmp))
    mesh = trimesh.load(tmp / "hole_plate.stl")
    lo, hi = mesh.bounds
    mesh.apply_translation([128 - (lo[0] + hi[0]) / 2, 128 - (lo[1] + hi[1]) / 2, -lo[2]])
    mesh.export(tmp / "onbed.stl")
    out = tmp / "plate.gcode.3mf"
    cmd = ["xvfb-run", "-a", str(ORCA), "--slice", "0", "--strict", "--orient", "0", "--arrange", "0",
           "--curr-bed-type", "Textured PEI Plate",
           "--load-settings", f"{PROFILES}/machine/Bambu Lab A1 0.4 nozzle.json;{PROFILES}/process/0.20mm Standard @BBL A1.json",
           "--load-filaments", f"{PROFILES}/filament/Bambu PLA Basic @BBL A1.json",
           *extra, "--outputdir", str(tmp), "--export-3mf", out.name, str(tmp / "onbed.stl")]
    subprocess.run(cmd, check=True, cwd=tmp, capture_output=True, timeout=300)
    return out


def predict(out: Path, tmp: Path) -> dict:
    import toolpath_holes
    from io import StringIO
    from contextlib import redirect_stdout
    buf = StringIO()
    with redirect_stdout(buf):
        toolpath_holes.main(str(out), str(tmp / "hole_plate.json"))
    return json.loads(buf.getvalue())


def test_slice_keeps_orientation_bed_and_presets(tmp_path):
    out = slice_probe(tmp_path, [])
    g = zipfile.ZipFile(out).read("Metadata/plate_1.gcode").decode()
    assert "; printer_model = Bambu Lab A1" in g
    assert '; filament_settings_id = "Bambu PLA Basic @BBL A1"' in g
    assert "M190 S65" in g
    import toolpath_holes
    pts = toolpath_holes.extrusion_points(g, 0.41, 5.59)
    span = pts.max(axis=0) - pts.min(axis=0)
    assert span[0] > span[1]          # long side stays along X as modelled


def test_hole_compensation_moves_predicted_diameter(tmp_path):
    base = predict(slice_probe(tmp_path, []), tmp_path)
    comp_dir = tmp_path / "comp"
    comp_dir.mkdir()
    comp = predict(slice_probe(comp_dir, ["--xy-hole-compensation", "0.1"]), comp_dir)
    for b, c in zip(base["holes"], comp["holes"]):
        assert abs(b["error_mm"]) < 0.01
        assert c["predicted_mm"] - b["predicted_mm"] == pytest.approx(0.2, abs=0.01)
