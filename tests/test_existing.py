"""A design that starts from a part the person already has."""

import json
from pathlib import Path

import pytest

from fab_agent import __main__ as cli
from fab_agent import existing
from fab_agent.job import JobStore
from fab_agent.printers.bambu import A1
from fab_agent.ui import create_app
from tests.test_design_folder import CHECKS, REQUIREMENTS, jobs, run  # noqa: F401

PLATE = """
from build123d import *
base = Box(60, 30, 5) - [Pos(x, 0, 0) * Cylinder(2.25, 10) for x in (-20, 20)]
part = Pos(100, 50, 7) * Rot(0, 90, 0) * base
"""


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """Somebody's plate with two 4.5 mm holes, standing on its end away from the origin."""
    from build123d import export_step
    space = {}
    exec(PLATE, space)
    f = tmp_path_factory.mktemp("mine") / "My Plate v2.step"
    export_step(space["part"], str(f))
    return f


@pytest.fixture
def folder(plate, tmp_path, monkeypatch):
    monkeypatch.setattr(existing, "DESIGNS", tmp_path / "designs")
    return Path(existing.start(plate, None, A1)["folder"])


LAID = """
from build123d import *
placement = Pos(0, 0, 2.5) * Rot(0, -90, 0) * Pos(-100, -50, -7)
original = placement * import_step("original.step")
intent = {"material_at": {"middle": (0, 0, 2)}}
"""
TAB = LAID + """
part = original + Pos(34, 0, 2.5) * Box(10, 20, 5)
part = part.solid()
changes = {"tab": Pos(35, 0, 2.5) * Box(10.2, 22, 6)}
"""


def checked(capsys, folder, code):
    (folder / "part.py").write_text(code)
    status, out = run(capsys, "check", str(folder))
    out = json.loads(out)
    assert (status == 0) == out["accepted"]
    return out


def test_the_report_says_what_is_in_the_file(plate, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(existing, "DESIGNS", tmp_path / "designs")
    status, out = run(capsys, "import", str(plate))
    out = json.loads(out)
    assert status == 0 and Path(out["folder"]).name == "my-plate-v2"
    assert Path(out["original"]).read_bytes() == plate.read_bytes()
    part = out["part"]
    assert out["as_it_lies"]["problems"] == [] or "topple" in out["as_it_lies"]["problems"][0]
    assert sorted(part["size_mm"]) == [5, 30, 60] and not part["check_units"] and part["symmetric_about_its_middle"] == ["XY", "XZ", "YZ"]
    assert [h["diameter_mm"] for h in part["holes"]] == [4.5, 4.5]
    for h in part["holes"]:
        assert h["open"] == "both ends" and h["length_mm"] == 5 and h["axis"] == [1, 0, 0] and "M4 screw shank" in h["maybe_for"]
    assert part["largest_flat_faces"][0]["area_mm2"] == pytest.approx(1800 - 2 * 15.9, abs=0.2) and part["on_the_bed_mm2"] == 150


def test_the_starting_script_is_the_original_lying_on_the_bed(folder, capsys):
    out = checked(capsys, folder, (folder / "part.py").read_text())
    assert out["ok"] and out["bbox_min_mm"][2] == 0 and out["changes"]["problems"] == []
    assert ["intent" in p for p in out["problems"]] == [True]


def test_a_blind_hole_and_a_boss_are_told_apart():
    from build123d import Box, Cylinder, Pos
    part = Box(40, 40, 10) - Pos(-10, 0, 3) * Cylinder(3, 6) + Pos(10, 0, 8) * Cylinder(4, 8)
    holes, others = existing._bores(part.solid())
    assert [(h["diameter_mm"], h["open"], h["length_mm"]) for h in holes] == [(6, "one end", 5)] and others == 1


def test_a_declared_change_is_accepted_and_listed(folder, capsys):
    out = checked(capsys, folder, TAB)
    assert out["accepted"], out["problems"]
    c = out["changes"]
    assert c["volume_change_mm3"] == pytest.approx(900, abs=1) and [a["name"] for a in c["areas"]] == ["tab"]


@pytest.mark.parametrize("edit,word", [
    ("part = part - Pos(-25, 0, 0) * Cylinder(1, 20)\n", "different outside"),                                    # an extra hole
    ("part = part + Pos(-20, 0, 2.5) * Cylinder(2.3, 5) - Pos(-19.8, 0, 2.5) * Cylinder(2.25, 9)\n", "by up to 0.2 mm"),  # a hole that moved 0.2 mm
    ("changes = {}\n", "different outside"),
    ('changes["lid"] = Pos(0, 0, 40) * Box(5, 5, 5)\n', "nothing changed in the declared area 'lid'"),
    ('changes["tab"] = Pos(0, 0, 0) * Box(500, 500, 500)\n', "past its change"),
    ("changes = {'tab': 5}\n", "to a solid"),
    ("placement = 3\n", "`placement` must be"),
])
def test_anything_else_is_refused(folder, capsys, edit, word):
    out = checked(capsys, folder, TAB + edit)
    assert any(p.startswith("compared with the original") and word in p for p in out["problems"]), out["problems"]


@pytest.mark.parametrize("cheat", ["scale(original, 1.01)", "mirror(original + Pos(20, 10, 5) * Box(4, 4, 4), about=Plane.YZ)"])
def test_an_original_altered_in_the_script_is_noticed(folder, capsys, cheat):
    out = checked(capsys, folder, LAID + f"original = {cheat}\npart = original.solid()\nchanges = {{}}\n")
    assert any("outside the declared areas" in p for p in out["problems"])


def test_a_rebuilt_part_is_shown_to_be_the_same(folder, capsys):
    same = LAID + "part = Pos(0, 0, 2.5) * Box(60, 30, 5) - [Pos(x, 0, 0) * Cylinder({r}, 20) for x in (-20, 20)]\n"
    assert checked(capsys, folder, same.replace("{r}", "2.25"))["accepted"]
    assert not checked(capsys, folder, same.replace("{r}", "2.35"))["accepted"]


def compared(old, new, tmp_path, areas=None):
    from build123d import export_step
    export_step(old, str(tmp_path / existing.ORIGINAL))
    (tmp_path / existing.SEAL).write_text(existing._sha256(tmp_path / existing.ORIGINAL))
    return existing.compare(new, tmp_path, None, areas)["problems"]


def test_a_tiny_hole_through_a_thin_sheet_is_noticed(tmp_path):
    from build123d import Box, Cylinder, Pos
    sheet = Box(60, 40, 0.5)
    assert compared(sheet, (sheet - Pos(10, 5, 0) * Cylinder(0.2, 5)).solid(), tmp_path)
    assert not compared(sheet, Box(60, 40, 0.5), tmp_path)


def test_an_edit_beside_a_freeform_face_is_accepted(tmp_path):
    from build123d import Box, Cylinder, Pos, Spline, Plane, Line, extrude, make_face
    wavy = extrude(Plane.XZ * make_face(Spline((-30, 8), (-12, 14), (9, 6), (30, 11)) + [Line((30, 11), (30, 0)), Line((30, 0), (-30, 0)), Line((-30, 0), (-30, 8))]), 15, both=True)
    drilled = (wavy - Pos(5, 7, 0) * Cylinder(2, 60)).solid()
    assert not compared(wavy, drilled, tmp_path, {"hole": Pos(5, 7, 8) * Cylinder(2.4, 20)})
    assert compared(wavy, drilled, tmp_path)


def test_a_replaced_original_is_noticed(folder, capsys):
    from build123d import Box, Pos, export_step, import_step
    edited = import_step(folder / "original.step").solid() - Pos(100, 50, 7) * Box(50, 1, 1)
    export_step(edited, str(folder / "original.step"))
    assert "not the file that was imported" in " ".join(checked(capsys, folder, TAB)["problems"])
    (folder / "original.step").unlink()
    alone = "from build123d import *\npart = Pos(0, 0, 5) * Box(10, 10, 10)\nintent = {'mirror': ['XZ']}\n"
    assert "is missing" in " ".join(checked(capsys, folder, alone)["problems"])


def test_holes_in_line_and_at_odd_places_are_found():
    from build123d import Box, Cylinder, Pos, Rot
    bracket = Box(40, 20, 20) - Pos(0, 0, 4) * Box(30, 20, 20) - Pos(0, 0.015, 2) * Rot(0, 90, 0) * Cylinder(2, 60)
    holes, _ = existing._bores(bracket.solid())
    assert [(h["diameter_mm"], h["length_mm"], h["open"]) for h in holes] == [(4, 5, "both ends")] * 2
    for x in (0.005, 0.015, 0.025, 7.005):
        assert len(existing._bores((Box(40, 20, 5) - Pos(x, 0, 0) * Cylinder(1.5, 9)).solid())[0]) == 1


def test_a_large_area_is_warned_about():
    assert existing.warnings({"areas": [{"name": "all", "share_of_surface": 0.9}, {"name": "tab", "share_of_surface": 0.1}]}) \
        == ["large_change: the area 'all' covers 90% of the original, where nothing was checked to have stayed the same"]
    assert existing.warnings(None) == []


def test_the_job_keeps_and_shows_what_changed(folder, jobs, capsys):  # noqa: F811
    from fastapi.testclient import TestClient
    (folder / "part.py").write_text(TAB.replace('"tab"', '"<b>tab"').replace("intent = {", 'intent = {"tool_access": {"M4": {"from": (20, 0, 5), "to": (20, 0, 80), "d": 8}}, '))
    (folder / "requirements.json").write_text(json.dumps(REQUIREMENTS))
    (folder / "checks.json").write_text(json.dumps(CHECKS))
    status, out = run(capsys, "prepare", str(folder))
    out = json.loads(out)
    assert status == 0, out
    page = TestClient(create_app(jobs, None, view_only=True)).get(f"/job/{out['sha256']}").text
    assert "What changed from the original" in page and "More material: 0.90 cm&sup3;" in page and "&lt;b&gt;tab" in page and "<b>tab" not in page
    assert JobStore(jobs).get(out["sha256"])


def prepared(folder, jobs, capsys):
    (folder / "part.py").write_text(TAB.replace('"tab"', '"<b>tab"').replace("intent = {", 'intent = {"tool_access": {"M4": {"from": (20, 0, 5), "to": (20, 0, 80), "d": 8}}, '))
    (folder / "requirements.json").write_text(json.dumps(REQUIREMENTS))
    (folder / "checks.json").write_text(json.dumps(CHECKS))
    status, out = run(capsys, "prepare", str(folder))
    out = json.loads(out)
    assert status == 0, out
    return out["sha256"]


def parts_of(data: bytes) -> dict:
    """Each coloured piece of a GLB: its name, colour and the x range it covers in mm."""
    import trimesh
    scene = trimesh.load(trimesh.util.wrap_as_stream(data), file_type="glb")
    return {n: (tuple(g.visual.material.baseColorFactor), g.bounds[:, 0] * 1000) for n, g in scene.geometry.items()}


def test_before_and_after_are_drawn_with_what_changed_in_the_accent_colour(folder, jobs, capsys):  # noqa: F811
    from fastapi.testclient import TestClient

    from fab_agent.ui import ACCENT, NEUTRAL
    sha = prepared(folder, jobs, capsys)
    assert (jobs / sha / existing.PLACED).is_file()
    client = TestClient(create_app(jobs, None, view_only=True))
    shown = {}
    for which in ("before", "after", "both"):
        r = client.get(f"/job/{sha}/{which}.glb")
        assert r.status_code == 200 and r.headers["content-type"] == "model/gltf-binary"
        assert r.headers["cache-control"].startswith("private")
        shown[which] = parts_of(r.content)
    after, before = shown["after"], shown["before"]
    assert tuple(after["changed"][0]) == ACCENT and tuple(after["same"][0]) == NEUTRAL
    assert after["changed"][1][0] > 28.9 and after["changed"][1][1] == pytest.approx(39, abs=0.1)     # the tab and the face it joins
    assert after["same"][1][0] == pytest.approx(-30, abs=0.1)
    assert before["changed"][1][0] > 28.9 and before["changed"][1][1] < 30.1                          # the end face that the tab covers
    assert before["same"][1][1] == pytest.approx(30, abs=0.1)
    assert tuple(shown["both"]["removed"][0])[3] < 255 and shown["both"]["removed"][0][:3] == ACCENT[:3]
    assert {"changed", "same"} <= set(shown["both"])
    page = client.get(f"/job/{sha}").text
    for word in ("Before", "After", "Both"):
        assert f">{word}</button>" in page
    assert page.count('aria-pressed="true"') == 1 and 'alt="3D model of the new' in page and "orange" in page
    assert f'src="/job/{sha}/after.glb"' in page and "&lt;b&gt;tab" in page and "<b>tab" not in page


def test_without_the_original_the_changes_stay_text_only(folder, jobs, capsys):  # noqa: F811
    from fastapi.testclient import TestClient
    sha = prepared(folder, jobs, capsys)
    for f in (jobs / sha).glob("*.glb"):
        f.unlink()
    (jobs / sha / existing.PLACED).unlink()
    client = TestClient(create_app(jobs, None, view_only=True))
    page = client.get(f"/job/{sha}")
    assert page.status_code == 200 and "More material: 0.90 cm&sup3;" in page.text and "after.glb" not in page.text
    assert client.get(f"/job/{sha}/after.glb").status_code == 404 and client.get(f"/job/{sha}/nothing.glb").status_code == 404


def test_a_model_that_cannot_be_drawn_is_not_tried_again(folder, jobs, capsys, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    from fab_agent import ui
    sha = prepared(folder, jobs, capsys)
    for f in (jobs / sha).glob("*.glb"):
        f.unlink()
    (jobs / sha / existing.PLACED).write_text("not a step file")
    client = TestClient(create_app(jobs, None, view_only=True))
    page = client.get(f"/job/{sha}").text
    assert f"/job/{sha}/after.glb" in page and "Drawing the comparison" in page and "error" in page      # the page leaves the drawing to the request
    assert not list((jobs / sha).glob("[abd]*.glb")) and not list((jobs / sha).glob("*.tmp"))
    assert client.get(f"/job/{sha}/before.glb").status_code == 404 and (jobs / sha / "before.failed").is_file()
    monkeypatch.setattr(existing, "read", lambda *a, **k: pytest.fail("tried again"))
    assert client.get(f"/job/{sha}/before.glb").status_code == 404
    assert ui.build_diff_glb(jobs / sha, "before") is None
    assert not list((jobs / sha).glob("*.tmp"))


def test_a_model_that_fails_for_another_reason_is_tried_again(folder, jobs, capsys, monkeypatch):  # noqa: F811
    from fab_agent import ui
    sha = prepared(folder, jobs, capsys)
    real = existing.read
    monkeypatch.setattr(existing, "read", lambda *a, **k: (_ for _ in ()).throw(MemoryError()))
    assert ui.build_diff_glb(jobs / sha, "after") is None and not (jobs / sha / "after.failed").exists()
    monkeypatch.setattr(existing, "read", real)
    assert ui.build_diff_glb(jobs / sha, "after") is not None


def test_the_models_are_drawn_once_when_asked_at_the_same_time(folder, jobs, capsys, monkeypatch):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from fab_agent import ui
    sha = prepared(folder, jobs, capsys)
    for f in (jobs / sha).glob("*.glb"):
        f.unlink()
    drawn, real = [], ui._differing
    monkeypatch.setattr(ui, "_differing", lambda *a: drawn.append(1) or real(*a))
    client = TestClient(create_app(jobs, None, view_only=True))
    assert client.get(f"/job/{sha}").status_code == 200 and not drawn and not list((jobs / sha).glob("[abd]*.glb"))   # the page draws nothing
    with ThreadPoolExecutor(4) as pool:
        codes = list(pool.map(lambda _: client.get(f"/job/{sha}/after.glb").status_code, range(4)))
    assert codes == [200] * 4 and len(drawn) == 1
    assert not (jobs / sha / "before.glb").exists()


def test_a_job_folder_is_reached_only_by_a_full_hash(folder, jobs, capsys):  # noqa: F811
    from fastapi.testclient import TestClient
    sha = prepared(folder, jobs, capsys)
    client = TestClient(create_app(jobs, None, view_only=True))
    for bad in ("a" * 62 + "..", "%2e%2e", "a" * 64 + "/..", sha[:63], sha.upper(), sha + "0"):
        for tail in ("", "/after.glb", "/model.glb", "/preview.png", "/toolpath"):
            assert client.get(f"/job/{bad}{tail}").status_code == 404, (bad, tail)
    assert client.get(f"/job/{sha}/after.glb").status_code == 200
    assert client.get(f"/job/{'0' * 64}/preview.png").status_code == 404


def test_curved_faces_that_did_not_change_are_not_drawn_as_changed(tmp_path):
    import numpy as np
    import trimesh
    from build123d import Box, Cylinder, GeomType, Pos, Sphere, export_step, fillet

    from fab_agent import ui
    from fab_agent.ui import ACCENT
    base = Cylinder(60, 40) + Pos(0, 0, 20) * Sphere(48)
    base = base - Cylinder(18, 100)
    base = fillet(base.edges().filter_by(GeomType.CIRCLE).sort_by(lambda e: e.center().Z)[0], 1)
    new = (base + Pos(65, 0, -5) * Box(20, 12, 12)).solid()
    export_step(base, str(tmp_path / existing.PLACED))
    export_step(new, str(tmp_path / "part.step"))
    for which in ("before", "after"):
        glb = ui.build_diff_glb(tmp_path, which)
        scene = trimesh.load(trimesh.util.wrap_as_stream(glb.read_bytes()), file_type="glb")
        changed = scene.geometry["changed"]
        assert tuple(changed.visual.material.baseColorFactor) == ACCENT
        (x0, z0, y1), (x1, z1, y0) = changed.bounds * 1000       # the glTF is y-up: its y is the part's z, its z the part's -y
        margin = 4      # the tab spans x 55..75, y -6..6, z -11..1; a triangle or a cell of them may reach past it
        assert 55 - margin < x0 and x1 < 75 + margin and -6 - margin < y0 and y1 < 6 + margin and -11 - margin < z0 and z1 < 1 + margin, (which, x0, x1, y0, y1, z0, z1)


def test_a_rerun_job_does_not_show_what_an_earlier_run_drew(folder, jobs, capsys, monkeypatch):  # noqa: F811
    first, add = [], JobStore.add

    def same_job(self, sliced):         # slicing twice gives files that differ in their hash; the job folder is the same one
        first.append(first[0] if first else add(self, sliced))
        return first[-1]
    monkeypatch.setattr(JobStore, "add", same_job)
    sha = prepared(folder, jobs, capsys)
    stale = {existing.PLACED: "an earlier original", "after.glb": "x", "before.glb": "x", "both.glb": "x", "part.glb": "x", "after.failed": ""}
    for name, text in stale.items():
        (jobs / sha / name).write_text(text)
    assert prepared(folder, jobs, capsys) == sha
    assert (jobs / sha / existing.PLACED).read_bytes().startswith(b"ISO-10303")
    assert not [n for n in stale if n != existing.PLACED and (jobs / sha / n).exists()]


def test_the_original_is_laid_out_only_for_a_comparison_with_areas_and_without_problems(folder, capsys):
    assert checked(capsys, folder, TAB)["accepted"] and (folder / existing.PLACED).is_file()
    assert checked(capsys, folder, LAID + "part = original.solid()\nchanges = {}\n")["accepted"]
    assert not (folder / existing.PLACED).exists()
    undeclared = LAID + "part = (original + Pos(34, 0, 2.5) * Box(10, 20, 5)).solid()\nchanges = {}\n"
    assert not checked(capsys, folder, undeclared)["accepted"] and not (folder / existing.PLACED).exists()


def test_a_tampered_original_is_not_laid_out(folder, tmp_path):
    from build123d import Box, export_step
    target = tmp_path / "placed.step"
    assert existing.export_placed(folder, None, target) and target.is_file()
    target.unlink()
    export_step(Box(5, 5, 5), str(folder / existing.ORIGINAL))
    assert not existing.export_placed(folder, None, target) and not target.exists()
    assert not existing.export_placed(folder, "not a location", target)


def test_files_that_cannot_be_used_say_what_to_do(plate, tmp_path, monkeypatch, capsys):
    from build123d import Box, Compound, Pos, export_step
    monkeypatch.setattr(existing, "DESIGNS", tmp_path / "designs")
    for name in ("a.stl", "a.f3d", "a.step"):
        (tmp_path / name).write_text("nonsense")
    two = tmp_path / "two.step"
    export_step(Compound(children=[Box(10, 10, 10), Pos(30, 0, 0) * Box(20, 10, 5)]), str(two))
    for name, word in (("a.stl", "only triangles"), ("a.f3d", "export the part as STEP"), ("a.step", "a.step"), ("none.step", "does not exist"),
                       ("two.step", "holds 2 solids")):
        status, out = run(capsys, "import", str(tmp_path / name))
        assert status == 1 and word in out
    assert not (tmp_path / "designs").exists()
    status, out = run(capsys, "import", str(two), "--solid", "2", "--name", "second")
    assert status == 0 and '"volume_mm3": 1000.0' in out
    assert run(capsys, "import", str(plate), "--name", "second")[1].startswith("error: ")


def test_a_damaged_part_is_said_to_be_and_leaves_no_folder(plate, tmp_path, monkeypatch):
    from fab_agent import design
    monkeypatch.setattr(existing, "DESIGNS", tmp_path / "designs")
    monkeypatch.setattr(design, "run_file", lambda *a: {"ok": False, "error": "script ran longer than 180 s"})
    with pytest.raises(existing.Unusable, match="probably damaged"):
        existing.start(plate, None, A1)
    assert not list((tmp_path / "designs").iterdir())


def test_corners_a_hair_apart_do_not_leave_the_mesh_open(tmp_path):
    import numpy as np
    import trimesh
    from fab_agent.cad_runner import _joined
    box = trimesh.creation.box((10, 10, 10))
    loose = lambda by: trimesh.Trimesh(box.triangles.reshape(-1, 3) + np.arange(36)[:, None] % 2 * by, np.arange(36).reshape(-1, 3), process=False)
    assert _joined(loose(1e-5), 1000) is not None
    assert _joined(loose(0.2), 1000) is None and _joined(loose(1e-5), 2000) is None
