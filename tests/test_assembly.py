"""Assembly mode: names, STEP round trip, catalogue, parts, geometry queries, checks and the command line."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest
import math

from build123d import Align, Box, Compound, Cylinder, Pos

sys.path.insert(0, str(Path(__file__).parent))
from assembly_models import BRIEF, TEXTBOOK_BRIEF, TEXTBOOK_ROWS, shaft_in_housing, textbook_unit   # noqa: E402

from fab_agent.__main__ import main                     # noqa: E402
from fab_agent.assembly import brief as briefmod, checks, geometry as g, io, parts   # noqa: E402
from fab_agent.assembly.catalogue import CatalogPart, Catalogue, CatalogueError   # noqa: E402
from fab_agent.assembly.names import parse_gear, parse_name, parse_thread, pos_matches   # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "standard_parts.json"
MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def make_catalogue_db(path: Path) -> Path:
    rows = json.loads(FIXTURE.read_text())["parts"]
    dims = ["d", "outer", "width", "length", "dk", "k", "s", "d1", "d2", "h", "b"]
    rows += TEXTBOOK_ROWS
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE fab_parts (designation TEXT, family TEXT, {', '.join(d + ' REAL' for d in dims)})")
    for r in rows:
        con.execute(f"INSERT INTO fab_parts VALUES ({','.join('?' * (2 + len(dims)))})",
                    [r["designation"], r["family"], *[r.get(d) for d in dims]])
    con.commit()
    con.close()
    return path


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory):
    return Catalogue.open(make_catalogue_db(tmp_path_factory.mktemp("cat") / "parts.sqlite"))


def as_dict(solids) -> dict:
    return {s.label: s for s in solids}


def ctx_of(solids, brief=BRIEF, cat=None):
    return checks.Context(as_dict(solids), brief, cat)


def status(results, id_prefix):
    return [r for r in results if r["id"].startswith(id_prefix)]


# names -----------------------------------------------------------------------------------------------------------

def test_names():
    n = parse_name("7.1 Deep groove ball bearing [6204]")
    assert (n.pos, n.instance, n.name, n.designation) == ("7", 1, "Deep groove ball bearing", "6204")
    n = parse_name("12 Hex bolt ISO 4017 M8x30")
    assert (n.pos, n.instance, n.name, n.designation) == ("12", None, "Hex bolt", "ISO 4017 M8x30")
    assert parse_name("3 Cover").designation is None
    assert parse_name("2 Ball bearing 6204").designation is None
    assert parse_name("2 Ball bearing 6204", lambda t: t == "6204").designation == "6204"
    assert parse_name("4 Helical pinion [z = 23, m_n = 2, beta = 15]").gear == {"z": 23, "m_n": 2, "beta": 15}
    assert parse_name("4 Helical pinion z = 23, m_n = 2, beta = 15").gear["z"] == 23
    n = parse_name("9 Lead screw [Tr 20x4]")
    assert n.thread.kind == "Tr" and n.thread.diameter == 20 and n.thread.pitch == 4
    assert pos_matches("7", parse_name("7.2 Bearing")) and not pos_matches("7.1", parse_name("7.2 Bearing"))
    assert pos_matches("7", parse_name("7 Bearing"))
    for bad in ("Shaft", "1", "1 6204", "x1 Shaft"):
        with pytest.raises(ValueError):
            parse_name(bad)
    assert parse_gear("hello") is None and parse_thread("6204") is None
    assert parse_thread("M6x20").second == 20 and parse_thread("M6x20").pitch is None


# STEP round trip -------------------------------------------------------------------------------------------------

def test_step_round_trip_keeps_names(tmp_path):
    a = parts.bearing(20, 47, 14, name="3.1 Ball bearing [6204]")
    b = parts.place(parts.dowel(10, 30, name="5 Dowel pin [ISO 2338 10x30]"), (50, 0, 0))
    path = io.export_assembly([a, b], tmp_path / "a.step")
    assert io.read_names(path) == ["3.1 Ball bearing [6204]", "5 Dowel pin [ISO 2338 10x30]"]
    back = io.load_assembly(path)
    assert back["5 Dowel pin [ISO 2338 10x30]"].bounding_box().center().X == pytest.approx(50)
    assert back["3.1 Ball bearing [6204]"].volume == pytest.approx(a.volume, rel=1e-6)
    with pytest.raises(ValueError):
        io.export_assembly([a, a], tmp_path / "dup.step")


# catalogue -------------------------------------------------------------------------------------------------------

def test_catalogue_default_view(catalogue):
    p = catalogue.lookup("6204")
    assert (p.family, p.dims["d"], p.dims["outer"], p.dims["width"]) == ("bearing", 20, 47, 14)
    assert catalogue.lookup("iso 4762 m6 x 20").dims["dk"] == 10
    assert catalogue.lookup("M6x20").designation == "ISO 4762 M6x20"
    assert catalogue.lookup("9999") is None


def test_catalogue_mapping(tmp_path, monkeypatch):
    db = tmp_path / "other.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE brg (code TEXT, bore_in REAL, od_in REAL, w_in REAL)")
    con.execute("INSERT INTO brg VALUES ('R8', 0.5, 1.375, 0.4375)")
    con.execute("CREATE TABLE misc (name TEXT, kind TEXT, dia REAL, len REAL)")
    con.execute("INSERT INTO misc VALUES ('DP 6x20', 'pin', 6, 20)")
    con.commit(); con.close()
    mapping = {"sources": [
        {"table": "brg", "designation": "code", "family": "bearing", "scale": 25.4,
         "columns": {"d": "bore_in", "outer": "od_in", "width": "w_in"}},
        {"table": "misc", "designation": "name", "family": {"column": "kind", "values": {"pin": "dowel"}},
         "columns": {"d": "dia", "length": "len"}}]}
    cat = Catalogue.open(db, mapping)
    assert cat.lookup("R8").dims["outer"] == pytest.approx(34.925)
    assert cat.lookup("DP 6x20").family == "dowel"
    (tmp_path / "map.json").write_text(json.dumps(mapping))
    monkeypatch.setenv("FAB_CATALOG", str(db))
    monkeypatch.setenv("FAB_CATALOG_MAP", str(tmp_path / "map.json"))
    assert Catalogue.open().lookup("R8") is not None
    monkeypatch.delenv("FAB_CATALOG")
    assert Catalogue.open() is None
    with pytest.raises(CatalogueError):
        Catalogue.open(tmp_path / "missing.sqlite")


# parts -----------------------------------------------------------------------------------------------------------

def test_parts_dimensions_and_place(catalogue):
    b = parts.from_catalogue(catalogue.lookup("6204"), "3 Bearing")
    m = g.measure(b)
    assert (m["bore_diameter"], m["outer_diameter"], m["length"]) == pytest.approx((20, 47, 14))
    s = parts.from_catalogue(catalogue.lookup("ISO 4762 M6x20"))
    bb = s.bounding_box()
    assert (bb.min.Z, bb.max.Z) == pytest.approx((-6, 20))
    p = parts.place(s, (10, 0, 0), (1, 0, 0))
    assert (p.bounding_box().min.X, p.bounding_box().max.X) == pytest.approx((4, 30))
    inner, outer = parts.bearing(20, 47, 14, rings=True)
    assert g.measure(inner)["outer_diameter"] < g.measure(outer)["bore_diameter"]
    assert parts.gear_diameters(23, 2, 15)["da"] == pytest.approx(23 * 2 / 0.9659258 + 4, rel=1e-5)
    for s in (parts.nut(6, 5, 10), parts.washer(6.4, 12, 1.6), parts.key(6, 6, 20), parts.retaining_ring(19, 23, 1.2),
              parts.seal(20, 35, 7), parts.o_ring(20, 2), parts.dowel(6, 20), parts.gear(20, 2, 0, 15, 10),
              parts.bevel_gear(20, 2, 30, 8, 8), parts.screw(8, 30, 13, 8, 13, head="hex")):
        assert s.is_valid and s.volume > 0


# geometry queries ------------------------------------------------------------------------------------------------

def test_interference_and_contacts():
    a = Box(10, 10, 10)
    b = Pos(5, 0, 0) * Box(10, 10, 10)       # shares 5 x 10 x 10
    c = Pos(10, 0, 0) * Box(10, 10, 10)      # shares volume with b, touches nothing else
    bodies = {"a": a, "b": b, "c": c, "d": Pos(40, 0, 0) * Box(2, 2, 2)}
    hits = g.interference(bodies)
    assert any((x, y) == ("a", "b") and v == pytest.approx(500) for x, y, v in hits)
    edges = g.contacts(bodies, 0.05)
    groups = g.components(list(bodies), edges)
    assert sorted(map(len, groups)) == [1, 3]


def test_sweeps_and_removal():
    block = Box(10, 10, 10)
    wall = Pos(40, 0, 0) * Box(4, 40, 40)
    bodies = {"block": block, "wall": wall}
    hit = g.sweep_translate(bodies, ["block"], (1, 0, 0), 50)
    assert hit.other == "wall" and 33 <= hit.at <= 35
    assert g.sweep_translate(bodies, ["block"], (-1, 0, 0), 50) is None
    arm = Pos(15, 0, 0) * Box(20, 4, 4)
    obstacle = Pos(0, 20, 0) * Box(4, 4, 10)
    assert g.sweep_rotate({"arm": arm, "post": obstacle}, ["arm"], (0, 0, 0), (0, 0, 1), 36).other == "post"
    assert g.sweep_rotate({"arm": arm, "post": Pos(0, 20, 30) * Box(4, 4, 4)}, ["arm"], (0, 0, 0), (0, 0, 1), 36) is None
    free = g.removal_directions("block", bodies)
    assert (-1, 0, 0) in free and (1, 0, 0) not in free


def test_tool_access_and_measure():
    s = parts.place(parts.screw(6, 20, 10, 6, 5), (0, 0, 20), (0, 0, -1))
    assert g.tool_access(s, {})["free"]
    plate = Pos(0, 0, 40) * Box(30, 30, 3)
    r = g.tool_access(s, {"plate": plate}, 40)
    assert not r["free"] and r["blockers"][0]["body"] == "plate"
    assert g.tool_access(s, {"plate": plate}, 10)["free"]
    cyl = g.cylinders(parts.bearing(20, 47, 14))
    assert sorted((round(c.radius, 3), c.internal) for c in cyl) == [(10.0, True), (23.5, False)]


# checks ----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def good():
    return as_dict(shaft_in_housing())


def test_all_checks_pass_on_good_assembly(good, catalogue):
    out = checks.check(good, BRIEF, catalogue)
    assert out["clean"], [r for r in out["results"] if r["status"] == "fail"]
    assert out["counts"]["skip"] == 0
    ids = {r["id"] for r in out["results"]}
    assert {"solids_valid", "names_format", "parts_complete", "interference", "catalogue_dims", "connected",
            "rotation:shaft", "disassembly"} <= ids
    order = status(out["results"], "disassembly")[0]["order"]
    assert order[-1]["body"] == "2 Housing" and len(order) == len(good)


def test_catalogue_check_skips_without_catalogue(good):
    assert checks.check_catalogue(checks.Context(good, BRIEF))[0]["status"] == "skip"


def test_names_and_parts_list_fail(good):
    bodies = dict(good)
    bad = bodies.pop("4 Cover")
    bad.label = "Cover"
    bodies["Cover"] = bad
    ctx = checks.Context(bodies, BRIEF)
    r = checks.check_names(ctx)[0]
    assert r["status"] == "fail" and r["bodies"] == ["Cover"] and r["hint"]
    assert checks.check_parts_list(ctx)[0]["status"] == "fail"
    bodies = dict(good)
    del bodies["5.4 Socket head screw [ISO 4762 M6x20]"]
    r = checks.check_parts_list(checks.Context(bodies, BRIEF))[0]
    assert r["status"] == "fail" and "3 bodies" in r["message"]
    extra = parts.dowel(4, 10, name="9 Pin")
    r = checks.check_parts_list(checks.Context({**good, "9 Pin": extra}, BRIEF))[0]
    assert r["status"] == "fail" and "9 Pin" in r["bodies"]


def test_interference_fail_and_waivers(good):
    ctx = checks.Context(good, BRIEF)
    assert checks.check_interference(ctx)[0]["status"] == "pass"
    clash = dict(good)
    clash["6 Pin"] = Pos(30, 0, 30) * Cylinder(5, 10)
    clash["6 Pin"].label = "6 Pin"
    r = checks.check_interference(checks.Context(clash, BRIEF))[0]
    assert r["status"] == "fail" and "6 Pin" in r["bodies"] and "2 Housing" in r["bodies"]
    # a screw through a solid plate is not a thread
    plate = Pos(0, 0, 10) * Box(30, 30, 5)
    screw = parts.place(parts.screw(6, 20, 10, 6, 5, name="2 Screw"), (0, 0, 20), (0, 0, -1))
    plate.label = "1 Plate"
    assert checks.check_interference(checks.Context({"1 Plate": plate, "2 Screw": screw}, {"parts": []}))[0]["status"] == "fail"
    tapped = plate - Pos(0, 0, 7) * Cylinder(2.5, 7, align=MIN)
    tapped.label = "1 Plate"
    assert checks.check_interference(checks.Context({"1 Plate": tapped, "2 Screw": screw}, {"parts": []}))[0]["status"] == "pass"


def test_catalogue_dims_fail(good, catalogue):
    bodies = dict(good)
    bodies["3.1 Ball bearing [6204]"] = parts.bearing(20, 47, 15, name="3.1 Ball bearing [6204]")
    r = checks.check_catalogue(checks.Context(bodies, BRIEF, catalogue))[0]
    assert r["status"] == "fail" and "3.1 Ball bearing [6204]" in r["bodies"] and "width is 14" in r["message"]
    brief = json.loads(json.dumps(BRIEF))
    brief["parts"][2]["designation"] = "6299"
    bodies = dict(good)
    bodies["3.1 Ball bearing [6299]"] = bodies.pop("3.1 Ball bearing [6204]")
    bodies["3.2 Ball bearing [6299]"] = bodies.pop("3.2 Ball bearing [6204]")
    r = checks.check_catalogue(checks.Context(bodies, brief, catalogue))[0]
    assert r["status"] == "fail" and "not a catalogue part" in r["message"]


def test_floating_body_fails(good):
    bodies = dict(good)
    bodies["6 Pin"] = Pos(200, 0, 0) * Cylinder(5, 10)
    r = checks.check_connected(checks.Context(bodies, BRIEF))[0]
    assert r["status"] == "fail" and r["bodies"] == ["6 Pin"]
    assert checks.check_connected(checks.Context(good, BRIEF))[0]["status"] == "pass"


def test_motion_checks(good):
    ctx = checks.Context(good, BRIEF)
    assert checks.check_motions(ctx)[0]["status"] == "pass"
    lug = Pos(15, 0, -5) * Box(20, 4, 4)
    shaft_with_lug = (good["1 Shaft"] + lug).solids()[0]
    shaft_with_lug.label = "1 Shaft"
    post = Pos(0, 20, -5) * Box(4, 4, 10)
    post.label = "6 Post"
    bodies = {**good, "1 Shaft": shaft_with_lug, "6 Post": post}
    r = checks.check_motions(checks.Context(bodies, BRIEF))[0]
    assert r["status"] == "fail" and set(r["bodies"]) == {"1 Shaft", "6 Post"}
    brief = {**BRIEF, "motions": [
        {"name": "cover off", "type": "translate", "direction": [0, 0, 1], "stroke": 30, "members": ["4", "5"]},
        {"name": "shaft push", "type": "translate", "direction": [0, 0, 1], "stroke": 10, "members": ["1"]}]}
    r = checks.check_motions(checks.Context(good, brief))
    assert [x["status"] for x in r] == ["pass", "fail"]
    assert r[1]["bodies"][0] == "1 Shaft"


def gear_pair(centre: float):
    g1 = parts.gear(20, 2, 0, 15, 10, name="4 Pinion [z = 20, m_n = 2, beta = 0]")
    g2 = parts.place(parts.gear(40, 2, 0, 15, 10, name="5 Wheel [z = 40, m_n = 2, beta = 0]"), (centre, 0, 0))
    return {g1.label: g1, g2.label: g2}


GEAR_BRIEF = {"parts": [{"pos": "4", "name": "Pinion"}, {"pos": "5", "name": "Wheel"}],
              "gears": [{"pinion": "4", "wheel": "5"}]}


def test_gear_checks():
    r = checks.check_gears(checks.Context(gear_pair(60), GEAR_BRIEF))[0]
    assert r["status"] == "pass"
    assert checks.check_interference(checks.Context(gear_pair(60), GEAR_BRIEF))[0]["status"] == "pass"
    assert checks.check_interference(checks.Context(gear_pair(60), {**GEAR_BRIEF, "gears": []}))[0]["status"] == "fail"
    r = checks.check_gears(checks.Context(gear_pair(63), GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "centre distance" in r["message"]
    wrong = gear_pair(60)
    wrong["5 Wheel [z = 40, m_n = 2, beta = 0]"] = parts.place(parts.gear(40, 2.5, 0, 15, 10), (60, 0, 0))
    wrong["5 Wheel [z = 40, m_n = 2, beta = 0]"].label = "5 Wheel [z = 40, m_n = 2, beta = 0]"
    r = checks.check_gears(checks.Context(wrong, GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "tip diameter" in r["message"]


def test_disassembly_fail_for_enclosed_body():
    case = Box(40, 40, 40) - Box(20, 20, 20)
    case.label = "1 Case"
    ball = Cylinder(5, 10)
    ball.label = "2 Ball"
    r = checks.check_disassembly(checks.Context({"1 Case": case, "2 Ball": ball}, {"parts": []}))[0]
    assert r["status"] == "fail" and set(r["bodies"]) == {"1 Case", "2 Ball"} and r["hint"]


def test_tool_access_fail(good):
    plate = Pos(30, 30, 80) * Box(20, 20, 3)
    plate.label = "6 Guard"
    r = checks.check_tool_access(checks.Context({**good, "6 Guard": plate}, BRIEF))
    failed = [x for x in r if x["status"] == "fail"]
    assert [x["bodies"][0] for x in failed] == ["5.4 Socket head screw [ISO 4762 M6x20]"] and "6 Guard" in failed[0]["bodies"]


def test_invalid_solid_fails():
    shell = Box(10, 10, 10).faces()[0]
    r = checks.check_solids(checks.Context({"1 Face": shell}, {"parts": []}))[0]
    assert r["status"] == "fail"


def test_brief_validation(tmp_path):
    p = tmp_path / "brief.json"
    p.write_text(json.dumps(BRIEF))
    assert briefmod.load_brief(p)["parts"][0]["pos"] == "1"
    p.write_text(json.dumps({"parts": [{"pos": "1"}], "motions": [{"type": "rotate", "axis": "nope"}]}))
    with pytest.raises(briefmod.BriefError) as err:
        briefmod.load_brief(p)
    assert "name" in str(err.value) and "axes" in str(err.value)


# command line ----------------------------------------------------------------------------------------------------

ASSEMBLY_PY = '''
from fab_agent.assembly import parts

def build():
    shaft = parts.dowel(20, 60, name="1 Shaft")
    bearing = parts.place(parts.bearing(20, 47, 14, name="2 Ball bearing [6204]"), (0, 0, 10))
    return [shaft, bearing]
'''
SMALL_BRIEF = {"parts": [{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Ball bearing", "designation": "6204"}],
               "axes": [{"name": "a", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1"]}],
               "motions": [{"type": "rotate", "axis": "a", "name": "shaft"}]}


def test_cli_rules(capsys):
    assert main(["assembly", "rules"]) == 0
    out = capsys.readouterr().out
    assert "Schema of brief.json" in out and '"motions"' in out


def test_cli_check_and_query(tmp_path, capsys, catalogue):
    folder = tmp_path / "gearbox"
    folder.mkdir()
    (folder / "assembly.py").write_text(ASSEMBLY_PY)
    (folder / "brief.json").write_text(json.dumps(SMALL_BRIEF))
    db = make_catalogue_db(tmp_path / "c.sqlite")
    assert main(["assembly", "check", str(folder), "--catalog", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["clean"] and (folder / "assembly.step").is_file()
    assert json.loads((folder / "checks.json").read_text())["clean"]
    assert io.read_names(folder / "assembly.step") == ["1 Shaft", "2 Ball bearing [6204]"]
    assert main(["assembly", "query", str(folder), "list"]) == 0
    assert [b["name"] for b in json.loads(capsys.readouterr().out)] == ["1 Shaft", "2 Ball bearing [6204]"]
    assert main(["assembly", "query", str(folder), "measure", "--body", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["outer_diameter"] == pytest.approx(47)
    assert main(["assembly", "query", str(folder), "removal", "--body", "2"]) == 0
    assert [0, 0, 1] in [[abs(c) if c == 0 else c for c in d] for d in json.loads(capsys.readouterr().out)["free_directions"]]
    assert main(["assembly", "query", str(folder), "sweep-translate", "--bodies", "2", "--direction", "1", "0", "0",
                 "--distance", "20"]) == 0
    assert json.loads(capsys.readouterr().out)["collision"]["other"] == "1 Shaft"
    assert main(["assembly", "query", str(folder), "contacts"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert main(["assembly", "query", str(folder), "interference"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["assembly", "query", str(folder), "measure"]) == 1


def test_cli_check_reports_failures(tmp_path, capsys):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "assembly.py").write_text("def build():\n    raise RuntimeError('no geometry yet')\n")
    (folder / "brief.json").write_text(json.dumps(SMALL_BRIEF))
    assert main(["assembly", "check", str(folder)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["results"][0]["id"] == "build" and "no geometry yet" in out["results"][0]["message"]
    (folder / "brief.json").write_text("{}")
    assert main(["assembly", "check", str(folder)]) == 1
    assert json.loads(capsys.readouterr().out)["results"][0]["id"] == "brief"


# review fixes ----------------------------------------------------------------------------------------------------

def named(shape, label):
    shape.label = label
    return shape


def one(brief_parts=(), **extra):
    return {"parts": list(brief_parts), **extra}


def mapped_db(tmp_path, columns, table="brg", family="bearing"):
    db = tmp_path / "m.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE brg (code TEXT, bore_mm REAL, outer_mm REAL, width_mm REAL)")
    con.execute("INSERT INTO brg VALUES ('R8', 12.7, 34.9, 11.1)")
    con.commit(); con.close()
    mapping = {"sources": [{"table": table, "designation": "code", "family": family, "columns": columns}]}
    mp = tmp_path / "m.map.json"
    mp.write_text(json.dumps(mapping))
    return db, mp


def test_catalogue_mapping_errors_are_clear(tmp_path, capsys):
    db, mp = mapped_db(tmp_path, {"d": "bore_mm", "D": "outer_mm", "B": "width_mm"})      # not dimension names
    with pytest.raises(CatalogueError, match="not dimensions of a bearing"):
        Catalogue.open(db, mp)
    db, mp = mapped_db(tmp_path, {"d": "bore_mm", "outer": "outer_mm", "width": "wide_mm"})   # no such column
    with pytest.raises(CatalogueError, match="no dimension 'width' column 'wide_mm'"):
        Catalogue.open(db, mp)
    db, mp = mapped_db(tmp_path, {"d": "bore_mm", "outer": "outer_mm", "width": "width_mm"})
    assert Catalogue.open(db, mp).lookup("R8").dims["outer"] == pytest.approx(34.9)
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "assembly.py").write_text(ASSEMBLY_PY)
    (folder / "brief.json").write_text(json.dumps(SMALL_BRIEF))
    db, mp = mapped_db(tmp_path, {"d": "bore_mm", "outer": "outer_mm", "width": "wide_mm"})
    assert main(["assembly", "check", str(folder), "--catalog", str(db), "--catalog-map", str(mp)]) == 1
    assert capsys.readouterr().out.startswith("error:")


def test_catalogue_check_never_passes_without_comparing(tmp_path):
    db = tmp_path / "k.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE fab_parts (designation TEXT, family TEXT, b REAL)")
    con.execute("INSERT INTO fab_parts VALUES ('XK1', 'key', 6)")
    con.commit(); con.close()
    cat = Catalogue.open(db)
    brief = one([{"pos": "1", "name": "Key", "designation": "XK1"}])
    key = parts.key(6, 6, 20, name="1 Key [XK1]")
    r = checks.check_catalogue(checks.Context({key.label: key}, brief, cat))[0]
    assert r["status"] == "fail" and "could not compare" in r["message"]


def test_bracketed_screw_designation_is_checked_as_a_screw(catalogue):
    brief = one([{"pos": "5", "name": "Socket head screw"}])
    ok = parts.screw(6, 20, 10, 6, 5, name="5 Socket head screw [M6x20]")
    assert checks.check_catalogue(checks.Context({ok.label: ok}, brief, catalogue))[0]["status"] == "pass"
    long = parts.screw(6, 25, 10, 6, 5, name="5 Socket head screw [M6x20]")
    r = checks.check_catalogue(checks.Context({long.label: long}, brief, catalogue))[0]
    assert r["status"] == "fail" and "length is 20" in r["message"]


def test_free_text_designation_is_not_a_catalogue_lookup(catalogue):
    cover = named(Box(10, 10, 10), "3 Cover [rev A]")
    ctx = checks.Context({cover.label: cover}, one([{"pos": "3", "name": "Cover"}]), catalogue)
    assert checks.check_catalogue(ctx)[0]["status"] == "pass"
    assert checks.check_names(ctx)[0]["status"] == "pass"
    listed = one([{"pos": "3", "name": "Cover", "designation": "rev A"}])
    r = checks.check_catalogue(checks.Context({cover.label: cover}, listed, catalogue))[0]
    assert r["status"] == "fail" and "not a catalogue part" in r["message"]


def test_names_without_brackets_need_a_known_grammar():
    for raw, name in (("6 Spacer 30x10", "Spacer 30x10"), ("3 Plate 2024 alloy", "Plate 2024 alloy"),
                      ("12 Cover M6 pattern", "Cover M6 pattern"), ("4 Seal housing 12", "Seal housing 12")):
        n = parse_name(raw)
        assert (n.name, n.designation) == (name, None)
    assert parse_name("3 Cover [rev A]").designation == "rev A"
    assert parse_name("5 Socket head screw M6x20").designation == "M6x20"
    assert parse_name("7 Ball bearing 6204-2RS", lambda t: True).designation == "6204-2RS"
    assert parse_name("8 Shaft seal 20x35x7", lambda t: True).designation == "20x35x7"
    n = parse_name("9 Lead screw Tr 20x4")
    assert (n.name, n.thread.kind, n.thread.pitch) == ("Lead screw", "Tr", 4)
    assert parse_name("4 Pinion z = 23, m_n = 2").gear == {"z": 23, "m_n": 2}


def test_gear_key_b_is_not_the_helix_angle():
    n = parse_name("4 Pinion [z = 23, m_n = 2, b = 15]")
    assert "beta" not in n.gear and n.warnings and "'b'" in n.warnings[0]
    ctx = checks.Context({"4 Pinion [z = 23, m_n = 2, b = 15]": Box(5, 5, 5)}, one())
    assert checks.check_names(ctx)[0]["status"] == "fail"
    assert parse_name("4 Pinion [z = 23, m_n = 2, β = 15]").gear["beta"] == 15


def test_families_come_from_the_head_noun_not_substrings():
    names = ["5 Sealing plate", "6 Gearbox housing", "7 Keyed hub", "8 Screw cover", "9 Lead screw [Tr 20x4]",
             "10 Socket head screw", "11 Lead screw", "12 Shaft seal", "13 Retaining ring", "14 O-ring", "15 Dowel pin"]
    ctx = checks.Context({n: Box(1, 1, 1) for n in names}, one())
    fam = [ctx.family[n] for n in names]
    assert fam == ["", "", "", "", "power_screw", "screw", "power_screw", "seal", "retaining_ring", "o_ring", "dowel"]
    brief = one([{"pos": "8", "name": "Screw cover", "family": "screw"}])
    assert checks.Context({"8 Screw cover": Box(1, 1, 1)}, brief).family["8 Screw cover"] == "screw"
    lead = parts.place(parts.dowel(20, 40, name="9 Lead screw [Tr 20x4]"), (0, 0, 0))
    assert checks.check_tool_access(checks.Context({lead.label: lead}, one()))[0]["message"] == "no screws"


def test_compound_body_fails_solids_and_connected():
    base = named(Box(10, 10, 10), "1 Base")
    pair = named(Compound([Pos(10, 0, 0) * Box(10, 10, 10), Pos(60, 0, 0) * Box(10, 10, 10)]), "2 Pair")
    ctx = checks.Context({"1 Base": base, "2 Pair": pair}, one())
    r = checks.check_solids(ctx)[0]
    assert r["status"] == "fail" and r["bodies"] == ["2 Pair"] and "2 solids" in r["message"]
    r = checks.check_connected(ctx)[0]
    assert r["status"] == "fail" and r["bodies"] == ["2 Pair"]


@pytest.mark.parametrize("offset,expected", [(10.0, "pass"), (10.005, "pass"), (10.02, "fail"), (9.0, "pass")])
def test_connected_tolerance(offset, expected):
    a, b = named(Box(10, 10, 10), "1 A"), named(Pos(offset, 0, 0) * Box(10, 10, 10), "2 B")
    assert checks.check_connected(checks.Context({"1 A": a, "2 B": b}, one()))[0]["status"] == expected


def test_connected_needs_a_face_not_an_edge():
    a, b = named(Box(10, 10, 10), "1 A"), named(Pos(10, 10, 0) * Box(10, 10, 10), "2 B")
    assert checks.check_connected(checks.Context({"1 A": a, "2 B": b}, one()))[0]["status"] == "fail"
    c = named(Pos(10, 10, 10) * Box(10, 10, 10), "3 C")           # a corner only
    assert checks.check_connected(checks.Context({"1 A": a, "3 C": c}, one()))[0]["status"] == "fail"


def test_rotation_sweep_catches_a_thin_post_at_large_radius():
    arm = Pos(35, 0, 0) * Box(50, 2, 2)                                       # reaches r = 60
    a = math.radians(95)
    post = Pos(57 * math.cos(a), 57 * math.sin(a), 0) * Box(0.6, 0.6, 4)
    assert g.rotation_steps(60) >= 377
    hit = g.sweep_rotate({"arm": arm, "post": post}, ["arm"], (0, 0, 0), (0, 0, 1))
    assert hit is not None and hit.other == "post"


def test_translation_sweep_catches_a_thin_shim_in_a_wall():
    shim = Pos(-2.35, 0, 0) * Box(0.5, 10, 10)
    wall = Pos(0.5, 0, 0) * Box(1, 40, 40)
    hit = g.sweep_translate({"shim": shim, "wall": wall}, ["shim"], (1, 0, 0), 12)
    assert hit is not None and hit.other == "wall"
    assert g.sweep_translate({"shim": shim, "wall": wall}, ["shim"], (1, 0, 0), 12, step=2.0) is None   # the documented limit


def tapped_plate(hole_r: float):
    plate = Pos(0, 0, 10) * Box(30, 30, 5)
    return named(plate - Pos(0, 0, 7) * Cylinder(hole_r, 7, align=MIN), "1 Plate")


def m6(x=0.0):
    return parts.place(parts.screw(6, 20, 10, 6, 5, name="2 Screw"), (x, 0, 20), (0, 0, -1))


def interference_status(*bodies):
    return checks.check_interference(checks.Context({b.label: b for b in bodies}, one()))[0]["status"]


def test_thread_waiver_is_tied_to_a_coaxial_hole():
    assert interference_status(tapped_plate(2.5), m6()) == "pass"
    assert interference_status(tapped_plate(2.5), m6(1.5)) == "fail"        # off centre
    assert interference_status(tapped_plate(2.0), m6()) == "fail"           # hole smaller than the minor diameter
    plain = named(Pos(0, 0, 10) * Box(30, 30, 5), "1 Plate")
    assert interference_status(plain, m6()) == "fail"                       # no hole at all


def test_nut_waiver():
    nut = parts.place(parts.nut(5.2, 5, 10, name="3 Hex nut"), (0, 0, 5))   # bore at the minor diameter
    assert interference_status(m6(), nut) == "pass"
    off = parts.place(parts.nut(5.2, 5, 10, name="3 Hex nut"), (1.5, 0, 5))
    assert interference_status(m6(), off) == "fail"


def test_dowel_press_fit_waiver():
    def plate(r):
        return named(Box(30, 30, 10) - Cylinder(r, 12), "1 Plate")
    dowel = parts.place(parts.dowel(6, 20, name="2 Dowel pin"), (0, 0, -5))
    assert interference_status(plate(2.97), dowel) == "pass"                # 0.03 mm interference
    assert interference_status(plate(2.9), dowel) == "fail"                 # 0.1 mm interference
    assert interference_status(plate(3.0), dowel) == "pass"


def test_o_ring_squeeze_waiver():
    ring = named(parts.o_ring(20, 2), "2 O-ring")
    shallow = named(Pos(0, 0, -1) * Box(60, 60, 1), "1 Plate")              # takes a sliver of the ring
    deep = named(Pos(0, 0, 0) * Box(60, 60, 1), "1 Plate")                  # takes most of it
    assert interference_status(shallow, ring) == "pass"
    assert interference_status(deep, ring) == "fail"


def gear_names(z1, z2, m, beta1=0, beta2=0):
    return (f"4 Pinion [z = {z1}, m_n = {m}, beta = {beta1}]", f"5 Wheel [z = {z2}, m_n = {m}, beta = {beta2}]")


def test_helical_pair_tip_diameter_and_centre_distance():
    n1, n2 = gear_names(23, 46, 2, 15, -15)
    p = parts.gear(23, 2, 15, 20, 10, name=n1)
    centre = 2 * (23 + 46) / (2 * math.cos(math.radians(15)))
    w = parts.place(parts.gear(46, 2, -15, 20, 10, name=n2), (centre, 0, 0))
    assert g.measure(p)["outer_diameter"] == pytest.approx(23 * 2 / math.cos(math.radians(15)) + 2 * 2)
    ctx = checks.Context({n1: p, n2: w}, GEAR_BRIEF)
    assert checks.check_gears(ctx)[0]["status"] == "pass"
    assert checks.check_interference(ctx)[0]["status"] == "pass"


def test_cylindrical_pair_needs_parallel_axes_and_face_overlap():
    n1, n2 = gear_names(20, 40, 2)
    p = parts.gear(20, 2, 0, 15, 10, name=n1)
    tilted = parts.place(parts.gear(40, 2, 0, 15, 10, name=n2), (60, 0, 0), (0, math.sin(math.radians(5)), math.cos(math.radians(5))))
    r = checks.check_gears(checks.Context({n1: p, n2: tilted}, GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "parallel" in r["message"]
    apart = parts.place(parts.gear(40, 2, 0, 15, 10, name=n2), (60, 0, 12))
    r = checks.check_gears(checks.Context({n1: p, n2: apart}, GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "face widths" in r["message"]


def test_mesh_overlap_waiver_is_capped_at_the_tooth_depth():
    n1, n2 = gear_names(20, 40, 2)
    p = parts.gear(20, 2, 0, 15, 10, name=n1)
    w = parts.place(parts.gear(40, 2, 0, 15, 10, name=n2), (50, 0, 0))      # tip cylinders overlap by 14 mm
    brief = {**GEAR_BRIEF, "gears": [{"pinion": "4", "wheel": "5", "centre_distance": 50}]}
    ctx = checks.Context({n1: p, n2: w}, brief)
    r = checks.check_gears(ctx)[0]
    assert r["status"] == "fail" and "tooth depth" in r["message"]
    assert checks.check_interference(ctx)[0]["status"] == "fail"


def bevel_pair(shift=0.0):
    z1, z2, m = 20, 30, 2
    d1, d2 = math.degrees(math.atan2(z1, z2)), math.degrees(math.atan2(z2, z1))
    apex = (0, 0, z1 * m / 2 / math.tan(math.radians(d1)))
    n1, n2 = "4 Pinion [z = 20, m_n = 2]", "5 Wheel [z = 30, m_n = 2]"
    a = parts.bevel_gear(z1, m, d1, 8, 8, name=n1)
    dist2 = z2 * m / 2 / math.tan(math.radians(d2))
    b = parts.place(parts.bevel_gear(z2, m, d2, 8, 8, name=n2), (apex[0] - dist2, apex[1], apex[2] + shift), (1, 0, 0))
    brief = {**GEAR_BRIEF, "gears": [{"pinion": "4", "wheel": "5", "kind": "bevel", "delta1": d1, "delta2": d2}]}
    return {n1: a, n2: b}, brief


def test_bevel_pair_needs_a_common_apex():
    bodies, brief = bevel_pair()
    r = checks.check_gears(checks.Context(bodies, brief))[0]
    assert r["status"] == "pass", r
    assert checks.check_interference(checks.Context(bodies, brief))[0]["status"] == "pass"
    bodies, brief = bevel_pair(shift=3.0)
    r = checks.check_gears(checks.Context(bodies, brief))[0]
    assert r["status"] == "fail" and "apex" in r["message"]
    assert checks.check_interference(checks.Context(bodies, brief))[0]["status"] == "fail"


def test_two_segment_removal_path():
    ball = Box(10, 10, 10)
    others = {"floor": Pos(0, 0, -6) * Box(100, 100, 2), "left": Pos(-8, 0, 0) * Box(2, 100, 100),
              "front": Pos(0, -8, 0) * Box(100, 2, 100), "back": Pos(0, 8, 0) * Box(100, 2, 100),
              "roof": Pos(-9, 0, 8) * Box(22, 16, 2), "step": Pos(8, 0, -12) * Box(2, 16, 16)}
    path = checks.find_path(ball, others, [], 100.0, 1.0, None)
    assert path is not None and len(path) == 2
    assert path[0][0] == (0, 0, 1) and path[0][1] == pytest.approx(2.0) and path[1][0] == (1, 0, 0)


def test_brief_rejects_zero_direction(tmp_path):
    p = tmp_path / "brief.json"
    brief = {**BRIEF, "axes": [{"name": "a", "point": [0, 0, 0], "direction": [0, 0, 0], "members": ["1"]}],
             "motions": [{"type": "translate", "direction": [0, 0, 0], "stroke": 3, "members": ["1"]}]}
    p.write_text(json.dumps(brief))
    with pytest.raises(briefmod.BriefError) as err:
        briefmod.load_brief(p)
    assert "axes/0/direction" in str(err.value) and "motions/0/direction" in str(err.value)


def test_internal_retaining_ring():
    ring = parts.retaining_ring(44.5, 48.5, 1.75, internal=True)
    m = g.measure(ring)
    assert (m["bore_diameter"], m["outer_diameter"]) == pytest.approx((44.5, 48.5))
    part = CatalogPart("DIN 472 47", "retaining_ring", {"d": 47, "s": 1.75, "d2": 48.5, "inner": 44.5})
    built = parts.from_catalogue(part)
    assert checks._expected_vs_measured(part, built) == {"d2": (48.5, pytest.approx(48.5)), "inner": (44.5, pytest.approx(44.5)),
                                                         "s": (1.75, pytest.approx(1.75))}
    with pytest.raises(ValueError):
        parts.retaining_ring(50, 40, 1)


# review findings ---------------------------------------------------------------------------------------------------

def test_textbook_unit_is_clean(catalogue):
    out = checks.check(as_dict(textbook_unit()), TEXTBOOK_BRIEF, catalogue)
    assert out["clean"], [r for r in out["results"] if r["status"] != "pass"]
    assert out["counts"]["skip"] == 0
    order = next(r for r in out["results"] if r["id"] == "disassembly")["order"]
    ring = next(s for s in order if s["body"].startswith("9 "))
    assert ring["spread"] is True


def test_ring_trapped_in_a_sleeve_blocks_disassembly():
    shaft = _plain_shaft_with_groove()
    ring = parts.place(parts.retaining_ring(18.5, 27, 1.2, name="2 Retaining ring"), (0, 0, 18))
    sleeve = _cyl_body(20, 10, 28) - Pos(0, 0, 17.9) * Cylinder(13.6, 1.4, align=MIN) \
        - Pos(0, 0, 9) * Cylinder(10, 20, align=MIN)
    sleeve.label = "3 Sleeve"
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Retaining ring", "custom": True},
                 {"pos": "3", "name": "Sleeve"}])
    ctx = ctx_of([shaft, ring, sleeve], brief)
    r = checks.check_disassembly(ctx)[0]
    assert r["status"] == "fail" and "2 Retaining ring" in r["bodies"]
    free, carriers = g.spread_access(ring, {"1 Shaft": shaft, "3 Sleeve": sleeve}, 40.0)
    assert free == [] and carriers == ["1 Shaft"]


def _cyl_body(r, z0, z1):
    return Pos(0, 0, z0) * Cylinder(r, z1 - z0, align=MIN)


def _plain_shaft_with_groove():
    shaft = _cyl_body(10, 0, 40) - (Pos(0, 0, 18) * Cylinder(10.1, 1.2, align=MIN) - Pos(0, 0, 17) * Cylinder(9.25, 3, align=MIN))
    shaft.label = "1 Shaft"
    return shaft


def test_exposed_ring_comes_off_by_spreading():
    shaft = _plain_shaft_with_groove()
    ring = parts.place(parts.retaining_ring(18.5, 27, 1.2, name="2 Retaining ring"), (0, 0, 18))
    free, carriers = g.spread_access(ring, {"1 Shaft": shaft}, 40.0)
    assert sorted(free) == [(0.0, 0.0, -1.0), (0.0, 0.0, 1.0)] and carriers == ["1 Shaft"]
    assert g.free_distance(ring, {"1 Shaft": shaft}, (0, 0, 1), 60.0) < 60.0       # a rigid ring cannot pass the shaft


def test_internal_ring_and_o_ring_spread_too():
    housing = Box(60, 60, 30, align=MIN) - Pos(0, 0, -1) * Cylinder(23, 32, align=MIN)
    housing = housing - Pos(0, 0, 14) * Cylinder(24, 1.75, align=MIN)
    housing.label = "1 Housing"
    ring = parts.place(parts.retaining_ring(44, 48, 1.75, name="2 Ring", internal=True), (0, 0, 14))
    free, carriers = g.spread_access(ring, {"1 Housing": housing}, 40.0)
    assert free and carriers == ["1 Housing"]
    shaft = _plain_shaft_with_groove()
    o_ring = parts.place(parts.o_ring(18.5, 2.4, name="2 O-ring"), (0, 0, 18.6))
    free, carriers = g.spread_access(o_ring, {"1 Shaft": shaft}, 40.0)
    assert free and carriers == ["1 Shaft"]


def test_moving_screw_keeps_its_waiver_and_name():
    plate, screw = tapped_plate(2.5), m6()
    ignore = checks.overlap_allowed(checks.Context({plate.label: plate, screw.label: screw}, one()))
    assert g.free_distance(screw, {plate.label: plate}, (0, 0, 1), 40.0, ignore=ignore, label=screw.label) >= 40.0
    path = checks.find_path(screw, {plate.label: plate}, [], 40.0, 1.0, ignore, screw.label)
    assert path is not None
    assert g.removal_directions(screw.label, {plate.label: plate, screw.label: screw}, 40.0, ignore=ignore)


def buried_in_plate(hole_depth: float, part):
    plate = named(Box(40, 40, 30, align=MIN) - Pos(0, 0, 30 - hole_depth) * Cylinder(2.5, hole_depth + 1, align=MIN), "1 Plate")
    return plate, part


def test_case_a_screw_buried_in_solid_below_a_shallow_hole_fails():
    shallow, screw = buried_in_plate(1.0, parts.place(parts.screw(6, 20, 10, 6, 5, name="2 Screw"), (0, 0, 30), (0, 0, -1)))
    assert interference_status(shallow, screw) == "fail"
    deep, screw = buried_in_plate(25.0, parts.place(parts.screw(6, 20, 10, 6, 5, name="2 Screw"), (0, 0, 30), (0, 0, -1)))
    assert interference_status(deep, screw) == "pass"                       # the same screw, in a hole that holds it


def test_case_b_dowel_in_a_half_millimetre_hole_fails():
    def plate(depth):
        return named(Box(40, 40, 30, align=MIN) - Pos(0, 0, 30 - depth) * Cylinder(2.97, depth + 1, align=MIN), "1 Plate")
    dowel = parts.place(parts.dowel(6, 20, name="2 Dowel pin"), (0, 0, 10))
    assert interference_status(plate(0.5), dowel) == "fail"
    assert interference_status(plate(25.0), dowel) == "pass"


def test_thread_overlap_volume_is_capped_by_the_annulus():
    plate = named(Box(40, 40, 30, align=MIN) - Pos(0, 0, 15) * Cylinder(2.5, 16, align=MIN), "1 Plate")
    bare = parts.place(parts.screw(6, 12, 10, 6, 5, name="2 Screw"), (0, 0, 30), (0, 0, -1))      # shank z 18 to 30
    assert interference_status(plate, bare) == "pass"
    plugged = named(plate + Pos(0, 0, 18) * Cylinder(2.5, 1.0, align=MIN), "1 Plate")            # solid plug in the hole
    assert interference_status(plugged, bare) == "fail"


def test_standard_part_family_needs_a_designation():
    bodies = [named(Box(10, 10, 10), "1 Shaft"), named(Pos(0, 0, 10) * Box(10, 10, 10), "2 Socket head screw")]
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Socket head screw"}])
    r = checks.check_designations(ctx_of(bodies, brief))[0]
    assert r["status"] == "fail" and r["bodies"] == ["2 Socket head screw"]
    custom = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Socket head screw", "custom": True}])
    assert checks.check_designations(ctx_of(bodies, custom))[0]["status"] == "pass"
    listed = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Socket head screw", "designation": "ISO 4762 M6x20"}])
    assert checks.check_designations(ctx_of(bodies, listed))[0]["status"] == "pass"


def test_bare_numbers_are_designations_only_when_known(catalogue):
    assert parse_name("7 Ball bearing 6204").designation is None
    assert parse_name("8 Shaft seal 20x35x7").designation is None
    assert parse_name("7 Ball bearing 6204", catalogue.lookup).designation == "6204"
    brief = one([{"pos": "8", "name": "Shaft seal", "designation": "20x35x7"}])
    ctx = checks.Context({"8 Shaft seal 20x35x7": Box(5, 5, 5)}, brief)
    assert ctx.parsed["8 Shaft seal 20x35x7"].designation == "20x35x7"
    assert checks.Context({"8 Shaft seal 20x35x7": Box(5, 5, 5)}, one()).parsed["8 Shaft seal 20x35x7"].name == "Shaft seal 20x35x7"


def test_profile_shift_enters_tip_diameter_and_centre_distance():
    assert parts.gear_diameters(20, 2, 0, 0.5)["da"] == pytest.approx(20 * 2 + 2 * 2 * 1.5)
    assert parts.working_centre_distance(20, 40, 2, 0) == pytest.approx(60)
    a = parts.working_centre_distance(17, 17, 2, 0, 0.5, 0.5)
    alpha_w = math.acos(34 * math.cos(math.radians(20)) / a)
    inv = lambda t: math.tan(t) - t                                          # noqa: E731
    assert inv(alpha_w) == pytest.approx(2 * math.tan(math.radians(20)) * 1.0 / 34 + inv(math.radians(20)), rel=1e-6)
    assert a == pytest.approx(35.72, abs=0.01)
    n1, n2 = "4 Pinion [z = 17, m_n = 2, x = 0.5]", "5 Wheel [z = 17, m_n = 2, x = 0.5]"
    p = parts.gear(17, 2, 0, 15, 10, name=n1, x=0.5)
    w = parts.place(parts.gear(17, 2, 0, 15, 10, name=n2, x=0.5), (a, 0, 0))
    assert checks.check_gears(checks.Context({n1: p, n2: w}, GEAR_BRIEF))[0]["status"] == "pass"
    standard = parts.place(parts.gear(17, 2, 0, 15, 10, name=n2, x=0.5), (34, 0, 0))
    r = checks.check_gears(checks.Context({n1: p, n2: standard}, GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "centre distance" in r["message"]
    unshifted = parts.gear(17, 2, 0, 15, 10, name=n1)
    r = checks.check_gears(checks.Context({n1: unshifted, n2: w}, GEAR_BRIEF))[0]
    assert r["status"] == "fail" and "tip diameter" in r["message"]


def test_helical_pair_hands():
    def pair(b1, b2):
        n1, n2 = gear_names(23, 46, 2, b1, b2)
        centre = 2 * (23 + 46) / (2 * math.cos(math.radians(15)))
        return checks.check_gears(checks.Context({n1: parts.gear(23, 2, 15, 20, 10, name=n1),
                                                  n2: parts.place(parts.gear(46, 2, 15, 20, 10, name=n2), (centre, 0, 0))},
                                                 GEAR_BRIEF))[0]
    assert pair(15, -15)["status"] == "pass" and not pair(15, -15)["warnings"]
    r = pair(-15, -15)
    assert r["status"] == "fail" and "opposite hands" in r["message"]
    r = pair(15, 15)
    assert r["status"] == "pass" and "opposite hands" in r["warnings"][0]


def test_rotation_steps_are_capped_and_the_arc_is_reported():
    assert g.rotation_steps(1000) == g.MAX_ROTATION_STEPS
    assert g.rotation_steps(1000, least=1000) == 1000
    arm = Pos(500, 0, 0) * Box(1000, 4, 4)
    brief = one([{"pos": "1", "name": "Arm"}], axes=[{"name": "a", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1"]}],
                motions=[{"type": "rotate", "axis": "a"}])
    r = checks.check_motions(checks.Context({"1 Arm": named(arm, "1 Arm")}, brief))[0]
    assert r["status"] == "pass" and r["sampling"]["steps"] == g.MAX_ROTATION_STEPS
    assert r["sampling"]["arc_step"] == pytest.approx(2 * math.pi * 1000 / 720, rel=0.01)
    assert "sampled every" in r["message"]
