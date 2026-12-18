"""Assembly mode: names, STEP round trip, catalogue, parts, geometry queries, checks and the command line."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest
import math

from build123d import Align, Box, Compound, Cylinder, Pos

sys.path.insert(0, str(Path(__file__).parent))
from assembly_models import (ADJUSTED_BRIEF, ADJUSTED_ROWS, BRIEF, LOCATING_FLOATING_BRIEF, TEXTBOOK_BRIEF,   # noqa: E402
                             TEXTBOOK_ROWS, ADJUSTED_OUTER_BRIEF, adjusted_pair, adjusted_pair_outer, key_unit, lead_screw_brief, lead_screw_frame,
                             locating_floating, shaft_in_housing, textbook_unit)

from fab_agent.__main__ import main                     # noqa: E402
from fab_agent.assembly import brief as briefmod, checks, geometry as g, io, mechanics, parts, rules   # noqa: E402
from fab_agent.assembly.catalogue import CatalogPart, Catalogue, CatalogueError   # noqa: E402
from fab_agent.assembly.names import parse_gear, parse_name, parse_thread, pos_matches   # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "standard_parts.json"
MIN = (Align.CENTER, Align.CENTER, Align.MIN)


def make_catalogue_db(path: Path) -> Path:
    rows = json.loads(FIXTURE.read_text())["parts"]
    dims = ["d", "outer", "width", "length", "dk", "k", "s", "d1", "d2", "h", "b", "cs", "t1", "t2", "groove_width",
            "shaft_abut_min", "shaft_abut_max", "bore_abut_min", "bore_abut_max", "squeeze_min", "squeeze_max"]
    rows += TEXTBOOK_ROWS + ADJUSTED_ROWS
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
    lug = Pos(15, 0, -11) * Box(20, 4, 4)
    shaft_with_lug = (good["1 Shaft"] + lug).solids()[0]
    shaft_with_lug.label = "1 Shaft"
    post = Pos(0, 20, -11) * Box(4, 4, 4)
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


# machine-design rules --------------------------------------------------------------------------------------------------

def rule_ids(out, prefix):
    return [r for r in out["results"] if r["id"].startswith(prefix)]


def full_check(solids, brief, cat):
    return checks.check(as_dict(solids), brief, cat)


def rules_check(solids, brief, cat):
    """Only the machine-design checks, in the shape of `checks.check`."""
    ctx = ctx_of(solids, brief, cat)
    results = [r for fn in rules.CHECKS for r in fn(ctx)]
    return {"clean": all(r["status"] != "fail" for r in results), "results": results}


def with_arrangement(brief, **arrangement):
    out = json.loads(json.dumps(brief))
    out["arrangements"] = [{"axis": "shaft", **arrangement}]
    return out


def test_new_catalogue_dimensions_are_read(catalogue):
    row = catalogue.lookup("6204")
    assert (row.dims["shaft_abut_min"], row.dims["shaft_abut_max"], row.dims["bore_abut_max"]) == (25, 26.5, 42)
    assert "bore_abut_min" not in row.dims
    assert catalogue.lookup("KEY 6x6x16").dims["t1"] == 3.5
    assert catalogue.lookup("ORING 20x2").dims["squeeze_max"] == 30


def test_brief_arrangements_are_validated(tmp_path):
    p = tmp_path / "brief.json"
    p.write_text(json.dumps({**TEXTBOOK_BRIEF, "arrangements": [{"axis": "nope", "type": "cross_located"}]}))
    with pytest.raises(briefmod.BriefError) as err:
        briefmod.load_brief(p)
    assert "arrangement" in str(err.value) and "axes" in str(err.value)
    p.write_text(json.dumps({**TEXTBOOK_BRIEF, "arrangements": [{"axis": "shaft", "type": "thrust"}]}))
    with pytest.raises(briefmod.BriefError) as err:
        briefmod.load_brief(p)
    assert "direction" in str(err.value)
    p.write_text(json.dumps({**TEXTBOOK_BRIEF, "arrangements": [{"axis": "shaft", "type": "sideways"}]}))
    with pytest.raises(briefmod.BriefError):
        briefmod.load_brief(p)


def test_textbook_unit_passes_every_design_rule(catalogue):
    out = rules_check(textbook_unit(), TEXTBOOK_BRIEF, catalogue)
    for prefix in ("double_fits", "unintended_motion", "required_motion", "bearing_support", "seats:", "abutments",
                   "screw_joints"):
        found = rule_ids(out, prefix)
        assert found and all(r["status"] == "pass" for r in found), (prefix, found)
    assert {r["id"] for r in rule_ids(out, "seats:")} == {"seats:seal:6 Radial shaft seal [SEAL 20x35x7]",
                                                        "seats:key:8 Parallel key [KEY 6x6x16]",
                                                        "seats:ring:9 Retaining ring [RING 18x1.2]"}
    assert len(rule_ids(out, "screw_joints")) == 2                    # one result per screw position
    play = rule_ids(out, "unintended_motion")[0]["message"]
    assert "free motions meet a stop" in play and "0 free motions" not in play    # play in the clearance holes, not loose


def test_cross_located_unit_fails_the_locating_floating_intent(catalogue):
    out = rules_check(textbook_unit(), with_arrangement(TEXTBOOK_BRIEF, type="locating_floating"), catalogue)
    r = rule_ids(out, "bearing_support")[0]
    assert r["status"] == "fail" and "exactly one bearing must hold both axial directions; 0 do" in r["message"]
    assert "holds -" in r["message"] and "holds +" in r["message"] and r["hint"]
    assert set(r["bodies"]) == {"5.1 Deep groove ball bearing [6204]", "5.2 Deep groove ball bearing [6204]"}


def test_locating_floating_shaft_is_clean(catalogue):
    out = full_check(locating_floating(), LOCATING_FLOATING_BRIEF, catalogue)
    assert out["clean"], [r for r in out["results"] if r["status"] != "pass"]
    assert out["counts"]["skip"] == 0
    r = rule_ids(out, "bearing_support")[0]
    assert "5.2 Deep groove ball bearing [6204]': holds +-" in r["message"] and "5.1 Deep groove ball bearing [6204]': holds nothing" in r["message"]
    assert next(r for r in rule_ids(out, "unintended_motion"))["status"] == "pass"


def test_clamped_floating_outer_ring_is_a_double_fit_and_a_second_locating_bearing(catalogue):
    out = rules_check(locating_floating(clamped=True), LOCATING_FLOATING_BRIEF, catalogue)
    double = [r for r in rule_ids(out, "double_fits") if r["status"] == "fail"]
    assert [r["id"] for r in double] == ["double_fits:1 Shaft"]
    assert "-z" in double[0]["message"] and "5.1 Deep groove ball bearing" in double[0]["message"] and double[0]["hint"]
    r = rule_ids(out, "bearing_support")[0]
    assert r["status"] == "fail" and "must float" in r["message"] and "5.1 Deep groove ball bearing [6204]" in r["bodies"]
    assert not out["clean"]


def test_adjusted_pair_with_shims_is_clean_and_the_intent_decides(catalogue):
    out = full_check(adjusted_pair(), ADJUSTED_BRIEF, catalogue)
    assert out["clean"], [r for r in out["results"] if r["status"] == "fail"]
    assert rule_ids(out, "bearing_support")[0]["status"] == "pass"
    assert rule_ids(out, "seats:shaft_nut")[0]["status"] == "pass"
    # the adjusting element may sit on either side: the same pair declared adjusted_X passes too
    x = rules_check(adjusted_pair(), with_arrangement(ADJUSTED_BRIEF, type="adjusted_X"), catalogue)
    assert rule_ids(x, "bearing_support")[0]["status"] == "pass"
    # and as a plain cross-located pair it needs none
    assert rule_ids(rules_check(adjusted_pair(), with_arrangement(ADJUSTED_BRIEF, type="cross_located"), catalogue),
                    "bearing_support")[0]["status"] == "pass"


@pytest.mark.parametrize("arrangement", ["adjusted_O", "adjusted_X"])
def test_adjusting_ring_on_the_housing_side_adjusts_either_declaration(catalogue, arrangement):
    brief = with_arrangement(ADJUSTED_OUTER_BRIEF, type=arrangement)
    r = rules.check_bearing_support(ctx_of(adjusted_pair_outer(), brief, catalogue))[0]
    assert r["status"] == "pass", r


def test_adjusted_pair_without_any_adjusting_element_fails(catalogue):
    r = rules.check_bearing_support(ctx_of(adjusted_pair_outer(adjuster=False),
                                           {**ADJUSTED_OUTER_BRIEF, "parts": [
                                               {"pos": "6", "name": "Distance tube"} if p["pos"] == "6" else p
                                               for p in ADJUSTED_OUTER_BRIEF["parts"]]}, catalogue))[0]
    assert r["status"] == "fail" and "adjusting element" in r["message"] and r["hint"]
    r = rule_ids(rules_check(textbook_unit(), with_arrangement(TEXTBOOK_BRIEF, type="adjusted_O"), catalogue),
                 "bearing_support")[0]
    assert r["status"] == "fail" and "adjusting element" in r["message"]


def test_a_pair_of_bearings_next_to_each_other_is_the_locating_position(catalogue):
    # the pair holds +z with one bearing and -z with the other, against one housing rib; nothing else holds an axis direction
    pair = rules_check(adjusted_pair(), with_arrangement(ADJUSTED_BRIEF, type="locating_floating"), catalogue)
    r = rule_ids(pair, "bearing_support")[0]
    assert r["status"] == "pass", r
    # the same two bearings 16 mm apart with nothing between them are cross-located, not one locating position
    far = rules_check(textbook_unit(), with_arrangement(TEXTBOOK_BRIEF, type="locating_floating"), catalogue)
    assert rule_ids(far, "bearing_support")[0]["status"] == "fail"


def test_shaft_nut_needs_its_lock_washer(catalogue):
    brief = json.loads(json.dumps(ADJUSTED_BRIEF))
    brief["parts"] = [p for p in brief["parts"] if p["pos"] != "7"]
    out = rules_check(adjusted_pair(lock_washer=False), brief, catalogue)
    r = rule_ids(out, "seats:shaft_nut")[0]
    assert r["status"] == "fail" and "lock washer" in r["message"] and r["bodies"] == ["8 Shaft nut [NUT M20]"]


def _nut_brief(pos7: dict | None, **nut):
    brief = json.loads(json.dumps(ADJUSTED_BRIEF))
    brief["parts"] = [p for p in brief["parts"] if p["pos"] != "7"] + ([pos7] if pos7 else [])
    for p in brief["parts"]:
        if p["pos"] == "8":
            p.update(nut)
    return brief


def _nut_result(solids, brief, catalogue):
    return rule_ids(rules_check(solids, brief, catalogue), "seats:shaft_nut")[0]


def test_a_plain_washer_does_not_lock_a_shaft_nut(catalogue):
    r = _nut_result(adjusted_pair(lock="plain"), _nut_brief({"pos": "7", "name": "Washer", "custom": True}), catalogue)
    assert r["status"] == "fail" and "not locked" in r["message"]
    assert "lock or jam nut" in r["hint"] and "locking: true" in r["hint"]


def test_a_shaft_nut_is_locked_by_a_lock_nut_or_a_declaration(catalogue):
    jam = _nut_result(adjusted_pair(lock="jam"), _nut_brief({"pos": "7", "name": "Jam nut", "custom": True}), catalogue)
    assert jam["status"] == "pass" and "lock nut" in jam["message"]
    declared = _nut_result(adjusted_pair(lock="none"), _nut_brief(None, locking=True), catalogue)
    assert declared["status"] == "pass" and "declared" in declared["message"]
    assert _nut_result(adjusted_pair(lock="none"), _nut_brief(None), catalogue)["status"] == "fail"


def test_lock_washer_is_recognised_by_name_or_designation(catalogue):
    by_name = adjusted_pair(lock="plain")
    named_lock = [b for b in by_name]
    for b in named_lock:
        if b.label == "7 Washer":
            b.label = "7 Tab washer"
    r = _nut_result(named_lock, _nut_brief({"pos": "7", "name": "Tab washer", "custom": True}), catalogue)
    assert r["status"] == "pass" and "lock washer" in r["message"]
    assert _nut_result(adjusted_pair(), ADJUSTED_BRIEF, catalogue)["status"] == "pass"       # MB WASHER 20


def test_thrust_arrangement(catalogue):
    up = rules_check(textbook_unit(), with_arrangement(TEXTBOOK_BRIEF, type="thrust", direction=[0, 0, 1]), catalogue)
    assert rule_ids(up, "bearing_support")[0]["status"] == "pass"
    both = rules_check(locating_floating(), with_arrangement(LOCATING_FLOATING_BRIEF, type="thrust", direction=[0, 0, 1]),
                      catalogue)
    r = rule_ids(both, "bearing_support")[0]
    assert r["status"] == "fail" and "also holds the opposite direction" in r["message"]


def test_bearings_without_a_declared_arrangement_are_skipped(catalogue):
    brief = {k: v for k, v in TEXTBOOK_BRIEF.items() if k != "arrangements"}
    r = rule_ids(rules_check(textbook_unit(), brief, catalogue), "bearing_support")[0]
    assert r["status"] == "skip" and "declare" in r["hint"]


def test_hub_without_an_axial_stop_is_loose(catalogue):
    solids = textbook_unit(ring=False)
    brief = json.loads(json.dumps(TEXTBOOK_BRIEF))
    brief["parts"] = [p for p in brief["parts"] if p["pos"] != "9"]
    brief["axes"][0]["members"] = ["1", "7", "8"]
    r = [x for x in rules.check_unintended_motion(ctx_of(solids, brief, catalogue)) if x["status"] == "fail"]
    assert [x["id"] for x in r] == ["unintended_motion:7 Hub"]
    assert r[0]["bodies"] == ["7 Hub"] and "2 mm of travel meets nothing" in r[0]["message"] and r[0]["hint"]


def test_probe_limit_is_reported_not_passed(catalogue, monkeypatch):
    monkeypatch.setattr(rules, "MAX_PROBES", 1)
    out = rules.check_unintended_motion(ctx_of(textbook_unit(), TEXTBOOK_BRIEF, catalogue))
    skip = [r for r in out if r["id"] == "unintended_motion"]
    assert len(skip) == 1 and skip[0]["status"] == "skip", out
    assert "were not probed" in skip[0]["message"] and "the limit is 4 probes" in skip[0]["message"] and skip[0]["hint"]
    assert not any(r["status"] == "pass" and r["id"] == "unintended_motion" for r in out)


def test_play_in_a_clearance_hole_is_not_loose(catalogue):
    ctx = ctx_of(textbook_unit(), TEXTBOOK_BRIEF, catalogue)
    system = checks_motion_system(ctx)
    covers = [m for m in system.free_motions() if m.bodies[0] in ("3 Closed cover",)]
    assert covers                                   # the cover has free motions (sideways, 0.3 mm of hole clearance) ...
    from fab_agent.assembly import motion
    ignore = checks.overlap_allowed(ctx)
    assert all(motion.probe(system, m, ignore)[0] == "play" for m in covers)     # ... and each meets the screws


def checks_motion_system(ctx):
    from fab_agent.assembly import motion
    return motion.System(ctx, mechanics.mechanics(ctx))


def test_required_motion_fails_when_the_rotation_is_blocked():
    bodies = [named(Cylinder(10, 40, align=MIN) - Pos(8.5, 0, 5) * Box(4, 6, 30, align=MIN), "1 Shaft"),
              named(Pos(0, 0, 5) * Box(40, 40, 30, align=MIN) - Pos(0, 0, 4) * Cylinder(10, 32, align=MIN)
                    - Pos(10.5, 0, 4) * Box(5, 6, 32, align=MIN), "2 Housing"),
              named(Pos(9.5, 0, 10) * Box(6, 6, 20, align=MIN), "3 Parallel key")]
    brief = {"parts": [{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Housing"},
                       {"pos": "3", "name": "Parallel key", "custom": True}], "housings": ["2"],
             "axes": [{"name": "a", "point": [0, 0, 0], "direction": [0, 0, 1], "members": ["1"]}],
             "motions": [{"name": "turn", "type": "rotate", "axis": "a"}]}
    r = rules.check_unintended_motion(ctx_of(bodies, brief))
    blocked = next(x for x in r if x["id"] == "required_motion:turn")
    assert blocked["status"] == "fail" and "blocked" in blocked["message"] and "3 Parallel key" in blocked["bodies"]
    free = {**brief, "motions": []}
    assert not any(x["id"].startswith("required_motion") for x in rules.check_unintended_motion(ctx_of(bodies, free)))


def test_lead_screw_nut_is_coupled_by_the_lead():
    ok = rules.check_unintended_motion(ctx_of(lead_screw_frame(), lead_screw_brief()))
    assert [r["status"] for r in ok] == ["pass", "pass"]               # turning the screw moves the nut: no free motion
    travel = rules.check_unintended_motion(ctx_of(lead_screw_frame(), lead_screw_brief(translate=True)))
    assert travel[0]["id"] == "required_motion:travel" and travel[0]["status"] == "pass"
    ctx = ctx_of(lead_screw_frame(), lead_screw_brief())
    assert [lead for _, lead in mechanics.mechanics(ctx).helical()] == [4.0]
    rod = rules.check_unintended_motion(ctx_of(lead_screw_frame(thread=False), lead_screw_brief(thread=False)))
    assert any(r["status"] == "fail" and r["bodies"] == ["3 Carriage"] for r in rod)    # without the thread the carriage slides
    loose = rules.check_unintended_motion(ctx_of(lead_screw_frame(collars=False), lead_screw_brief()))
    assert any(r["status"] == "fail" and "2 Lead screw [Tr 20x4]" in r["bodies"] for r in loose)


def test_motions_without_a_housing_are_skipped():
    r = rules.check_unintended_motion(ctx_of(lead_screw_frame(), {**lead_screw_brief(), "housings": []}))
    assert r[0]["status"] == "skip"


def stepped_block(notch: bool):
    base = Box(60, 40, 10, align=MIN) + Pos(-20, 0, 10) * Box(20, 40, 5, align=MIN)
    base = base.solids()[0]
    block = Pos(0, 0, 10) * Box(40, 40, 20, align=MIN)
    if notch:
        block = block - Pos(-15, 0, 10) * Box(10, 40, 5, align=MIN)
    return [named(Pos(30, 20, 0) * base, "1 Base"), named(Pos(30, 20, 0) * block, "2 Block")]


def test_part_on_two_planes_of_one_body_is_a_double_fit():
    brief = one([{"pos": "1", "name": "Base"}, {"pos": "2", "name": "Block"}], housings=["1"])
    flat = rules.check_double_fits(ctx_of([named(Pos(30, 20, 0) * Box(60, 40, 10, align=MIN), "1 Base"),
                                           named(Pos(30, 20, 10) * Box(40, 40, 20, align=MIN), "2 Block")], brief))
    assert [r["status"] for r in flat] == ["pass"]
    stepped = rules.check_double_fits(ctx_of(stepped_block(True), brief))
    assert [r["id"] for r in stepped if r["status"] == "fail"] == ["double_fits:2 Block"]
    assert "-z" in stepped[0]["message"] and set(stepped[0]["bodies"]) == {"2 Block", "1 Base"}


def test_two_stops_of_separate_unjoined_parts_are_not_a_double_fit():
    # the block rests on two plates that touch nothing else: the pushes on them reach no common body
    plate1 = named(Pos(-30, 0, 0) * Box(20, 40, 10, align=MIN), "3 Plate")
    plate2 = named(Pos(30, 0, 0) * Box(20, 40, 10, align=MIN), "4 Plate")
    block = named(Pos(0, 0, 10) * Box(100, 40, 10, align=MIN), "2 Block")
    ground = named(Pos(0, 50, 0) * Box(10, 10, 10, align=MIN), "1 Base")
    brief = one([{"pos": str(i), "name": n} for i, n in ((1, "Base"), (2, "Block"), (3, "Plate"), (4, "Plate"))], housings=["1"])
    assert rules.check_double_fits(ctx_of([ground, block, plate1, plate2], brief))[0]["status"] == "pass"
    # joined by a common frame they would be: the plates are the same body then
    frame = named(Pos(0, 0, -10) * Box(100, 40, 10, align=MIN) + plate1 + plate2, "1 Base")
    brief2 = one([{"pos": "1", "name": "Base"}, {"pos": "2", "name": "Block"}], housings=["1"])
    r = rules.check_double_fits(ctx_of([frame, block], brief2))
    assert r[0]["status"] == "pass"       # one body, one plane: a flat top is not two fits


def test_stops_that_end_on_two_separate_ground_parts_are_a_double_fit():
    # the block is held up by two lids at different heights; the lids are not joined, but both are housing parts
    block = named((Pos(0, 0, 10) * Box(40, 40, 10, align=MIN) + Pos(20, 0, 20) * Box(20, 40, 5, align=MIN)).solids()[0],
                  "2 Block")
    lid_a = named(Pos(0, 0, 20) * Box(20, 40, 5, align=MIN), "3 Lid")
    lid_b = named(Pos(20, 0, 25) * Box(20, 40, 5, align=MIN), "4 Lid")
    entries = [{"pos": "2", "name": "Block"}, {"pos": "3", "name": "Lid"}, {"pos": "4", "name": "Lid"}]
    both = one(entries, housings=["3", "4"])
    r = [x for x in rules.check_double_fits(ctx_of([block, lid_a, lid_b], both)) if x["status"] == "fail"]
    assert [x["id"] for x in r] == ["double_fits:2 Block"] and {"3 Lid", "4 Lid"} <= set(r[0]["bodies"]), r
    # a lid that is not a housing part is a part the block can push: it is no stop
    one_housing = one(entries, housings=["3"])
    assert rules.check_double_fits(ctx_of([block, lid_a, lid_b], one_housing))[0]["status"] == "pass"


def test_side_wall_is_a_stop_in_its_own_direction_only():
    base = named(Box(60, 40, 10, align=MIN) + Pos(-30, 0, 10) * Box(2, 40, 10, align=MIN), "1 Base")
    block = named(Pos(-28, 0, 10) * Box(20, 40, 10, align=MIN), "2 Block")
    brief = one([{"pos": "1", "name": "Base"}, {"pos": "2", "name": "Block"}], housings=["1"])
    assert rules.check_double_fits(ctx_of([base, block], brief))[0]["status"] == "pass"     # floor (-z) and wall (-x)


def test_two_coaxial_centring_fits_are_a_double_fit():
    housing = Box(80, 80, 40, align=MIN) - Pos(0, 0, 5) * Cylinder(25, 40, align=MIN)
    housing = named((housing + Pos(0, 0, 4) * Cylinder(10, 30, align=MIN)).solids()[0], "1 Housing")

    def cover(bore):
        return named(Pos(0, 0, 20) * Cylinder(25, 8, align=MIN) - Pos(0, 0, 19) * Cylinder(bore, 10, align=MIN), "2 Cover")
    brief = one([{"pos": "1", "name": "Housing"}, {"pos": "2", "name": "Cover"}], housings=["1"])
    r = [x for x in rules.check_double_fits(ctx_of([housing, cover(10)], brief)) if x["status"] == "fail"]
    assert len(r) == 1 and "centred twice" in r[0]["message"] and set(r[0]["bodies"]) == {"2 Cover", "1 Housing"}
    assert rules.check_double_fits(ctx_of([housing, cover(10.5)], brief))[0]["status"] == "pass"


def ring_in_groove(bearing_z: float, ring_z: float, groove: float = 1.5):
    shaft = named(Cylinder(10, 60, align=MIN) - (Pos(0, 0, 20) * Cylinder(10.1, groove, align=MIN)
                                                   - Pos(0, 0, 19) * Cylinder(9.25, groove + 2, align=MIN)), "1 Shaft")
    ring = parts.place(parts.retaining_ring(18.5, 26, 1.2, name="2 Retaining ring [RING 20x1.2]"), (0, 0, ring_z))
    bearing = parts.place(parts.bearing(20, 47, 14, name="3 Ball bearing [6204]"), (0, 0, bearing_z))
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Retaining ring", "designation": "RING 20x1.2"},
                 {"pos": "3", "name": "Ball bearing", "designation": "6204"}])
    return mechanics.mechanics(ctx_of([shaft, ring, bearing], brief)), brief


def ring_bearing_patches(m):
    return [p for p in m.patches if {p.a, p.b} == {"2 Retaining ring [RING 20x1.2]", "3 Ball bearing [6204]"}]


def test_retaining_ring_holds_a_face_across_its_groove_play():
    m, _ = ring_in_groove(bearing_z=6.0, ring_z=20.3)         # ring on the far wall (z = 21.5), 0.3 mm to the bearing
    held = ring_bearing_patches(m)
    assert len(held) == 1 and held[0].gap == pytest.approx(0.3) and m.groove["2 Retaining ring [RING 20x1.2]"][1] == pytest.approx(0.35)
    assert ring_bearing_patches(ring_in_groove(bearing_z=5.6, ring_z=20.3)[0]) == []      # 0.7 mm: more than the groove play
    assert ring_bearing_patches(ring_in_groove(bearing_z=6.0, ring_z=20.15)[0]) == []     # ring not on the far wall
    touching = ring_bearing_patches(ring_in_groove(bearing_z=6.0, ring_z=20.0)[0])         # on the near wall: plain contact
    assert len(touching) == 1 and touching[0].gap == 0


def test_ring_seat_is_the_catalogues_groove(catalogue):
    ok_bodies, ok_brief = key_unit()
    shaft = named(Cylinder(10, 60, align=MIN) - (Pos(0, 0, 20) * Cylinder(10.1, 1.2, align=MIN)
                                                   - Pos(0, 0, 19) * Cylinder(9.25, 3, align=MIN)), "1 Shaft")
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Retaining ring", "designation": "RING 20x1.2"}])
    ring = parts.place(parts.retaining_ring(18.5, 26, 1.2, name="2 Retaining ring [RING 20x1.2]"), (0, 0, 20))
    assert rules.check_seats(ctx_of([shaft, ring], brief, catalogue))[0]["status"] == "pass"
    wide = named(Cylinder(10, 60, align=MIN) - (Pos(0, 0, 20) * Cylinder(10.1, 2.0, align=MIN)
                                                  - Pos(0, 0, 19) * Cylinder(9.25, 4, align=MIN)), "1 Shaft")
    r = rules.check_seats(ctx_of([wide, ring], brief, catalogue))[0]
    assert r["status"] == "fail" and "2.00 mm wide, the catalogue gives 1.2" in r["message"]
    small = named(Cylinder(10, 60, align=MIN) - (Pos(0, 0, 20) * Cylinder(10.1, 1.2, align=MIN)
                                                   - Pos(0, 0, 19) * Cylinder(9.0, 3, align=MIN)), "1 Shaft")
    ring9 = parts.place(parts.retaining_ring(18.0, 26, 1.2, name="2 Retaining ring [RING 20x1.2]"), (0, 0, 20))
    r = rules.check_seats(ctx_of([small, ring9], brief, catalogue))[0]
    assert r["status"] == "fail" and "groove diameter is 18.00, the catalogue gives 18.5" in r["message"]
    loose = parts.place(parts.retaining_ring(18.5, 26, 1.2, name="2 Retaining ring [RING 20x1.2]"), (0, 0, 30))
    assert rules.check_seats(ctx_of([shaft, loose], brief, catalogue))[0]["status"] == "fail"


@pytest.mark.parametrize("kwargs, expect", [
    ({}, None),
    ({"key_len": 16, "hub_z": (12, 24)}, "longer than the hub"),
    ({"key_b": 8}, "standard section for a 18 mm shaft is 6 x 6"),
    ({"t1": 4.5}, "shaft keyway is 4.50 mm deep"),
    ({"t2": 3.5}, "hub keyway is 3.50 mm deep"),
])
def test_key_seats(kwargs, expect, catalogue):
    bodies, brief = key_unit(**kwargs)
    r = rules.check_seats(ctx_of(bodies, brief, catalogue))[0]
    if expect is None:
        assert r["status"] == "pass"
    else:
        assert r["status"] == "fail" and expect in r["message"] and r["hint"] and len(r["bodies"]) == 3


def test_seal_runs_on_a_shaft_in_a_bore(catalogue):
    def unit(shaft_r, bore_r):
        shaft = named(Cylinder(shaft_r, 40, align=MIN), "1 Shaft")
        housing = named(Box(60, 60, 20, align=MIN) - Pos(0, 0, -1) * Cylinder(bore_r, 22, align=MIN), "2 Housing")
        seal = parts.place(parts.seal(20, 35, 7, name="3 Radial shaft seal [SEAL 20x35x7]"), (0, 0, 5))
        brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Housing"},
                     {"pos": "3", "name": "Radial shaft seal", "designation": "SEAL 20x35x7"}])
        return rules.check_seats(ctx_of([shaft, housing, seal], brief, catalogue))[0]
    assert unit(10, 17.5)["status"] == "pass"
    r = unit(9.5, 17.5)
    assert r["status"] == "fail" and "does not run on a shaft" in r["message"]
    r = unit(10, 18)
    assert r["status"] == "fail" and "not in a bore" in r["message"]


@pytest.mark.parametrize("bore_r, ok", [(10.5, True), (11.5, False), (10.1, False)])
def test_o_ring_squeeze_is_the_catalogues(bore_r, ok, catalogue):
    shaft = named(Cylinder(10, 60, align=MIN) - (Pos(0, 0, 20) * Cylinder(10.1, 2.5, align=MIN)
                                                   - Pos(0, 0, 19) * Cylinder(9.0, 4.5, align=MIN)), "1 Shaft")
    housing = named(Box(60, 60, 40, align=MIN) - Pos(0, 0, -1) * Cylinder(bore_r, 42, align=MIN), "2 Housing")
    ring = parts.place(parts.o_ring(18, 2, name="3 O-ring [ORING 18x2]"), (0, 0, 21.25))
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Housing"},
                 {"pos": "3", "name": "O-ring", "designation": "ORING 18x2"}])
    cat = Catalogue([CatalogPart("ORING 18x2", "o_ring", {"d1": 18, "cs": 2, "squeeze_min": 15, "squeeze_max": 30})])
    r = rules.check_seats(ctx_of([shaft, housing, ring], brief, cat))[0]
    assert (r["status"] == "pass") == ok, r
    if not ok:
        assert "catalogue range is 15 to 30" in r["message"]
    if bore_r == 10.5:
        assert "25 %" in r["message"]


def test_o_ring_without_a_catalogue_range_is_skipped():
    ring = parts.o_ring(18, 2, name="3 O-ring")
    r = rules.check_seats(ctx_of([ring], one([{"pos": "3", "name": "O-ring", "custom": True}])))[0]
    assert r["status"] == "skip"


def shoulder_unit(r_shoulder, plate_hole=None):
    shaft = Cylinder(10, 40, align=MIN) + Pos(0, 0, 30) * Cylinder(r_shoulder, 6, align=MIN)
    bodies = [named(shaft.solids()[0], "1 Shaft"), parts.place(parts.bearing(20, 47, 14, name="2 Ball bearing [6204]"), (0, 0, 16))]
    if plate_hole:
        plate = Pos(0, 0, 30) * Cylinder(30, 6, align=MIN) - Pos(0, 0, 29) * Cylinder(plate_hole, 8, align=MIN)
        bodies = [bodies[0] if False else named(Cylinder(10, 40, align=MIN), "1 Shaft"), bodies[1], named(plate, "3 Plate")]
    brief = one([{"pos": "1", "name": "Shaft"}, {"pos": "2", "name": "Ball bearing", "designation": "6204"}] +
                ([{"pos": "3", "name": "Plate"}] if plate_hole else []))
    return bodies, brief


@pytest.mark.parametrize("r_shoulder, ok, text", [(12.5, True, ""), (11.0, False, "below the minimum 25"),
                                                  (14.0, False, "above the maximum 26.5")])
def test_shoulder_against_the_catalogues_abutment_limits(r_shoulder, ok, text, catalogue):
    bodies, brief = shoulder_unit(r_shoulder)
    r = rules.check_abutments(ctx_of(bodies, brief, catalogue))[0]
    assert (r["status"] == "pass") == ok and text in r["message"], r
    if not ok:
        assert "1 Shaft" in r["bodies"] and r["hint"]


def test_plate_on_both_rings_and_outer_ring_limits(catalogue):
    bodies, brief = shoulder_unit(12.5, plate_hole=12)
    r = rules.check_abutments(ctx_of(bodies, brief, catalogue))[0]
    assert r["status"] == "fail" and "3 Plate" in r["message"] and "both rings" in r["message"]
    cat = Catalogue([CatalogPart("6204", "bearing", {"d": 20, "outer": 47, "width": 14, "bore_abut_min": 40, "bore_abut_max": 42})])
    housing = named(Box(80, 80, 6, align=MIN) - Cylinder(19, 8, align=MIN), "3 Plate")
    bodies = [parts.place(parts.bearing(20, 47, 14, name="2 Ball bearing [6204]"), (0, 0, 0)), Pos(0, 0, 14) * housing]
    bodies[1].label = "3 Plate"
    brief = one([{"pos": "2", "name": "Ball bearing", "designation": "6204"}, {"pos": "3", "name": "Plate"}])
    r = rules.check_abutments(ctx_of(bodies, brief, cat))[0]
    assert r["status"] == "fail" and "below the minimum 40" in r["message"]       # the cover abuts from 38 mm


def test_abutments_skip_without_limits_or_catalogue(catalogue):
    bodies, brief = shoulder_unit(12.5)
    assert rules.check_abutments(ctx_of(bodies, brief))[0]["status"] == "skip"
    bare = Catalogue([CatalogPart("6204", "bearing", {"d": 20, "outer": 47, "width": 14})])
    assert rules.check_abutments(ctx_of(bodies, brief, bare))[0]["status"] == "skip"


def joint(material, depth=9.0, hole_r=3.3, nut=False, length=17):
    base = named(Box(40, 40, 30, align=MIN) - Pos(0, 0, 30 - depth) * Cylinder(3, depth + 1, align=MIN), "1 Base")
    cover = named(Pos(0, 0, 30) * Box(40, 40, 8, align=MIN) - Pos(0, 0, 29) * Cylinder(hole_r, 10, align=MIN), "2 Cover")
    screw = parts.place(parts.screw(6, length, 10, 6, 5, name="3 Socket head screw [ISO 4762 M6x17]"), (0, 0, 38), (0, 0, -1))
    brief = one([{"pos": "1", "name": "Base", **({"material": material} if material else {})}, {"pos": "2", "name": "Cover"},
                 {"pos": "3", "name": "Socket head screw", "designation": "ISO 4762 M6x17"}])
    return [base, cover, screw], brief


@pytest.mark.parametrize("material, ok", [("steel", True), ("cast iron", True), ("aluminium", False), ("Aluminum", False)])
def test_thread_engagement_follows_the_receiving_material(material, ok):
    bodies, brief = joint(material)               # 9 mm in an M6 hole: 1.5 d
    r = rules.check_screw_joints(ctx_of(bodies, brief))[0]
    assert (r["status"] == "pass") == ok, r
    if not ok:
        assert "engaged 9.0 mm" in r["message"] and "2 d = 12.0 mm" in r["message"] and "1 Base" in r["bodies"] and r["hint"]


def test_cast_iron_needs_more_than_steel():
    r = rules.check_screw_joints(ctx_of(*joint("cast iron", depth=7.0, length=15)))[0]       # 7 mm = 1.17 d
    assert r["status"] == "fail" and "1.3 d = 7.8 mm" in r["message"]
    assert rules.check_screw_joints(ctx_of(*joint("steel", depth=7.0, length=15)))[0]["status"] == "pass"


def test_unknown_or_missing_material_is_skipped_not_passed():
    r = rules.check_screw_joints(ctx_of(*joint(None)))[0]
    assert r["status"] == "skip" and "no material" in r["message"]
    r = rules.check_screw_joints(ctx_of(*joint("PETG")))[0]
    assert r["status"] == "skip" and "PETG" in r["message"]


@pytest.mark.parametrize("hole_r, ok", [(3.15, False), (3.2, True), (3.3, True), (3.5, True), (3.6, False), (6.0, True)])
def test_clamped_holes_may_be_any_iso_273_series(hole_r, ok):
    # M6: fine 6.4, medium 6.6, coarse 7.0; a hole wider than the 10 mm head is a counterbore and is not judged
    r = rules.check_screw_joints(ctx_of(*joint("steel", hole_r=hole_r)))[0]
    assert (r["status"] == "pass") == ok, r
    if not ok:
        assert "ISO 273 clearance series for M6 (fine 6.4, medium 6.6, coarse 7)" in r["message"] and "2 Cover" in r["bodies"]


def test_screw_with_neither_thread_nor_nut_fails_and_a_nut_passes():
    bodies, brief = joint("steel", depth=0.0, length=17)
    base = named(Box(40, 40, 30, align=MIN) - Pos(0, 0, 14) * Cylinder(3.3, 17, align=MIN), "1 Base")
    r = rules.check_screw_joints(ctx_of([base, *bodies[1:]], brief))[0]
    assert r["status"] == "fail" and "no nut" in r["message"]
    nut = parts.place(parts.nut(6, 5.2, 10, name="4 Hex nut [ISO 4032 M6]"), (0, 0, 21))
    brief = {**brief, "parts": brief["parts"] + [{"pos": "4", "name": "Hex nut", "designation": "ISO 4032 M6"}]}
    r = rules.check_screw_joints(ctx_of([base, bodies[1], bodies[2], nut], brief))[0]
    assert r["status"] == "pass", r
    short = parts.place(parts.nut(6, 3.0, 10, name="4 Hex nut [ISO 4032 M6]"), (0, 0, 21))
    r = rules.check_screw_joints(ctx_of([base, bodies[1], bodies[2], short], brief))[0]
    assert r["status"] == "fail" and "less than 0.8 d" in r["message"]
    # a nut that only locks is not judged by its height: a thin nut by designation, a jam nut by name or brief role
    thin = parts.place(parts.nut(6, 3.0, 10, name="4 Thin nut [ISO 4035 M6]"), (0, 0, 21))
    thin_brief = {**brief, "parts": brief["parts"][:-1] + [{"pos": "4", "name": "Thin nut", "designation": "ISO 4035 M6"}]}
    assert rules.check_screw_joints(ctx_of([base, bodies[1], bodies[2], thin], thin_brief))[0]["status"] == "pass"
    role = {**brief, "parts": brief["parts"][:-1] + [{"pos": "4", "name": "Hex nut", "role": "jam nut", "designation": "ISO 4032 M6"}]}
    assert rules.check_screw_joints(ctx_of([base, bodies[1], bodies[2], short], role))[0]["status"] == "pass"
    jam = parts.place(parts.nut(6, 3.0, 10, name="4 Jam nut"), (0, 0, 21))
    jam_brief = {**brief, "parts": brief["parts"][:-1] + [{"pos": "4", "name": "Jam nut", "custom": True}]}
    assert rules.check_screw_joints(ctx_of([base, bodies[1], bodies[2], jam], jam_brief))[0]["status"] == "pass"
