"""Design-intent checks catch parts built in the wrong place, the asymmetric-rib bug included."""

from build123d import Box, BuildPart, BuildSketch, Cylinder, Locations, Mode, Plane, Polygon, Pos, extrude

from fab_agent.intent import check

RIB_Y, RIB_T = 24.0, 4.0
RIB = [(0, 0), (20, 0), (0, 15)]
INTENT = {"mirror": ["XZ"], "material_at": {"rib +y": (3, RIB_Y, 3), "rib -y": (3, -RIB_Y, 3)},
          "empty_at": {"hole": (10, 0, 2)}}


def plate_with_ribs(legacy: bool):
    with BuildPart() as p:
        with Locations(Pos(10, 0, -2)):
            Box(20, 60, 4)
        for y in (-RIB_Y, RIB_Y):
            if legacy:   # rib code that goes wrong: offset and extrude disagree in sign on Plane.XZ
                with BuildSketch(Plane.XZ.offset(-(y - RIB_T / 2))):
                    Polygon(*RIB, align=None)
                extrude(amount=RIB_T)
            else:        # the convention: sketch on the feature's centre plane, extrude both ways
                with BuildSketch(Plane.XZ.offset(-y)):
                    Polygon(*RIB, align=None)
                extrude(amount=RIB_T / 2, both=True)
        with Locations(Pos(10, 0, -2)):
            Cylinder(2, 10, mode=Mode.SUBTRACT)
    return p.part


def test_legacy_rib_code_is_caught():
    failures = check(plate_with_ribs(legacy=True), INTENT)
    assert any("not symmetric across XZ" in f for f in failures)
    assert any("rib +y" in f for f in failures) and any("rib -y" in f for f in failures)


def test_centred_ribs_pass():
    assert check(plate_with_ribs(legacy=False), INTENT) == []


def test_missing_intent_fails():
    assert check(plate_with_ribs(legacy=False), None) == [
        "no design intent declared: set `intent` (mirror planes, material_at and empty_at probe points)"]


def test_a_blocked_tool_path_is_caught():
    with BuildPart() as p:
        Box(40, 40, 4)
        Cylinder(1.7, 4, mode=Mode.SUBTRACT)
        with Locations(Pos(0, 5, 20)):
            Box(40, 4, 40)
    up = {"from": (0, 0, 2), "to": (0, 0, 60), "d": 8}
    assert "the part blocks driver" in check(p.part, {"tool_access": {"driver": up}})[0]
    assert check(p.part, {"tool_access": {"driver": up | {"d": 5.5}}}) == []
    down = {"from": (0, 0, -2), "to": (0, 0, -60), "d": 8}
    assert check(p.part, {"tool_access": {"driver": down}}) == []
    assert "needs `from`" in check(p.part, {"tool_access": {"driver": {"d": 8}}})[0]


def test_material_in_a_hole_is_caught():
    with BuildPart() as p:
        Box(20, 20, 4)
    assert check(p.part, {"empty_at": {"hole": (0, 0, 0)}}) == ["expected a void at hole (0, 0, 0), found material"]
