"""Fit cases: real parts a printed part must mate with, and how the mate is judged.

Each case names a reference part with dimensions read from a standard table (bd_warehouse data,
which carries ISO 273, ISO 4032, ISO 4762, bearing and heat-set insert tables) or a manufacturer
drawing, the feature the printed part must have, and the acceptance window for that feature's
as-printed size. Reference solids are generated for geometry checks and renders.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import bd_warehouse
from build123d import (Align, Box, BuildPart, BuildSketch, Cylinder, Locations, Mode, Part, RegularPolygon,
                       extrude, export_step)
from bd_warehouse.open_builds import VSlotLinearRailProfile

DATA = Path(bd_warehouse.__file__).parent / "data"
RPI4_DRAWING = "https://datasheets.raspberrypi.com/rpi4/raspberry-pi-4-mechanical-drawing.pdf"


@lru_cache
def table(name: str) -> dict[str, dict[str, str]]:
    with open(DATA / name, newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    return {r[0]: dict(zip(head, (c.strip() for c in r))) for r in rows[1:] if r}


def clearance(size: str, fit: str) -> float:
    return float(table("clearance_hole_sizes.csv")[size][fit])


@dataclass
class FitCase:
    id: str
    family: str
    reference: str
    source: str
    feature: str
    nominal_mm: float
    window_mm: tuple[float, float]
    fit: str
    reference_dims: dict = field(default_factory=dict)

    def passes(self, measured_mm: float) -> bool:
        return self.window_mm[0] <= measured_mm <= self.window_mm[1]


def screw_clearance_cases() -> list[FitCase]:
    cases = []
    for size in ["M2", "M2.5", "M3", "M4", "M5", "M6", "M8"]:
        shank = float(size[1:])
        cases.append(FitCase(
            id=f"clearance_{size.lower().replace('.', '_')}", family="fastener",
            reference=f"{size} screw shank", source="ISO 273 via bd_warehouse clearance_hole_sizes.csv",
            feature="vertical through-hole", nominal_mm=clearance(size, "Normal"),
            window_mm=(round(shank + 0.1, 2), clearance(size, "Loose")), fit="clearance",
            reference_dims={"shank_mm": shank, "close": clearance(size, "Close"),
                            "normal": clearance(size, "Normal"), "loose": clearance(size, "Loose")}))
    cases.append(FitCase(
        id="clearance_m5_horizontal", family="fastener", reference="M5 screw shank",
        source="ISO 273 via bd_warehouse clearance_hole_sizes.csv", feature="horizontal through-hole",
        nominal_mm=clearance("M5", "Normal"), window_mm=(5.1, clearance("M5", "Loose")), fit="clearance",
        reference_dims={"shank_mm": 5.0}))
    return cases


def insert_cases() -> list[FitCase]:
    rows = table("heatset_nut_parameters.csv")
    cases = []
    for size in ["M3-0.5-Standard", "M4-0.7-Standard", "M5-0.8-Standard"]:
        r = rows[size]
        hole = float(r["McMaster-Carr:dc"])
        cases.append(FitCase(
            id=f"insert_{size.split('-')[0].lower()}", family="insert", reference=f"heat-set insert {size} (McMaster-Carr)",
            source="bd_warehouse heatset_nut_parameters.csv; Qidi heat-set guide",
            feature="blind hole for heat-set insert", nominal_mm=hole, window_mm=(round(hole - 0.1, 2), round(hole + 0.3, 2)),
            fit="interference (melt-in)",
            reference_dims={"insert_od_mm": float(r["McMaster-Carr:s"]), "insert_length_mm": float(r["McMaster-Carr:m"]),
                            "hole_mm": hole, "min_wall_mm": float(r["McMaster-Carr:material_thickness"])}))
    return cases


def bearing_cases() -> list[FitCase]:
    rows = table("single_row_deep_groove_ball_bearing_parameters.csv")
    cases = []
    for key, name in [("M8-22-7", "608"), ("M5-16-5", "625")]:
        r = rows[key]
        d, big_d, b = float(r["SKT:d"]), float(r["SKT:D"]), float(r["SKT:B"])
        cases.append(FitCase(
            id=f"bearing_{name}_housing", family="bearing", reference=f"{name} deep groove ball bearing",
            source="bd_warehouse single_row_deep_groove_ball_bearing_parameters.csv", feature="bearing seat bore",
            nominal_mm=big_d, window_mm=(big_d, round(big_d + 0.15, 2)), fit="light press",
            reference_dims={"d_mm": d, "D_mm": big_d, "B_mm": b}))
        cases.append(FitCase(
            id=f"bearing_{name}_shaft", family="bearing", reference=f"{name} deep groove ball bearing",
            source="bd_warehouse single_row_deep_groove_ball_bearing_parameters.csv", feature="printed shaft through bore",
            nominal_mm=d, window_mm=(round(d - 0.2, 2), round(d - 0.05, 2)), fit="slip",
            reference_dims={"d_mm": d, "D_mm": big_d, "B_mm": b}))
    return cases


def nut_and_head_cases() -> list[FitCase]:
    nuts = table("hex_nut_parameters.csv")
    heads = table("socket_head_cap_parameters.csv")
    cases = []
    for size in ["M3-0.5", "M5-0.8"]:
        s = float(nuts[size]["iso4032:s"])
        cases.append(FitCase(
            id=f"nut_trap_{size.split('-')[0].lower()}", family="fastener", reference=f"ISO 4032 hex nut {size}",
            source="ISO 4032 via bd_warehouse hex_nut_parameters.csv", feature="hex nut trap (across flats)",
            nominal_mm=s, window_mm=(round(s + 0.1, 2), round(s + 0.4, 2)), fit="clearance",
            reference_dims={"s_mm": s, "m_mm": float(nuts[size]["iso4032:m"])}))
    h = heads["M3-0.5"]
    dk, k = float(h["iso4762:dk"]), float(h["iso4762:k"])
    cases.append(FitCase(
        id="counterbore_m3_shcs", family="fastener", reference="ISO 4762 M3 socket head cap screw",
        source="ISO 4762 via bd_warehouse socket_head_cap_parameters.csv", feature="counterbore diameter",
        nominal_mm=dk, window_mm=(round(dk + 0.2, 2), round(dk + 0.8, 2)), fit="clearance",
        reference_dims={"dk_mm": dk, "k_mm": k}))
    return cases


def vslot_case() -> FitCase:
    opening = vslot_slot_opening()
    return FitCase(
        id="vslot_2020_tab", family="extrusion", reference="OpenBuilds V-slot 20x20",
        source="bd_warehouse open_builds.VSlotLinearRailProfile", feature="locating tab width through slot neck",
        nominal_mm=opening, window_mm=(round(opening - 0.4, 2), round(opening - 0.1, 2)), fit="slip",
        reference_dims={"profile_mm": 20.0, "slot_neck_mm": opening})


def rpi4_case() -> FitCase:
    return FitCase(
        id="rpi4_mount_pattern", family="pcb", reference="Raspberry Pi 4 Model B",
        source=f"Raspberry Pi 4 mechanical drawing ({RPI4_DRAWING})", feature="M2.5 mounting hole pattern spacing X",
        nominal_mm=58.0, window_mm=(57.85, 58.15), fit="position",
        reference_dims={"board_mm": [85.0, 56.0], "corner_radius_mm": 3.0, "hole_spacing_mm": [58.0, 49.0],
                        "hole_edge_offset_mm": 3.5, "hole_mm": 2.7})


def vslot_slot_opening() -> float:
    """Slot neck of the 20x20 profile: the narrowest gap a tab must pass, behind the V at the face."""
    with BuildSketch() as sk:
        VSlotLinearRailProfile("20x20")
    face = sk.sketch.faces()[0]
    xs = [abs(v.X) for v in face.vertices() if 4.0 < v.Y < 9.99 and abs(v.X) < 6]
    return round(2 * min(xs), 3)


def all_cases() -> list[FitCase]:
    return (screw_clearance_cases() + insert_cases() + bearing_cases() + nut_and_head_cases()
            + [vslot_case(), rpi4_case()])


def reference_solid(case: FitCase) -> Part:
    """A simple solid of the reference part, at its nominal dimensions."""
    d = case.reference_dims
    with BuildPart() as p:
        if case.family == "bearing":
            Cylinder(d["D_mm"] / 2, d["B_mm"])
            Cylinder(d["d_mm"] / 2, d["B_mm"], mode=Mode.SUBTRACT)
        elif case.id.startswith("clearance"):
            Cylinder(d["shank_mm"] / 2, 20)
        elif case.family == "insert":
            Cylinder(d["insert_od_mm"] / 2, d["insert_length_mm"])
        elif case.id.startswith("nut_trap"):
            with BuildSketch():
                RegularPolygon(d["s_mm"] / 2, 6, major_radius=False)
            extrude(amount=d["m_mm"])
        elif case.id.startswith("counterbore"):
            Cylinder(d["dk_mm"] / 2, d["k_mm"])
        elif case.family == "extrusion":
            with BuildSketch():
                VSlotLinearRailProfile("20x20")
            extrude(amount=40)
        elif case.family == "pcb":
            Box(85, 56, 1.4, align=(Align.MIN, Align.MIN, Align.MIN))
            sx, sy = d["hole_spacing_mm"]
            o = d["hole_edge_offset_mm"]
            with Locations((o, o), (o + sx, o), (o, o + sy), (o + sx, o + sy)):
                Cylinder(d["hole_mm"] / 2, 1.4, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part


def main(out_dir: str) -> None:
    out = Path(out_dir)
    (out / "reference").mkdir(parents=True, exist_ok=True)
    cases = all_cases()
    for c in cases:
        export_step(reference_solid(c), str(out / "reference" / f"{c.id}.step"))
    (out / "fitcases.json").write_text(json.dumps([asdict(c) for c in cases], indent=2))
    print(f"{len(cases)} fit cases written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/fitcases")
