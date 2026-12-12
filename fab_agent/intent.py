"""Check a built part against what its designer meant.

Generic checks (valid, one solid, printable) cannot see a feature built in the wrong place. A design
therefore declares its intent and every build is checked against it before export or slicing:

  intent = {
      "mirror": ["XZ"],                                  # symmetric across these base planes (XY, XZ, YZ)
      "material_at": {"rib +y": (99, 24, 75), ...},      # points that must lie inside the solid
      "empty_at": {"insert hole y0": (100, 0, 80), ...}, # points that must lie outside it (holes, slots)
      "tool_access": {"M4 driver": {"from": (0, 0, 5),   # straight paths a screw, nut or tool takes to its seat:
                                    "to": (0, 0, 80),    # from the seat to outside the part, as wide as the tool
                                    "d": 8.0}, ...},
  }

Mirror symmetry is checked exactly: the volume of the part outside its own mirror image must be below
`MIRROR_TOL_MM3`. A tool path is a cylinder, and no more than `PATH_TOL_MM3` of the part may lie in it.
"""

from __future__ import annotations

from build123d import Plane, Solid, Vector, mirror

MIRROR_TOL_MM3 = 0.5
PATH_TOL_MM3 = 0.5
PLANES = {"XY": Plane.XY, "XZ": Plane.XZ, "YZ": Plane.YZ}


def check(part, intent: dict | None) -> list[str]:
    """Failures, empty when the part matches its declared intent; a missing intent is itself a failure."""
    if not intent:
        return ["no design intent declared: set `intent` (mirror planes, material_at and empty_at probe points)"]
    failures: list[str] = []
    for name in intent.get("mirror", []):
        if name not in PLANES:
            failures.append(f"unknown mirror plane {name!r}; use one of {sorted(PLANES)}")
            continue
        outside = part - mirror(part, about=PLANES[name])
        vol = 0.0 if outside is None else outside.volume
        if vol > MIRROR_TOL_MM3:
            failures.append(f"not symmetric across {name}: {vol:.1f} mm3 has no mirror image")
    for label, p in intent.get("material_at", {}).items():
        if not part.is_inside(Vector(*p)):
            failures.append(f"expected material at {label} {tuple(p)}, found none")
    for label, p in intent.get("empty_at", {}).items():
        if part.is_inside(Vector(*p)):
            failures.append(f"expected a void at {label} {tuple(p)}, found material")
    for label, path in intent.get("tool_access", {}).items():
        try:
            start, end, d = Vector(*path["from"]), Vector(*path["to"]), float(path["d"])
        except (KeyError, TypeError, ValueError):
            failures.append(f"tool_access {label} needs `from`, `to` and `d`")
            continue
        along = end - start
        if along.length < 1 or d <= 0:
            failures.append(f"tool_access {label} has no length or width")
            continue
        blocked = part & Solid.make_cylinder(d / 2, along.length, Plane(origin=start, z_dir=along))
        vol = 0.0 if blocked is None else sum(s.volume for s in blocked.solids())
        if vol > PATH_TOL_MM3:
            failures.append(f"the part blocks {label}: {vol:.1f} mm3 in the {d:g} mm path from {tuple(path['from'])}")
    return failures
