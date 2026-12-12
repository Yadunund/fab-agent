"""Check a built part against what its designer meant.

Generic checks (valid, one solid, printable) cannot see a feature built in the wrong place. A design
therefore declares its intent and every build is checked against it before export or slicing:

  intent = {
      "mirror": ["XZ"],                                  # symmetric across these base planes (XY, XZ, YZ)
      "material_at": {"rib +y": (99, 24, 75), ...},      # points that must lie inside the solid
      "empty_at": {"insert hole y0": (100, 0, 80), ...}, # points that must lie outside it (holes, slots)
  }

Mirror symmetry is checked exactly: the volume of the part outside its own mirror image must be below
`MIRROR_TOL_MM3`.
"""

from __future__ import annotations

from build123d import Plane, Vector, mirror

MIRROR_TOL_MM3 = 0.5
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
    return failures
