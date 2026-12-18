"""`fab assembly ...`: rules, check, query.

  fab assembly rules
      the assembly design rules and the schema of brief.json
  fab assembly check DIR [--catalog FILE] [--catalog-map FILE]
      run DIR/assembly.py, write DIR/assembly.step and DIR/checks.json, print the results; exits 0 only when clean
  fab assembly query DIR QUERY [options]
      geometry queries on DIR/assembly.step (built from assembly.py when missing or older):
        list                                        bodies with their volumes
        measure --body B                            axis, length, diameters, cylinders of one body
        interference [--bodies A,B,..]              pairs sharing volume
        contacts [--tol T]                          pairs touching over a face within T mm
        sweep-rotate --bodies A,B --point X Y Z --axis X Y Z [--steps N] [--step S]   (arc step at the largest radius <= S)
        sweep-translate --bodies A,B --direction X Y Z --distance D [--step S]
        removal --body B                            straight directions in which B slides out
        tool-access --body B [--tool-length L]      room above a screw head
      A body is selected by its full name or its position (`7` selects 7, 7.1, 7.2 ...).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fab_agent.assembly import brief as briefmod
from fab_agent.assembly import checks, geometry as g
from fab_agent.assembly.catalogue import Catalogue, CatalogueError
from fab_agent.assembly.names import parse_name, pos_matches
from fab_agent.assembly.runner import build_folder, ensure_step

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "assembly-guide.md"


def rules() -> str:
    schema = json.dumps(briefmod.BRIEF_SCHEMA, indent=2)
    return GUIDE.read_text() + "\n\n## Schema of brief.json\n\n```json\n" + schema + "\n```\n"


def _select(bodies: dict, selectors: list[str]) -> list[str]:
    out = []
    for n in bodies:
        try:
            p = parse_name(n)
        except ValueError:
            p = None
        if any(n == s or (p and pos_matches(s, p)) for s in selectors):
            out.append(n)
    return out


def _ignore(bodies: dict, folder: Path, catalogue):
    brief_path = folder / "brief.json"
    if not brief_path.is_file():
        return None
    ctx = checks.Context(bodies, briefmod.load_brief(brief_path), catalogue)
    return checks.overlap_allowed(ctx)


def run_check(folder: Path, catalogue: Catalogue | None) -> dict:
    try:
        brief = briefmod.load_brief(folder / "brief.json")
    except briefmod.BriefError as err:
        return {"clean": False, "counts": {"pass": 0, "fail": 1, "skip": 0},
                "results": [checks.result("brief", "fail", str(err), [], "fix brief.json (see `fab assembly rules`)")]}
    bodies, err = build_folder(folder)
    if err:
        return {"clean": False, "counts": {"pass": 0, "fail": 1, "skip": 0},
                "results": [checks.result("build", "fail", err, [], "fix assembly.py")]}
    return checks.check(bodies, brief, catalogue)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="fab assembly")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rules")
    for name in ("check", "query"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        p.add_argument("--catalog", type=Path)
        p.add_argument("--catalog-map", type=Path)
        if name == "query":
            p.add_argument("query", choices=["list", "measure", "interference", "contacts", "sweep-rotate",
                                             "sweep-translate", "removal", "tool-access"])
            p.add_argument("--body")
            p.add_argument("--bodies")
            p.add_argument("--point", type=float, nargs=3, default=(0.0, 0.0, 0.0))
            p.add_argument("--axis", type=float, nargs=3, default=(0.0, 0.0, 1.0))
            p.add_argument("--direction", type=float, nargs=3)
            p.add_argument("--distance", type=float)
            p.add_argument("--steps", type=int, default=36)
            p.add_argument("--step", type=float, default=g.DEFAULT_STEP)
            p.add_argument("--tol", type=float, default=0.01)
            p.add_argument("--tool-length", type=float, default=40.0)
    a = ap.parse_args(argv)
    if a.cmd == "rules":
        print(rules())
        return 0
    try:
        catalogue = Catalogue.open(a.catalog, a.catalog_map)
    except (CatalogueError, OSError, ValueError, KeyError, TypeError, IndexError) as err:
        print(f"error: {err}")
        return 1
    folder = a.folder.resolve()
    if a.cmd == "check":
        out = run_check(folder, catalogue)
        (folder / "checks.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return 0 if out["clean"] else 1
    bodies, err = ensure_step(folder)
    if err:
        print(f"error: {err}")
        return 1
    try:
        out = _query(a, bodies, folder, catalogue)
    except (KeyError, ValueError) as err:
        print(f"error: {err.args[0] if isinstance(err, KeyError) else err}")
        return 1
    print(json.dumps(out, indent=2))
    return 0


def _query(a, bodies: dict, folder: Path, catalogue) -> dict | list:
    sel = _select(bodies, a.bodies.split(",")) if a.bodies else None
    if a.bodies and not sel:
        raise ValueError(f"no body matches {a.bodies!r}")
    one = None
    if a.body:
        found = _select(bodies, [a.body])
        if len(found) != 1:
            raise ValueError(f"--body {a.body!r} must match exactly one body; it matches {found}")
        one = found[0]
    q = a.query
    if q == "list":
        return [{"name": n, "volume": round(s.volume, 2)} for n, s in bodies.items()]
    if q == "measure":
        return g.measure(bodies[_need(one, "--body")])
    if q == "interference":
        return [{"a": x, "b": y, "volume": round(v, 2)} for x, y, v in g.interference(bodies, sel)]
    if q == "contacts":
        return [{"a": x, "b": y, "distance": round(d, 4)} for x, y, d in g.contacts(bodies, a.tol)]
    if q == "sweep-rotate":
        hit = g.sweep_rotate(bodies, _need(sel, "--bodies"), tuple(a.point), tuple(a.axis), a.steps, _ignore(bodies, folder, catalogue), a.step)
        n_steps, arc, _ = g.rotation_plan(bodies, sel, tuple(a.point), tuple(a.axis), a.steps, a.step)
        return {"collision": hit.to_dict() if hit else None, "steps": n_steps, "arc_step": round(arc, 3)}
    if q == "sweep-translate":
        if a.direction is None or a.distance is None:
            raise ValueError("sweep-translate needs --direction and --distance")
        hit = g.sweep_translate(bodies, _need(sel, "--bodies"), tuple(a.direction), a.distance, a.step,
                                _ignore(bodies, folder, catalogue))
        return {"collision": hit.to_dict() if hit else None}
    if q == "removal":
        n = _need(one, "--body")
        return {"body": n, "free_directions": [list(map(lambda c: round(c, 4), d)) for d in
                                               g.removal_directions(n, bodies, step=a.step, ignore=_ignore(bodies, folder, catalogue))]}
    n = _need(one, "--body")
    r = g.tool_access(bodies[n], {k: v for k, v in bodies.items() if k != n}, a.tool_length)
    return {"body": n, **r}


def _need(value, flag: str):
    if not value:
        raise ValueError(f"this query needs {flag}")
    return value
