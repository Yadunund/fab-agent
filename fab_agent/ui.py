"""Review page, usable on a computer or a phone: review a sliced job, approve it, follow the printer.

Approving records the approval for the job's exact sha256 and sends it to the configured printer.
The approve control is only rendered when every check passed; the server refuses otherwise too.

Every slice is a job of its own. The page lists designs: jobs with the same part name are the versions of
one design, and jobs whose G-code is the same are one version sliced more than once.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from fab_agent import gcode_view
from fab_agent.approve import approve_and_send
from fab_agent.job import Job, JobStore
from fab_agent.printers import MOCK, Printer, connect

ROOT = Path(__file__).resolve().parents[1]
TOKENS = (ROOT / "tokens.css").read_text() if (ROOT / "tokens.css").exists() else ""

STYLE = """
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--canvas);color:var(--ink);font:16px/1.5 var(--font-body);
 background-image:linear-gradient(var(--line) 1px,transparent 1px),linear-gradient(90deg,var(--line) 1px,transparent 1px);
 background-size:8px 8px}
main{max-width:1100px;margin:0 auto;padding:16px}
.block{background:var(--surface);border:1px solid var(--ink);border-radius:var(--radius);padding:12px 16px;margin-bottom:16px}
.title{display:grid;grid-template-columns:1fr;gap:4px;font-family:var(--font-display)}
@media(min-width:600px){.title{grid-template-columns:minmax(0,2fr) minmax(0,1fr)}.title>:nth-child(even){text-align:right}}
.title h1{overflow-wrap:anywhere}
.title h1{margin:0;font-size:28px;line-height:1.1}
.mono{font-family:var(--font-mono);font-variant-numeric:tabular-nums}
.quiet{color:var(--quiet);font-size:13px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:13px;font-weight:600}
.good{background:var(--good-soft);color:var(--good)}.warn{background:var(--warn-soft);color:var(--warn)}
.bad{background:var(--bad-soft);color:var(--bad)}
.grid{display:grid;gap:16px}@media(min-width:900px){.grid{grid-template-columns:1fr 1fr}}
img{width:100%;height:auto;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface)}
table{width:100%;border-collapse:collapse;table-layout:fixed}td{padding:6px 0;border-bottom:1px solid var(--line);vertical-align:top}
td:first-child:not(:only-child){width:38%;padding-right:8px}
td.n{text-align:right;overflow-wrap:anywhere}
button{width:100%;min-height:48px;border:0;border-radius:var(--radius);font:600 17px var(--font-body);cursor:pointer}
.approve{background:var(--accent);color:#fff}.approve:focus-visible{outline:3px solid var(--ink)}
a{color:var(--accent)}
.viewer{position:relative;aspect-ratio:4/3;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);overflow:hidden}
.viewer img,.viewer model-viewer{position:absolute;inset:0;width:100%;height:100%;border:0;border-radius:0}
.viewer img{object-fit:contain}
.viewer model-viewer{background:var(--surface);opacity:0;transition:opacity .2s;--poster-color:transparent}
.viewer.on model-viewer{opacity:1}
.viewer:not(.on) model-viewer{pointer-events:none}
.bed{display:flex;gap:12px;align-items:center;margin-top:12px}.bed img{width:96px;flex:none}
.specs tr{display:block;padding:8px 0;border-bottom:1px solid var(--line)}
.specs td,.specs td:first-child:not(:only-child){display:block;width:auto;border:0;padding:0;overflow-wrap:anywhere}
.rests h2{margin:0 0 8px;font:600 20px var(--font-display)}
@media(min-width:700px){.specs,.specs tbody{display:block}.specs tr{display:grid;grid-template-columns:2fr 3fr 2fr;gap:12px}}
.rests p{margin:0 0 12px}
.diff .row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 8px}
.diff .row button{width:auto;min-width:88px;min-height:44px;padding:0 16px;font:600 15px var(--font-body);background:var(--surface);color:var(--ink);
 border:1px solid var(--line);border-radius:var(--radius)}
.diff .row button[aria-pressed=true]{background:var(--accent-soft);border-color:var(--accent)}
.diff .row button:focus-visible{outline:3px solid var(--accent);outline-offset:1px}
.diff model-viewer{display:block;width:100%;aspect-ratio:4/3;max-height:70vh;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);--poster-color:transparent}
.diff .legend{display:flex;align-items:center;gap:8px;margin:8px 0 12px}.diff .legend i{flex:none;width:14px;height:14px;border-radius:3px;background:var(--accent)}
.versions{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.versions a,.versions .off{display:inline-flex;align-items:center;justify-content:center;min-width:44px;min-height:44px;padding:0 12px;
 border:1px solid var(--line);border-radius:var(--radius);text-decoration:none}
.versions .off{color:var(--quiet);opacity:.5}
.versions a[aria-current]{background:var(--accent-soft);border-color:var(--accent);font-weight:600}
.versions .about{flex-basis:100%;overflow-wrap:anywhere}
#toolpath h2{margin:0 0 4px;font:600 20px var(--font-display)}#toolpath p{margin:0 0 12px}
.paths{position:relative;height:min(62vh,600px,100vw);min-height:320px;border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}
.paths canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}.paths canvas:active{cursor:grabbing}
.paths canvas:focus-visible{outline:3px solid var(--accent);outline-offset:-3px}
.paths .note{position:absolute;inset:0;background:var(--surface);display:grid;place-items:center;padding:16px;text-align:center}.paths .note[hidden]{display:none}
#toolpath:not(.ready) .controls{display:none}
.controls{display:grid;gap:12px;margin-top:12px}.controls .row{display:flex;flex-wrap:wrap;gap:8px}
.controls button,.controls select{width:auto;min-height:44px;padding:0 16px;font:600 15px var(--font-body);background:var(--surface);color:var(--ink);
 border:1px solid var(--line);border-radius:var(--radius)}
.controls .play{min-width:88px;border-color:var(--ink)}
.controls :is(button,select,input):focus-visible{outline:3px solid var(--accent);outline-offset:1px}
.slide{display:grid;gap:2px}.slide span{font-variant-numeric:tabular-nums}.slide input{width:100%;height:32px;margin:0;accent-color:var(--accent)}
.kinds{display:flex;flex-wrap:wrap;gap:0 16px}.kinds label{display:inline-flex;align-items:center;gap:6px;min-height:36px;font-size:14px}
.kinds input{width:18px;height:18px;margin:0;accent-color:var(--ink)}.kinds i{width:14px;height:14px;border-radius:3px}
"""

MODEL_VIEWER = ("https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js",
                "sha384-wjsPzEO+lXOf7d9csIDfAQpPt2OKuUU3m0K9qsdKIuzX4N8czSF6hdh23eAbZa3p")
ACCENT = (0xC4, 0x42, 0x0F, 255)        # DESIGN.md's light `accent`
SHA256 = re.compile(r"[0-9a-f]{64}")
NEUTRAL = (0x8D, 0x91, 0x98, 255)       # surfaces that are the same in the original and the new part
EXACT_MAX = 2000                        # measurements on the true surface per part, about three seconds
GHOST = 80                              # alpha of the original shown over the new part


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>{TOKENS}{STYLE}</style></head><body><main>{body}</main>
<script>{{
const el=document.getElementById('printer');
async function poll(){{try{{const r=await fetch('/api/status');const s=await r.json();
el.title=s.error||'';el.textContent=s.error?'printer: not reachable':('printer: '+s.state+(s.state=='printing'&&s.progress_pct!=null?' '+Math.round(s.progress_pct)+'%':''));}}
catch(e){{el.textContent='printer: unreachable';}}}}
if(el){{poll();setInterval(poll,5000);}}
}}</script></body></html>""")


def part_name(job) -> str | None:
    """What the part is called in its requirements, or None when they do not say."""
    try:
        data = json.loads((job.path.parent / "requirements.json").read_text())
    except (OSError, ValueError):
        return None
    name = data.get("part_name") if isinstance(data, dict) else None
    return name.strip() or None if isinstance(name, str) else None


def display_name(job) -> str:
    return part_name(job) or job.name


@dataclass
class Version:
    """One sliced result of a design; `jobs` holds every slice that gave it, newest first."""
    number: int
    jobs: list[Job]


def sliced_at(job: Job) -> float:
    return job.path.stat().st_mtime


def gcode_print(job: Job) -> str:
    """A hash of the plate G-code without the line in which the slicer writes the time."""
    lines = (line for line in job.gcode().splitlines() if not line.startswith("; generated by "))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


class Designs:
    """The jobs of a store as designs with numbered versions, the most recent design first."""

    def __init__(self, store: JobStore):
        self.store = store
        self._prints: dict[str, str] = {}       # by job sha256, which fixes the G-code

    def _print(self, job: Job) -> str:
        if job.sha256 not in self._prints:
            self._prints[job.sha256] = gcode_print(job)
        return self._prints[job.sha256]

    def all(self) -> list[list[Version]]:
        """Each design's versions, the one sliced last at the end. A job without a part name is a design of its own."""
        groups: dict[tuple, list[Job]] = {}
        for j in sorted(self.store.jobs(), key=lambda j: (sliced_at(j), j.sha256)):
            name = part_name(j)
            groups.setdefault(("name", name) if name else ("job", j.sha256), []).append(j)
        designs = []
        for jobs in groups.values():
            same: dict[str, list[Job]] = {}
            for j in jobs:
                same.setdefault(self._print(j), []).insert(0, j)
            by_last_slice = sorted(same.values(), key=lambda js: (sliced_at(js[0]), js[0].sha256))
            designs.append([Version(n, js) for n, js in enumerate(by_last_slice, 1)])
        return sorted(designs, key=lambda vs: max(sliced_at(v.jobs[0]) for v in vs), reverse=True)

    def of(self, sha256: str) -> tuple[list[Version], Version]:
        """The versions of the design this job belongs to, and the job's own version."""
        for versions in self.all():
            for v in versions:
                if any(j.sha256 == sha256 for j in v.jobs):
                    return versions, v
        raise KeyError(sha256)


def when(job: Job) -> str:
    return datetime.fromtimestamp(sliced_at(job)).strftime("%Y-%m-%d %H:%M")


def version_bar(versions: list[Version], shown: Version, job: Job) -> str:
    """Links to step through a design's versions, and to the other slices of the one shown."""
    i = versions.index(shown)

    def link(k: int, text: str, label: str) -> str:
        if not 0 <= k < len(versions):
            return f'<span class="off" aria-hidden="true">{text}</span>'
        current = ' aria-current="page"' if k == i else ""
        return f'<a href="/job/{versions[k].jobs[0].sha256}" aria-label="{label}"{current}>{text}</a>'

    about = f"Version {shown.number} of {len(versions)}, sliced {when(job)}"
    state = '<span class="pill good">latest</span>' if shown is versions[-1] else '<span class="pill warn">older version</span>'
    others = [j for j in shown.jobs if j.sha256 != job.sha256]
    if others:
        about += "; same print file as " + ", ".join(f'<span class="mono">{j.sha256[:8]}</span>' for j in others)
    steps = ""
    if len(versions) > 1:
        steps = (link(i - 1, "&larr; Older", "Older version")
                 + "".join(link(k, str(v.number), f"Version {v.number}") for k, v in enumerate(versions))
                 + link(i + 1, "Newer &rarr;", "Newer version"))
    return f'<nav class="block versions" aria-label="Versions of this design">{steps}<span class="about">{state} {about}</span></nav>'


def design_warnings(job) -> dict[str, list[str]]:
    """What the printability analysis flagged without refusing the part, by kind."""
    design = job.path.parent / "design.json"
    found: dict[str, list[str]] = {}
    for w in json.loads(design.read_text()).get("warnings", []) if design.exists() else []:
        found.setdefault(w.split(":")[0], []).append(w.split(": ", 1)[-1])
    return found


def _mesh_from_step(path: Path):
    import numpy as np
    import trimesh
    from build123d import import_step
    verts, faces = import_step(str(path)).tessellate(0.05, 0.2)
    return trimesh.Trimesh(np.array([(v.X, v.Y, v.Z) for v in verts]), np.array(faces))


def _mesh_from_3mf(path: Path):
    """The mesh of a .gcode.3mf's build items, in the file's millimetres, components and transforms resolved."""
    import numpy as np
    import trimesh

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    def matrix(text):
        m = np.eye(4)
        if text:
            m[:3, :4] = np.array(text.split(), dtype=float).reshape(4, 3).T
        return m

    with zipfile.ZipFile(path) as z:
        models = {n: ET.fromstring(z.read(n)) for n in z.namelist() if n.endswith(".model")}
    objects = {(n, o.get("id")): o for n, root in models.items() for o in root.iter() if local(o.tag) == "object"}
    parts: list = []

    def emit(file, obj, to_world):
        for child in obj:
            if local(child.tag) == "mesh":
                v = np.array([[float(x.get(k)) for k in "xyz"] for x in child.iter() if local(x.tag) == "vertex"])
                f = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in child.iter() if local(t.tag) == "triangle"])
                parts.append(trimesh.Trimesh(v, f).apply_transform(to_world))
            elif local(child.tag) == "components":
                for c in child:
                    ref = (c.get("{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path", "").lstrip("/") or file, c.get("objectid"))
                    emit(ref[0], objects[ref], to_world @ matrix(c.get("transform")))

    root_name = "3D/3dmodel.model"
    for item in next(e for e in models[root_name].iter() if local(e.tag) == "build"):
        emit(root_name, objects[(root_name, item.get("objectid"))], matrix(item.get("transform")))
    return trimesh.util.concatenate(parts)


def _to_gltf(mesh):
    """Millimetres, z-up to metres, y-up."""
    import numpy as np
    mesh.apply_scale(0.001)
    mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float))
    return mesh


def _material(name: str, colour: tuple, ghost: bool = False):
    import trimesh
    rgba = (*colour[:3], GHOST if ghost else 255)
    return trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.55, name=name,
                                                alphaMode="BLEND" if ghost else "OPAQUE", doubleSided=ghost)


def _differing(solid, own, other) -> tuple:
    """The solid's triangles (corners, faces) and, per triangle, whether its surface lies more than `SAME_MM` from `other`'s.

    `own` and `other` are the `existing.Surface` of the solid and of the part it is compared with. Distances to triangles are a
    little off on curved faces, so a triangle that is only slightly off (up to 5 * `SAME_MM`) is measured again on the true
    surface, as `existing.compare` does. At most `EXACT_MAX` such measurements are made: when there are more such triangles, the
    most distant one in each cell of a grid stands for the others in its cell, and the grid is coarsened until it fits, so on
    such parts a difference under 5 * `SAME_MM` is coloured by cell, not by triangle."""
    import numpy as np
    import trimesh
    from fab_agent import existing
    corners, faces = existing._triangles(solid)
    corners = np.array([(c.X, c.Y, c.Z) for c in corners])
    edge = max(1.0, float(np.ptp(corners, axis=0).max()) / 60)
    corners, faces = trimesh.remesh.subdivide_to_size(corners, np.array(faces), edge, max_iter=20)
    tri = corners[faces]
    middles = tri.mean(axis=1)
    off = np.maximum(other.distance(middles), other.distance(tri.reshape(-1, 3)).reshape(-1, 3).max(axis=1))
    differs = off > 5 * existing.SAME_MM
    near = np.flatnonzero((off > existing.SAME_MM) & ~differs)
    cell = edge
    cells = np.arange(len(near))
    while len(np.unique(cells)) > EXACT_MAX:
        cell *= 2
        cells = np.unique(np.floor(middles[near] / cell).astype(int), axis=0, return_inverse=True)[1].reshape(-1)
    order = np.argsort(cells, kind="stable")
    for members in np.split(near[order], np.flatnonzero(np.diff(cells[order])) + 1):
        if not len(members):
            continue
        stand_in = members[np.argmax(off[members])]
        if existing._differs(middles[stand_in], own, other) > existing.SAME_MM:
            differs[members] = True
    return corners, faces, differs


def _shaded(corners, faces, keep, name: str, colour: tuple, ghost: bool = False):
    """The kept triangles as one smooth-shaded glTF mesh in `colour`, or None when none are kept."""
    import numpy as np
    import trimesh
    if not keep.any():
        return None
    mesh = trimesh.Trimesh(corners, faces[keep], process=False)
    mesh.remove_unreferenced_vertices()
    mesh = trimesh.graph.smooth_shade(_to_gltf(mesh), angle=np.radians(35))
    mesh.visual = trimesh.visual.TextureVisuals(material=_material(name, colour, ghost))
    return mesh


def _write(job_dir: Path, name: str, meshes: dict) -> None:
    import trimesh
    scene = trimesh.Scene()
    for key, mesh in meshes.items():
        if mesh is not None:
            scene.add_geometry(mesh, geom_name=key, node_name=key)
    _replace(job_dir, name, scene.export(file_type="glb"))


def _replace(job_dir: Path, name: str, data: bytes) -> None:
    """Writes `job_dir/name` whole or not at all; no temporary file is left behind."""
    with tempfile.NamedTemporaryFile(dir=job_dir, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(job_dir / name)
    finally:
        tmp.unlink(missing_ok=True)


_LOCKS: dict[Path, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def job_lock(job_dir: Path) -> threading.Lock:
    """The lock that makes one request at a time build a job's cached files."""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(job_dir, threading.Lock())


DIFFS = {"before": "before.glb", "after": "after.glb", "both": "both.glb"}


def has_comparison(job_dir: Path) -> bool:
    """Whether the job holds the original as laid on the bed and the new part, which the comparison is drawn from."""
    from fab_agent import existing
    return (job_dir / existing.PLACED).is_file() and (job_dir / "part.step").is_file()


def build_diff_glb(job_dir: Path, which: str) -> Path | None:
    """The original (`before`), the new part (`after`), or both with the original as a ghost, as binary glTF cached in the job.

    Surfaces more than `SAME_MM` from the other part are `ACCENT`, the rest `NEUTRAL`. Built by the first request for it. None
    when the job has no original laid on the bed, or either part cannot be read or measured; a part that cannot be read or
    measured is remembered in `<which>.failed`, so that it is not tried again."""
    from fab_agent import existing
    out, failed = job_dir / DIFFS[which], job_dir / f"{which}.failed"
    if out.exists():
        return out
    if failed.exists() or not has_comparison(job_dir):
        return None
    with job_lock(job_dir):
        if out.exists():
            return out
        if failed.exists():
            return None
        try:
            old, new = existing.read(job_dir / existing.PLACED), existing.read(job_dir / "part.step")
            before, after = existing.Surface(old), existing.Surface(new)
            meshes = {}
            if which in ("after", "both"):
                n_corners, n_faces, n_diff = _differing(new, after, before)
                meshes["same"] = _shaded(n_corners, n_faces, ~n_diff, "same", NEUTRAL)
                meshes["changed"] = _shaded(n_corners, n_faces, n_diff, "changed", ACCENT)
            if which in ("before", "both"):
                o_corners, o_faces, o_diff = _differing(old, before, after)
                if which == "before":
                    meshes["same"] = _shaded(o_corners, o_faces, ~o_diff, "same", NEUTRAL)
                    meshes["changed"] = _shaded(o_corners, o_faces, o_diff, "changed", ACCENT)
                else:       # the original's unchanged surfaces coincide with the new part's, so only what differs is drawn over it
                    meshes["removed"] = _shaded(o_corners, o_faces, o_diff, "removed", ACCENT, ghost=True)
            if all(m is None for m in meshes.values()):
                raise ValueError("nothing to draw")
            _write(job_dir, DIFFS[which], meshes)
            return out
        except (existing.Unusable, ValueError):     # the same parts fail the same way, so they are not tried again
            try:
                _replace(job_dir, failed.name, b"")
            except OSError:
                pass
            return None
        except Exception:           # may pass on another try; the block stays text only meanwhile
            return None


def build_glb(job_dir: Path, job_file: Path) -> Path | None:
    """The part as binary glTF (metres, y-up, orange, smooth-shaded) cached as part.glb, or None without a source."""
    out = job_dir / "part.glb"
    if out.exists():
        return out
    with job_lock(job_dir):
        return out if out.exists() else _build_glb(job_dir, job_file, out)


def _build_glb(job_dir: Path, job_file: Path, out: Path) -> Path | None:
    import numpy as np
    import trimesh
    step = job_dir / "part.step"
    try:
        mesh = _mesh_from_step(step) if step.exists() else _mesh_from_3mf(job_file)
    except Exception:               # the page then shows the slicer's picture; a part that cannot be drawn can still be reviewed
        return None
    if mesh.is_empty:
        return None
    mesh.apply_scale(0.001)
    mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float))
    mesh = trimesh.graph.smooth_shade(mesh, angle=np.radians(35))
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=ACCENT, metallicFactor=0.0, roughnessFactor=0.55, name="part"))
    _replace(job_dir, out.name, trimesh.Scene(mesh).export(file_type="glb"))
    return out


def toolpath_block(job: Job) -> str:
    """The sliced file as it will be printed, drawn by gcode_view.js once the block is in sight."""
    return (f'<div class="block" id="toolpath" data-src="/job/{job.sha256}/toolpath"><h2>How it prints</h2>'
            '<p class="quiet">Every line in the print file, at its real width. Drag to turn, scroll or pinch to zoom, shift-drag or two fingers to move.</p>'
            '<div class="paths"><canvas tabindex="0" role="img" aria-label="The printed lines in 3D; arrow keys turn it, plus and minus zoom"></canvas>'
            '<div class="note quiet">Reading the print file&hellip;</div></div>'
            '<div class="controls"><div class="row"><button class="play" type="button">Play</button>'
            '<select name="speed" aria-label="Length of the whole animation"><option value="15">in 15 s</option>'
            '<option value="45" selected>in 45 s</option><option value="180">in 3 min</option></select>'
            '<button type="button" data-look="-0.6 0.6">Reset</button><button type="button" data-look="0 1.5708">Top</button>'
            '<button type="button" data-look="0 0.02">Front</button></div>'
            '<label class="slide"><span class="layer"></span><input type="range" name="layer" min="1" value="1"></label>'
            '<label class="slide"><span class="line"></span><input type="range" name="line" min="0" value="0"></label>'
            '<div class="kinds" role="group" aria-label="Kinds of lines, with their share of the plastic"></div></div></div>'
            '<script type="module" src="/gcode_view.js"></script>')


def changed_block(job: Job) -> str:
    """What a design that started from the person's own part added and removed; every name is untrusted text."""
    from fab_agent.existing import SAME_MM
    try:
        changes = json.loads((job.path.parent / "design.json").read_text()).get("changes")
        if not changes:
            return ""
        mm = lambda p: " &times; ".join(f"{b - a:.1f}" for a, b in zip(p["from"], p["to"]))
        rows = [f'<tr><td>{html.escape(str(a["name"]))}</td><td class="n mono">{mm(a)} mm</td></tr>' for a in changes["areas"]]
        net = changes["volume_change_mm3"] / 1000
        total = f'{"More" if net > 0 else "Less"} material: {abs(net):.2f} cm&sup3;'
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ""
    return (f'<div class="block rests diff"><h2>What changed from the original</h2><p>{total}. Everywhere else the part was measured to be the same as the original, to within {SAME_MM:g} mm.</p>'
            f'{diff_viewer(job)}<table>{"".join(rows) or "<tr><td>Nothing: the same part.</td></tr>"}</table></div>')


def diff_viewer(job: Job) -> str:
    """Before, After and Both views of the part with what differs in the accent colour; empty when the job holds no original.

    The models are drawn by the requests for them, not by the page. Until the first one has loaded the block says so, and when
    one cannot be drawn the viewer is hidden."""
    from fab_agent import existing
    if not has_comparison(job.path.parent):
        return ""
    src, sri = MODEL_VIEWER
    name = html.escape(display_name(job))
    mm = f"{existing.SAME_MM:g}"
    first = f"/job/{job.sha256}/after.glb"
    buttons = "".join(f'<button type="button" aria-pressed="{"true" if k == "after" else "false"}" data-src="/job/{job.sha256}/{k}.glb" '
                      f'data-alt="{alt}">{label}</button>' for k, label, alt in (
                          ("before", "Before", f"3D model of the original of {name}; the surfaces that were changed are orange"),
                          ("after", "After", f"3D model of the new {name}; the surfaces that were added or changed are orange"),
                          ("both", "Both", f"3D model of the new {name} with the original as a translucent ghost; changed surfaces are orange")))
    return (f'<div class="compare"><p class="quiet drawing" role="status">Drawing the comparison&hellip;</p>'
            f'<div class="row" role="group" aria-label="Which part to show">{buttons}</div>'
            f'<model-viewer src="{first}" alt="3D model of the new {name}; the surfaces that were added or changed are orange" '
            f'camera-controls touch-action="pan-y" exposure="0.75" shadow-intensity="1" shadow-softness="1" interaction-prompt="none"></model-viewer>'
            f'<p class="legend quiet"><i aria-hidden="true"></i>Orange surfaces differ from the other part by more than {mm} mm; grey ones are the same. '
            'Both shows the original\'s removed surfaces as a translucent ghost.</p>'
            f'<script type="module" src="{src}" integrity="{sri}" crossorigin="anonymous"></script>'
            '<script>(()=>{const c=document.currentScript.parentElement,v=c.querySelector("model-viewer"),d=c.querySelector(".drawing"),'
            'b=c.querySelectorAll(".row button"),fail=()=>{c.hidden=true};'
            'v.addEventListener("load",()=>{d.hidden=true});v.addEventListener("error",fail);'
            'c.querySelector("script[type=module]").addEventListener("error",fail);'
            'b.forEach(x=>x.addEventListener("click",()=>{d.hidden=false;v.src=x.dataset.src;v.alt=x.dataset.alt;'
            'b.forEach(y=>y.setAttribute("aria-pressed",y===x?"true":"false"))}))})()</script></div>')


def rests_on(job) -> str:
    """The requirements' summary and specs as a block; every value is untrusted text."""
    req = job.path.parent / "requirements.json"
    if not req.exists():
        return ""
    try:
        data = json.loads(req.read_text())
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    summary = str(data.get("summary") or "")
    rows = []
    for sp in data.get("specs") or []:
        if not isinstance(sp, dict):
            continue
        src = str(sp.get("source") or "").strip()
        if src.lower() == "assumed":
            cell = '<span class="pill warn">assumed</span>'
        elif re.match(r"https?://\S+$", src, re.I):
            cell = f'<a href="{html.escape(src)}" rel="noopener noreferrer">{html.escape(src)}</a>'
        else:
            cell = html.escape(src)
        rows.append(f'<tr><td><span class="quiet">{html.escape(str(sp.get("item") or ""))}</span><br>'
                    f'{html.escape(str(sp.get("spec") or ""))}</td><td class="mono">{html.escape(str(sp.get("value") or ""))}</td>'
                    f'<td class="quiet">{cell}</td></tr>')
    if not summary and not rows:
        return ""
    return ('<div class="block rests"><h2>What the design rests on</h2>'
            + (f"<p>{html.escape(summary)}</p>" if summary else "")
            + (f'<table class="specs">{"".join(rows)}</table>' if rows else "") + "</div>")


def create_app(jobs_dir: Path, printer: Printer | None, approver: str = "person", view_only: bool = False) -> FastAPI:
    if printer is None and not view_only:
        raise ValueError("a printer is required unless the page is view only")
    store = JobStore(jobs_dir)
    designs = Designs(store)
    app = FastAPI(title="fab-agent")

    printer_name = "" if printer is None else "simulated printer" if printer.name == MOCK else printer.name
    status_span = ('<span class="mono quiet">view only</span>' if view_only
                   else '<span id="printer" class="mono quiet">printer: …</span>')

    def title_block(name: str, sub: str) -> str:
        return (f'<div class="block title"><h1>{html.escape(name)}</h1>'
                f'{status_span}'
                f'<span class="quiet">{html.escape(sub)}</span><span class="quiet">{html.escape(printer_name)}</span></div>')

    def job_or_404(sha: str) -> Job:
        if not SHA256.fullmatch(sha):
            raise HTTPException(404)
        try:
            return store.get(sha)
        except KeyError:
            raise HTTPException(404)

    @app.get("/", response_class=HTMLResponse)
    def index():
        rows = []
        for versions in designs.all():
            latest = versions[-1]
            j = latest.jobs[0]
            approved = [v for v in versions if any(store.approval(x) for x in v.jobs)]
            passed = (store.report(j) or {}).get("passed")
            label = "approved" if latest in approved else "checks pass" if passed else "checks fail"
            state = "good" if latest in approved or passed else "bad"
            about = f"{len(versions)} version{'s' if len(versions) > 1 else ''}, latest {when(j)}"
            earlier = [str(v.number) for v in approved if v is not latest]
            if earlier:
                about += f"; approved: version {', '.join(earlier)}"
            rows.append(f'<tr><td><a href="/job/{j.sha256}">{html.escape(display_name(j))}</a><div class="quiet">{about}</div></td>'
                        f'<td class="n"><span class="pill {state}">{label}</span></td></tr>')
        body = title_block("Designs", f"{len(rows)} sliced") + f'<div class="block"><table>{"".join(rows) or "<tr><td>No jobs yet.</td></tr>"}</table></div>'
        return page("fab-agent jobs", body)

    @app.get("/job/{sha}", response_class=HTMLResponse)
    def job_page(sha: str):
        j = job_or_404(sha)
        rep = store.report(j) or {"passed": False, "failures": ["not checked"]}
        s, e = j.settings(), j.estimates()
        approval = store.approval(j)
        fails = "".join(f'<tr><td><span class="pill bad">fail</span> {html.escape(f)}</td></tr>' for f in rep.get("failures", []))
        checks = fails or '<tr><td><span class="pill good">pass</span> print file checks</td></tr>'
        checks += "".join(f'<tr><td><span class="pill warn">look</span> {html.escape(kind.replace("_", " "))} &times; {len(w)}: '
                          f'{html.escape(w[0])}</td></tr>' for kind, w in design_warnings(j).items())
        rows = [("Material", s.get("filament_settings_id")), ("Process", s.get("print_settings_id")),
                ("Plate", s.get("curr_bed_type")), ("Print time", f'{e["print_time_min"]} min'),
                ("Filament", f'{e["filament_g"]} g'), ("Max nozzle", f'{rep.get("max_nozzle_c")} °C'),
                ("Max bed", f'{rep.get("max_bed_c")} °C'), ("md5", j.md5)]
        info = "".join(f'<tr><td>{k}</td><td class="n mono">{html.escape(str(v))}</td></tr>' for k, v in rows)
        action = ""
        if approval:
            action = (f'<div class="block"><span class="pill good">approved</span> '
                      f'for {html.escape(approval.printer or "an earlier version")}, {"sent" if approval.used_at else "not sent"} '
                      f'<span class="quiet mono">{html.escape(approval.approved_at)} via {html.escape(approval.via)}</span></div>')
        if view_only:
            action += '<div class="block quiet">View only: approve in chat or in the terminal, or open the page with <span class="mono">fab serve --printer NAME</span></div>'
        elif rep.get("passed"):
            action += (f'<form class="block" method="post" action="/job/{j.sha256}/approve">'
                      f'<input type="hidden" name="sha256" value="{j.sha256}">'
                      f'<button class="approve" type="submit">Approve and print {j.sha256[:8]}</button></form>')
        else:
            action += '<div class="block"><span class="pill bad">cannot be approved</span> fix the failed checks first</div>'
        name = display_name(j)
        plate = f'<img alt="the sliced plate" src="/job/{j.sha256}/preview.png">'
        if build_glb(j.path.parent, j.path):
            src, sri = MODEL_VIEWER
            view = (f'<div class="viewer" id="viewer">{plate}'
                    f'<model-viewer src="/job/{j.sha256}/model.glb" alt="3D model of {html.escape(name)}; drag to turn it" '
                    f'aria-label="3D model of {html.escape(name)}; drag to turn it" camera-controls touch-action="pan-y" '
                    f'exposure="0.75" shadow-intensity="1" shadow-softness="1" interaction-prompt="none"></model-viewer></div>'
                    f'<div class="bed"><img alt="the part as it lies on the print bed" src="/job/{j.sha256}/preview.png">'
                    f'<span class="quiet">as it lies on the print bed</span></div>'
                    f'<script type="module" src="{src}" integrity="{sri}" crossorigin="anonymous"></script>'
                    '<script>document.querySelector("model-viewer").addEventListener("load",()=>'
                    'document.getElementById("viewer").classList.add("on"))</script>')
        else:
            view = f'<div class="viewer">{plate}</div>'
        body = (title_block(name, f"job {j.sha256[:12]}") + version_bar(*designs.of(j.sha256), j) + action +
                f'<div class="grid"><div class="block">{view}</div>'
                f'<div><div class="block"><table>{checks}</table></div><div class="block"><table>{info}</table></div></div></div>'
                + changed_block(j) + toolpath_block(j) + rests_on(j) + '<p><a href="/">All designs</a></p>')
        return page(display_name(j), body)

    @app.get("/job/{sha}/preview.png")
    def preview(sha: str):
        png = job_or_404(sha).preview_png()
        if png is None:
            raise HTTPException(404)
        return Response(png, media_type="image/png")

    @app.get("/gcode_view.js")
    def viewer_script():
        return Response((Path(__file__).parent / "gcode_view.js").read_text(), media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})

    @app.get("/job/{sha}/toolpath")
    def paths(sha: str):
        j = job_or_404(sha)
        data = gcode_view.build(j)
        if data is None:
            raise HTTPException(404)
        return Response(data, media_type="application/octet-stream",
                        headers={"Content-Encoding": "gzip", "Cache-Control": "private, no-cache"})

    @app.get("/job/{sha}/model.glb")
    def model(sha: str):
        j = job_or_404(sha)
        glb = build_glb(j.path.parent, j.path)
        if glb is None:
            raise HTTPException(404)
        return Response(glb.read_bytes(), media_type="model/gltf-binary", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/job/{sha}/{which}.glb")
    def diff_model(sha: str, which: str):
        j = job_or_404(sha)
        glb = build_diff_glb(j.path.parent, which) if which in DIFFS else None
        if glb is None:
            raise HTTPException(404)
        return Response(glb.read_bytes(), media_type="model/gltf-binary", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/job/{sha}/approve")
    def approve(sha: str, sha256: str = Form(...)):
        if view_only:
            raise HTTPException(403, "view only: approve in chat or in the terminal")
        j = job_or_404(sha)
        if sha256 != j.sha256:
            raise HTTPException(409, "the job shown is not the job on file")
        try:
            approve_and_send(store, j, printer, approver, "web page")
        except (PermissionError, RuntimeError) as err:
            raise HTTPException(409, str(err))
        return RedirectResponse(f"/job/{sha}", status_code=303)

    @app.get("/api/status")
    def status():
        if printer is None:
            return {"state": "view only"}
        try:
            s = printer.status().to_dict()
            s.pop("details")
            return s
        except Exception as err:  # the page shows the printer as unreachable rather than failing
            return JSONResponse({"error": str(err)[:200]})

    return app


def main() -> None:
    import uvicorn
    with connect(os.environ.get("FAB_PRINTER", MOCK)) as printer:
        app = create_app(Path(os.environ.get("FAB_JOBS", ROOT / "jobs")), printer)
        uvicorn.run(app, host=os.environ.get("FAB_HOST", "127.0.0.1"), port=int(os.environ.get("FAB_PORT", "8800")))


if __name__ == "__main__":
    main()
