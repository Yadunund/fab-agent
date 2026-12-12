"""Review page, usable on a computer or a phone: review a sliced job, approve it, follow the printer.

Approving records the approval for the job's exact sha256 and sends it to the configured printer.
The approve control is only rendered when every check passed; the server refuses otherwise too.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from fab_agent.approve import approve_and_send
from fab_agent.job import JobStore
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
"""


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


def display_name(job) -> str:
    """What the part is called in its requirements, or the job file's name."""
    req = job.path.parent / "requirements.json"
    return json.loads(req.read_text())["part_name"] if req.exists() else job.name


def design_warnings(job) -> dict[str, list[str]]:
    """What the printability analysis flagged without refusing the part, by kind."""
    design = job.path.parent / "design.json"
    found: dict[str, list[str]] = {}
    for w in json.loads(design.read_text()).get("warnings", []) if design.exists() else []:
        found.setdefault(w.split(":")[0], []).append(w.split(": ", 1)[-1])
    return found


def create_app(jobs_dir: Path, printer: Printer, approver: str = "person") -> FastAPI:
    store = JobStore(jobs_dir)
    app = FastAPI(title="fab-agent")

    printer_name = "simulated printer" if printer.name == MOCK else printer.name

    def title_block(name: str, sub: str) -> str:
        return (f'<div class="block title"><h1>{html.escape(name)}</h1>'
                f'<span id="printer" class="mono quiet">printer: …</span>'
                f'<span class="quiet">{html.escape(sub)}</span><span class="quiet">{html.escape(printer_name)}</span></div>')

    @app.get("/", response_class=HTMLResponse)
    def index():
        rows = []
        for j in store.jobs():
            rep = store.report(j) or {}
            state = "good" if store.approval(j) else ("good" if rep.get("passed") else "bad")
            label = "approved" if store.approval(j) else ("checks pass" if rep.get("passed") else "checks fail")
            rows.append(f'<tr><td><a href="/job/{j.sha256}">{html.escape(display_name(j))}</a><div class="quiet mono">{j.sha256[:12]}</div></td>'
                        f'<td class="n"><span class="pill {state}">{label}</span></td></tr>')
        body = title_block("Jobs", f"{len(rows)} sliced") + f'<div class="block"><table>{"".join(rows) or "<tr><td>No jobs yet.</td></tr>"}</table></div>'
        return page("fab-agent jobs", body)

    @app.get("/job/{sha}", response_class=HTMLResponse)
    def job_page(sha: str):
        try:
            j = store.get(sha)
        except KeyError:
            raise HTTPException(404)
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
        if rep.get("passed"):
            action += (f'<form class="block" method="post" action="/job/{j.sha256}/approve">'
                      f'<input type="hidden" name="sha256" value="{j.sha256}">'
                      f'<button class="approve" type="submit">Approve and print {j.sha256[:8]}</button></form>')
        else:
            action += '<div class="block"><span class="pill bad">cannot be approved</span> fix the failed checks first</div>'
        body = (title_block(display_name(j), f"job {j.sha256[:12]}") + action +
                f'<div class="grid"><div class="block"><img alt="sliced plate" src="/job/{j.sha256}/preview.png"></div>'
                f'<div><div class="block"><table>{checks}</table></div><div class="block"><table>{info}</table></div></div></div>'
                '<p><a href="/">All jobs</a></p>')
        return page(display_name(j), body)

    @app.get("/job/{sha}/preview.png")
    def preview(sha: str):
        png = store.get(sha).preview_png()
        if png is None:
            raise HTTPException(404)
        return Response(png, media_type="image/png")

    @app.post("/job/{sha}/approve")
    def approve(sha: str, sha256: str = Form(...)):
        j = store.get(sha)
        if sha256 != j.sha256:
            raise HTTPException(409, "the job shown is not the job on file")
        try:
            approve_and_send(store, j, printer, approver, "web page")
        except (PermissionError, RuntimeError) as err:
            raise HTTPException(409, str(err))
        return RedirectResponse(f"/job/{sha}", status_code=303)

    @app.get("/api/status")
    def status():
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
