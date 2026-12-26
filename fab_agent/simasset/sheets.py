"""Contact sheets of the picture checks.

- `sheet_overview.png`: five pictures spread round the object, each as a column of three panels: the photo, the asset's colour render from
  the same camera after the fit, and the photo with the surface cells marked. A cell is marked in the colour of the check that found it
  failing (the legend is on the top row); small green dots are cells that were judged and are right, grey dots cells no check could judge.
- `cluster_<check>_<n>.png`: for each located cluster, up to six, one large close-up from the picture that sees it best: the photo, the photo
  with the edges of the asset's geometry over it (green), and the colour render.
- `clear_<n>.png`: for each see-through part, the two pictures that see it best, each plain and with the part's outline (green), headed with its area and
  the scan surface on it, so that a person can say whether it is clear.

Opencv draws the text and scales the panels; without it no sheet is written.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from fab_agent.simasset import png, posed, raster

PANEL = 340
CLOSEUP = 520
MAX_CLOSEUPS = 6
OVERVIEW_VIEWS = 5
BACKGROUND = 0.35
COLOUR = {"position": (255, 0, 255), "extra": (0, 150, 255), "missing": (255, 220, 0)}  # RGB
JUDGED, UNJUDGED = (90, 220, 90), (150, 150, 150)


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _text(img: np.ndarray, s: str, xy, colour=(240, 240, 240), scale=0.55) -> None:
    cv2 = _cv2()
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def colour_render(scene: raster.Scene, tri: np.ndarray) -> np.ndarray:
    """The asset's base colours, unshaded, over a grey background."""
    out = np.full(tri.shape + (3,), BACKGROUND, np.float32)
    s = tri >= 0
    out[s] = np.clip(scene.colour[tri[s]] * 0.9, 0, 1)
    return (out * 255).astype(np.uint8)


def _crop(img: np.ndarray, box, size: int) -> np.ndarray:
    """The square `box` = (cx, cy, half) of `img`, padded with grey where it leaves the picture, scaled to `size`."""
    cv2 = _cv2()
    cx, cy, half = box
    half = max(int(math.ceil(half)), 8)
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(60, 60, 60))
    x0, y0 = int(round(cx)), int(round(cy))
    return cv2.resize(pad[y0:y0 + 2 * half, x0:x0 + 2 * half], (size, size), interpolation=cv2.INTER_AREA)


def _box_of(mask: np.ndarray):
    y, x = np.nonzero(mask)
    if not len(y):
        return mask.shape[1] / 2, mask.shape[0] / 2, max(mask.shape) / 2
    return (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(np.ptp(x), np.ptp(y)) / 2 * 1.12


def _marks(img: np.ndarray, m: posed.Measurement, cam: raster.Camera, z: np.ndarray, flagged: dict, judged: np.ndarray, radius: int) -> np.ndarray:
    cv2 = _cv2()
    out = (img * 0.75).astype(np.uint8)
    ok, u, v, _, _ = posed.visible(m.p, m.n, cam, z, 0.15, 0.35 * m.cell)
    for i in np.nonzero(ok)[0]:
        c = (int(u[i]), int(v[i]))
        hit = [k for k in COLOUR if flagged[k][i]]
        if hit:
            for w, k in enumerate(hit):
                cv2.circle(out, c, max(2, radius - 3 * w), COLOUR[k], -1 if w == 0 else 3)
        else:
            cv2.circle(out, c, max(1, radius // 4), JUDGED if judged[i] else UNJUDGED, -1)
    return out


def _flagged(m: posed.Measurement, clusters: dict) -> dict:
    out = {}
    for ch, cl in clusters.items():
        f = np.zeros(len(m.p), bool)
        for c in cl:
            f[c["cell_ids"]] = True
        out[ch] = f
    return out


def _closeup(w, z, tri, scene_placed: raster.Scene, cluster: dict, m: posed.Measurement, label: str) -> np.ndarray:
    q = cluster["cell_ids"]
    u, v, d = w.cam_s.project(m.p[q])
    ok = np.isfinite(u)
    cx, cy = float(np.mean(u[ok])), float(np.mean(v[ok]))
    half = max(3.0 * m.cell * w.cam_s.K[0, 0] / float(np.median(d[ok])), 1.5 * float(max(np.ptp(u[ok]), np.ptp(v[ok]))), 24.0)
    box = (cx, cy, half)
    buf = raster.render(scene_placed, w.cam_s, only_opaque=True)
    edges = raster.edge_strength(buf) > 0.5
    over = w.rgb.copy()
    over[edges] = (0, 255, 0)
    row = np.hstack([_crop(w.rgb, box, CLOSEUP), _crop(over, box, CLOSEUP), _crop(colour_render(scene_placed, tri), box, CLOSEUP)])
    head = np.zeros((34, row.shape[1], 3), np.uint8)
    _text(head, label, (8, 24))
    return np.vstack([head, row])


def _legend(width: int, name: str) -> np.ndarray:
    top = np.zeros((40, width, 3), np.uint8)
    x = 10
    for label, c in list(COLOUR.items()) + [("judged", JUDGED), ("not judged", UNJUDGED)]:
        _text(top, label, (x, 28), c)
        x += 40 + 11 * len(label)
    _text(top, name, (x + 30, 28))
    return top


def _best_picture(wl: list, usable: list, scene_placed: raster.Scene, m: posed.Measurement, q: np.ndarray, cache: dict):
    """The usable picture that sees most of the cells `q` and sees them face on: (index, depth, triangle ids), or None."""
    nrm = m.n[q].mean(axis=0)
    ctr = m.p[q].mean(axis=0)
    order = sorted(usable, key=lambda i: -float(((wl[i].cam_s.centre - ctr) / np.linalg.norm(wl[i].cam_s.centre - ctr)) @ nrm))
    for i in order[:12]:
        if i not in cache:
            cache[i] = raster.render_ids(scene_placed, wl[i].cam_s)
        z, tri = cache[i]
        ok = posed.visible(m.p[q], m.n[q], wl[i].cam_s, z, 0.3, 0.35 * m.cell)[0]
        if ok.mean() >= 0.6:
            return i, z, tri
    return None


def _clear_sheet(wl: list, usable: list, scene_placed: raster.Scene, part: int, label: str) -> np.ndarray | None:
    """The two usable pictures that show the see-through part `part` over most pixels (among the twelve that face it best), each plain and
    with the part's outline."""
    cv2 = _cv2()
    sel = np.nonzero(scene_placed.part == part)[0]
    nrm = scene_placed.face_normals[sel].mean(axis=0)
    ctr = scene_placed.vertices[scene_placed.triangles[sel]].reshape(-1, 3).mean(axis=0)
    length = float(np.linalg.norm(nrm))

    def key(i):  # face on to the part when its normals agree, else the nearest
        d = wl[i].cam_s.centre - ctr
        return -float(d @ nrm) / (np.linalg.norm(d) * length) if length > 0.3 else float(np.linalg.norm(d))

    only = np.arange(len(scene_placed.names)) == part
    shown = []
    for i in sorted(usable, key=key)[:12]:
        tri = raster.render_ids(scene_placed, wl[i].cam_s, only_opaque=False, keep=only)[1]
        mask = tri >= 0
        shown.append((int(mask.sum()), i, mask))
    shown = [t for t in sorted(shown, key=lambda t: -t[0])[:2] if t[0] > 0]
    if not shown:
        return None
    panels = []
    for _, i, mask in shown:
        box = _box_of(mask)
        over = wl[i].rgb.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, contours, -1, (0, 255, 0), 2)
        panels += [_crop(wl[i].rgb, box, CLOSEUP), _crop(over, box, CLOSEUP)]
    head = np.zeros((34, CLOSEUP * len(panels), 3), np.uint8)
    _text(head, label + ", pictures " + " and ".join(wl[i].view.id for _, i, _ in shown), (8, 24))
    return np.vstack([head, np.hstack(panels)])


def write(st, result, out_dir: Path) -> dict:
    """Write the sheets of a finished analysis; returns the folder and the files with what each shows."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in (*out_dir.glob("cluster_*.png"), *out_dir.glob("clear_*.png"), out_dir / "sheet_overview.png"):
        old.unlink(missing_ok=True)
    if _cv2() is None:
        return {"folder": str(out_dir), "files": {}, "reason": "opencv is not available"}
    internal = result["_internal"]
    m = internal["measurement"]
    clusters = internal["clusters"]
    wl = internal["works"]
    scene_placed = m.placed.scene_in_scan()
    judged = m.judged["position"] | m.judged["extra"] | m.judged["missing"]
    flagged = _flagged(m, clusters)
    usable = [i for i, w in enumerate(wl) if w.usable and w.group >= 0]
    sel = sorted({usable[int(round(k))] for k in np.linspace(0, len(usable) - 1, min(OVERVIEW_VIEWS, len(usable)))}) if usable else []
    cache: dict = {}
    files = {}
    if sel:
        cols = []
        for i in sel:
            cache[i] = raster.render_ids(scene_placed, wl[i].cam_s)
            z, tri = cache[i]
            box = _box_of(tri >= 0)
            cols.append(np.vstack([_crop(wl[i].rgb, box, PANEL), _crop(colour_render(scene_placed, tri), box, PANEL),
                                   _crop(_marks(wl[i].rgb, m, wl[i].cam_s, z, flagged, judged, 9), box, PANEL)]))
        png.write_rgb(out_dir / "sheet_overview.png", np.vstack([_legend(PANEL * len(cols), st.folder.name), np.hstack(cols)]), srgb=True)
        files["sheet_overview.png"] = [wl[i].view.id for i in sel]
    items = sorted(((ch, n, c) for ch, cl in clusters.items() for n, c in enumerate(cl)), key=lambda t: -t[2]["cells"])[:MAX_CLOSEUPS]
    for ch, n, c in items:
        best = _best_picture(wl, usable, scene_placed, m, c["cell_ids"], cache)
        if best is None:
            continue
        k, z, tri = best
        label = f"{ch} {c['cells']} cells {c['area_cm2']:.0f} cm2 {c['part']} at {np.round(np.array(c['centre_asset_m']) * 1000).astype(int).tolist()} mm, picture {wl[k].view.id}"
        fn = f"cluster_{ch}_{n + 1}.png"
        png.write_rgb(out_dir / fn, _closeup(wl[k], z, tri, scene_placed, c, m, label), srgb=True)
        files[fn] = label
    surface = internal.get("surface")
    for n, c in enumerate(surface.clear if surface is not None and surface.floor["usable"] else []):
        label = (f"{st.scene.names[c['part']]} {c['area_cm2']:.0f} cm2; scans show a surface on {c['scan_surface_cm2']:.1f} cm2 of it, "
                 f"{c['unexplained_scan_surface_cm2']:.1f} cm2 of which no opaque part explains")
        img = _clear_sheet(wl, usable, scene_placed, c["part"], label)
        if img is not None:
            fn = f"clear_{n + 1}.png"
            png.write_rgb(out_dir / fn, img, srgb=True)
            files[fn] = label
    return {"folder": str(out_dir), "files": files}
