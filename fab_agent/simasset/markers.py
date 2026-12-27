"""The printable marker sheet and the scale that its markers give a reconstruction.

The sheet holds square ArUco markers (4x4 bits) round a patterned area for the object, and a control bar of nominal length
`BAR_MM`. Printers rescale, so the person measures the printed bar and states it in `capture.json`; every length on the sheet
is its nominal length times `bar_mm / BAR_MM`. Layout units are millimetres of the nominal sheet with the origin at the lower left
corner of the paper and y up. A marker's corners run top left, top right, bottom right, bottom left, as seen upright on the paper.

Scale from a reconstruction: the corners of the markers are triangulated from the registered pictures that show them, and the
similarity that maps the sheet onto them gives the nominal length of one scan unit. The relative uncertainty combines, as
independent terms, the corner noise propagated through the similarity fit (checked against the bootstrap spread over markers) and
the reading of the control bar, whose length is the person's measurement with a ruler.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BAR_MM = 240.0  # along the long side of the paper: the longest length an A4 or letter sheet holds with a margin
MARKER_MM = 26.0
MARGIN_MM = 14.0
BAR_X_MM = 6.0  # the control bar runs up the left edge, clear of the markers' quiet zones
LEGEND_MM = 24.0  # height of the strip at the bottom that holds the control bar and its text
PAPERS = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}
MARKERS_ACROSS = 5
MARKERS_DOWN = 3  # per side column
TEXTURE_SEED = 11
RULER_READING_MM = 0.5  # standard deviation of the measured bar length: each end is read to half of a millimetre division (0.25 mm), a bar that is not perfectly straight on the paper or a ruler not laid exactly along it adds the rest
MIN_MARKERS = 3
MIN_VIEWS_PER_CORNER = 3
MIN_TRIANGULATION_DEG = 5.0
CORNER_REPROJECTION_PX = 2.0
BOOTSTRAP_SAMPLES = 400
BOOTSTRAP_SEED = 0
CONFIDENCE_SIGMAS = 2.0  # relative_uncertainty is two standard deviations
SYSTEMATIC_FLOOR = 0.001  # relative error that scatter cannot show (lens model, drifting camera poses, corner detector bias): the largest scale error measured against ground truth in rendered captures was 0.084 %


class MarkerError(Exception):
    pass


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float
    grey: float  # 0 black, 1 white


def _dictionary():
    import cv2
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_cells(marker_id: int) -> np.ndarray:
    """(6, 6) uint8, 1 for a black cell: the 4x4 bits with their black border, top row first."""
    import cv2
    img = cv2.aruco.generateImageMarker(_dictionary(), marker_id, 6)
    return (img < 128).astype(np.uint8)


def marker_positions(paper: str) -> dict[int, tuple[float, float]]:
    """id -> lower left corner (x, y) of each marker in mm: a row along the top, a row above the legend and a column on each side."""
    if paper not in PAPERS:
        raise MarkerError(f"paper must be one of {', '.join(PAPERS)}")
    w, h = PAPERS[paper]
    s = MARKER_MM
    x0, x1 = MARGIN_MM, w - MARGIN_MM - s
    y_low, y_high = MARGIN_MM + LEGEND_MM, h - MARGIN_MM - s
    xs = np.linspace(x0, x1, MARKERS_ACROSS)
    pos: dict[int, tuple[float, float]] = {}
    i = 0
    for y in (y_high, y_low):
        for x in xs:
            pos[i] = (float(x), float(y))
            i += 1
    ys = np.linspace(y_low, y_high, MARKERS_DOWN + 2)[1:-1]
    for x in (x0, x1):
        for y in ys:
            pos[i] = (float(x), float(y))
            i += 1
    return pos


def marker_corners(paper: str) -> dict[int, np.ndarray]:
    """id -> (4, 3) nominal corner positions in mm (z = 0), in the ArUco order."""
    s = MARKER_MM
    return {i: np.array([[x, y + s, 0], [x + s, y + s, 0], [x + s, y, 0], [x, y, 0]], float) for i, (x, y) in marker_positions(paper).items()}


def texture_area(paper: str) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of the patterned area for the object, between the markers."""
    w, h = PAPERS[paper]
    pad = MARKER_MM * 1.3
    return MARGIN_MM + pad, MARGIN_MM + LEGEND_MM + pad, w - MARGIN_MM - pad, h - MARGIN_MM - pad


def bar_segment(paper: str) -> tuple[float, float, float]:
    """(x, y0, y1) of the control bar: a vertical line centred on the long side of the paper."""
    h = PAPERS[paper][1]
    y0 = (h - BAR_MM) / 2
    return BAR_X_MM, y0, y0 + BAR_MM


def sheet_rects(paper: str) -> list[Rect]:
    """Every filled rectangle of the sheet, back to front: white paper, pattern, quiet zones, black marker cells, control bar."""
    w, h = PAPERS[paper]
    rects = [Rect(0, 0, w, h, 1.0)]
    x0, y0, x1, y1 = texture_area(paper)
    rng = np.random.RandomState(TEXTURE_SEED)
    for _ in range(900):  # blobs of many sizes and greys: features for the reconstruction at every distance
        size = float(rng.choice([1.5, 2.5, 4.0, 6.5, 10.0]))
        bw, bh = size * float(rng.uniform(0.6, 1.6)), size * float(rng.uniform(0.6, 1.6))
        bx, by = float(rng.uniform(x0, x1 - bw)), float(rng.uniform(y0, y1 - bh))
        rects.append(Rect(bx, by, bw, bh, float(rng.choice([0.1, 0.3, 0.55, 0.8]))))
    cell = MARKER_MM / 6
    for i, (mx, my) in marker_positions(paper).items():
        rects.append(Rect(mx - cell, my - cell, MARKER_MM + 2 * cell, MARKER_MM + 2 * cell, 1.0))
        cells = marker_cells(i)
        for r in range(6):
            for c in range(6):
                if cells[r, c]:
                    rects.append(Rect(mx + c * cell, my + (5 - r) * cell, cell, cell, 0.0))
    bx, by0, by1 = bar_segment(paper)
    rects += [Rect(bx - 0.4, by0, 0.8, by1 - by0, 0.0), Rect(bx - 3, by0 - 0.4, 6, 0.8, 0.0), Rect(bx - 3, by1 - 0.4, 6, 0.8, 0.0)]
    for k in range(1, 24):
        rects.append(Rect(bx - 1.5, by0 + k * BAR_MM / 24 - 0.2, 3, 0.4, 0.0))
    return rects


def render_sheet(paper: str, px_per_mm: float) -> np.ndarray:
    """The sheet as a grey picture (uint8, row 0 at the top of the paper), for tests and for floor textures."""
    w, h = PAPERS[paper]
    img = np.full((int(round(h * px_per_mm)), int(round(w * px_per_mm))), 255, np.uint8)
    for r in sheet_rects(paper):
        c0, c1 = int(round(r.x * px_per_mm)), int(round((r.x + r.w) * px_per_mm))
        r0, r1 = int(round((h - r.y - r.h) * px_per_mm)), int(round((h - r.y) * px_per_mm))
        img[max(r0, 0):r1, max(c0, 0):c1] = int(round(r.grey * 255))
    return img


def sheet_pdf(paper: str) -> bytes:
    """A one-page PDF of the sheet at its nominal size (print it at 100 %)."""
    w, h = PAPERS[paper]
    k = 72.0 / 25.4
    ops = []
    last = None
    for r in sheet_rects(paper):
        if r.grey != last:
            ops.append(f"{r.grey:.3f} g")
            last = r.grey
        ops.append(f"{r.x * k:.3f} {r.y * k:.3f} {r.w * k:.3f} {r.h * k:.3f} re f")
    text = ["Control bar (the line up the left edge): nominal %d mm, end tick to end tick. Print at 100 %% (no fit to page), measure the bar" % BAR_MM,
            "with a ruler and write its length as bar_mm in capture.json. Lay the sheet flat beside or under the object and do not move it."]
    ops += ["0 g", "BT"]
    for n, line in enumerate(text):
        safe = line.replace("\\", "").replace("(", "[").replace(")", "]")
        ops.append(f"/F1 8 Tf 1 0 0 1 {MARGIN_MM * k:.3f} {(MARGIN_MM + 8 + (1 - n) * 4.5) * k:.3f} Tm ({safe}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w * k:.3f} {h * k:.3f}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offsets:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def detect(gray: np.ndarray) -> dict[int, np.ndarray]:
    """id -> (4, 2) corner pixels of every marker of the sheet found in a grey picture (sub-pixel)."""
    import cv2
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(), params).detectMarkers(gray)
    out: dict[int, np.ndarray] = {}
    if ids is None:
        return out
    n_markers = len(marker_positions("a4"))
    for c, i in zip(corners, ids.ravel()):
        if 0 <= int(i) < n_markers:
            out.setdefault(int(i), np.asarray(c, float).reshape(4, 2))
    return out


def triangulate(rays: list[tuple[np.ndarray, np.ndarray, np.ndarray]], focal_px: float) -> tuple[np.ndarray, float, int] | None:
    """Least-squares point from views. Each view is (R, t, normalised undistorted xy) with X_cam = R X + t.
    Returns (point, rms reprojection error in pixels at `focal_px`, views used), dropping views above `CORNER_REPROJECTION_PX`; None when
    fewer than `MIN_VIEWS_PER_CORNER` views remain or their rays are within `MIN_TRIANGULATION_DEG` of parallel."""
    views = list(rays)
    while len(views) >= MIN_VIEWS_PER_CORNER:
        a = []
        for R, t, xy in views:
            P = np.hstack([R, t.reshape(3, 1)])
            a.append(xy[0] * P[2] - P[0])
            a.append(xy[1] * P[2] - P[1])
        X = np.linalg.svd(np.array(a))[2][-1]
        if abs(X[3]) < 1e-12:
            return None
        X = X[:3] / X[3]
        errs = []
        for R, t, xy in views:
            c = R @ X + t
            errs.append(np.nan if c[2] <= 0 else float(np.linalg.norm(c[:2] / c[2] - xy) * focal_px))
        errs_a = np.array(errs)
        worst = int(np.nanargmax(errs_a)) if np.isfinite(errs_a).any() else 0
        if np.isnan(errs_a).any():
            worst = int(np.argmax(np.isnan(errs_a)))
        elif errs_a[worst] <= CORNER_REPROJECTION_PX:
            centres = np.array([-R.T @ t for R, t, _ in views])
            d = centres - X
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            if np.degrees(np.arccos(np.clip(np.min(d @ d.T), -1, 1))) < MIN_TRIANGULATION_DEG:
                return None
            return X, float(np.sqrt(np.mean(errs_a ** 2))), len(views)
        views.pop(worst)
    return None


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """(s, R, t, rms) with target ~ s R source + t, from corresponding (n, 3) points (Umeyama, rotation not reflection)."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    R = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / (a ** 2).sum(axis=1).mean())
    t = mu_t - s * R @ mu_s
    rms = float(np.sqrt(np.mean(np.sum((target - (s * source @ R.T + t)) ** 2, axis=1))))
    return s, R, t, rms


@dataclass
class MarkerScale:
    m_per_unit: float
    relative_uncertainty: float
    markers_used: list[int]
    units_per_nominal_mm: float
    rms_unit: float  # similarity fit residual, scan units
    corner_px_rms: float
    marker_px: float
    terms: dict[str, float]
    note: str = ""
    paper: str = ""
    residual_mm: float = 0.0  # similarity fit residual in millimetres of the printed sheet
    plane: tuple[np.ndarray, float, np.ndarray] | None = None  # (unit normal, offset, centroid) of the triangulated corners in scan units; the normal's sign is arbitrary


def scale_from_markers(paper: str, corners: dict[int, np.ndarray], bar_mm: float, corner_px_rms: float = 0.0, marker_px: float = 0.0) -> MarkerScale:
    """The scale from triangulated corners (id -> (4, 3) scan units; missing ids absent).

    The similarity fit gives the scale s (scan units per nominal mm) as sum(b . R a) / sum(|a|^2) over the corners, a being the centred
    nominal position and b the centred triangulated one. A noise of standard deviation sigma on every coordinate of every corner moves s by
    sigma / sqrt(sum(|a|^2)), so the relative error is sigma / (s sqrt(sum(|a|^2))); sigma is read from the fit's own residual, with the
    seven fitted parameters taken off the degrees of freedom. The bootstrap over markers measures the same spread from the markers' scatter
    and the larger of the two is used. `SYSTEMATIC_FLOOR` stands for what no scatter shows and the control bar's reading adds `RULER_READING_MM` over its length.
    `corner_px_rms` and `marker_px` are reported only."""
    nominal = marker_corners(paper)
    ids = sorted(i for i in corners if i in nominal)
    if len(ids) < MIN_MARKERS:
        raise MarkerError(f"only {len(ids)} markers of the sheet were seen in {MIN_VIEWS_PER_CORNER} or more registered pictures; "
                          f"{MIN_MARKERS} are needed: film the sheet again with all its markers in view from several sides")
    src = np.concatenate([nominal[i] for i in ids])
    dst = np.concatenate([corners[i] for i in ids])
    s, _, _, rms = fit_similarity(src, dst)
    n = len(src)
    sigma = rms * float(np.sqrt(n / max(3 * n - 7, 1)))
    spread = float(np.sqrt(((src - src.mean(axis=0)) ** 2).sum()))
    u_fit = sigma / (s * spread)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    boots = []
    for _ in range(BOOTSTRAP_SAMPLES):
        pick = rng.choice(len(ids), len(ids))
        if len(set(pick.tolist())) < 3:
            continue
        sb, _, _, _ = fit_similarity(np.concatenate([nominal[ids[k]] for k in pick]), np.concatenate([corners[ids[k]] for k in pick]))
        boots.append(sb)
    u_boot = float(np.std(boots) / s) if boots else 0.0
    u_read = RULER_READING_MM / bar_mm
    terms = {"corner_noise_through_fit": u_fit, "bootstrap_over_markers": u_boot, "systematic_floor": SYSTEMATIC_FLOOR, "control_bar_reading": u_read}
    total = float(np.sqrt(max(u_fit, u_boot) ** 2 + SYSTEMATIC_FLOOR ** 2 + u_read ** 2))
    k = bar_mm / BAR_MM  # actual millimetres per nominal millimetre
    m_per_unit = k / (s * 1000.0)
    centroid = dst.mean(axis=0)
    normal = np.linalg.svd(dst - centroid, full_matrices=False)[2][2]
    return MarkerScale(m_per_unit, min(CONFIDENCE_SIGMAS * total, 0.5), ids, s, rms, corner_px_rms, marker_px, terms, paper=paper, residual_mm=rms / s * k,
                       plane=(normal, float(normal @ centroid), centroid))
