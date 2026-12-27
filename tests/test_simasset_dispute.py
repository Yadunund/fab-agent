"""Where scan and model disagree the pictures decide: pictures of a small textured floor, flat or with a raised block, drawn by the checker's own raster."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from fab_agent.simasset import dispute, evidence, posed, raster  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
EDGE, CELL, T = 0.0015, 0.0035, 0.0006
STEP = 0.0006
HALF = 0.03
SIDE = 0.009  # of the square that differs


def height(x, y, h):
    return np.where((abs(x) < SIDE / 2) & (abs(y) < SIDE / 2), h, 0.0)


def sheet(h, textured=True):
    """A square of floor with a block of height `h` in the middle, one colour per triangle."""
    k = np.arange(-HALF, HALF + STEP / 2, STEP)
    x, y = np.meshgrid(k, k, indexing="ij")
    n = len(k)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    tri = np.r_[np.c_[i, i + n, i + n + 1], np.c_[i, i + n + 1, i + 1]]
    v = np.stack([x, y, height(x, y, h)], -1).reshape(-1, 3)
    c = v[tri].mean(1) * 1e3
    grey = 0.5 + 0.2 * np.sin(1.9 * c[:, 0] + 0.7 * c[:, 1]) * np.cos(1.3 * c[:, 1] - 0.4 * c[:, 0]) if textured else np.full(len(tri), 0.5)
    return raster.Scene.from_parts([("sheet", v, tri, False, np.repeat(grey[:, None], 3, 1))])


def cameras():
    out = []
    for el in (35, 60):
        for az in range(0, 360, 20):
            a, e = np.radians(az), np.radians(el)
            z = -np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            x = np.cross(z, UP)
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            out.append(raster.Camera(np.array([[700.0, 0, 120], [0, 700.0, 90], [0, 0, 1]]), R, -R @ (-0.35 * z), (240, 180)))
    return out


def elements(h):
    """The surface a scan shows: elements an edge apart at the height `h` over the square, on the floor elsewhere."""
    k = np.arange(-0.02, 0.02, EDGE)
    x, y = (a.ravel() for a in np.meshgrid(k, k))
    p = np.stack([x, y, height(x, y, h)], 1)
    return SimpleNamespace(p=p, n=np.tile(UP, (len(p), 1)), edge=EDGE, area=np.full(len(p), EDGE ** 2))


def ask(truth, model, scan, textured=True):
    cams = cameras()
    pictures = []
    for cam in cams:
        s = sheet(truth, textured)
        _, t = raster.render_ids(s, cam)
        pictures.append(np.where(t >= 0, s.colour[t, 0], 0.5).astype(np.float32))
    E = elements(scan)
    patch = np.nonzero(abs(E.p[:, 2] - height(E.p[:, 0], E.p[:, 1], model)) > T)[0]
    depth = [raster.render_ids(sheet(model), c)[0] for c in cams]
    bins = [posed.bin_of(c.centre, np.zeros(3), posed.floor_axes(UP)) for c in cams]
    return E, patch, (depth, cams, pictures, bins)


def verdicts(E, patch, pics):
    depth, cams, pictures, bins = pics
    return [said for _, said in dispute.judge([patch], E, depth, cams, pictures, bins, UP, 0.0, CELL, 1)[0]]


def test_a_scan_that_is_wrong_is_contradicted():
    said = verdicts(*ask(truth=0.0, model=0.0, scan=0.0012))
    assert all(s["contradicted"] for s in said)


@pytest.mark.parametrize("truth, model", [(0.0012, 0.0), (0.0, 0.0012), (0.003, 0.0)])
def test_a_model_that_is_wrong_is_not_excused(truth, model):
    said = verdicts(*ask(truth=truth, model=model, scan=truth))
    assert not any(s["contradicted"] or s["untold"] for s in said)
    assert max(s["weight_for_model"] for s in said) < 0.25


def test_a_plain_spot_is_untold():
    said = verdicts(*ask(truth=0.0, model=0.0, scan=0.0012, textured=False))
    assert all(s["untold"] and not s["contradicted"] for s in said)


@pytest.mark.parametrize("scan, textured, stands", [(0.0012, True, False), (0.0011, False, False), (0.0025, False, True)])
def test_what_stands_after_the_pictures_are_asked(scan, textured, stands):
    """A contradicted patch falls whatever its offset; one the pictures cannot judge falls only below the smallest offset a pass excludes (2 T)."""
    E, patch, (depth, cams, pictures, bins) = ask(truth=0.0, model=0.0, scan=scan, textured=textured)
    distance = abs(E.p[:, 2])
    left, fallen = evidence.settle(E, [patch], distance, T, 0.0, UP, CELL ** 2, depth, cams, pictures, bins, CELL, 1)
    assert bool(left) == stands and bool(fallen) == (not stands)


def test_pieces_cover_a_patch_once():
    p = elements(0.0).p
    q = dispute.pieces(p, 0.005)
    assert sorted(np.concatenate(q).tolist()) == list(range(len(p)))
    assert all(np.linalg.norm(p[k] - p[k].mean(0), axis=1).max() < 0.01 for k in q)


@pytest.mark.parametrize("depth", [0.001, 0.002, 0.004])
def test_a_hole_does_not_shrink_with_its_depth(depth):
    """A model with a square hole, one cell and two edges wide: the surface beside it explains one edge of scan surface over the hole and no more."""
    width = CELL + 2 * EDGE
    k = np.arange(-0.012, 0.012, EDGE / 2)
    x, y = (a.ravel() for a in np.meshgrid(k, k))
    inside = (abs(x) < width / 2) & (abs(y) < width / 2)
    q = np.stack([x, y, np.where(inside, -depth, 0.0)], 1)
    g = np.linspace(-CELL / 2, CELL / 2, 9)[1:-1]
    p = np.stack([a.ravel() for a in np.meshgrid(g, g)] + [np.zeros(49)], 1)
    d = evidence.surface_distance(p, q, np.tile(UP, (len(q), 1)), EDGE, evidence.MODEL_LATERAL_EDGES)
    assert d.min() > 0.9 * min(depth, EDGE)


def test_any_number_of_picture_positions_can_be_sampled():
    """A close picture of a patch has more pixels than OpenCV takes in one row."""
    img = np.add.outer(np.arange(50.0), 2 * np.arange(60.0)).astype(np.float32)
    rng = np.random.RandomState(0)
    for n in (0, 1, posed.SAMPLE_ROW, 100_000):
        u, v = rng.uniform(1, 59, n), rng.uniform(1, 49, n)
        assert np.allclose(posed.sample(img, u, v), (v - 0.5) + 2 * (u - 0.5), atol=0.05)  # OpenCV places a position to 1/32 pixel


def test_the_light_map_is_the_correlation_of_what_the_light_terms_leave():
    """Against the direct computation at every shift, with hidden pixels; without light terms it is OpenCV's normalised correlation."""
    import cv2
    rng = np.random.RandomState(3)
    r, n = 4, 21
    G = cv2.GaussianBlur(rng.uniform(0, 1, (n + 2 * r,) * 2).astype(np.float32), (0, 0), 1.0)
    T = cv2.GaussianBlur(rng.uniform(0, 1, (n, n)).astype(np.float32), (0, 0), 1.0)
    N = np.zeros((n, n, 3), np.float32)
    N[:, :9, 0], N[5:, 12:, 1] = 1, 1
    known = np.ones((n, n), bool)
    plain, _ = posed.light_map(T, G, np.zeros((n, n, 3), np.float32), known)
    assert np.allclose(plain, cv2.matchTemplate(G, T, cv2.TM_CCOEFF_NORMED), atol=2e-3)
    known[-4:, 3:15] = False
    cc, _ = posed.light_map(T, G, N, known)
    A = np.c_[np.ones(known.sum()), N[known][:, :2]].astype(float)
    free = lambda x: x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    a = free(T[known].astype(float))
    for dy, dx in ((0, 0), (3, 7), (8, 8), (5, 1)):
        b = free(G[dy:dy + n, dx:dx + n][known].astype(float))
        assert cc[dy, dx] == pytest.approx(float(a @ b / np.sqrt((a @ a) * (b @ b))), abs=2e-3)


def _pattern_rows(contrast, near, bins=6):
    """One cell seen from `bins` directions 20 degrees apart, one registration row per picture, and the cameras."""
    from types import SimpleNamespace
    rows, cams = [], []
    for k in range(bins):
        x = np.zeros((1, 12))
        x[0, [posed.COL.flag, posed.COL.contrast, posed.COL.cos, posed.COL.near]] = 1, contrast, 0.9, near
        a = np.radians(20 * k + 5)
        rows.append(x)
        cams.append(SimpleNamespace(centre=np.array([np.cos(a), np.sin(a), 0.5])))
    return rows, cams


@pytest.mark.parametrize("contrast, near, judged, fails, faint", [
    (0.04, 0.3, True, True, False), (0.04, 0.95, True, False, False),  # a faint print is judged, whether wrong or right
    (0.025, 0.1, False, False, True),  # fainter still: not judged, and said so
    (0.01, 0.1, False, False, False)])  # plain: there is no pattern to judge
def test_a_faint_pattern_is_judged_and_a_fainter_one_is_reported_as_not_judged(contrast, near, judged, fails, faint):
    j, f, _, u = posed.structure_extra(*_pattern_rows(contrast, near), np.zeros(3), np.eye(3), 1)
    assert (bool(j[0]), bool(f[0]), bool(u[0])) == (judged, fails, faint)


def test_the_result_line_names_the_parts_whose_pattern_is_too_faint_to_judge(tmp_path):
    from fab_agent.simasset import check
    entry = lambda share: {"name": "view_extra", "status": "pass", "target": "", "measured": {"faint_pattern": {"contrast": [0.02, 0.03], "share": share, "parts": ["v_lid"]}}}
    line = check._finish(tmp_path, [entry(0.2)], None)["result"]
    assert line.startswith("passed") and "not judged" in line and "v_lid" in line and "20%" in line, line
    assert "not judged" not in check._finish(tmp_path, [entry(0.001)], None)["result"]


def test_the_far_part_of_a_piece_that_the_pictures_cannot_judge_stands():
    """A narrow step 3 T high amid scan surface that lies within the limit is not set aside with it."""
    E, patch, (depth, cams, pictures, bins) = ask(truth=0.0, model=0.0, scan=0.0011, textured=False)
    distance = abs(E.p[:, 2]).copy()
    far = np.zeros(len(E.p), bool)
    far[patch[np.linalg.norm(E.p[patch, :2] - E.p[patch, :2].mean(0), axis=1) < CELL]] = True
    distance[far] = 3 * T
    left, fallen = evidence.settle(E, [patch], distance, T, -1.0, UP, CELL ** 2, depth, cams, pictures, bins, CELL, 1)
    assert set(np.concatenate(left)) == set(np.nonzero(far)[0])
    assert not far[np.concatenate([q for q, _ in fallen])].any()


def test_a_mesh_with_more_triangles_than_pieces_allowed_is_left_uncut(monkeypatch):
    from fab_agent.simasset import scene
    monkeypatch.setattr(scene, "MAX_PIECES", 5)
    n = 10
    v = np.random.RandomState(0).uniform(0, 1, (3 * n, 3))
    colour = scene._Textured.__new__(scene._Textured)
    monkeypatch.setattr(scene, "_textured_part", lambda v, tri, c, counts: (v, tri, counts))
    (_, _, tri, _, counts), = scene._colour_parts([("v_a", v, np.arange(3 * n).reshape(-1, 3), False, colour)])
    assert len(tri) == n and (counts == 1).all()


def test_triangles_are_drawn_the_same_in_blocks(monkeypatch):
    rng = np.random.RandomState(0)
    uvz = np.concatenate([rng.uniform(0, 40, (50, 1, 2)) + rng.uniform(-6, 6, (50, 3, 2)), rng.uniform(1, 2, (50, 3, 1))], -1)
    draw = lambda: [np.concatenate(x) for x in zip(*raster.covered(uvz, np.arange(50), 40, 40))]
    whole = draw()
    monkeypatch.setattr(raster, "CHUNK_TRIANGLES", 7)
    parts = draw()
    a, b = (np.lexsort((x[1], x[0])) for x in (whole, parts))
    assert all(np.allclose(x[a], y[b]) for x, y in zip(whole, parts))


@pytest.mark.parametrize("patterned", [False, True])
def test_a_plain_part_beside_floor_that_no_picture_shows_says_nothing(monkeypatch, patterned):
    """The outline against a background that is not known is no pattern of the model: a plain window gives no vote, a patterned one does."""
    from types import SimpleNamespace
    n = 121
    rng = np.random.RandomState(1)
    import cv2
    noise = cv2.GaussianBlur(rng.uniform(-1, 1, (n, n)).astype(np.float32), (0, 0), 2)
    value = 0.4 + (0.4 * noise if patterned else 0 * noise)
    object_ = np.zeros((n, n), bool)
    object_[:66] = True
    render = np.where(object_, value, 0.8).astype(np.float32)
    gray = np.where(object_, value, 0.8 + 0.6 * noise[::-1]).astype(np.float32)
    floor = SimpleNamespace(background=lambda *a: (render, np.zeros((n, n), bool), ~object_))
    cam = SimpleNamespace(size=(n, n), K=np.array([[1000.0, 0, 60], [0, 1000, 60], [0, 0, 1]]))
    c = SimpleNamespace(pics=[SimpleNamespace(cam=cam, gray=gray, ignore=None)], rend=[(np.ones((n, n)), np.where(object_, 0, -1))], floor=floor,
                        lum=np.zeros(1), cell=0.02, window=0.03, search=0.012, near=0.004, depth_tol=0.01, p=np.zeros((1, 3)), n=np.zeros((1, 3)),
                        face_normals=np.array([[0.0, 0, 1]]))
    monkeypatch.setattr(posed, "_G", c)
    monkeypatch.setattr(posed, "flat_render", lambda *a: (gray, render, object_, object_))
    monkeypatch.setattr(posed, "visible", lambda *a: (np.array([True]), np.array([60.0]), np.array([60.0]), np.array([1.0]), np.array([0.9])))
    row, = posed._register_view(0)
    if patterned:
        assert row[posed.COL.flag] == 1 and row[posed.COL.near] > 0.9 and np.hypot(row[posed.COL.dx], row[posed.COL.dy]) < 0.2
    else:
        assert row[posed.COL.flag] == 0 and row[posed.COL.contrast] < posed.PATTERN_MIN
