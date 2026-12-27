"""Tests of `fab simasset scan` and `sheet` (fab_agent.simasset.capture, frames, markers, marks, coverage, scanner, sheet).

The unit tests need neither COLMAP nor a GPU: capture validation, frame choice, marker detection and scale on rendered pictures of the
printed sheet, the split into two disjoint sets of pictures, the coverage report, the floor, the outline, atomic output and every refusal.
The end-to-end test (marked `slow`) renders a textured object on the sheet with the software renderer, makes a video of it and runs the
whole command; it is skipped without the `scan` environment's COLMAP and an NVIDIA GPU.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fab_agent.simasset import capture, cli, coverage, dispatch, frames, heights, markers, marks, scan as scanmod, scanner, sfm  # noqa: E402


# ---------------------------------------------------------------- capture.json

def write_capture(folder: Path, body: dict, files=("orbit.mp4",)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_bytes(b"x")
    (folder / "capture.json").write_text(json.dumps(body))
    return folder


def problems_of(folder: Path) -> list[str]:
    with pytest.raises(capture.CaptureError) as err:
        capture.load(folder)
    return err.value.problems


def test_capture_markers_is_loaded(tmp_path):
    cap = capture.load(write_capture(tmp_path, {"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6}, "notes": "x"}))
    assert cap.scale_types == ["markers"] and cap.bar_mm == 238.6 and [p.name for p in cap.videos] == ["orbit.mp4"]


def test_capture_marks_is_loaded(tmp_path):
    body = {"videos": ["orbit.mp4"], "photos": ["a.jpg"],
            "scale": {"type": "marks", "marks": [{"photo": "a.jpg", "a": [10, 20], "b": [110, 20], "mm": 25.4, "width_px": 1666}]}}
    cap = capture.load(write_capture(tmp_path, body, ("orbit.mp4", "a.jpg")))
    assert cap.marks[0].mm == 25.4 and cap.marks[0].width_px == 1666 and cap.marks[0].b == (110.0, 20.0)


def test_capture_height_is_loaded_with_its_default_reading(tmp_path):
    cap = capture.load(write_capture(tmp_path, {"videos": ["orbit.mp4"], "scale": {"type": "height", "mm": 142}}))
    assert cap.scale_types == ["height"] and cap.height_mm == 142.0 and cap.height_reading_mm == capture.DEFAULT_HEIGHT_READING_MM
    cap = capture.load(write_capture(tmp_path, {"videos": ["orbit.mp4"], "scale": {"type": "height", "mm": 142, "reading_mm": 0.5}}))
    assert cap.height_reading_mm == 0.5


def test_capture_takes_a_list_of_sources_in_a_fixed_order(tmp_path):
    body = {"videos": ["orbit.mp4"], "photos": ["a.jpg"],
            "scale": [{"type": "height", "mm": 142}, {"type": "markers", "bar_mm": 238.6},
                      {"type": "marks", "marks": [{"photo": "a.jpg", "a": [10, 20], "b": [110, 20], "mm": 25.4}]}]}
    cap = capture.load(write_capture(tmp_path, body, ("orbit.mp4", "a.jpg")))
    assert cap.scale_types == ["markers", "marks", "height"] and cap.bar_mm == 238.6 and cap.height_mm == 142.0 and cap.marks[0].mm == 25.4


@pytest.mark.parametrize("scale, field", [
    ([], "scale: must be a source or a non-empty list"),
    ([{"type": "height", "mm": 142}, {"type": "height", "mm": 143}], "scale[1].type: 'height' is given twice"),
    ([{"type": "markers", "bar_mm": 238.6}, {"type": "height", "mm": -3}], "scale[1].mm"),
    ([{"type": "markers", "bar_mm": 238.6}, {"type": "height"}], "scale[1].mm: is required"),
    ([{"type": "markers", "bar_mm": 238.6}, {"type": "inch", "mm": 3}], "scale[1].type"),
    ({"type": "height", "mm": 142, "reading_mm": 0}, "scale.reading_mm"),
    ({"type": "height", "mm": 142, "bar_mm": 1}, "scale.bar_mm: unknown field"),
    ([{"type": "marks", "marks": [{"photo": "zz.jpg", "a": [1, 2], "b": [3, 4], "mm": 5}]}], "scale[0].marks[0].photo"),
])
def test_capture_names_the_field_of_a_bad_source(tmp_path, scale, field):
    messages = problems_of(write_capture(tmp_path, {"videos": ["orbit.mp4"], "photos": ["a.jpg"], "scale": scale}, ("orbit.mp4", "a.jpg")))
    assert any(field in m for m in messages), messages


@pytest.mark.parametrize("body, field", [
    ({"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6}, "zoom": 3}, "zoom"),
    ({"videos": ["orbit.mp4"]}, "scale"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "markers"}}, "bar_mm"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": -1}}, "scale.bar_mm"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6, "inch": 1}}, "inch"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "tape", "mm": 10}}, "scale.type"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "marks", "marks": []}}, "scale.marks"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "marks", "marks": [{"photo": "a.jpg", "a": [1, 2], "b": [3, 4]}]}}, "mm"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "marks", "marks": [{"photo": "a.jpg", "a": [1], "b": [3, 4], "mm": 5}]}}, "scale.marks[0].a"),
    ({"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 100}}, "scale.bar_mm: 100 mm, but the control bar is 240 mm"),
    ({"videos": ["orbit.mp4"], "scale": [{"type": "height", "mm": 142}, {"type": "markers", "bar_mm": 9.4}]}, "scale[1].bar_mm"),
    ({"videos": "orbit.mp4", "scale": {"type": "markers", "bar_mm": 238.6}}, "videos"),
])
def test_capture_errors_name_the_field(tmp_path, body, field):
    messages = problems_of(write_capture(tmp_path, body, ("orbit.mp4", "a.jpg")))
    assert any(field in m for m in messages), messages


def test_capture_refuses_missing_outside_and_unknown_files(tmp_path):
    base = {"scale": {"type": "markers", "bar_mm": 238.6}}
    assert any("videos[0]" in m and "missing" in m for m in problems_of(write_capture(tmp_path / "a", {**base, "videos": ["gone.mp4"]}, ())))
    outside = tmp_path / "out.mp4"
    outside.write_bytes(b"x")
    assert any("outside the capture folder" in m for m in problems_of(write_capture(tmp_path / "b", {**base, "videos": ["../out.mp4"]}, ())))
    assert any("videos[0]" in m and "not one of" in m for m in problems_of(write_capture(tmp_path / "c", {**base, "videos": ["a.txt"]}, ("a.txt",))))
    assert any("a file is listed once" in m for m in problems_of(write_capture(tmp_path / "d", {**base, "videos": ["orbit.mp4", "orbit.mp4"]})))


def test_capture_needs_a_video_or_many_photos(tmp_path):
    msgs = problems_of(write_capture(tmp_path, {"photos": ["a.jpg"], "scale": {"type": "markers", "bar_mm": 238.6}}, ("a.jpg",)))
    assert any("videos:" in m for m in msgs)


def test_capture_mark_photo_must_be_listed_and_ends_differ(tmp_path):
    body = {"videos": ["orbit.mp4"], "scale": {"type": "marks", "marks": [{"photo": "zz.jpg", "a": [1, 1], "b": [1, 1], "mm": 5}]}}
    msgs = problems_of(write_capture(tmp_path, body))
    assert any("scale.marks[0].photo" in m for m in msgs) and any("same pixel" in m for m in msgs)


def test_capture_missing_and_invalid_json(tmp_path):
    assert problems_of(tmp_path)[0].startswith("capture.json: not found")
    (tmp_path / "capture.json").write_text("{nope")
    assert "not valid JSON" in problems_of(tmp_path)[0]


def test_capture_accepts_a_symlinked_file_inside_the_folder(tmp_path):
    real = tmp_path / "elsewhere.mp4"
    real.write_bytes(b"x")
    cap_dir = tmp_path / "cap"
    cap_dir.mkdir()
    (cap_dir / "orbit.mp4").symlink_to(real)
    (cap_dir / "capture.json").write_text(json.dumps({"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6}}))
    assert capture.load(cap_dir).videos


# ---------------------------------------------------------------- frames

def _moving_thumbs(n, per_frame=2.0):
    base = np.random.RandomState(3).randint(40, 120, (12, 20)).astype(np.float32)
    return np.stack([base + per_frame * i * np.linspace(0, 1, 240).reshape(12, 20) for i in range(n)]).astype(np.float32)


def test_choose_frames_spaces_the_pictures_by_the_path_of_the_camera_and_is_repeatable():
    n = 300
    thumbs = _moving_thumbs(n, 4.0)  # a steady move: the same change between neighbours everywhere
    sharp = np.random.RandomState(1).uniform(1, 2, n)
    kept, _ = frames.choose_frames(sharp, thumbs, 30.0)
    assert len(kept) == frames.FRAMES_PER_VIDEO
    gaps = np.diff(kept)
    assert gaps.min() >= 1 and gaps.max() <= 2 * n / frames.FRAMES_PER_VIDEO + 1
    assert frames.choose_frames(sharp, thumbs, 30.0)[0] == kept
    # a pause adds no pictures: the second half shows one view
    still = np.concatenate([thumbs[:150], np.repeat(thumbs[149:150], 150, axis=0)])
    kept_still, dropped = frames.choose_frames(sharp, still, 30.0)
    assert sum(f >= 150 for f in kept_still) <= 1


def test_choose_frames_takes_the_sharpest_frame_of_each_stretch():
    n = 400
    thumbs = _moving_thumbs(n, 4.0)
    sharp = np.ones(n)
    sharp[1::2] = 5.0
    kept, _ = frames.choose_frames(sharp, thumbs, 30.0)
    assert all(sharp[f] == 5.0 for f in kept)


def test_choose_frames_drops_near_duplicates_and_caps_the_count():
    n = 40
    thumbs = np.zeros((n, 12, 20), np.uint8)
    kept, dropped = frames.choose_frames(np.ones(n), thumbs, 8.0)  # a still camera: all frames identical
    assert len(kept) == 1
    n = 4000
    rng = np.random.RandomState(0)
    thumbs = rng.randint(0, 255, (n, 12, 20)).astype(np.uint8)
    kept, _ = frames.choose_frames(rng.uniform(size=n), thumbs, 30.0)
    assert len(kept) <= frames.FRAMES_PER_VIDEO


def test_target_size_limits_the_long_side_and_keeps_even_sizes():
    assert frames.target_size(1000, 500) == (1000, 500)
    w, h = frames.target_size(4000, 3000)
    assert max(w, h) == frames.MAX_SIDE and w % 2 == 0 and h % 2 == 0
    assert frames.target_size(1080, 1920)[1] == frames.MAX_SIDE - 80 or frames.target_size(1080, 1920) == (1080, 1920)


def test_photo_is_turned_upright_by_its_exif_orientation(tmp_path):
    from PIL import Image
    img = Image.fromarray(np.tile(np.linspace(0, 255, 300).astype(np.uint8), (200, 1)))  # 300 wide, 200 high
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    path = tmp_path / "p.jpg"
    img.convert("RGB").save(path, exif=exif)
    pic = frames.prepare_photo(path, "p.jpg", tmp_path / "out", 0)
    assert isinstance(pic, frames.Picture)
    assert pic.source_size == (200, 300)  # upright: taller than wide
    assert cv2.imread(str(pic.path)).shape[:2] == (300, 200)


def test_unreadable_and_tiny_photos_are_refused_with_a_reason(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"not a picture")
    assert "cannot be read" in frames.prepare_photo(tmp_path / "bad.jpg", "bad.jpg", tmp_path / "o", 0).reason
    cv2.imwrite(str(tmp_path / "tiny.jpg"), np.zeros((50, 60, 3), np.uint8))
    assert "too small" in frames.prepare_photo(tmp_path / "tiny.jpg", "tiny.jpg", tmp_path / "o", 1).reason


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_video_frames_come_out_upright_sharp_and_distinct(tmp_path):
    rng = np.random.RandomState(0)
    base = (rng.rand(120, 160, 3) * 255).astype(np.uint8)
    for i in range(300):  # a texture that moves, and a blurred frame at 20
        img = np.roll(base, i * 3, axis=1)
        if i == 20:
            img = cv2.GaussianBlur(img, (0, 0), 6)
        cv2.imwrite(str(tmp_path / f"f{i:03d}.png"), img)
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(tmp_path / "f%03d.png"), "-pix_fmt", "yuv420p", str(video)], check=True)
    pics, refused = frames.extract_video(video, "v.mp4", tmp_path / "out", 0)
    assert 4 <= len(pics) <= frames.FRAMES_PER_VIDEO and all(p.kind == "video" for p in pics)
    assert 20 not in [p.frame for p in pics]  # the blurred frame is never the sharpest of its stretch
    assert cv2.imread(str(pics[0].path)).shape[:2] == (120, 160)
    pics2, _ = frames.extract_video(video, "v.mp4", tmp_path / "out2", 0)
    assert [p.frame for p in pics2] == [p.frame for p in pics]


# ---------------------------------------------------------------- the marker sheet

@pytest.mark.parametrize("paper", ["a4", "letter"])
def test_sheet_has_distinct_detectable_markers_and_a_pdf(paper):
    img = markers.render_sheet(paper, 8.0)
    found = markers.detect(img)
    assert sorted(found) == sorted(markers.marker_positions(paper))
    px = found[0]
    nominal = markers.marker_corners(paper)[0]
    expected = np.array([[x * 8.0, (markers.PAPERS[paper][1] - y) * 8.0] for x, y, _ in nominal])
    assert np.abs(px - expected).max() < 1.5  # corners are where the layout says, in the ArUco order
    pdf = markers.sheet_pdf(paper)
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF") and b"/MediaBox" in pdf


def test_sheet_markers_do_not_overlap_the_pattern_or_each_other():
    for paper in markers.PAPERS:
        w, h = markers.PAPERS[paper]
        x0, y0, x1, y1 = markers.texture_area(paper)
        boxes = [(x - markers.MARKER_MM / 6, y - markers.MARKER_MM / 6, x + markers.MARKER_MM * 7 / 6, y + markers.MARKER_MM * 7 / 6)
                 for x, y in markers.marker_positions(paper).values()]
        for b in boxes:
            assert b[0] >= 0 and b[1] >= 0 and b[2] <= w and b[3] <= h
            assert b[2] <= x0 or b[0] >= x1 or b[3] <= y0 or b[1] >= y1
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_sheet_command_writes_a_pdf(tmp_path, capsys):
    from fab_agent.simasset import sheet
    out = tmp_path / "x" / "sheet.pdf"
    assert sheet.main(["-o", str(out), "--paper", "letter"]) == 0
    assert out.read_bytes().startswith(b"%PDF")
    with pytest.raises(SystemExit):
        sheet.main(["-o", str(out), "--paper", "a3"])


def look_at(centre, target, up=(0, 0, 1.0)):
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ centre


def render_sheet_view(paper, R, t, K, size, units_per_mm, px_per_mm=8.0):
    """The sheet (z = 0 plane, world units = `units_per_mm` per nominal mm) seen by a pinhole camera: a perspective warp of the sheet picture."""
    sheet = markers.render_sheet(paper, px_per_mm)
    h = sheet.shape[0]
    S = np.array([[1 / px_per_mm * units_per_mm, 0, 0], [0, -1 / px_per_mm * units_per_mm, h / px_per_mm * units_per_mm], [0, 0, 1.0]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    return cv2.warpPerspective(sheet, H, size, flags=cv2.INTER_LINEAR, borderValue=255)


_VIEWS = {}


def _sheet_detections(paper, units_per_mm, n_views):
    key = (paper, units_per_mm, n_views)
    if key not in _VIEWS:
        K = np.array([[1500.0, 0, 800], [0, 1500.0, 600], [0, 0, 1]])
        size = (1600, 1200)
        centre_sheet = np.array([markers.PAPERS[paper][0] / 2, markers.PAPERS[paper][1] / 2, 0.0]) * units_per_mm
        views = []
        for k in range(n_views):
            az = 2 * np.pi * k / n_views + 0.3
            c = centre_sheet + 400 * units_per_mm * np.array([np.cos(az) * 0.7, np.sin(az) * 0.7, 0.8])
            R, t = look_at(c, centre_sheet)
            views.append((R, t, markers.detect(render_sheet_view(paper, R, t, K, size, units_per_mm))))
        _VIEWS[key] = (K, views)
    return _VIEWS[key]


def triangulated_corners(paper, units_per_mm, noise_px=0.0, seed=0, n_views=8):
    """Corners triangulated from the detected corners of a rendered sheet, each moved by `noise_px` of Gaussian noise;
    returns (corners by marker id, rms reprojection px, median marker side px)."""
    rng = np.random.RandomState(seed)
    K, views = _sheet_detections(paper, units_per_mm, n_views)
    obs: dict[tuple[int, int], list] = {}
    sides = []
    for R, t, found in views:
        for mid, px in found.items():
            px = px + rng.normal(0, noise_px, px.shape)
            xn = (px - K[:2, 2]) / K[0, 0]
            sides.append(np.mean([np.linalg.norm(px[i] - px[(i + 1) % 4]) for i in range(4)]))
            for i in range(4):
                obs.setdefault((mid, i), []).append((R, t, xn[i]))
    corners, rms = {}, []
    for mid in sorted({m for m, _ in obs}):
        pts = [markers.triangulate(obs[(mid, i)], 1500.0) for i in range(4)]
        if all(p is not None for p in pts):
            corners[mid] = np.array([p[0] for p in pts])
            rms += [p[1] for p in pts]
    return corners, float(np.sqrt(np.mean(np.square(rms)))), float(np.median(sides))


@pytest.mark.parametrize("bar_mm", [240.0, 233.1])
def test_scale_from_markers_recovers_the_true_scale_within_its_uncertainty(bar_mm):
    units_per_mm = 0.01 * (bar_mm / markers.BAR_MM)  # world units per nominal millimetre of a sheet printed at bar_mm / BAR_MM of its size
    corners, px_rms, side_px = triangulated_corners("a4", units_per_mm, noise_px=0.3)
    result = markers.scale_from_markers("a4", corners, bar_mm, px_rms, side_px)
    true_m_per_unit = (1 / units_per_mm) * (bar_mm / markers.BAR_MM) / 1000.0
    err = abs(result.m_per_unit / true_m_per_unit - 1)
    assert err < result.relative_uncertainty, (err, result.relative_uncertainty)
    assert 0.001 < result.relative_uncertainty < 0.03
    assert len(result.markers_used) == 16


def test_scale_uncertainty_grows_with_corner_noise_and_markers_are_needed():
    corners, px_rms, side_px = triangulated_corners("a4", 0.01, noise_px=0.2)
    low = markers.scale_from_markers("a4", corners, 240.0, px_rms, side_px)
    corners_n, px_rms_n, side_px_n = triangulated_corners("a4", 0.01, noise_px=1.5, seed=1)
    high = markers.scale_from_markers("a4", corners_n, 240.0, px_rms_n, side_px_n)
    assert high.relative_uncertainty > low.relative_uncertainty
    with pytest.raises(markers.MarkerError, match="3 are needed"):
        markers.scale_from_markers("a4", {0: corners[0], 1: corners[1]}, 100.0, 0.1, 100.0)


def test_triangulation_refuses_parallel_rays_and_drops_an_outlier():
    X = np.array([0.1, 0.2, 5.0])
    views = []
    for c in ([-1.0, 0, 0], [0, 1.0, 0], [1.0, 0.5, 0], [0.4, -1, 0]):
        R, t = np.eye(3), -np.array(c)
        xc = R @ X + t
        views.append((R, t, xc[:2] / xc[2]))
    point, rms, n = markers.triangulate(views, 1000.0)
    assert np.allclose(point, X, atol=1e-6) and n == 4
    views.append((np.eye(3), np.zeros(3), np.array([0.5, 0.5])))  # one view that sees something else
    point, rms, n = markers.triangulate(views, 1000.0)
    assert n == 4 and np.allclose(point, X, atol=1e-6)
    close = [(np.eye(3), -np.array([x, 0, 0.0]), (X + [-x, 0, 0])[:2] / X[2]) for x in (0, 1e-4, 2e-4)]
    assert markers.triangulate(close, 1000.0) is None


# ---------------------------------------------------------------- tape marks

def plane_scene(depth=3.0, tilt_deg=40.0, noise=0.0, spacing=0.004, seed=0):
    """A tilted plane in front of a camera at the origin looking along +z, sampled densely; returns points in camera coordinates."""
    rng = np.random.RandomState(seed)
    u, v = np.meshgrid(np.arange(-1.2, 1.2, spacing), np.arange(-1.2, 1.2, spacing))
    n = np.array([0, np.sin(np.radians(tilt_deg)), -np.cos(np.radians(tilt_deg))])
    e1 = np.array([1.0, 0, 0])
    e2 = np.cross(n, e1)
    pts = np.array([0, 0, depth]) + u.reshape(-1, 1) * e1 + v.reshape(-1, 1) * e2
    return pts + rng.normal(0, noise, pts.shape) * n


def mark_rays(pts_a, pts_b, f=1400.0):
    return pts_a[:2] / pts_a[2], pts_b[:2] / pts_b[2]


def test_mark_scale_on_a_tilted_surface_within_its_uncertainty():
    cloud_a = plane_scene(noise=0.0015, seed=1)
    cloud_b = plane_scene(noise=0.0015, seed=2)
    f = 1400.0
    # two ends 0.5 units apart on the plane (true length 0.5 units, stated as 50 mm: 0.1 m per unit... here 0.05 m / 0.5 = 0.1)
    n = np.array([0, np.sin(np.radians(40)), -np.cos(np.radians(40))])
    e2 = np.cross(n, [1.0, 0, 0])
    a = np.array([0, 0, 3.0]) - 0.15 * np.array([1.0, 0, 0]) + 0.1 * e2
    b = a + 0.5 * np.array([1.0, 0, 0])
    est = marks.estimate(50.0, mark_rays(a, b), f, (cloud_a, cloud_b), 2000.0, np.random.RandomState(0))
    assert abs(est.m_per_unit / 0.1 - 1) < 2 * est.relative_uncertainty
    assert est.relative_uncertainty < 0.05


def test_one_mark_is_less_certain_than_three_and_a_missing_surface_is_refused():
    cloud_a, cloud_b = plane_scene(noise=0.002, seed=3), plane_scene(noise=0.002, seed=4)
    f = 1400.0
    ests = []
    n = np.array([0, np.sin(np.radians(40)), -np.cos(np.radians(40))])
    e2 = np.cross(n, [1.0, 0, 0])
    for k, dx in enumerate((-0.4, 0.0, 0.4)):
        a = np.array([dx, 0.0, 3.0]) + 0.1 * (k - 1) * e2
        b = a + np.array([0.3, 0, 0])
        ests.append(marks.estimate(30.0, mark_rays(a, b), f, (cloud_a, cloud_b), 2000.0, np.random.RandomState(k)))
    _, one, _ = marks.combine(ests[:1])
    _, three, _ = marks.combine(ests)
    assert one > three
    far = np.array([[5.0, 5.0], [5.3, 5.0]])
    with pytest.raises(marks.MarkError, match="no surface"):
        marks.estimate(30.0, (far[0], far[1]), f, (cloud_a, cloud_b), 2000.0, np.random.RandomState(0))


# ---------------------------------------------------------------- split and coverage

def ring_cameras(n_per_ring=24, elevations=(15, 40, 65), distance=3.0, azimuths=None):
    cams = []
    for r, e in enumerate(elevations):
        for k in range(n_per_ring):
            a = np.radians(360.0 * k / n_per_ring + 7 * r if azimuths is None else azimuths[k])
            centre = distance * np.array([np.cos(np.radians(e)) * np.cos(a), np.cos(np.radians(e)) * np.sin(a), np.sin(np.radians(e))])
            R, t = look_at(centre, np.zeros(3))
            cams.append(coverage.Camera(f"c{r}_{k:02d}", centre, R[2], R[1]))
    return cams


def test_split_is_disjoint_complete_and_covers_all_sides():
    cams = ring_cameras()
    up = coverage.up_from_cameras(cams)
    assert np.allclose(up, [0, 0, 1], atol=0.2)
    az, el = coverage.directions(cams, np.zeros(3), np.array([0, 0, 1.0]))
    a, b, held = coverage.split(cams, az, el)
    assert not (set(a) & set(b)) and not (set(a) & set(held)) and not (set(b) & set(held))
    assert set(a) | set(b) | set(held) == {c.name for c in cams}
    assert abs(len(a) - len(b)) <= coverage.ELEVATION_BANDS and len(held) >= coverage.MIN_HELD_OUT
    index = {c.name: i for i, c in enumerate(cams)}
    for names in (a, b):
        for sector in range(6):  # every 60 degree sector of azimuth has pictures from each scan
            assert any(sector * 60 <= (az[index[n]] % 360) < (sector + 1) * 60 for n in names)
        assert {int(el[index[n]] // 25) for n in names} >= {0, 1, 2}  # at every height
    a2, b2, h2 = coverage.split(cams, az, el)
    assert (a, b, held) == (a2, b2, h2)  # the same pictures give the same split


def test_split_leaves_out_excluded_pictures_from_the_held_out_set():
    cams = ring_cameras()
    az, el = coverage.directions(cams, np.zeros(3), np.array([0, 0, 1.0]))
    _, _, held = coverage.split(cams, az, el)
    _, _, held2 = coverage.split(cams, az, el, excluded=set(held))
    assert not set(held) & set(held2)


def test_coverage_names_the_directions_without_a_picture():
    full = ring_cameras()
    az, el = coverage.directions(full, np.zeros(3), np.array([0, 0, 1.0]))
    regions, share = coverage.gaps(az, el, float(az[0]))
    assert regions == [] and share == 0.0
    half = ring_cameras(azimuths=np.linspace(-80, 80, 24))  # nothing from the back
    az, el = coverage.directions(half, np.zeros(3), np.array([0, 0, 1.0]))
    regions, share = coverage.gaps(az, el, float(az[np.argmin(np.abs(az))]))
    assert 0.2 < share < 0.7 and regions
    assert any("opposite" in r["words"] for r in regions)
    low = ring_cameras(elevations=(50, 70))  # nothing at floor level
    az, el = coverage.directions(low, np.zeros(3), np.array([0, 0, 1.0]))
    regions, _ = coverage.gaps(az, el, float(az[0]))
    assert any("floor level" in r["words"] for r in regions)


# ---------------------------------------------------------------- floor, outline, scan difference

def test_floor_is_the_largest_plane_facing_the_cameras_and_pointing_up():
    rng = np.random.RandomState(0)
    floor = np.column_stack([rng.uniform(-2, 2, 6000), rng.uniform(-2, 2, 6000), rng.normal(0.3, 0.002, 6000)])
    wall = np.column_stack([rng.uniform(-2, 2, 3000), np.full(3000, 2.0), rng.uniform(0.3, 2, 3000)])
    obj = rng.normal(0, 0.15, (1500, 3)) + [0, 0, 0.8]
    n, d, inl = scanner.fit_floor(np.concatenate([floor, wall, obj]), np.array([0.05, 0.0, 1.0]) / np.linalg.norm([0.05, 0, 1]), 3.0, np.random.RandomState(0))
    assert n[2] > 0.999 and abs(d - 0.3) < 0.004 and inl > 5000
    n2, d2, _ = scanner.fit_floor(np.concatenate([floor, wall, obj]), np.array([0.05, 0.0, 1.0]), 3.0, np.random.RandomState(0))
    assert np.allclose(n, n2) and d == d2


def test_floor_refused_when_no_plane_faces_up():
    rng = np.random.RandomState(0)
    wall = np.column_stack([rng.uniform(-2, 2, 3000), np.full(3000, 2.0), rng.uniform(0.3, 2, 3000)])
    with pytest.raises(scanner.ScanFailed, match="no floor plane"):
        scanner.fit_floor(wall, np.array([0, 0, 1.0]), 3.0, np.random.RandomState(0))


def sphere_shell(radius=0.1, n=20000, seed=0, skip_cap_deg=0.0):
    rng = np.random.RandomState(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if skip_cap_deg:
        v = v[np.degrees(np.arccos(np.clip(v[:, 2], -1, 1))) > skip_cap_deg]
    return v * radius


def test_silhouette_without_depth_is_small_for_a_full_surface_and_large_for_a_patch_without_points():
    sp = scanmod.spacing(sphere_shell())
    K = np.array([[900.0, 0, 400], [0, 900.0, 300], [0, 0, 1]])
    views = []
    for az in (0, 90, 180, 270):
        R, t = look_at(0.5 * np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.4]), np.zeros(3))
        views.append(SimpleNamespace(K=K, R=R, t=t))
    shell = sphere_shell()
    normals = shell / np.linalg.norm(shell, axis=1, keepdims=True)
    full, worst, n = scanner.silhouette_without_depth(shell, normals, sp, views)
    cap = np.degrees(np.arccos(shell[:, 0] / np.linalg.norm(shell, axis=1))) > 45  # no points within 45 degrees of +x
    holey, worst_holey, _ = scanner.silhouette_without_depth(shell[cap], normals[cap], sp, views)
    under = shell[:, 2] > -0.02  # the underside rests on the floor and is not seen from above
    far_side_only, _, _ = scanner.silhouette_without_depth(shell[under], normals[under], sp, views)
    assert full < 0.03 and n == 4 and worst_holey > 0.2 and holey > full + 0.05 and far_side_only < 0.05

def test_scan_difference_measures_along_the_normals_and_ignores_far_points():
    xs, ys = np.meshgrid(np.arange(0, 0.2, 0.004), np.arange(0, 0.2, 0.004))
    b = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    nb = np.tile([0, 0, 1.0], (len(b), 1))
    a = b + [0.0005, 0.0003, 0.002]
    d = scanner.scan_difference(a, b, nb, 0.004)
    assert np.allclose(np.median(d), 0.002, atol=1e-6) and len(d) == len(a)
    far = np.vstack([a, [[0.5, 0.5, 0.0]]])
    assert len(scanner.scan_difference(far, b, nb, 0.004)) == len(a)


# ---------------------------------------------------------------- refusals and atomic output

def valid_capture(tmp_path) -> Path:
    return write_capture(tmp_path / "cap", {"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6}})


def test_scan_refuses_before_any_work_without_colmap_or_gpu(tmp_path, monkeypatch, capsys):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"
    monkeypatch.setattr(sfm, "colmap_binary", lambda: None)
    assert scanner.run(cap, asset) == 2
    assert "pixi install -e scan" in capsys.readouterr().err and not asset.exists()
    monkeypatch.setattr(sfm, "colmap_binary", lambda: "/bin/true")
    monkeypatch.setattr(scanner, "gpu_present", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/" + name)
    assert scanner.run(cap, asset) == 2
    assert "no NVIDIA GPU" in capsys.readouterr().err and not asset.exists()


def test_scan_refuses_a_bad_capture_naming_the_field(tmp_path, capsys):
    cap = write_capture(tmp_path / "cap", {"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 0}})
    assert scanner.run(cap, tmp_path / "asset") == 2
    assert "scale.bar_mm" in capsys.readouterr().err


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(scanner, "preflight", lambda needs_video: None)


def fake_pipeline(content: str = "ok"):
    def pipeline(cap, work, stage, rep):
        (stage / "views" / "views.json").write_text(content)
        rep.data["pictures"] = {"registered": 1}
    return pipeline


def test_scan_does_not_overwrite_views_without_force_and_replaces_with_it(tmp_path, monkeypatch, ready, capsys):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"
    (asset / "views").mkdir(parents=True)
    (asset / "views" / "views.json").write_text("old")
    monkeypatch.setattr(scanner, "_pipeline", fake_pipeline("new"))
    assert scanner.run(cap, asset) == 2
    assert (asset / "views" / "views.json").read_text() == "old" and "--force" in capsys.readouterr().err
    monkeypatch.setattr(scanner, "summarise", lambda rep: ["summary"])
    assert scanner.run(cap, asset, force=True) == 0
    assert (asset / "views" / "views.json").read_text() == "new" and (asset / "views" / scanner.REPORT).is_file()
    assert not (asset / scanner.STAGE).exists() and not (asset / scanner.WORK).exists() and not (asset / ".views-old").exists()


def test_a_failed_scan_leaves_no_views_and_writes_the_reasons(tmp_path, monkeypatch, ready, capsys):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"

    def failing(cap, work, stage, rep):
        (stage / "views" / "views.json").write_text("half")
        raise scanner.ScanFailed(["only 3 pictures were placed: film again slower"])
    monkeypatch.setattr(scanner, "_pipeline", failing)
    assert scanner.run(cap, asset) == 1
    assert not (asset / "views").exists() and not (asset / scanner.STAGE).exists() and not (asset / scanner.WORK).exists()
    report = json.loads((asset / scanner.REPORT).read_text())
    assert report["result"] == "not usable" and "film again slower" in report["reasons"][0]
    assert "film again slower" in capsys.readouterr().out


def test_a_failed_forced_scan_keeps_the_old_views(tmp_path, monkeypatch, ready):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"
    (asset / "views").mkdir(parents=True)
    (asset / "views" / "views.json").write_text("old")
    monkeypatch.setattr(scanner, "_pipeline", lambda *a: (_ for _ in ()).throw(sfm.ColmapError("colmap mapper failed")))
    assert scanner.run(cap, asset, force=True) == 1
    assert (asset / "views" / "views.json").read_text() == "old"


def test_cli_says_plainly_when_the_scan_environment_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(dispatch, "scan_python_command", lambda: None)
    assert cli.main(["scan", "a", "b"]) == 2
    assert "pixi install -e scan" in capsys.readouterr().err
    assert cli.main(["sheet", "-o", "x.pdf"]) == 2


def test_the_two_scans_of_a_view_set_report_the_pictures_they_share():
    from fab_agent.simasset import views
    pts, nrm = np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]])

    def view_set(a, b):
        return views.ViewSet(Path("."), 1.0, 0.0, "", None, [], [views.Scan(pts, nrm, a), views.Scan(pts, nrm, b)], None)
    assert view_set(["v0", "v1"], ["v1", "v2"]).shared_views == ["v1"]
    assert view_set(["v0", "v1"], ["v2", "v3"]).shared_views == []
    assert views.ViewSet(Path("."), 1.0, 0.0, "", None, [], [views.Scan(pts, nrm, ["v0"])], None).shared_views == []


# ---------------------------------------------------------------- scale from the height

def _plane_points(rng, lo, hi, axis, value, density):
    free = [i for i in range(3) if i != axis]
    n = int((hi[free[0]] - lo[free[0]]) * (hi[free[1]] - lo[free[1]]) * density)
    p = np.zeros((n, 3))
    p[:, free[0]] = rng.uniform(lo[free[0]], hi[free[0]], n)
    p[:, free[1]] = rng.uniform(lo[free[1]], hi[free[1]], n)
    p[:, axis] = value
    return p


def _box_points(rng, lo, hi, density):
    faces = [_plane_points(rng, lo, hi, 2, hi[2], density)]
    for axis in (0, 1):
        faces += [_plane_points(rng, lo, hi, axis, lo[axis], density), _plane_points(rng, lo, hi, axis, hi[axis], density)]
    return np.concatenate(faces)


def _cylinder_points(rng, cx, cy, radius, z0, z1, density):
    n_side, n_cap = int(2 * np.pi * radius * (z1 - z0) * density), int(np.pi * radius ** 2 * density)
    a = rng.uniform(0, 2 * np.pi, n_side)
    side = np.column_stack([cx + radius * np.cos(a), cy + radius * np.sin(a), rng.uniform(z0, z1, n_side)])
    r, b = radius * np.sqrt(rng.rand(n_cap)), rng.uniform(0, 2 * np.pi, n_cap)
    return np.concatenate([side, np.column_stack([cx + r * np.cos(b), cy + r * np.sin(b), np.full(n_cap, z1)])])


def _dome_points(rng, base_radius, height, density):
    big_r = (base_radius ** 2 + height ** 2) / (2 * height)
    n = int(2 * np.pi * big_r * height * density)
    z = (big_r - height) + rng.rand(n) * height  # equal areas lie in equal slices of height
    phi = rng.uniform(0, 2 * np.pi, n)
    rho = np.sqrt(big_r ** 2 - z ** 2)
    return np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z - (big_r - height)])


def top_shape(kind: str, rng, density: float):
    """(points of the object's surface in metres standing on z = 0, the true height of its highest surface)."""
    if kind == "flat":
        return _box_points(rng, (-0.03, -0.02, 0.0), (0.03, 0.02, 0.030), density), 0.030
    if kind == "dome":
        return _dome_points(rng, 0.04, 0.030, density), 0.030
    base = _box_points(rng, (-0.012, -0.008, 0.0), (0.012, 0.008, 0.025), density)
    radius = {"knob": 0.0015, "pin": 0.0008}[kind]  # a knob 3 mm and a pin 1.6 mm wide, both 6 mm tall
    return np.concatenate([base, _cylinder_points(rng, 0.005, 0.0, radius, 0.025, 0.031, density)]), 0.031


def two_scans(kind: str, seed: int, spacing=None, sigma=0.00015, strays=0):
    """Two half scans of one shape: each keeps half of the surface points with its own noise, and `strays` points that float up to 2 cm above it."""
    rng = np.random.RandomState(seed)
    spacing = spacing or (0.0005 if kind in ("knob", "pin") else 0.0008)  # a knob and a pin are small: finer points, on a smaller body
    surface, top = top_shape(kind, rng, 1.0 / spacing ** 2)
    halves = []
    for half in range(2):
        r = np.random.RandomState(1000 + 7 * seed + half)
        p = surface[r.rand(len(surface)) < 0.5]
        p = p + r.normal(0, sigma, p.shape)
        if strays:
            p = np.concatenate([p, np.column_stack([r.uniform(-0.03, 0.03, strays), r.uniform(-0.02, 0.02, strays), top + r.uniform(0.002, 0.02, strays)])])
        halves.append(p)
    return halves, top


def top_of(halves, **kw):
    a, b = halves
    return heights.top_of_scans(a, a[:, 2], b, b[:, 2], max(scanmod.spacing(a), scanmod.spacing(b)), scanmod.spacing)


@pytest.mark.parametrize("kind, spacings", [("flat", 0.4), ("dome", 0.3), ("knob", 0.6), ("pin", 1.0)])
def test_the_top_is_the_highest_surface_not_a_percentile_and_not_a_stray_point(kind, spacings):
    """A flat top, a dome, a 3 mm knob and a 1.6 mm pin, with and without 40 stray points floating up to 2 cm above: the top is within a fraction of a point spacing (a thing narrower than the patch reads lower, by up to about one)."""
    for strays in (0, 40):
        for seed in range(3):
            halves, true_top = two_scans(kind, seed, strays=strays)
            top = top_of(halves)
            err = (0.5 * (top.height_a_m + top.height_b_m) - true_top) * 1000
            assert abs(err) < spacings * top.spacing_m * 1000, (kind, strays, seed, err, top.spacing_m)
            assert abs(top.height_a_m - top.height_b_m) < top.spacing_m  # the halves agree to within a spacing
    # a 99th percentile of the heights would have cut the knob
    halves, true_top = two_scans("knob", 0)
    assert np.percentile(np.concatenate([h[:, 2] for h in halves]), 99) < true_top - 0.0008


def test_the_top_is_refused_when_no_surface_supports_it():
    """The highest points of both scans are single points, none with neighbours in both halves."""
    rng = np.random.RandomState(0)
    a = rng.uniform(-0.03, 0.03, (3000, 3)) * np.array([1, 1, 0.0])
    b = a + rng.normal(0, 0.00005, a.shape)
    a, b = a[:2500], b[:2500]
    a[:5, 2], b[:5, 2] = 0.05, 0.05 + 0.0001  # five points float 5 cm up, spread apart
    a[:5, 0] = np.linspace(-0.03, 0.03, 5)
    b[:5, 0] = a[:5, 0] + 0.02
    top = heights.top_of_scans(a, a[:, 2], b, b[:, 2], 0.0006)
    assert top.height_a_m < 0.001  # the floating points are not the top; the flat sheet of the scans is
    with pytest.raises(heights.HeightError, match="supported"):
        heights.top_of_scans(a[:5], a[:5, 2], b[:5], b[:5, 2], 0.0006)


def test_height_uncertainty_follows_the_reading_the_difference_between_the_scans_and_the_spacing():
    halves, true_top = two_scans("flat", 1)
    top = top_of(halves)
    base = heights.estimate(true_top * 1000, 1.0, top, 0.00015)
    assert heights.estimate(true_top * 1000, 3.0, top, 0.00015).relative_uncertainty > 2 * base.relative_uncertainty
    off = heights.Top(top.height_a_m, top.height_b_m + 0.002, top.seed, top.patch_points, top.spacing_m, top.candidates)
    assert heights.estimate(true_top * 1000, 1.0, off, 0.00015).terms["difference_between_scans"] > 10 * base.terms["difference_between_scans"]
    coarse = heights.Top(top.height_a_m, top.height_b_m, top.seed, top.patch_points, 4 * top.spacing_m, top.candidates)
    assert heights.estimate(true_top * 1000, 1.0, coarse, 0.00015).terms["spacing_at_top"] == pytest.approx(4 * base.terms["spacing_at_top"])
    assert base.relative_uncertainty == pytest.approx(2 * np.sqrt(sum(v * v for v in base.terms.values())))
    with pytest.raises(heights.HeightError):
        heights.estimate(30.0, 1.0, heights.Top(-0.001, -0.001, top.seed, (5, 5), 0.0005, 1), 0.0001)


@pytest.mark.parametrize("kind", ["flat", "dome", "knob", "pin"])
def test_stated_height_scale_uncertainty_covers_the_true_scale_at_its_confidence(kind):
    """Twenty draws per shape: the scans' noise, their points and the person's reading (1 mm, one standard deviation) differ; the true scale lies inside the stated interval in at least 90 %."""
    rng = np.random.RandomState(3)
    inside, widths = 0, []
    for seed in range(20):
        halves, true_top = two_scans(kind, seed, strays=20)
        top = top_of(halves)
        est = heights.estimate(true_top * 1000 + rng.normal(0, capture.DEFAULT_HEIGHT_READING_MM), capture.DEFAULT_HEIGHT_READING_MM, top, 0.00015)
        inside += abs(est.factor - 1) < est.relative_uncertainty
        widths.append(est.relative_uncertainty)
    assert inside >= 18, inside
    assert 0.02 < np.median(widths) < 0.12  # a 3 cm object read to a millimetre cannot be better than a few percent


def test_scan_noise_alone_stays_inside_the_scan_terms_of_the_height_uncertainty():
    """With a perfect reading the interval is made of the scan's own terms: they still cover the error on every shape."""
    for kind in ("flat", "dome", "knob", "pin"):
        for seed in range(5):
            halves, true_top = two_scans(kind, seed, strays=20)
            est = heights.estimate(true_top * 1000, 0.001, top_of(halves), 0.00015)
            assert abs(est.factor - 1) < est.relative_uncertainty, (kind, seed, est.factor, est.relative_uncertainty)


def height_scene(unit_m: float, seed: int, spacing=0.0015):
    """Two half scans of a body with a knob on a textured floor, in scan units of `unit_m` metres (the scale the scan does not know)."""
    halves = []
    for half in range(2):
        r = np.random.RandomState(100 + seed * 3 + half)
        floor = _plane_points(r, (-0.25, -0.25, 0), (0.25, 0.25, 0), 2, 0.0, 1.0 / spacing ** 2)
        body = np.concatenate([_box_points(r, (-0.04, -0.03, 0.0), (0.04, 0.03, 0.045), 1.0 / (spacing / 2) ** 2),
                               _cylinder_points(r, 0.01, 0.0, 0.004, 0.045, 0.060, 1.0 / (spacing / 2) ** 2)])
        under = (np.abs(floor[:, 0]) < 0.04) & (np.abs(floor[:, 1]) < 0.03)
        p = np.concatenate([floor[~under], body])
        halves.append((p + r.normal(0, 0.0001, p.shape)) / unit_m)
    return halves


@pytest.mark.parametrize("unit_m, first_m", [(0.05, 0.5), (0.05, 5.0), (2.0, 0.5)])
def test_scale_from_height_settles_from_any_first_guess(monkeypatch, unit_m, first_m):
    """The scan knows no unit: whatever the first guess of the scale, the iteration lands on the same scale, within its stated uncertainty of the true one."""
    a, b = height_scene(unit_m, 0)
    monkeypatch.setattr(scanner, "HEIGHT_FIRST_DISTANCE_M", first_m)
    cap = SimpleNamespace(height_mm=60.0, height_reading_mm=1.0)
    look = np.array([0.0, 0.0, 0.03]) / unit_m
    m, unc, info = scanner.scale_from_height(cap, a, b, np.array([0.0, 0.0, 1.0]), 0.0, look, 0.4 / unit_m)
    assert abs(m / unit_m - 1) < unc, (m, unit_m, unc)
    assert abs(m / unit_m - 1) < 0.01  # the scene's own noise is far below the stated millimetre
    assert info["iterations"] <= scanner.HEIGHT_ITERATIONS and set(info["terms_1sigma"]) >= {"reading", "difference_between_scans", "floor_noise", "spacing_at_top"}


def test_a_mistyped_height_gives_a_scale_that_another_source_then_contradicts():
    a, b = height_scene(0.05, 0)
    cap = SimpleNamespace(height_mm=180.0, height_reading_mm=1.0, bar_mm=238.6, marks=[])  # the object is 60 mm tall
    look = np.array([0.0, 0.0, 0.03]) / 0.05
    m, unc, info = scanner.scale_from_height(cap, a, b, np.array([0.0, 0.0, 1.0]), 0.0, look, 0.4 / 0.05, first_m=0.05)
    assert m == pytest.approx(0.15, rel=0.02)
    with pytest.raises(scanner.ScanFailed, match="disagree") as err:
        scanner.reconcile(_sources(markers=(0.05, 0.01), height=(m, unc)), cap)
    assert "50.000 mm per unit" in err.value.reasons[0] and "180" in err.value.reasons[0]


def test_scale_from_height_fails_plainly_when_the_scan_has_no_object():
    a, b = height_scene(0.05, 0)
    flat = [p[p[:, 2] * 0.05 < 0.0005] for p in (a, b)]  # only the floor
    cap = SimpleNamespace(height_mm=60.0, height_reading_mm=1.0)
    with pytest.raises(scanner.ScanFailed, match="no object was found"):
        scanner.scale_from_height(cap, flat[0], flat[1], np.array([0.0, 0.0, 1.0]), 0.0, np.array([0.0, 0.0, 0.6]), 8.0)


# ---------------------------------------------------------------- several sources of scale

def _sources(**m):
    return {k: (v[0], v[1], {}) for k, v in m.items()}


def test_sources_that_agree_are_combined_and_never_stated_tighter_than_half_the_best():
    cap = SimpleNamespace(bar_mm=238.6, height_mm=142.0, marks=[])
    m, unc, info = scanner.reconcile(_sources(markers=(0.0886, 0.012), height=(0.0889, 0.030)), cap)
    assert 0.0886 < m < 0.0889 and abs(m - 0.0886) < abs(m - 0.0889)  # the more certain source weighs more
    assert scanner.COMBINED_FLOOR * 0.012 <= unc <= 0.012 and info["combined_from"] == ["markers", "height"]
    m, unc, info = scanner.reconcile(_sources(markers=(0.0886, 0.012), height=(0.0886, 0.012)), cap)
    assert unc == pytest.approx(0.012 / np.sqrt(2) * 1.0) or unc == pytest.approx(scanner.COMBINED_FLOOR * 0.012)
    assert scanner.reconcile(_sources(height=(0.0889, 0.03)), cap)[:2] == (0.0889, 0.03)


def test_sources_that_disagree_fail_naming_both_values():
    cap = SimpleNamespace(bar_mm=238.6, height_mm=412.0, marks=[])  # a mistyped height
    with pytest.raises(scanner.ScanFailed) as err:
        scanner.reconcile(_sources(markers=(0.0886, 0.012), height=(0.0889 * 2.9, 0.03)), cap)
    text = err.value.reasons[0]
    assert "disagree" in text and "88.600 mm per unit" in text and "257.810 mm per unit" in text and "412" in text and "238.6" in text


def test_sources_just_inside_their_combined_uncertainty_are_accepted():
    cap = SimpleNamespace(bar_mm=238.6, height_mm=142.0, marks=[])
    inside = float(np.exp(0.9 * np.hypot(0.02, 0.03)))
    scanner.reconcile(_sources(markers=(0.0886, 0.02), height=(0.0886 * inside, 0.03)), cap)
    outside = float(np.exp(1.1 * np.hypot(0.02, 0.03)))
    with pytest.raises(scanner.ScanFailed):
        scanner.reconcile(_sources(markers=(0.0886, 0.02), height=(0.0886 * outside, 0.03)), cap)


# ---------------------------------------------------------------- end to end

def _cuda_colmap() -> bool:
    return sfm.colmap_binary() is not None and scanner.gpu_present() is not None and "with CUDA" in subprocess.run(
        [sfm.colmap_binary(), "version"], capture_output=True, text=True).stdout + subprocess.run([sfm.colmap_binary(), "version"], capture_output=True, text=True).stderr


@pytest.mark.slow
@pytest.mark.skipif(not _cuda_colmap() or shutil.which("ffmpeg") is None, reason="needs COLMAP with CUDA, an NVIDIA GPU and ffmpeg (pixi environment `scan`)")
def test_end_to_end_on_a_rendered_object(tmp_path):
    from scan_fixture import make_capture
    from fab_agent.simasset import views as viewsmod
    cap, truth = make_capture(tmp_path / "cap")
    asset = tmp_path / "asset"
    assert scanner.run(cap, asset) == 0
    vs = viewsmod.load(asset)
    assert vs.problems == [] and vs.scan is not None and len(vs.scans) == 2 and not vs.shared_views
    report = json.loads((asset / "views" / scanner.REPORT).read_text())
    assert report["result"] == "usable" and report["split"]["held_out"]
    # cameras: pairwise distances between camera centres against the true ones give the scale
    centres = {v.id: -v.R.T @ v.t for v in vs.views}
    ids = sorted(centres)
    ratios = []
    for i in range(0, len(ids) - 1):
        for j in range(i + 1, len(ids)):
            fi, fj = int(ids[i].split("_")[1]), int(ids[j].split("_")[1])
            true = np.linalg.norm(truth["centres_m"][fi] - truth["centres_m"][fj])
            ratios.append(true / np.linalg.norm(centres[ids[i]] - centres[ids[j]]))
    assert abs(vs.m_per_unit / float(np.median(ratios)) - 1) < vs.scale_uncertainty
    # the object cluster against the fixture's own mesh, in the truth frame found from the camera centres
    from scan_fixture import object_mesh
    from scipy.spatial import cKDTree
    from fab_agent.simasset import scan as scanmod
    ids_f = [int(i.split("_")[1]) for i in ids]
    s_, R_, t_, _ = markers.fit_similarity(np.array([centres[i] for i in ids]), truth["centres_m"][ids_f])
    ov, ot = object_mesh()
    rng = np.random.RandomState(0)
    tri = ov[ot]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(ot), 100000, p=area / area.sum())
    u = rng.rand(100000, 2)
    flip = u.sum(axis=1) > 1
    u[flip] = 1 - u[flip]
    surface = tri[pick, 0] + u[:, :1] * (tri[pick, 1] - tri[pick, 0]) + u[:, 1:] * (tri[pick, 2] - tri[pick, 0])
    d = cKDTree(surface).query(s_ * (vs.scan.points / vs.m_per_unit) @ R_.T + t_)[0]
    assert np.percentile(d, 50) < 0.002 and np.percentile(d, 95) < 0.003  # on the surface; the rest is floor beside the foot (under 5 % of the points)
    # `size_m` is the diagonal of a box on fixed floor axes, so it depends on how the scan frame lies: the mesh's own surface gives the reference
    back = (surface - t_) @ R_ / s_ * vs.m_per_unit
    e1 = scanmod._floor_axis(vs.scan.up)
    e2 = np.cross(vs.scan.up, e1)
    heights = back @ vs.scan.up - vs.floor[1] * vs.m_per_unit
    lo = np.array([np.percentile(back @ e, 1) for e in (e1, e2)] + [np.percentile(heights, 1)])
    hi = np.array([np.percentile(back @ e, 99) for e in (e1, e2)] + [np.percentile(heights, 99)])
    assert vs.scan.size_m == pytest.approx(float(np.linalg.norm(hi - lo)), rel=0.05)  # 1.7 % over on the measured run: floor beside the foot widens the box
    assert scanner.run(cap, asset) == 2  # refuses to overwrite


@pytest.mark.slow
@pytest.mark.skipif(not _cuda_colmap() or shutil.which("ffmpeg") is None, reason="needs COLMAP with CUDA, an NVIDIA GPU and ffmpeg (pixi environment `scan`)")
def test_end_to_end_with_the_marker_sheet_and_the_height_together(tmp_path):
    """Both sources of scale are given: the scan combines them when they agree, and fails naming both values when the stated height is mistyped."""
    from scan_fixture import OBJECT_HEIGHT_MM, make_capture
    cap, _ = make_capture(tmp_path / "cap", scale=[{"type": "markers", "bar_mm": markers.BAR_MM}, {"type": "height", "mm": OBJECT_HEIGHT_MM}])
    asset = tmp_path / "asset"
    assert scanner.run(cap, asset) == 0
    report = json.loads((asset / "views" / scanner.REPORT).read_text())
    sources = report["scale"]["sources"]
    assert set(sources) == {"markers", "height"} and report["scale"]["combined_from"] == ["markers", "height"]
    gap = abs(np.log(sources["markers"]["m_per_unit"] / sources["height"]["m_per_unit"]))
    assert gap < np.hypot(sources["markers"]["relative_uncertainty"], sources["height"]["relative_uncertainty"])
    (cap / "capture.json").write_text(json.dumps({"videos": ["orbit.mp4"], "scale": [{"type": "markers", "bar_mm": markers.BAR_MM}, {"type": "height", "mm": 3 * OBJECT_HEIGHT_MM}]}))
    assert scanner.run(cap, asset, force=True) == 1
    failed = json.loads((asset / scanner.REPORT).read_text())
    assert "disagree" in failed["reasons"][0] and f"{3 * OBJECT_HEIGHT_MM:g}" in failed["reasons"][0] and (asset / "views").exists()  # the earlier views stay


def test_camera_normalise_inverts_the_lens_model():
    cam = sfm.Camera(1, "SIMPLE_RADIAL", 2000, 1500, np.array([1500.0, 1000.0, 750.0, -0.08]))
    xn = np.array([[0.1, -0.2], [-0.4, 0.3], [0.0, 0.0], [0.5, 0.35]])
    assert np.abs(cam.normalise(cam.pixels(xn)) - xn).max() < 1e-9


def test_stated_scale_uncertainty_covers_the_true_scale_at_its_confidence():
    """Many noisy draws of the detected corners (0.5 px, independent) and of the ruler reading: the truth lies inside the stated interval
    in at least 90 % of them (the stated confidence is 2 sigma, 95 %), and the propagated corner-noise term matches the scatter of the corner-caused error."""
    units_per_mm = 0.01
    rng = np.random.RandomState(5)
    bar_true = markers.BAR_MM * 0.985
    inside = 0
    draws = 200
    corner_err, fit_terms, widths = [], [], []
    for k in range(draws):
        corners, px_rms, side_px = triangulated_corners("a4", units_per_mm, noise_px=0.5, seed=100 + k)
        read_error = rng.normal(0, markers.RULER_READING_MM)  # the measured bar differs from the true bar by this many mm
        res = markers.scale_from_markers("a4", corners, bar_true + read_error, px_rms, side_px)
        true_m_per_unit = (1 / units_per_mm) * (bar_true / markers.BAR_MM) / 1000.0
        inside += abs(res.m_per_unit / true_m_per_unit - 1) < res.relative_uncertainty
        corner_err.append(res.m_per_unit / true_m_per_unit / ((bar_true + read_error) / bar_true) - 1)
        fit_terms.append(max(res.terms["corner_noise_through_fit"], res.terms["bootstrap_over_markers"]))
        widths.append(res.relative_uncertainty)
    assert inside / draws >= 0.90, inside / draws
    ratio = np.std(corner_err) / np.median(fit_terms)  # about 1 when the propagation is right; the corners' own bias is not scatter
    assert 0.4 < ratio < 2.0, ratio
    assert np.median(widths) < 0.01  # a 240 mm bar keeps the interval under 1 %


# ---------------------------------------------------------------- floor texture above the margin


def _face(rng, lo, hi, axis, value, step):
    """Points of the rectangle [lo, hi] (2 free axes) at coordinate `value` on `axis`, a jittered lattice of the given step."""
    free = [i for i in range(3) if i != axis]
    g0, g1 = np.meshgrid(np.arange(lo[free[0]], hi[free[0]], step), np.arange(lo[free[1]], hi[free[1]], step), indexing="ij")
    p = np.zeros((g0.size, 3))
    p[:, free[0]] = g0.ravel() + rng.uniform(0, step, g0.size)
    p[:, free[1]] = g1.ravel() + rng.uniform(0, step, g1.size)
    p[:, axis] = value
    return p


def box_surface(rng, lo, hi, step, bottom=False):
    lo, hi = np.array(lo, float), np.array(hi, float)
    faces = [_face(rng, lo, hi, 2, hi[2], step)]
    for axis in (0, 1):
        faces += [_face(rng, lo, hi, axis, lo[axis], step), _face(rng, lo, hi, axis, hi[axis], step)]
    if bottom:
        faces.append(_face(rng, lo, hi, 2, lo[2], step))
    return np.concatenate(faces)


def floor_with_texture(rng, half, step, hidden, sigma=0.0001, raised=0.015):
    """A floor of side 2 * half metres; points under the boxes in `hidden` are not seen; a share `raised` of the points stand 0.7 to 2 mm up."""
    p = _face(rng, (-half, -half, 0), (half, half, 0), 2, 0.0, step)
    for lo, hi in hidden:
        under = (p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1])
        p = p[~under]
    p[:, 2] = rng.normal(0, sigma, len(p))
    up = rng.rand(len(p)) < raised
    p[up, 2] += rng.uniform(0.0007, 0.002, up.sum())
    return p


def fringe_scene(seed=0, step=0.0009):
    """(cloud, label per point): the floor, a body on a thin base plate, and a shelf of the body sticking out over the visible floor."""
    rng = np.random.RandomState(seed)
    body = ((-0.03, -0.03, 0.0), (0.03, 0.03, 0.040))
    plate = ((-0.07, -0.07, 0.0), (0.07, 0.07, 0.0015))  # a base plate thicker than the floor margin, wider than the body
    shelf = ((0.03, -0.02, 0.020), (0.055, 0.02, 0.035))  # sticks out over the visible floor at 2 cm
    floor = floor_with_texture(rng, 0.2, step, [((-0.07, -0.07), (0.07, 0.07))])
    parts = [("floor", floor), ("body", box_surface(rng, *body, step)), ("plate", box_surface(rng, *plate, step)), ("shelf", box_surface(rng, *shelf, step))]
    cloud = np.concatenate([p for _, p in parts])
    label = np.concatenate([np.full(len(p), i) for i, (_, p) in enumerate(parts)])
    return cloud + rng.normal(0, 0.0001, cloud.shape), label


FRINGE_PARTS = ["floor", "body", "plate", "shelf"]


def fringe_run(seed=0):
    cloud, label = fringe_scene(seed)
    return cloud, label, scanmod.extract(cloud, np.array([0.0, 0.0, 1.0]), 0.0, np.array([0.0, 0.0, 0.02]), 0.4)


def test_floor_texture_above_the_margin_does_not_join_the_object():
    cloud, label, obj = fringe_run()
    assert obj is not None
    in_obj = np.bincount(label[obj.index], minlength=4)
    assert in_obj[0] <= 0.002 * (label == 0).sum(), in_obj  # floor points left in the object: a few at the plate's rim at most
    assert np.abs(obj.points[:, :2]).max() < 0.08  # the plate reaches 0.07; the floor texture reached 0.2


def test_a_thin_base_plate_and_an_overhang_stay():
    cloud, label, obj = fringe_run()
    in_obj = np.bincount(label[obj.index], minlength=4)
    for k, share in ((1, 0.98), (2, 0.93), (3, 0.99)):  # the plate's rim shares its columns with the floor beside it: up to half a voxel of it is left out
        assert in_obj[k] >= share * (label == k).sum(), (FRINGE_PARTS[k], in_obj[k], (label == k).sum())


# ---------------------------------------------------------------- the printed sheet: paper size and layout fit

def _true_m_per_unit(units_per_mm, bar_mm):
    return (1 / units_per_mm) * (bar_mm / markers.BAR_MM) / 1000.0


@pytest.mark.parametrize("paper", ["a4", "letter"])
def test_the_sheet_layout_that_fits_the_markers_is_the_one_used(paper):
    bar_mm = 238.6
    units_per_mm = 0.01 * (bar_mm / markers.BAR_MM)
    corners, px_rms, side_px = triangulated_corners(paper, units_per_mm, noise_px=0.3)
    result = scanner.choose_sheet(corners, bar_mm, px_rms, side_px)
    assert result.paper == paper and result.residual_mm < 0.5
    assert abs(result.m_per_unit / _true_m_per_unit(units_per_mm, bar_mm) - 1) < result.relative_uncertainty
    other = "a4" if paper == "letter" else "letter"
    assert markers.scale_from_markers(other, corners, bar_mm, px_rms, side_px).residual_mm > 3.0  # the wrong layout leaves millimetres


def test_a_sheet_whose_markers_fit_no_layout_is_refused_in_plain_words():
    units_per_mm = 0.01
    corners, px_rms, side_px = triangulated_corners("a4", units_per_mm, noise_px=0.3)
    moved = {i: c + (np.array([0.06, 0.0, 0.0]) if i % 2 else 0.0) for i, c in corners.items()}  # every second marker 6 mm off its place: a sheet that shifted while filming
    with pytest.raises(scanner.ScanFailed, match="do not lie where the printed sheet puts them.*moved"):
        scanner.choose_sheet(moved, 240.0, px_rms, side_px)


def test_the_paper_and_the_fit_residual_are_in_the_summary():
    rep = scanner.Report(data={"scale": {"m_per_unit": 0.001, "relative_uncertainty": 0.01, "type": "markers",
                                         "sources": {"markers": {"m_per_unit": 0.001, "relative_uncertainty": 0.01, "paper": "letter", "sheet_residual_mm": 0.0751}}}})
    assert any("LETTER layout" in ln and "0.0751 mm" in ln for ln in scanner.summarise(rep))


# ---------------------------------------------------------------- folders, disk and CUDA before any work

def _tree(root: Path, *names: str) -> None:
    for n in names:
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text("x")


@pytest.mark.parametrize("where", ["same", "holds", "inside", "full", "holds_asset", "views"])
def test_a_work_folder_that_could_hold_the_capture_is_refused_and_nothing_is_deleted(tmp_path, monkeypatch, ready, capsys, where):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"
    work = {"same": cap, "holds": tmp_path, "inside": cap / "w", "full": tmp_path / "full", "holds_asset": tmp_path, "views": asset / "views" / "w"}[where]
    if where == "full":
        _tree(tmp_path, "full/keep.txt")
    monkeypatch.setattr(scanner, "_pipeline", fake_pipeline())
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert scanner.run(cap, asset, work_dir=work) == 2
    assert "--work" in capsys.readouterr().err
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before and (cap / "orbit.mp4").is_file()


def test_a_new_or_empty_work_folder_is_used_kept_and_the_capture_survives(tmp_path, monkeypatch, ready):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"
    monkeypatch.setattr(scanner, "_pipeline", fake_pipeline())
    monkeypatch.setattr(scanner, "summarise", lambda rep: ["summary"])
    (tmp_path / "empty").mkdir()
    for work in (tmp_path / "fresh" / "w", tmp_path / "empty"):
        assert scanner.run(cap, asset, force=True, work_dir=work) == 0
        assert work.is_dir() and (cap / "orbit.mp4").is_file() and (cap / "capture.json").is_file()


def test_a_capture_inside_the_views_folder_of_the_asset_is_refused(tmp_path, monkeypatch, ready, capsys):
    cap = write_capture(tmp_path / "asset" / "views" / "cap", {"videos": ["orbit.mp4"], "scale": {"type": "markers", "bar_mm": 238.6}})
    monkeypatch.setattr(scanner, "_pipeline", fake_pipeline())
    assert scanner.run(cap, tmp_path / "asset", force=True) == 2
    assert "inside" in capsys.readouterr().err and (cap / "orbit.mp4").is_file()


def test_the_scan_refuses_when_the_disk_is_nearly_full(tmp_path, monkeypatch, ready, capsys):
    cap = valid_capture(tmp_path)
    monkeypatch.setattr(scanner.shutil, "disk_usage", lambda p: SimpleNamespace(total=10**12, used=10**12 - 10**9, free=10**9))
    assert scanner.run(cap, tmp_path / "asset") == 2
    err = capsys.readouterr().err
    assert "1.0 GB are free" in err and "--work" in err and not (tmp_path / "asset").exists()


def test_colmap_without_cuda_is_found_in_a_second_not_after_an_hour(monkeypatch):
    def fake(banner):
        return lambda cmd, **kw: SimpleNamespace(stdout=banner + "\nUsage:\n", stderr="", returncode=0)
    monkeypatch.setattr(sfm.subprocess, "run", fake("COLMAP 4.2.1 (Commit abc on 2026 with CUDA, std hash maps)"))
    assert sfm.colmap_has_cuda("colmap")
    monkeypatch.setattr(sfm.subprocess, "run", fake("COLMAP 4.2.1 (Commit abc on 2026 without CUDA, std hash maps)"))
    assert not sfm.colmap_has_cuda("colmap")
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(sfm, "colmap_binary", lambda: "/opt/colmap")
    monkeypatch.setattr(scanner, "gpu_present", lambda: "a GPU")
    with pytest.raises(scanner.ScanRefused, match="not a CUDA build"):
        scanner.preflight(True)


# ---------------------------------------------------------------- one unexpected fault, working names, duplicates

def test_an_unexpected_exception_gives_a_report_and_its_own_exit_code(tmp_path, monkeypatch, ready, capsys):
    cap = valid_capture(tmp_path)
    asset = tmp_path / "asset"

    def broken(cap, work, stage, rep):
        rep.data["pictures"] = {"registered": 3}
        raise ZeroDivisionError("division by zero")
    monkeypatch.setattr(scanner, "_pipeline", broken)
    assert scanner.run(cap, asset) == scanner.EXIT_UNEXPECTED not in (0, 1, 2)
    report = json.loads((asset / scanner.REPORT).read_text())
    assert report["result"] == "failed" and "ZeroDivisionError" in report["reasons"][0] and "Traceback" in report["error"] and report["pictures"] == {"registered": 3}
    assert "fault of the program" in capsys.readouterr().err and not (asset / "views").exists() and not (asset / scanner.STAGE).exists()


def test_photos_get_working_names_without_spaces_and_the_report_keeps_the_source_name(tmp_path):
    img = np.random.RandomState(0).randint(0, 255, (300, 400, 3), np.uint8)
    path = tmp_path / "my photo (1).jpg"
    cv2.imwrite(str(path), img)
    pic = frames.prepare_photo(path, "my photo (1).jpg", tmp_path / "out", 0)
    assert pic.path.name == "p00.jpg" and " " not in pic.path.name and pic.source == "my photo (1).jpg"
    assert (tmp_path / "out" / "p00.jpg").is_file()


def test_a_dotted_path_and_the_plain_one_are_the_same_photo(tmp_path):
    base = {"scale": {"type": "markers", "bar_mm": 238.6}}
    assert any("a file is listed once" in m for m in problems_of(write_capture(tmp_path / "a", {**base, "videos": ["orbit.mp4", "./orbit.mp4"]})))
    marks_scale = {"type": "marks", "marks": [{"photo": "./a.jpg", "a": [1, 1], "b": [5, 5], "mm": 20}]}
    cap = capture.load(write_capture(tmp_path / "b", {"videos": ["orbit.mp4"], "photos": ["a.jpg"], "scale": marks_scale}, ("orbit.mp4", "a.jpg")))
    assert cap.marks[0].photo == "a.jpg"
    assert any("not in photos" in m for m in problems_of(write_capture(tmp_path / "c", {"videos": ["orbit.mp4"], "photos": ["a.jpg"], "scale": {
        "type": "marks", "marks": [{"photo": "b/a.jpg", "a": [1, 1], "b": [5, 5], "mm": 20}]}}, ("orbit.mp4", "a.jpg"))))


def test_ffmpeg_messages_cannot_block_the_frame_reader(tmp_path, monkeypatch):
    import threading
    stub = tmp_path / "bin" / "ffmpeg"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\nhead -c 400000 /dev/zero >&2\nhead -c 307200 /dev/zero\n")  # 400 kB of messages, then two 480 x 320 frames
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub.parent}:{os.environ['PATH']}")
    out = {}
    t = threading.Thread(target=lambda: out.update(r=frames._scan_video(tmp_path / "v.mp4", 480, 320)), daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), "the reader is blocked on ffmpeg's messages"
    assert len(out["r"][0]) == 2


def test_a_missing_pixi_is_not_reported_as_a_missing_environment(monkeypatch, capsys):
    monkeypatch.setattr(dispatch, "scan_python_command", lambda: ["pixi", "run", "-e", "scan", "python"])

    def gone(*a, **kw):
        raise FileNotFoundError(2, "No such file or directory: 'pixi'")
    monkeypatch.setattr(dispatch.subprocess, "run", gone)
    assert cli.main(["scan", "a", "b"]) == 2
    err = capsys.readouterr().err
    assert "`pixi` was not found" in err and "is not installed: run" not in err


def test_dense_cloud_shifts_the_cameras_once_however_often_it_is_called(tmp_path, monkeypatch):
    import struct
    monkeypatch.setattr(sfm, "run", lambda args, log: None)
    ws = tmp_path / "dense"
    (ws / "sparse").mkdir(parents=True)
    (ws / "sparse" / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<iiQQ4d", 1, 1, 100, 100, 500.0, 500.0, 50.0, 60.0))
    for _ in range(2):
        sfm.dense_cloud(ws, tmp_path)
    cx, cy = struct.unpack_from("<2d", (ws / "sparse" / "cameras.bin").read_bytes(), 8 + 24 + 16)
    assert (cx, cy) == (49.5, 59.5)


# ---------------------------------------------------------------- lengths in capture.json and the camera distance

@pytest.mark.parametrize("text, where", [
    ('{"scale": {"type": "height", "mm": NaN}, "videos": ["orbit.mp4"]}', "not valid JSON"),
    ('{"scale": {"type": "markers", "bar_mm": Infinity}, "videos": ["orbit.mp4"]}', "not valid JSON"),
    ('{"scale": {"type": "height", "mm": 1e999}, "videos": ["orbit.mp4"]}', "scale.mm"),
    ('{"scale": {"type": "height", "mm": 0.15}, "videos": ["orbit.mp4"]}', "unit slip"),
    ('{"scale": {"type": "height", "mm": 150000}, "videos": ["orbit.mp4"]}', "unit slip"),
    ('{"scale": {"type": "marks", "marks": [{"photo": "a.jpg", "a": [1, 1], "b": [5, 5], "mm": 90000}]}, "videos": ["orbit.mp4"], "photos": ["a.jpg"]}', "scale.marks[0].mm"),
])
def test_absurd_and_non_finite_lengths_are_refused(tmp_path, text, where):
    write_capture(tmp_path, {}, ("orbit.mp4", "a.jpg"))
    (tmp_path / "capture.json").write_text(text)
    assert any(where in m for m in problems_of(tmp_path))


@pytest.mark.parametrize("mm", [5.0, 142.0, 2400.0])
def test_lengths_from_a_ring_to_a_wardrobe_are_accepted(tmp_path, mm):
    assert capture.load(write_capture(tmp_path, {"videos": ["orbit.mp4"], "scale": {"type": "height", "mm": mm}})).height_mm == mm


@pytest.mark.parametrize("metres", [0.05, 0.3, 1.5, 6.0])
def test_a_camera_distance_a_hand_can_film_from_passes(metres):
    scanner.check_camera_distance(metres)


@pytest.mark.parametrize("metres, word", [(0.0005, "too small"), (400.0, "too large")])
def test_an_impossible_camera_distance_names_the_likely_unit_slip(metres, word):
    with pytest.raises(scanner.ScanFailed, match=f"{word}.*unit slip"):
        scanner.check_camera_distance(metres)


def test_the_summary_gives_the_object_size_the_camera_distance_and_what_was_left_out():
    rep = scanner.Report(data={"scale": {"m_per_unit": 0.001, "relative_uncertainty": 0.01, "type": "height", "camera_distance_m": 0.43},
                               "object": {"size_m": 0.1252, "height_m": 0.0562, "floor_points_left_out": 128, "floor_points_left_out_share": 0.0043,
                                          "floor_points_left_out_height_mm": [0.7, 1.2]}})
    text = "\n".join(scanner.summarise(rep))
    assert "125 mm across" in text and "56 mm high" in text and "0.43 m away" in text and "128 points (0.43 % of the object), 0.7 to 1.2 mm" in text


# ---------------------------------------------------------------- the floor the object stands on

def _disc(rng, n, radius, z, centre=(0.0, 0.0), noise=0.0005):
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), z + rng.normal(0, noise, n)])


def table_scene(seed=0, ledge=0):
    """Scan units, cameras 0.4 from the look point: a room floor 0.75 under the table's top, the table (z = 0), an object on it and its legs."""
    rng = np.random.RandomState(seed)
    room = _disc(rng, 14000, 1.0, -0.75)
    table = _disc(rng, 6000, 0.3, 0.0)
    legs = np.column_stack([rng.choice([-0.25, 0.25], 800), rng.choice([-0.25, 0.25], 800), rng.uniform(-0.75, 0, 800)])
    obj = np.concatenate([_disc(rng, 1500, 0.05, 0.1), rng.normal(0, 0.03, (1500, 3)) * [1, 1, 0.5] + [0, 0, 0.05]])
    parts = [room, table, legs, obj] + ([_disc(rng, ledge, 0.04, 0.03, (0.1, 0.0))] if ledge else [])
    return np.concatenate(parts)


LOOK = np.array([0.0, 0.0, 0.05])
UP = np.array([0.02, 0.0, 1.0]) / np.linalg.norm([0.02, 0, 1])


def test_the_object_stands_on_the_table_not_on_the_largest_plane_of_the_room():
    cloud = table_scene()
    n_old, d_old, _ = scanner.fit_floor(cloud, UP, 0.4, np.random.RandomState(0))
    assert abs(d_old + 0.75) < 0.01  # the largest plane is the room's floor
    n, d, k, how = scanner.find_floor(cloud, UP, 0.4, LOOK)
    assert n[2] > 0.999 and abs(d) < 0.003 and k > 4000 and how["chosen_by"].startswith("support plane")
    again = scanner.find_floor(cloud, UP, 0.4, LOOK)
    assert np.allclose(n, again[0]) and d == again[1] and k == again[2]


def test_the_floor_is_refused_when_a_smaller_surface_nearer_the_object_leaves_it_unclear():
    with pytest.raises(scanner.ScanFailed, match="not clear what the object stands on"):
        scanner.find_floor(table_scene(ledge=450), UP, 0.4, LOOK)


def test_without_a_surface_under_the_look_point_the_floor_is_refused():
    rng = np.random.RandomState(0)
    ceiling = _disc(rng, 5000, 0.5, 0.4)
    with pytest.raises(scanner.ScanFailed, match="no flat surface was found under"):
        scanner.find_floor(ceiling, UP, 0.4, LOOK)


def _sheet(normal, offset):
    """The sheet's plane normal . x = offset, as `MarkerScale.plane` gives it, with its centroid above the origin."""
    n = np.array(normal, float)
    n /= np.linalg.norm(n)
    return n, offset, np.array([0.0, 0.0, offset / n[2]])


def test_with_the_sheet_the_floor_is_the_scan_plane_at_the_sheet():
    cloud = table_scene()
    n, d, k, how = scanner.find_floor(cloud, UP, 0.4, LOOK, _sheet([0, 0, -1.0], 0.0))
    assert n[2] > 0.999 and abs(d) < 0.003 and how["chosen_by"] == "printed sheet" and how["sheet_tilt_deg"] < 1.0


@pytest.mark.parametrize("normal, offset, words", [([0, 0, 1.0], 0.015, "disagrees with the sheet"), ([0.105, 0, 1.0], 0.0, "disagrees with the sheet"),
                                                   ([0, 0, 1.0], 0.2, "no surface at the printed sheet")])
def test_a_scan_surface_that_does_not_agree_with_the_sheet_is_refused(normal, offset, words):
    with pytest.raises(scanner.ScanFailed, match=words):
        scanner.find_floor(table_scene(), UP, 0.4, LOOK, _sheet(normal, offset))


# ---------------------------------------------------------------- the fringe rule keeps what hovers over the floor

def hover_scene(kind: str, step: float, z: float, seed: int = 0):
    """(cloud, label, labels): a body 0.1 wide and 0.14 high on a floor of 0.3 half-width with sigma 0.3 mm of which 1 % of the points stand 0 to 20 mm up,
    and a single-layer `rim` plate or a 4 mm `cable`, hovering `z` over the visible floor."""
    rng = np.random.RandomState(seed)
    floor = _face(rng, (-0.3, -0.3, 0), (0.3, 0.3, 0), 2, 0.0, step)
    floor[:, 2] = rng.normal(0, 0.0003, len(floor))
    bumped = rng.rand(len(floor)) < 0.01
    floor[bumped, 2] += rng.uniform(0, 0.02, bumped.sum())
    body = box_surface(rng, (-0.05, -0.05, 0), (0.05, 0.05, 0.14), step)
    if kind == "rim":
        part = _face(rng, (-0.07, -0.07, z), (0.07, 0.07, z), 2, z, step)
        part = part[(np.abs(part[:, 0]) > 0.05) | (np.abs(part[:, 1]) > 0.05)]
    else:
        n = int(0.16 / step * 2)
        a = rng.uniform(0, np.pi, n)
        part = np.column_stack([rng.uniform(0.05, 0.13, n), 0.002 * np.cos(a), z + 0.002 + 0.002 * np.sin(a)])
    cloud = np.concatenate([floor, body, part])
    label = np.concatenate([np.zeros(len(floor), int), np.ones(len(body), int), np.full(len(part), 2)])
    return cloud + rng.normal(0, 0.0001, cloud.shape), label


@pytest.mark.parametrize("kind, z, step", [("rim", 0.005, 0.002), ("rim", 0.005, 0.004), ("rim", 0.012, 0.002), ("rim", 0.012, 0.004), ("cable", 0.005, 0.002), ("cable", 0.005, 0.004)])
def test_a_rim_or_cable_with_a_clear_gap_over_the_floor_is_not_taken_for_floor_texture(kind, z, step):
    cloud, label = hover_scene(kind, step, z)
    obj = scanmod.extract(cloud, np.array([0.0, 0.0, 1.0]), 0.0, np.array([0.0, 0.0, 0.06]), 0.4)
    assert obj is not None
    part = np.nonzero(label == 2)[0]
    above = part[cloud[part, 2] > obj.margin_m]
    lost = 1 - np.isin(above, obj.index).mean()
    assert lost < 0.02, lost
    assert obj.floor_fringe > 0 and 0 < obj.fringe_height_m[0] <= obj.fringe_height_m[1] < 0.025  # the floor's bumps were still taken out
    assert np.bincount(label[obj.index], minlength=3)[0] < 0.002 * (label == 0).sum()


def test_the_points_left_out_are_counted_with_their_share_and_height_and_warned_about_above_one_percent():
    cloud, label, obj = fringe_run()
    assert obj.floor_fringe > 0 and obj.fringe_height_m[0] >= obj.margin_m * 0.99 and obj.fringe_height_m[1] < 0.0025
    assert scanner.left_out_share(obj) == obj.floor_fringe / (len(obj.points) + obj.floor_fringe)
    assert scanner.left_out_entry(obj)["floor_points_left_out_height_mm"][0] > 0
    quiet = SimpleNamespace(floor_fringe=5, points=np.zeros((1000, 3)), fringe_height_m=(0.0007, 0.0012))
    loud = SimpleNamespace(floor_fringe=50, points=np.zeros((1000, 3)), fringe_height_m=(0.0007, 0.0012))
    assert scanner.left_out_warning(quiet) is None
    assert "4.8 % of the points" in scanner.left_out_warning(loud) and "0.7 and 1.2 mm above the floor" in scanner.left_out_warning(loud)
