"""Tests of fab_agent.simasset.

Pure tests run in the cad environment. Tests that need Blender (FAB_BLENDER or `blender` on PATH, 4.x) or the `simasset`
pixi environment (mujoco 4.2 with Filament; Vulkan for the render tests) skip with the reason when they are missing.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import simasset_fixture as fx  # noqa: E402

from fab_agent.simasset import build as sbuild, envlight, fit, png, stage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _blender_reason():
    try:
        sbuild.find_blender()
    except sbuild.BuildError as err:
        return str(err)
    return None


def _sim_python():
    """The interpreter that has mujoco 4.2, or None with the reason."""
    if os.environ.get("FAB_SIMASSET_PYTHON"):
        cmd = [os.environ["FAB_SIMASSET_PYTHON"]]
    elif (ROOT / ".pixi" / "envs" / "simasset").is_dir():
        cmd = ["pixi", "run", "--frozen", "-e", "simasset", "python"]
    else:
        return None, "the simasset pixi environment is not installed (.pixi/envs/simasset)"
    try:
        out = subprocess.run(cmd + ["-c", "import mujoco; print(mujoco.__version__)"], cwd=ROOT, capture_output=True,
                             text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as err:
        return None, f"cannot start the simasset environment: {err}"
    if out.returncode != 0 or not out.stdout.strip().startswith("4."):
        return None, f"mujoco 4 is not importable in the simasset environment: {out.stderr.strip()[-200:]}"
    return cmd, None


BLENDER_REASON = _blender_reason()
SIM_CMD, SIM_REASON = _sim_python()
needs_blender = pytest.mark.skipif(BLENDER_REASON is not None, reason=f"Blender: {BLENDER_REASON}")
needs_sim = pytest.mark.skipif(SIM_CMD is None, reason=f"simasset environment: {SIM_REASON}")


def build_asset(folder: Path):
    """`build`, which runs its normal-map step in the simasset environment."""
    if SIM_CMD is None:
        pytest.skip(f"simasset environment: {SIM_REASON}")
    return sbuild.build(folder)


def sim(*args, check=True) -> subprocess.CompletedProcess:
    """`fab simasset ARGS` with the MuJoCo part in the simasset environment."""
    env = {**os.environ, "FAB_SIMASSET_PYTHON": SIM_CMD[0]} if len(SIM_CMD) == 1 else dict(os.environ)
    out = subprocess.run([sys.executable, "-m", "fab_agent", "simasset", *map(str, args)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    if check and out.returncode != 0:
        raise AssertionError(f"exit {out.returncode}\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    return out


def write_wedge_hull(path: Path):
    """A convex hull with the box's bounding box that is a triangular prism: the box's top far corner is 3.7 cm from it."""
    sx, sy, sz = (s / 2 for s in fx.SIZE)
    v = [(-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0), (-sx, -sy, 2 * sz), (-sx, sy, 2 * sz)]
    f = [(1, 3, 2), (1, 4, 3), (1, 2, 5), (4, 6, 3), (1, 5, 6, 4), (2, 3, 6, 5)]
    path.write_text("\n".join(f"v {x} {y} {z}" for x, y, z in v) + "\n" + "\n".join("f " + " ".join(map(str, q)) for q in f) + "\n")


def tilt_hull_bottom(path: Path):
    """Lift the +x vertices of the hull's bottom by 3.5 mm: the asset then rests 2 degrees off upright."""
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            x, y, z = map(float, line.split()[1:4])
            if z < 1e-6 and x > 0:
                z = 0.0035
            line = f"v {x} {y} {z}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n")


def box_report(name="box", size=(0.1, 0.06, 0.04), closed=True):
    return {"objects": {name: {"closed": closed}}, "collision": {name + "_hull": {}}}


def write_box_obj(path: Path, size, name_uv=False):
    sx, sy, sz = (s / 2 for s in size)
    v = [(x, y, z) for z in (0, 2 * sz) for y in (-sy, sy) for x in (-sx, sx)]
    quads = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    lines = [f"v {x} {y} {z}" for x, y, z in v] + ["f " + " ".join(map(str, q)) for q in quads]
    path.write_text("\n".join(lines) + "\n")


# --- pure tests -------------------------------------------------------------------------------------------------

def test_png_roundtrip_and_header(tmp_path):
    from PIL import Image
    px = np.random.default_rng(0).integers(0, 256, (7, 9, 3), dtype=np.uint8)
    png.write_rgb(tmp_path / "a.png", px, srgb=True)
    assert (np.array(Image.open(tmp_path / "a.png")) == px).all()
    info = png.read_info(tmp_path / "a.png")
    assert (info["width"], info["height"], info["channels"], info["bit_depth"], info["srgb_chunk"]) == (9, 7, 3, 8, True)
    data = bytearray((tmp_path / "a.png").read_bytes())
    data[40] ^= 0xFF  # a damaged chunk is reported
    (tmp_path / "b.png").write_bytes(bytes(data))
    with pytest.raises(ValueError):
        png.read_info(tmp_path / "b.png")
    with pytest.raises(ValueError):
        png.write_rgb(tmp_path / "c.png", px.astype(np.float32))


def test_inertia_of_a_box_matches_the_formula(tmp_path):
    size = (0.1, 0.06, 0.04)
    write_box_obj(tmp_path / "b.obj", size)
    v, t = sbuild.read_obj(tmp_path / "b.obj")
    vol, com, i0 = sbuild.solid(v, t)
    assert vol == pytest.approx(np.prod(size))
    assert com == pytest.approx([0, 0, size[2] / 2])
    m = 0.25
    i = sbuild.about_com(m, com, i0 * m / vol)
    expect = [m / 12 * (size[1] ** 2 + size[2] ** 2), m / 12 * (size[0] ** 2 + size[2] ** 2), m / 12 * (size[0] ** 2 + size[1] ** 2)]
    assert np.diag(i) == pytest.approx(expect)
    hv, hc, hi = sbuild.convex_solid(v)
    assert (hv, hc) == (pytest.approx(vol), pytest.approx(com))
    assert hi == pytest.approx(i0)
    assert sbuild.inertia_valid(i)
    assert not sbuild.inertia_valid(np.diag([1.0, 1.0, 3.0]))


def test_mass_properties_use_part_densities_scaled_to_the_mass(tmp_path):
    (tmp_path / "build" / "meshes").mkdir(parents=True)
    write_box_obj(tmp_path / "build" / "meshes" / "box.obj", fx.SIZE)
    write_box_obj(tmp_path / "build" / "meshes" / "box_hull.obj", fx.SIZE)
    asset = {"mass_kg": {"value": 0.5}, "parts": [{"name": "box", "density_kg_m3": 2000}]}
    p = sbuild.mass_properties(tmp_path, asset, box_report())
    assert p["method"] == "parts" and p["density_scale"] == pytest.approx(0.5 / (2000 * np.prod(fx.SIZE)))
    asset = {"mass_kg": {"value": 0.5}, "parts": [{"name": "box"}], "com_m": {"value": [0, 0, 0.01]}}
    p = sbuild.mass_properties(tmp_path, asset, box_report())
    assert p["method"] == "hull" and p["com_m"] == [0, 0, 0.01] and p["computed_com_m"][2] == pytest.approx(0.02)
    asset = {"mass_kg": {"value": 0.5}, "parts": [{"name": "box", "density_kg_m3": 1}]}
    assert sbuild.mass_properties(tmp_path, asset, box_report(closed=False))["method"] == "hull"


def test_asset_xml_layers_colour_spaces_and_hidden_collision(tmp_path):
    import xml.etree.ElementTree as ET
    fx.write(tmp_path / "a")
    asset = json.loads((tmp_path / "a" / "asset.json").read_text())
    props = {"mass_kg": 0.25, "com_m": [0, 0, 0.02], "inertia_kg_m2": np.diag([1e-4, 2e-4, 2.5e-4]).tolist()}
    root = ET.fromstring(sbuild.asset_xml(asset, box_report(), props))
    tex = {t.get("name"): t for t in root.iter("texture")}
    assert tex["box_basecolor"].get("colorspace") == "sRGB"
    assert tex["box_normal"].get("colorspace") == tex["box_orm"].get("colorspace") == "linear"
    assert [(la.get("role"), la.get("texture")) for la in root.find("asset/material").findall("layer")] == [
        ("rgb", "box_basecolor"), ("normal", "box_normal"), ("orm", "box_orm")]
    geoms = {g.get("name"): g for g in root.iter("geom")}
    v, c = geoms["v_box"], geoms["c_box_hull"]
    assert (v.get("contype"), v.get("conaffinity"), v.get("mass")) == ("0", "0", "0")
    assert c.get("group") == "3" and c.get("friction").split()[0] == "0.4"
    assert c.get("priority") == "1"  # the asset's friction is used alone, not the larger of it and the floor's
    assert root.find(".//inertial").get("mass") == "0.25"
    assert root.find("option") is None  # the time step belongs to the scene
    assert root.find("custom/numeric[@name='friction_slide_range']").get("data") == "0.3 0.5"
    for el in root.iter():  # paths are relative so the folder can move
        for k in ("file",):
            assert not el.get(k, "").startswith("/")


def test_the_normal_layer_reads_the_map_in_filaments_frame(tmp_path):
    import xml.etree.ElementTree as ET
    fx.write(tmp_path / "a")
    asset = json.loads((tmp_path / "a" / "asset.json").read_text())
    props = {"mass_kg": 0.25, "com_m": [0, 0, 0.02], "inertia_kg_m2": np.diag([1e-4, 2e-4, 2.5e-4]).tolist()}
    root = ET.fromstring(sbuild.asset_xml(asset, box_report(), props))
    files = {t.get("name"): t.get("file") for t in root.iter("texture")}
    assert files["box_normal"] == "textures/box_normal_filament.png"
    bare = ET.fromstring(sbuild.asset_xml(asset, box_report(), props, normal_layer=False))
    assert [la.get("role") for la in bare.find("asset/material").findall("layer")] == ["rgb", "orm"]


def test_the_frame_that_filament_builds_from_a_normal():
    from fab_agent.simasset import filament_normals as fn
    n = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0]], float)
    t = fn.tangent_frame(n)
    assert t[0] == pytest.approx([0, 0, 1]) and t[3] == pytest.approx([-1, 0, 0])  # the singular case n.y = -1
    rng = np.random.default_rng(0)
    v = rng.normal(size=(200, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    t = fn.tangent_frame(v)
    assert np.abs(np.einsum("ij,ij->i", t, v)).max() < 1e-5 and np.linalg.norm(t, axis=1) == pytest.approx(1, abs=1e-5)


def test_scene_xml_has_lights_floor_and_filament_settings():
    import xml.etree.ElementTree as ET
    root = ET.fromstring(stage.scene_xml("x", 0.4))
    assert root.find("include").get("file") == "asset.xml"
    lights = list(root.iter("light"))
    assert len(lights) == 1 + len(stage.STUDIO_LIGHTS)
    assert [l.get("type") for l in lights].count("image") == 1
    assert all(float(l.get("intensity")) > 0 for l in lights)  # with any intensity set, MuJoCo's built-in light is off
    assert sum(l.get("castshadow") == "true" for l in lights if l.get("type") == "spot") >= 2
    texture = root.find("asset/texture")
    assert (texture.get("file"), texture.get("name")) == (stage.ENV_TEXTURE, root.find(".//light[@type='image']").get("texture"))
    assert root.find(".//geom[@name='floor']").get("friction").split()[0] == "0.4"
    assert {t.get("name") for t in root.iter("text")} == set(stage.text("studio"))
    assert not [n for n in root.iter("numeric") if "fallback" in n.get("name")]


def test_the_room_scene_leaves_every_light_without_an_intensity_and_exposure_is_a_numeric():
    import xml.etree.ElementTree as ET
    room = ET.fromstring(stage.scene_xml("x", 0.4, light="room"))
    assert len(list(room.iter("light"))) == len(stage.ROOM_LIGHTS)
    assert all(l.get("intensity") is None and l.get("type") == "spot" for l in room.iter("light"))
    assert room.find("asset/texture") is None
    assert {n.get("name") for n in room.iter("numeric")} == set(stage.ROOM_NUMERIC)
    stops = ET.fromstring(stage.scene_xml("x", 0.4, exposure=1.5))
    assert [n.get("data") for n in stops.iter("numeric") if n.get("name") == "filament.cg.exposure"] == ["1.5"]
    with pytest.raises(ValueError, match="studio, room"):
        stage.scene_xml("x", 0.4, light="dark")


def test_load_asset_rejects_missing_facts(tmp_path):
    fx.write(tmp_path / "a", friction={"slide": [0.5, 0.4, 0.3], "source": "x"})
    with pytest.raises(sbuild.BuildError, match="friction.slide"):
        sbuild.load_asset(tmp_path / "a")
    with pytest.raises(sbuild.BuildError, match="missing"):
        sbuild.load_asset(tmp_path / "nowhere")


def test_find_blender_needs_blender_4(tmp_path, monkeypatch):
    monkeypatch.setenv("FAB_BLENDER", str(tmp_path / "nope"))
    with pytest.raises(sbuild.BuildError, match="cannot run"):
        sbuild.find_blender()
    old = tmp_path / "blender"
    old.write_text("#!/bin/sh\necho 'Blender 3.6.1'\n")
    old.chmod(0o755)
    monkeypatch.setenv("FAB_BLENDER", str(old))
    with pytest.raises(sbuild.BuildError, match="Blender 4.x is needed"):
        sbuild.find_blender()
    monkeypatch.delenv("FAB_BLENDER")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(sbuild.BuildError, match="not found"):
        sbuild.find_blender()


def test_camera_fit_recovers_pose_and_rejects_degenerate_input():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.1, 0.1, (9, 3)) + [0, 0, 0.1]
    rv = Rotation.from_euler("xyz", [2.5, 0.2, -0.3]).as_rotvec()
    t, f, size = np.array([0.01, -0.02, 0.7]), 1100.0, (1280, 960)
    uv = fit.project(pts, rv, t, f, size)
    r = fit.fit(pts, uv + rng.normal(0, 0.3, uv.shape), size)
    assert r["reprojection_px"]["mean"] < 0.6
    assert r["focal_px"] == pytest.approx(f, rel=0.05)
    bad = uv.copy()
    bad[0] += 40
    assert fit.fit(pts, bad, size)["reprojection_px"]["max"] > 5  # a wrong pair shows up as error
    with pytest.raises(fit.FitError, match="at least 6"):
        fit.fit(pts[:5], uv[:5], size)
    flat = pts.copy()
    flat[:, 2] = 0.1
    with pytest.raises(fit.FitError, match="plane"):
        fit.fit(flat, uv, size)
    holed = uv.copy()
    holed[3, 1] = np.nan
    with pytest.raises(fit.FitError, match="finite"):
        fit.fit(pts, holed, size)


def test_importing_fab_agent_needs_neither_mujoco_nor_bpy():
    code = ("import sys, fab_agent, fab_agent.__main__, fab_agent.simasset.cli, fab_agent.simasset.build, "
            "fab_agent.simasset.fit; bad = [m for m in ('mujoco', 'bpy') if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_cli_prints_its_usage():
    out = subprocess.run([sys.executable, "-m", "fab_agent", "simasset", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "fab simasset build FOLDER" in out.stdout
    bad = subprocess.run([sys.executable, "-m", "fab_agent", "simasset", "frobnicate"], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode == 2


# --- the studio environment file --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def studio_file(tmp_path_factory):
    return envlight.write(tmp_path_factory.mktemp("env") / "studio_env.ktx")


def test_the_environment_file_is_a_small_deterministic_ktx1_cube_map_with_the_sh_key(studio_file, tmp_path):
    data = studio_file.read_bytes()
    assert data[:12] == b"\xabKTX 11\xbb\r\n\x1a\n" and len(data) < 5_000_000
    (endian, gl_type, type_size, gl_format, internal, base_format, width, height, depth, array, faces, levels, kv) = struct.unpack("<13I", data[12:64])
    assert (endian, gl_type, type_size, gl_format, internal, base_format) == (0x04030201, 0x140B, 2, 0x1908, 0x881A, 0x1908)
    assert (width, height, depth, array, faces) == (256, 256, 0, 0, 6) and levels == 5 and kv % 4 == 0
    assert data[64 + 4:64 + 7] == b"sh\x00"
    offset = 64 + kv
    for level in range(levels):  # each level: one size word, six faces of 8-byte texels
        face = struct.unpack("<I", data[offset:offset + 4])[0]
        assert face == 8 * (256 >> level) ** 2
        offset += 4 + 6 * face
    assert offset == len(data)
    assert envlight.write(tmp_path / "again.ktx").read_bytes() == data


def test_the_base_level_holds_the_environment_and_rougher_levels_are_blurrier(studio_file):
    chain, _ = envlight.read(studio_file)
    assert [c.shape[1] for c in chain] == [256, 128, 64, 32, 16]
    assert np.abs(chain[0][..., 0] - chain[0][..., 2]).max() == 0  # grey
    dirs, omega = envlight.cube_directions(256)
    exact = envlight.studio(dirs.reshape(-1, 3) @ envlight.CUBE_TO_WORLD.T).reshape(6, 256, 256)
    assert np.allclose(chain[0][..., 1], exact, rtol=2e-3, atol=1e-3)
    peaks = [c[..., 1].max() for c in chain]
    assert all(a > b for a, b in zip(peaks, peaks[1:])) and peaks[-1] > 0.9 * exact.mean()
    means = []
    for c in chain:
        d, w = envlight.cube_directions(c.shape[1])
        means.append(float((c[..., 1] * w).sum() / (4 * np.pi)))
    assert max(means) / min(means) < 1.04  # filtering moves light around; it does not make or lose any


def test_filtered_levels_follow_the_roughness_to_level_mapping_of_filament():
    assert [round(envlight.level_roughness(l, 5), 4) for l in range(5)] == [0.0, 0.1340, 0.2929, 0.5, 1.0]
    for level in range(1, 5):
        p = envlight.level_roughness(level, 5)
        assert 4 * p * (2 - p) == pytest.approx(level, abs=1e-6)


def test_the_sh_irradiance_agrees_with_a_numerical_integral_of_the_environment(studio_file):
    """E(n)/pi = integral of L(w) max(0, n.w) dw / pi, summed over a 512 px cube, against the file's nine coefficients."""
    _, sh = envlight.read(studio_file)
    assert np.allclose(sh[:, 0], sh[:, 1]) and np.allclose(sh[:, 0], sh[:, 2])
    dirs, omega = envlight.cube_directions(512)
    d = dirs.reshape(-1, 3)
    weight = omega.reshape(-1) * envlight.studio(d @ envlight.CUBE_TO_WORLD.T)
    normals = np.random.default_rng(3).normal(size=(400, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    exact = np.array([(weight * np.maximum(d @ n, 0)).sum() / np.pi for n in normals])
    from_sh = envlight.evaluate_sh(sh[:, 0], normals)
    assert np.abs(from_sh - exact).max() < 0.02 * exact.max()
    assert abs(from_sh.mean() - exact.mean()) < 0.01 * exact.mean()


def test_sh_of_simple_environments_have_the_known_irradiance():
    dirs, _ = envlight.cube_directions(64)
    sh = envlight.irradiance_sh(np.ones((6, 64, 64)))
    assert sh == pytest.approx([1, 0, 0, 0, 0, 0, 0, 0, 0], abs=2e-3)  # a uniform radiance of 1 gives E / pi = 1 everywhere
    sh = envlight.irradiance_sh(1 + dirs[..., 1])  # radiance 1 + y: E / pi = 1 + 2/3 n.y exactly, for any n
    n = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    assert envlight.evaluate_sh(sh, n) == pytest.approx([5 / 3, 1 / 3, 1.0], abs=3e-3)


@pytest.fixture
def counting_generator(monkeypatch):
    """`envlight.write` replaced by a fast stand-in that counts its calls; the cache goes to a fresh XDG_CACHE_HOME."""
    calls = []

    def fake(path, *args, **kwargs):
        calls.append(path)
        path.write_bytes(b"environment %d" % len(calls))
        return path

    monkeypatch.setattr(envlight, "write", fake)
    return calls


def test_the_studio_environment_is_made_once_per_user_and_copied_from_the_cache(counting_generator, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    first = envlight.studio_file(tmp_path / "a" / "env.ktx")
    second = envlight.studio_file(tmp_path / "b" / "env.ktx")
    assert len(counting_generator) == 1 and first.read_bytes() == second.read_bytes() == b"environment 1"
    cached = list((tmp_path / "cache" / "fab-agent" / "simasset").iterdir())
    assert sorted(p.suffix for p in cached) == [".ktx", ".sha256"]  # no temporary file is left behind
    assert envlight.cached_studio().parent == tmp_path / "cache" / "fab-agent" / "simasset"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert envlight.cache_dir() == tmp_path / "home" / ".cache" / "fab-agent" / "simasset"


def test_a_damaged_or_unverified_cache_file_is_made_again(counting_generator, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = envlight.cached_studio()
    path.write_bytes(b"damaged")  # the stored hash no longer matches
    assert envlight.studio_file(tmp_path / "x.ktx").read_bytes() == b"environment 2"
    path.with_name(path.name + ".sha256").unlink()  # a file without its hash is not trusted
    assert envlight.studio_file(tmp_path / "y.ktx").read_bytes() == b"environment 3"
    assert envlight.studio_file(tmp_path / "z.ktx").read_bytes() == b"environment 3"


def test_the_cache_name_follows_the_parameters_and_the_generator(monkeypatch):
    base = envlight.generator_key()
    assert base == envlight.generator_key() and len(base) == 20
    assert envlight.generator_key(size=128) != base and envlight.generator_key(samples=64) != base
    monkeypatch.setattr(envlight, "MIN_SIZE", 8)
    assert envlight.generator_key() != base


def test_an_unwritable_cache_falls_back_to_making_the_file_in_place(counting_generator, tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a folder")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    assert envlight.studio_file(tmp_path / "out" / "env.ktx").read_bytes() == b"environment 1"


def test_making_the_studio_environment_needs_little_memory(tmp_path):
    code = ("import sys, tracemalloc; from pathlib import Path; from fab_agent.simasset import envlight; tracemalloc.start(); "
            "envlight.write(Path(sys.argv[1]) / 'e.ktx'); print(tracemalloc.get_traced_memory()[1])")  # numpy reports to tracemalloc
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, capture_output=True, text=True, check=True)
    peak = int(done.stdout.split()[-1])
    assert peak < 200e6, f"{peak / 1e6:.0f} MB of arrays at the peak"


# --- Blender ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if BLENDER_REASON:
        pytest.skip(f"Blender: {BLENDER_REASON}")
    folder = fx.write(tmp_path_factory.mktemp("simasset") / "testbox")
    build_asset(folder)
    return folder


@needs_blender
def test_the_build_report_names_the_device_and_an_unknown_device_is_refused(built, tmp_path, monkeypatch):
    assert json.loads((built / "build" / "blender_report.json").read_text())["device"]["type"] == "CPU"
    assert json.loads((built / "build" / "build.json").read_text())["device"]["requested"] == "cpu"
    monkeypatch.setenv("FAB_BLENDER_DEVICE", "tpu")
    with pytest.raises(sbuild.BuildError, match="cpu or gpu"):
        sbuild.run_blender(fx.write(tmp_path / "t"))


@needs_blender
def test_a_gpu_bake_agrees_with_a_cpu_bake_within_noise_and_records_the_device(built, tmp_path, monkeypatch):
    from PIL import Image
    gpu = fx.write(tmp_path / "gpu")
    monkeypatch.setenv("FAB_BLENDER_DEVICE", "gpu")
    try:
        report = sbuild.run_blender(gpu)
    except sbuild.BuildError as err:
        if "neither an OptiX nor a CUDA device" in str(err):
            pytest.skip("no GPU that Blender can bake on")
        raise
    assert report["device"]["type"] in ("OPTIX", "CUDA") and report["device"]["devices"]
    for name in ("box_basecolor", "box_normal", "box_orm"):
        a = np.array(Image.open(built / "build" / "textures" / f"{name}.png")).astype(int)
        b = np.array(Image.open(gpu / "build" / "textures" / f"{name}.png")).astype(int)
        assert a.shape == b.shape
        diff = np.abs(a - b)
        assert diff.mean() < 0.5 and np.percentile(diff, 99.9) <= 8, f"{name}: mean {diff.mean():.3f}, max {diff.max()}"


@needs_blender
def test_build_writes_the_contract_files(built):
    b = built / "build"
    for rel in ("asset.xml", "scene.xml", "asset.glb", "meshes/box.obj", "meshes/box_hull.obj", "build.json", "manifest.json",
                "textures/box_basecolor.png", "textures/box_normal.png", "textures/box_normal_filament.png",
                "textures/box_normal_object.npy", "textures/box_orm.png", stage.ENV_TEXTURE):
        assert (b / rel).is_file(), rel
    assert stage.ENV_TEXTURE in json.loads((b / "manifest.json").read_text())
    assert f'file="{stage.ENV_TEXTURE}"' in (b / "scene.xml").read_text()
    assert (b / stage.ENV_TEXTURE).stat().st_size < 5_000_000
    for role in ("basecolor", "normal", "normal_filament", "orm"):
        info = png.read_info(b / "textures" / f"box_{role}.png")
        assert (info["width"], info["height"], info["channels"], info["bit_depth"]) == (64, 64, 3, 8)
    assert png.read_info(b / "textures" / "box_basecolor.png")["srgb_chunk"]
    obj = (b / "meshes" / "box.obj").read_text().splitlines()
    assert any(l.startswith("vn ") for l in obj) and any(l.startswith("vt ") for l in obj)
    assert all(len(l.split()) == 4 for l in obj if l.startswith("f "))  # triangles
    assert not any(l.startswith("vt ") for l in (b / "meshes" / "box_hull.obj").read_text().splitlines())
    glb = (b / "asset.glb").read_bytes()
    assert glb[:4] == b"glTF"
    n = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20:20 + n])
    assert len(gltf["images"]) == 3 and "occlusionTexture" in gltf["materials"][0]
    assert len(gltf["meshes"]) == 1  # only the visual object, not the collision hull or the bake source
    assert "/home/" not in (b / "asset.xml").read_text()
    assert 'file="textures/box_normal_filament.png"' in (b / "asset.xml").read_text()
    info = json.loads((b / "build.json").read_text())
    assert info["mujoco_version"].startswith("4.") and info["normal_maps"]["box"]["roundtrip_deg_p99"] < 1.0
    obj_normals = np.load(b / "textures" / "box_normal_object.npy")
    assert obj_normals.dtype == np.int16 and obj_normals.shape == (64, 64, 3)


@needs_blender
def test_baked_textures_hold_the_material(built):
    rep = json.loads((built / "build" / "blender_report.json").read_text())["objects"]["box"]
    assert rep["bake_source"] == "box__high"
    lin = rep["mean_basecolor_linear"]
    assert lin[0] > lin[2] * 1.5 or lin[2] > lin[0] * 1.5 or lin[1] > 0.05  # the checker's red and blue colours, not black
    from PIL import Image
    base = np.array(Image.open(built / "build" / "textures" / "box_basecolor.png")).astype(float)
    assert base.max() > 150 and base.reshape(-1, 3).max(axis=0)[0] > 150  # red squares are bright in sRGB
    orm = np.array(Image.open(built / "build" / "textures" / "box_orm.png")).astype(float)
    assert abs(orm[:, :, 1].max() / 255 - 0.4) < 0.01  # the roughness value of the material
    assert orm[:, :, 2].max() == 0  # not metallic
    assert orm[:, :, 0].max() > 200  # open surfaces are not occluded


def _asset_py(build_body: str) -> str:
    return fx.HELPERS + "\ndef build(asset):\n" + "\n".join("    " + l for l in build_body.strip("\n").splitlines()) + "\n"


STD = """
size = (0.1, 0.06, 0.04)
scene = bpy.context.scene
c = {n: bpy.data.collections.new(n) for n in ("visual", "collision")}
for x in c.values():
    scene.collection.children.link(x)
"""
VIS = """
box = _box("box", c["visual"], size)
_unwrap(box)
box.data.materials.append(_material())
"""
COL = '_box("hull", c["collision"], size)\n'

VIOLATIONS = {
    "no_uv": (STD + """
box = _box("box", c["visual"], size)
box.data.materials.append(_material())
""" + COL, "exactly one UV map"),
    "uv_range": (STD + VIS + """
for l in box.data.uv_layers[0].data:
    l.uv = (l.uv[0] * 3, l.uv[1])
""" + COL, "must lie in 0..1"),
    "uv_overlap": (STD + VIS + """
for l in box.data.uv_layers[0].data:
    l.uv = (0.1, 0.1)
for i, l in enumerate(box.data.uv_layers[0].data):
    l.uv = (0.1 + 0.8 * (i % 4 == 1), 0.1 + 0.8 * (i % 4 == 2))
""" + COL, "overlap"),
    "two_materials": (STD + VIS + "box.data.materials.append(_material())\n" + COL, "exactly one material"),
    "no_principled": (STD + """
box = _box("box", c["visual"], size)
_unwrap(box)
m = bpy.data.materials.new("m")
m.use_nodes = True
m.node_tree.nodes.clear()
m.node_tree.nodes.new("ShaderNodeOutputMaterial")
box.data.materials.append(m)
""" + COL, "Principled"),
    "not_convex": (STD + VIS + """
h = _box("hull", c["collision"], size)
h.data.vertices[0].co.z += 0.03
h.data.vertices[0].co.x += 0.04
for v in h.data.vertices:
    if v.co.z > 0.02 and v.co.x > 0 and v.co.y > 0:
        v.co.z = 0.005
""", "convex"),
    "extra_collection": (STD + VIS + COL + """
x = bpy.data.collections.new("props")
scene.collection.children.link(x)
""", "unknown collection"),
    "loose_object": (STD + VIS + COL + """
o = bpy.data.objects.new("loose", bpy.data.meshes.new("loose"))
scene.collection.objects.link(o)
""", "outside the collections"),
    "floating": (STD + VIS + """
h = _box("hull", c["collision"], size)
h.location.z = 0.05
""", "resting surface"),
    "empty_collision": (STD + VIS, "collision collection is empty"),
    "script_error": ("raise RuntimeError('boom')\n", "boom"),
    "script_exit": ("import sys\nsys.exit(0)\n", "asset.py failed"),
    "bake_extrusion_text": (STD + VIS + 'box["bake_extrusion"] = "abc"\n' + COL, "bake_extrusion must be a number"),
    "bake_extrusion_negative": (STD + VIS + 'box["bake_extrusion"] = -0.01\n' + COL, "bake_extrusion must be a number"),
}


@needs_blender
@pytest.mark.parametrize("case", sorted(VIOLATIONS))
def test_contract_violations_fail_the_build(tmp_path, case):
    body, message = VIOLATIONS[case]
    folder = fx.write(tmp_path / "a", asset_py=_asset_py(body))
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.build(folder)
    assert message in str(err.value)
    assert not (folder / "build" / "asset.xml").exists()


# --- the checks -------------------------------------------------------------------------------------------------

def run_check(folder: Path) -> dict:
    out = sim("check", folder, check=False)
    return {c["name"]: c for c in json.loads((folder / "build" / "report.json").read_text())["checks"]}


def variant(built: Path, tmp_path: Path, edit) -> dict:
    """Copy the built asset, apply `edit(folder)` and run the checks on the copy."""
    folder = tmp_path / "v"
    shutil.copytree(built, folder)
    edit(folder)
    return run_check(folder)


def edit_json(name, fn):
    def edit(folder):
        data = json.loads((folder / name).read_text())
        fn(data)
        (folder / name).write_text(json.dumps(data))
    return edit


def edit_text(rel, old, new):
    def edit(folder):
        p = folder / rel
        s = p.read_text()
        assert old in s
        p.write_text(s.replace(old, new))
    return edit


def edit_regex(rel, pattern, repl):
    import re

    def edit(folder):
        p = folder / rel
        s, n = re.subn(pattern, repl, p.read_text(), flags=re.S)
        assert n
        p.write_text(s)
    return edit


@needs_blender
@needs_sim
def test_every_check_passes_on_the_fixture(built):
    checks = run_check(built)
    assert {k: v["status"] for k, v in checks.items() if v["status"] == "fail"} == {}
    # without posed views the picture checks and the held-out photo are not run, and say why
    assert {k for k, v in checks.items() if v["status"] == "not_run"} == {"view_alignment", "view_depth", "view_position", "view_extra", "view_missing",
                                                                          "view_coverage", "view_clear", "held_out_photo"}
    assert all("no posed views" in checks[k]["reason"] for k in ("view_alignment", "view_depth", "view_position", "view_extra", "view_missing", "view_coverage", "view_clear"))
    for name in ("size_x", "size_y", "size_z", "model_mass_is_sourced_value", "mass_plausible_from_part_densities", "inertia_valid",
                 "inertia_matches_geometry", "collision_matches_visual", "textures_box", "drop_test", "slide_test", "sources",
                 "held_out_photo", "files_match_manifest"):
        assert name in checks
    assert checks["slide_test"]["measured"]["mu_estimated"] == pytest.approx(fx.FRICTION[1], rel=0.05)
    assert checks["drop_test"]["measured"]["worst_final_tilt_deg"] < 1
    assert len(checks["drop_test"]["measured"]["runs"]) == 8


FAILURES = {
    "size_x": (edit_json("asset.json", lambda a: a["size_m"].update(x=0.1 * 1.02)), "size_x"),
    "mass": (edit_json("asset.json", lambda a: a["mass_kg"].update(value=0.26)), "model_mass_is_sourced_value"),
    "collision": (edit_text("build/meshes/box_hull.obj", "v 0.050000 ", "v 0.070000 "), "collision_matches_visual"),
    "texture_corrupt": (lambda f: (f / "build/textures/box_normal_filament.png").write_bytes(b"not a png"), "asset_loads"),
    "texture_not_a_normal_map": (lambda f: png.write_rgb(f / "build/textures/box_normal_filament.png",
                                                         np.full((64, 64, 3), (255, 0, 0), np.uint8)), "textures_box"),
    "normal_map_differs_from_bake": (lambda f: np.save(f / "build/textures/box_normal_object.npy",
                                                       -np.load(f / "build/textures/box_normal_object.npy")), "textures_box"),
    "normal_map_other_mujoco": (edit_json("build/build.json", lambda b: b.update(mujoco_version="4.1.0")),
                                "normal_map_mujoco_version"),
    "texture_colourspace": (edit_text("build/asset.xml", 'colorspace="sRGB"', 'colorspace="linear"'), "textures_box"),
    "texture_role": (edit_text("build/asset.xml", '<layer role="orm"', '<layer role="roughness"'), "textures_box"),
    "drop_soft_contact": (edit_text("build/asset.xml", 'solref="0.005 1"', 'solref="0.3 1"'), "drop_test"),
    "slide_friction": (edit_text("build/asset.xml", 'friction="0.4 ', 'friction="0.2 '), "slide_test"),
    "com_outside": (edit_regex("build/asset.xml", r'(<inertial pos=")[^"]*"', r'\g<1>0 0 0.5"'), "com_inside_collision_bounds"),
    "source_missing": (edit_json("asset.json", lambda a: a["friction"].pop("source")), "sources"),
    "assumed_unlisted": (edit_json("asset.json", lambda a: a["mass_kg"].update(source="assumed")), "sources"),
    "no_held_out_photo": (edit_json("asset.json", lambda a: a["photos"][0].update(held_out=False)), "held_out_photo"),
    "normal_layer_required": (edit_regex("build/asset.xml", r'\s*<layer role="normal"[^>]*/>', ""), "textures_box"),
    "inertia_tensor": (edit_regex("build/asset.xml", r'fullinertia="[^"]*"', 'fullinertia="0.0002 0.0004 0.0005 0 0 0"'),
                       "inertia_matches_geometry"),
    "part_density_too_high": (edit_json("asset.json", lambda a: a["parts"][0].update(density_kg_m3=4200)),
                              "mass_plausible_from_part_densities"),
    "wedge_with_the_same_bounds": (lambda f: write_wedge_hull(f / "build/meshes/box_hull.obj"), "collision_matches_visual"),
    "hull_rests_tilted": (lambda f: tilt_hull_bottom(f / "build/meshes/box_hull.obj"), "drop_test"),
    "unseen_empty": (edit_json("asset.json", lambda a: a.update(unseen=[])), "sources"),
    "unseen_missing": (edit_json("asset.json", lambda a: a.pop("unseen")), "sources"),
    "source_placeholder": (edit_json("asset.json", lambda a: a["size_m"].update(source="TODO")), "sources"),
    "held_out_twice": (edit_json("asset.json", lambda a: a["photos"].append(dict(a["photos"][0]))), "held_out_photo"),
    "two_held_out": (edit_json("asset.json", lambda a: a["photos"].append({"file": "photos/held.png", "held_out": True,
                                                                         "shows": "x"})), "held_out_photo"),
    "manifest": (lambda f: (f / "build/meshes/box.obj").write_bytes((f / "build/meshes/box.obj").read_bytes() + b"# x\n"),
                 "files_match_manifest"),
}


@needs_blender
@needs_sim
@pytest.mark.parametrize("case", sorted(FAILURES))
def test_a_deliberate_defect_fails_its_check(built, tmp_path, case):
    edit, name = FAILURES[case]
    checks = variant(built, tmp_path, edit)
    if case == "com_outside":
        assert checks[name]["status"] == "fail"
    else:
        assert checks[name]["passed"] is False and checks[name]["status"] == "fail", checks[name]
    if case == "wedge_with_the_same_bounds":  # the bounding boxes agree: only the shape comparison sees the difference
        assert max(checks[name]["measured"]["bounds"]["deviation_m"]) < 1e-9
        assert checks[name]["measured"]["surface"]["worst"]["distance_m"] > 0.02
    if case == "hull_rests_tilted":
        assert 1.5 < checks[name]["measured"]["worst_final_tilt_deg"] < 2.5
    others = {k for k, v in checks.items() if v["status"] == "fail"} - {name}
    assert "size_y" not in others and "size_z" not in others


@needs_blender
@needs_sim
def test_an_invalid_inertia_fails(built):
    code = ("import json, sys; from pathlib import Path; from fab_agent.simasset import check; "
            "c = check.Context(Path(sys.argv[1])); c.model.body_inertia[c.body] = [1, 1, 3]; "
            "print(json.dumps(check.check_inertia(c)[0]))")
    out = subprocess.run(SIM_CMD + ["-c", code, str(built)], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1])["passed"] is False


@needs_blender
@needs_sim
def test_a_tall_asset_that_tips_is_not_run_for_sliding(tmp_path):
    folder = fx.write(tmp_path / "tall", size_m={"x": 0.02, "y": 0.02, "z": 0.2, "source": "test"})
    build_asset(folder)
    checks = run_check(folder)
    assert checks["slide_test"]["status"] == "not_run" and checks["slide_test"]["passed"] is False
    assert checks["slide_test"]["measured"] is None and "tips" in checks["slide_test"]["reason"]
    assert checks["drop_test"]["passed"] is False  # it falls over after the drop
    assert json.loads((folder / "build" / "report.json").read_text())["passed"] is False


@needs_sim
def test_a_missing_build_fails_every_check(tmp_path):
    fx.write(tmp_path / "a")
    checks = run_check(tmp_path / "a")
    assert list(checks) == ["asset_loads"] and checks["asset_loads"]["passed"] is False


# --- rendering --------------------------------------------------------------------------------------------------

def render_to(folder: Path, out: Path, pos, target, fov, size=(320, 240), file="scene.xml", up=None, light=None) -> np.ndarray:
    from PIL import Image
    extra = ["--up", *up] if up else []
    extra += ["--light", light] if light else []
    sim("render", folder, "--file", file, "--pos", *pos, "--target", *target, "--fov", fov, "--size", *size, "--out", out, *extra)
    return np.array(Image.open(out).convert("RGB"))


def project(points, pos, target, fov, size):
    """Pixels of world points seen by a camera at `pos` looking at `target` (world up +Z)."""
    from scipy.spatial.transform import Rotation
    r = fit._look_at(np.asarray(target, float), np.asarray(pos, float))
    f = size[1] / (2 * np.tan(np.radians(fov) / 2))
    return fit.project(np.asarray(points, float), Rotation.from_matrix(r).as_rotvec(), -r @ np.asarray(pos, float), f, size)


FLAT = """
size = (0.08, 0.08, 0.08)
scene = bpy.context.scene
c = {n: bpy.data.collections.new(n) for n in ("visual", "collision")}
for x in c.values():
    scene.collection.children.link(x)
box = _box("box", c["visual"], size)
box["texture_px"] = 16
_unwrap(box)
m = bpy.data.materials.new("flat")
m.use_nodes = True
pb = m.node_tree.nodes["Principled BSDF"]
pb.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
pb.inputs["Roughness"].default_value = 0.5
box.data.materials.append(m)
_box("hull", c["collision"], size)
"""


@needs_blender
@needs_sim
def test_flat_colour_renders_as_the_same_colour_the_material_declares(tmp_path):
    """A texture baked from a linear 0.5 grey must look like MuJoCo's own sRGB colour factor of 0.735."""
    folder = fx.write(tmp_path / "flat", asset_py=_asset_py(FLAT), size_m={"x": 0.08, "y": 0.08, "z": 0.08, "source": "t"})
    build_asset(folder)
    from PIL import Image
    base = np.array(Image.open(folder / "build/textures/box_basecolor.png"))
    assert base[8, 8].tolist() == [188, 188, 188]  # sRGB encoding of linear 0.5

    def centre(img):
        h, w = img.shape[:2]
        return img[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8].reshape(-1, 3).mean(axis=0)

    cam = dict(pos=(0.0, -0.01, 0.5), target=(0, 0, 0.08), fov=20)
    textured = centre(render_to(folder, tmp_path / "t.png", **cam))
    wrong = tmp_path / "wrong"
    shutil.copytree(folder, wrong)
    edit_text("build/asset.xml", 'name="box_basecolor" type="2d" file="textures/box_basecolor.png" colorspace="sRGB"',
              'name="box_basecolor" type="2d" file="textures/box_basecolor.png" colorspace="linear"')(wrong)
    linear = centre(render_to(wrong, tmp_path / "l.png", **cam))
    ref = tmp_path / "ref"
    shutil.copytree(folder, ref)
    edit_regex("build/asset.xml", r'<material name="box_mat">.*?</material>',
               '<material name="box_mat" rgba="0.7373 0.7373 0.7373 1" roughness="0.5" metallic="0"/>')(ref)
    reference = centre(render_to(ref, tmp_path / "r.png", **cam))
    print("textured", textured, "declared linear", linear, "reference", reference)
    assert np.abs(textured - reference).max() < 8
    assert np.abs(linear - reference).max() > 20  # the test can tell the colour spaces apart


QUAD = """
scene = bpy.context.scene
c = {n: bpy.data.collections.new(n) for n in ("visual", "collision")}
for x in c.values():
    scene.collection.children.link(x)
mesh = bpy.data.meshes.new("quad")
q = bpy.data.objects.new("quad", mesh)
c["visual"].objects.link(q)
bm = bmesh.new()
vs = [bm.verts.new((x, y, 0.005)) for x, y in ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05))]
face = bm.faces.new(vs)
uv = bm.loops.layers.uv.new("UVMap")
for loop in face.loops:
    x, y, _ = loop.vert.co
    loop[uv].uv = ((x / 0.1 + 0.5) * 0.9 + 0.05, (y / 0.1 + 0.5) * 0.9 + 0.05)
bm.to_mesh(mesh)
bm.free()
q["texture_px"] = 32
m = bpy.data.materials.new("uv")
m.use_nodes = True
nt = m.node_tree
pb = nt.nodes["Principled BSDF"]
coord = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
comb = nt.nodes.new("ShaderNodeCombineXYZ")
nt.links.new(coord.outputs["UV"], sep.inputs["Vector"])
nt.links.new(sep.outputs["X"], comb.inputs["X"])
nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
nt.links.new(comb.outputs["Vector"], pb.inputs["Base Color"])
pb.inputs["Roughness"].default_value = 0.8
q.data.materials.append(m)
h = _box("hull", c["collision"], (0.1, 0.1, 0.002))
"""


@needs_blender
@needs_sim
def test_uv_orientation_and_camera_projection_match_the_geometry(tmp_path):
    """Red grows with +X and green with +Y on the plate; its edges fall where the camera model projects them."""
    folder = fx.write(tmp_path / "quad", asset_py=_asset_py(QUAD), size_m={"x": 0.1, "y": 0.1, "z": 0.005, "source": "t"})
    build_asset(folder)
    cam = dict(pos=(0.10, -0.14, 0.2), target=(0, 0, 0.005), fov=40, size=(640, 480))
    img = render_to(folder, tmp_path / "q.png", **cam).astype(float)

    def at(x, y, z=0.005):
        (u, v), = project([[x, y, z]], **cam)
        return img[int(round(v)), int(round(u))]

    lo, hi = -0.035, 0.035
    for y in (lo, hi):
        assert at(hi, y)[0] > at(lo, y)[0] + 20, "red does not grow with +X"
    for x in (lo, hi):
        assert at(x, hi)[1] > at(x, lo)[1] + 20, "green does not grow with +Y"

    def saturation(p):
        return p.max() - p.min()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        inside, outside = at(0.046 * dx, 0.046 * dy), at(0.054 * dx, 0.054 * dy)
        assert saturation(inside) > 40 > saturation(outside), (dx, dy, inside, outside)


PLATE = """
import math
scene = bpy.context.scene
c = {n: bpy.data.collections.new(n) for n in ("visual", "collision", "highres")}
for x in c.values():
    scene.collection.children.link(x)
Z0 = 0.005


def quad(name, collection, tilt_deg=0.0):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    a = math.radians(tilt_deg)
    pts = []
    for x, y in ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05)):
        pts.append(bm.verts.new((x * math.cos(a), y, Z0 + x * math.sin(a) * -1)))
    f = bm.faces.new(pts)
    for loop, (x, y) in zip(f.loops, ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05))):
        loop[uv].uv = ((x / 0.1 + 0.5) * 0.96 + 0.02, (y / 0.1 + 0.5) * 0.96 + 0.02)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def grey():
    m = bpy.data.materials.new("grey")
    m.use_nodes = True
    pb = m.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    pb.inputs["Roughness"].default_value = 0.9
    return m


low = quad("plate", c["visual"])
low["texture_px"] = 32
low.data.materials.append(grey())
_box("hull", c["collision"], (0.1, 0.1, 0.002))
"""
TILT_DEG = 30.0


@needs_blender
def test_the_baked_normal_map_encodes_a_tilt_in_the_opengl_convention(tmp_path):
    """The plate's bake source is tilted toward +X (a rotation about Y): its normal is (sin, 0, cos) in tangent space."""
    from PIL import Image
    body = PLATE + f'quad("plate__high", c["highres"], {TILT_DEG})\n'
    folder = fx.write(tmp_path / "tilt", asset_py=_asset_py(body), size_m={"x": 0.1, "y": 0.1, "z": 0.03, "source": "t"})
    build_asset(folder)
    px = np.array(Image.open(folder / "build/textures/plate_normal.png")).astype(float)[12:20, 12:20].reshape(-1, 3).mean(axis=0)
    t = np.radians(TILT_DEG)
    expect = (np.array([np.sin(t), 0.0, np.cos(t)]) * 0.5 + 0.5) * 255
    assert np.abs(px - expect).max() < 4, (px, expect)


@needs_sim
@pytest.mark.parametrize("euler", [(0, 0, 0), (37, 61, 0), (90, 0, -50)], ids=["aligned", "rotated_a", "rotated_b"])
def test_normal_maps_light_a_curved_mesh_like_the_normals_they_encode(tmp_path, euler):
    """A sphere whose map holds a bumpy normal field renders like the same sphere carrying that field as vertex normals.

    The mesh is turned three ways so that MuJoCo's principal-axis alignment differs; each sphere has normals pointing to -y
    in the compiled frame. The mean grey-level difference (0..255) over the sphere's pixels must stay under 1.5, against
    more than 10 times that for a map written as if the frame were the identity.
    """
    work = tmp_path / "probe"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run(SIM_CMD + [str(ROOT / "tests" / "simasset_probe.py"), str(work), *map(str, euler)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
    assert line, out.stdout[-1500:] + out.stderr[-1500:]
    result = json.loads(line[0][len("RESULT"):])
    print(euler, "mesh_quat", result["mesh_quat"], "min n.y", result["min_corner_ny"],
          [(round(c["map_mean"], 2), round(c["map_p99"], 1), round(c["naive_mean"], 1)) for c in result["cameras"]])
    assert result["min_corner_ny"] < -0.999
    assert result["write_maps"]["objects"]["map"]["roundtrip_deg_p99"] < 1.0
    for cam in result["cameras"]:
        assert cam["map_mean"] < 1.5 and cam["map_p99"] < 12
        assert cam["naive_mean"] > 10 * cam["map_mean"]


DOME = """
import math
scene = bpy.context.scene
c = {n: bpy.data.collections.new(n) for n in ("visual", "collision", "highres")}
for x in c.values():
    scene.collection.children.link(x)
N, H, SIGMA, Z0 = 48, 0.010, 0.015, 0.005


def height(x, y):
    return Z0 + H * math.exp(-(x * x + y * y) / (2 * SIGMA ** 2))


def grid(name, collection, domed):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    verts = {}
    for i in range(N + 1):
        for j in range(N + 1):
            x, y = -0.05 + 0.1 * i / N, -0.05 + 0.1 * j / N
            verts[i, j] = bm.verts.new((x, y, height(x, y) if domed else Z0))
    for i in range(N):
        for j in range(N):
            f = bm.faces.new((verts[i, j], verts[i + 1, j], verts[i + 1, j + 1], verts[i, j + 1]))
            f.smooth = True
            for loop in f.loops:
                x, y, _ = loop.vert.co
                loop[uv].uv = ((x / 0.1 + 0.5) * 0.96 + 0.02, (y / 0.1 + 0.5) * 0.96 + 0.02)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def quad(name, collection):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    f = bm.faces.new([bm.verts.new((x, y, Z0)) for x, y in ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05))])
    for loop in f.loops:
        x, y, _ = loop.vert.co
        loop[uv].uv = ((x / 0.1 + 0.5) * 0.96 + 0.02, (y / 0.1 + 0.5) * 0.96 + 0.02)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def grey():
    m = bpy.data.materials.new("grey")
    m.use_nodes = True
    pb = m.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    pb.inputs["Roughness"].default_value = 0.45
    return m


_box("hull", c["collision"], (0.1, 0.1, 0.002))
"""
DOME_BAKED = DOME + """
low = quad("plate", c["visual"])
low["texture_px"] = 256
low.data.materials.append(grey())
grid("plate__high", c["highres"], True)
"""
DOME_REFERENCE = DOME + """
ref = grid("plate", c["visual"], False)
ref["texture_px"] = 16
ref.data.materials.append(grey())
"""


@needs_blender
@needs_sim
def test_a_baked_dome_lights_a_flat_plate_like_its_analytic_normals(tmp_path):
    """Baked from a dome and turned into Filament's frame, the map lights a 2-triangle plate like the dome's own normals.

    The reference is a finely divided flat plate whose vertex normals are the dome's analytic normals. The pictures use the
    room light, whose directional spots show the normals; the soft studio light hides them.
    """
    size = {"x": 0.1, "y": 0.1, "z": 0.015, "source": "t"}
    mapped = fx.write(tmp_path / "mapped", asset_py=_asset_py(DOME_BAKED), size_m=size)
    ref = fx.write(tmp_path / "ref", asset_py=_asset_py(DOME_REFERENCE), size_m=size)
    build_asset(mapped)
    build_asset(ref)
    obj = ref / "build/meshes/plate.obj"
    verts = [l.split()[1:4] for l in obj.read_text().splitlines() if l.startswith("v ")]
    sigma2, h = 0.015 ** 2, 0.010
    normals = []
    for x, y, _ in verts:
        x, y = float(x), float(y)
        g = h * np.exp(-(x * x + y * y) / (2 * sigma2))
        n = np.array([g * x / sigma2, g * y / sigma2, 1.0])
        normals.append(n / np.linalg.norm(n))
    lines = [l for l in obj.read_text().splitlines() if not l.startswith(("vn ", "f "))]
    faces = [l for l in obj.read_text().splitlines() if l.startswith("f ")]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals]
    for l in faces:
        corners = []
        for tok in l.split()[1:]:
            v, t, _ = tok.split("/")
            corners.append(f"{v}/{t}/{v}")
        lines.append("f " + " ".join(corners))
    obj.write_text("\n".join(lines) + "\n")
    cams = [dict(pos=(0.09, -0.12, 0.12), target=(0, 0, 0.01), fov=35), dict(pos=(-0.1, -0.05, 0.1), target=(0, 0, 0.01), fov=35),
            dict(pos=(0.02, 0.12, 0.09), target=(0, 0, 0.01), fov=35), dict(pos=(0.0, 0.0, 0.25), target=(0, 0, 0.01), fov=30)]
    errors = []
    for k, cam in enumerate(cams):
        a = render_to(mapped, tmp_path / f"m{k}.png", size=(480, 360), light="room", **cam).astype(float)
        b = render_to(ref, tmp_path / f"r{k}.png", size=(480, 360), light="room", **cam).astype(float)
        pix = project([(x, y, 0.005) for x in (-0.05, 0.05) for y in (-0.05, 0.05)], size=(480, 360), **cam)
        lo, hi = pix.min(axis=0).astype(int) + 6, pix.max(axis=0).astype(int) - 6
        sl = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
        errors.append((float(np.abs(a[sl] - b[sl]).mean()), float(np.percentile(np.abs(a[sl] - b[sl]).mean(axis=2), 99))))
        assert errors[-1][0] < 0.5, errors
    print("dome plate, mean and 99th percentile grey-level difference per camera:", errors)
    plain = tmp_path / "plain"  # the same asset with the standard tangent-space map: not what Filament needs
    shutil.copytree(mapped, plain)
    shutil.copy(plain / "build/textures/plate_normal.png", plain / "build/textures/plate_normal_filament.png")
    a = render_to(plain, tmp_path / "plain.png", size=(480, 360), light="room", **cams[0]).astype(float)
    b = render_to(ref, tmp_path / "r0.png", size=(480, 360), light="room", **cams[0]).astype(float)
    pix = project([(x, y, 0.005) for x in (-0.05, 0.05) for y in (-0.05, 0.05)], size=(480, 360), **cams[0])
    lo, hi = pix.min(axis=0).astype(int) + 6, pix.max(axis=0).astype(int) - 6
    control = float(np.abs(a - b)[lo[1]:hi[1], lo[0]:hi[0]].mean())
    print("the tangent-space map instead:", control)
    assert control > 10 * errors[0][0]


def box_corners():
    sx, sy, sz = fx.SIZE
    return [(x * sx / 2, y * sy / 2, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (0, 1)]


def project_roll(points, pos, target, fov, size, up):
    """Like `project`, for a camera rolled so that `up` points up in the image."""
    from scipy.spatial.transform import Rotation
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = (target - pos) / np.linalg.norm(target - pos)
    y_up = np.asarray(up, float) - z * (np.asarray(up, float) @ z)
    y_up /= np.linalg.norm(y_up)
    r = np.stack([np.cross(z, y_up), -y_up, z])
    f = size[1] / (2 * np.tan(np.radians(fov) / 2))
    return fit.project(np.asarray(points, float), Rotation.from_matrix(r).as_rotvec(), -r @ pos, f, size)


@needs_blender
@needs_sim
@pytest.mark.parametrize("up", [None, (0.3, 0.0, 1.0)], ids=["upright", "rolled"])
def test_compare_recovers_the_camera_of_a_photo(built, tmp_path, up):
    """A render from a known (optionally rolled) camera stands in for a photo: compare must find that camera again."""
    from PIL import Image
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=(640, 480))
    photo = render_to(folder, folder / "photos" / "view.png", **cam, up=up)
    edit_json("asset.json", lambda a: a["photos"].append({"file": "photos/view.png", "held_out": False, "shows": "a render"}))(folder)
    pts = box_corners()
    uv = (project(pts, **cam) if up is None else project_roll(pts, up=up, **cam))
    pairs = {"photo": "photos/view.png", "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, uv)]}
    (folder / "pairs.json").write_text(json.dumps(pairs))
    out = json.loads(sim("compare", folder, folder / "pairs.json").stdout)
    assert out["reprojection_px"]["max"] < 0.5
    assert out["focal_px"] == pytest.approx(240 / np.tan(np.radians(19)), rel=0.01)
    assert out["renderer"]["renderer"] == "filament" and out["held_out"] is False
    side = np.array(Image.open(out["image"]).convert("RGB")).astype(float)
    assert side.shape == (480, 1280, 3)
    left, right = side[:, :640], side[:, 640:]
    plain = np.abs(left - right).sum(axis=2) > 0
    marked = np.abs(left - photo.astype(float)).sum(axis=2) > 0  # pixels the markers drew over
    keep = ~marked & ~(np.abs(right - photo.astype(float)).sum(axis=2) > 0)
    assert np.abs(left - right)[keep].mean() < 2.0, "the render from the fitted camera differs from the photo"


@needs_blender
@needs_sim
def test_compare_reports_a_wrong_pair_and_refuses_too_few(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=(640, 480))
    render_to(folder, folder / "photos" / "view.png", **cam)
    edit_json("asset.json", lambda a: a["photos"].append({"file": "photos/view.png", "held_out": True, "shows": "a render"}))(folder)
    pts = box_corners()
    uv = project(pts, **cam)
    uv[2] += (35, -25)
    pairs = {"photo": "photos/view.png", "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, uv)]}
    (folder / "pairs.json").write_text(json.dumps(pairs))
    out = json.loads(sim("compare", folder, folder / "pairs.json", "--final").stdout)
    assert out["reprojection_px"]["max"] > 5 and out["held_out"] is True
    pairs["pairs"] = pairs["pairs"][:4]
    (folder / "few.json").write_text(json.dumps(pairs))
    bad = sim("compare", folder, folder / "few.json", "--final", check=False)
    assert bad.returncode == 1 and "at least 6" in bad.stderr


@needs_blender
@needs_sim
@pytest.mark.parametrize("size", [(640, 480), (480, 640)], ids=["landscape", "portrait"])
def test_compare_with_a_given_focal_length_fits_the_pose_alone_and_says_so(built, tmp_path, size):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=size)
    render_to(folder, folder / "photos" / "view.png", **cam)
    edit_json("asset.json", lambda a: a["photos"].append({"file": "photos/view.png", "held_out": False, "shows": "a render"}))(folder)
    pts = box_corners()
    focal = size[1] / (2 * np.tan(np.radians(19)))  # fov 38 spans the height of the picture
    pairs = {"photo": "photos/view.png", "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, project(pts, **cam))]}

    def compare(spec, name="p.json"):
        (folder / name).write_text(json.dumps(spec))
        return sim("compare", folder, folder / name, check=False)

    done = compare(pairs)
    assert done.returncode == 0, done.stderr
    free = json.loads(done.stdout)
    assert free["focal_given"] is False
    given = json.loads(compare({**pairs, "focal_px": focal}).stdout)
    assert given["focal_given"] is True and given["focal_px"] == pytest.approx(focal) and given["reprojection_px"]["max"] < 0.5
    assert given["fovy_deg"] == pytest.approx(38.0, abs=0.05)
    four = json.loads(compare({**pairs, "pairs": [pairs["pairs"][i] for i in (0, 3, 5, 6)], "focal_px": focal}).stdout)
    assert four["focal_given"] is True and four["reprojection_px"]["max"] < 1.0
    for bad in (0, -5, "wide", None, 1e9):
        refused = compare({**pairs, "focal_px": bad})
        assert refused.returncode == 1 and "focal_px" in refused.stderr, (bad, refused.stderr)


@needs_blender
@needs_sim
def test_render_uses_filament_and_both_files(built, tmp_path):
    from PIL import Image
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    out = json.loads(sim("render", folder, "--size", 320, 240).stdout)
    assert out["renderer"] == {"renderer": "filament", "backend": "vulkan", "mujoco": "4.2.0"}
    scene = np.array(Image.open(folder / "build/renders/render.png"))
    assert scene.shape == (240, 320, 3) and scene.std() > 5
    sim("render", folder, "--file", "asset.xml", "--size", 320, 240, "--out", folder / "asset.png")
    assert np.array(Image.open(folder / "asset.png")).shape == (240, 320, 3)
    assert out["lighting"] == {"light": "studio", "exposure": 0.0}
    for light in ("room", "studio"):
        sim("render", folder, "--file", "asset.xml", "--light", light, "--size", 320, 240, "--out", folder / f"{light}.png")
    assert not np.array_equal(np.array(Image.open(folder / "room.png")), np.array(Image.open(folder / "studio.png")))
    wrong = sim("render", folder, "--light", "dark", check=False)
    assert wrong.returncode == 2 and "studio" in wrong.stderr and "room" in wrong.stderr
    too_big = sim("render", folder, "--size", 1281, 960, check=False)
    assert too_big.returncode == 1 and "exceeds" in too_big.stderr
    missing = sim("render", tmp_path / "nowhere", check=False)
    assert missing.returncode == 1 and "run `fab simasset build" in missing.stderr


@needs_blender
@needs_sim
def test_exposure_scales_the_picture_and_the_light_option_is_reported(built, tmp_path):
    from PIL import Image
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    floor = {}
    for stops in (0.0, 1.0):
        out = json.loads(sim("render", folder, "--exposure", stops, "--size", 320, 240, "--out", folder / f"e{stops}.png").stdout)
        assert out["lighting"] == {"light": "studio", "exposure": stops}
        floor[stops] = lin(np.array(Image.open(folder / f"e{stops}.png"))[200:230, 10:60].reshape(-1, 3)).mean()
    assert floor[1.0] / floor[0.0] == pytest.approx(2.0, rel=0.1)  # one stop is a factor of two in linear light
    room = json.loads(sim("render", folder, "--light", "room", "--size", 320, 240, "--out", folder / "r.png").stdout)
    assert room["lighting"] == {"light": "room", "exposure": 0.0}


@needs_blender
@needs_sim
def test_a_damaged_environment_file_is_reported_in_plain_words(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    (folder / "build" / stage.ENV_TEXTURE).write_bytes(b"junk" * 50)
    done = sim("render", folder, "--size", 320, 240, "--out", folder / "x.png", check=False)
    text = done.stdout + done.stderr
    assert done.returncode != 0 and "may be damaged" in text and "Traceback" not in text, text


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "NaN", "x"])
def test_a_non_finite_exposure_is_refused_by_the_command_line_and_by_the_stage(bad, tmp_path):
    with pytest.raises(ValueError, match="exposure"):
        stage.numeric("studio", float(bad) if bad != "x" else bad)
    done = subprocess.run([sys.executable, "-m", "fab_agent.simasset.render", "render", str(tmp_path), "--exposure", bad],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 2 and "--exposure" in done.stderr


@needs_sim
def test_anything_but_filament_over_vulkan_is_refused():
    code = ("from fab_agent.simasset import render\n"
            "class I: pass\n"
            "for r, b in (('classic', 'opengl'), ('filament', 'opengl'), ('classic', 'vulkan')):\n"
            "    i = I(); i.renderer, i.backend = r, b\n"
            "    try:\n"
            "        render.assert_filament(i)\n"
            "    except render.RenderError as e:\n"
            "        print('refused', r, b)\n"
            "i = I(); i.renderer, i.backend = 'filament', 'vulkan'; render.assert_filament(i); print('accepted')\n")
    out = subprocess.run(SIM_CMD + ["-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[:4] == ["refused classic opengl", "refused filament opengl", "refused classic vulkan", "accepted"]


# --- asset.json rules -------------------------------------------------------------------------------------------

def good_asset(**overrides) -> dict:
    asset = {"name": "x", "size_m": {"x": 0.1, "y": 0.1, "z": 0.1, "source": "s"}, "mass_kg": {"value": 1.0, "source": "s"},
             "friction": {"slide": [0.3, 0.4, 0.5], "source": "s"}}
    asset.update(overrides)
    return asset


def test_the_schema_accepts_a_good_file_and_names_the_field_of_each_problem():
    from fab_agent.simasset import schema
    assert schema.problems(good_asset()) == []
    assert schema.problems(good_asset(parts=[{"name": "a", "density_kg_m3": 900}])) == []
    cases = [
        (dict(name="a b"), "name:"),
        (dict(name="ok\n"), "name:"),  # a newline at the end is not part of the allowed characters
        (dict(mass_kg={"value": 0}), "mass_kg.value"),
        (dict(mass_kg={"value": -1}), "mass_kg.value"),
        (dict(size_m={"x": 0.1, "y": 0.0, "z": 0.1}), "size_m.y"),
        (dict(friction={"slide": [0.4, 0.3, 0.5]}), "friction.slide"),
        (dict(friction={"slide": [0.0, 0.3, 0.5]}), "friction.slide[0]"),
        (dict(friction={"slide": [0.3, 0.4]}), "friction.slide"),
        (dict(parts=[{"name": "a", "density_kg_m3": 0}]), "parts[0].density_kg_m3"),
        (dict(parts=[{"name": "a b", "density_kg_m3": 5}]), "parts[0].name"),
        (dict(parts=[{"name": "a"}, {"name": "a"}]), "parts: names must be unique"),
        (dict(photos=[{"held_out": True}]), "photos[0]"),
        (dict(unseen="all"), "unseen"),
        (dict(com_m={"value": [0, 0]}), "com_m.value"),
    ]
    for override, field in cases:
        problems = schema.problems(good_asset(**override))
        assert problems and any(field in p for p in problems), (override, problems)
    assert any(p.startswith("mass_kg") for p in schema.problems({k: v for k, v in good_asset().items() if k != "mass_kg"}))
    assert schema.problems([]) == ["asset.json: must be a JSON object"]


def test_load_asset_reports_every_problem_with_its_field(tmp_path):
    fx.write(tmp_path / "a", mass_kg={"value": 0, "source": "s"}, friction={"slide": [0.0, 0.4, 0.5], "source": "s"})
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.load_asset(tmp_path / "a")
    assert "mass_kg.value" in str(err.value) and "friction.slide[0]" in str(err.value)
    (tmp_path / "a" / "asset.json").write_text("{not json")
    with pytest.raises(sbuild.BuildError, match="not valid JSON"):
        sbuild.load_asset(tmp_path / "a")


def test_the_manifest_hashes_only_what_build_writes(tmp_path):
    b = tmp_path / "build"
    for rel in ("asset.xml", "scene.xml", "build.json", "asset.glb", "blender_report.json", "meshes/a.obj", "textures/a.png"):
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_text(rel)
    before = sbuild.hash_tree(b)
    (b / "renders").mkdir()
    (b / "renders" / "render.png").write_text("a picture")
    (b / "report.json").write_text("{}")
    (b / "manifest.json").write_text("{}")
    assert sbuild.hash_tree(b) == before
    assert set(before) == {"asset.xml", "scene.xml", "build.json", "asset.glb", "blender_report.json", "meshes/a.obj", "textures/a.png"}


# --- Blender runs: failures are reported, nothing stale survives -------------------------------------------------

def fake_blender(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "fake_blender"
    path.write_text(f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "Blender 4.2.1"; exit 0; fi\n'
                    f'echo "$@" > {tmp_path}/args.txt\n{body}\n')
    path.chmod(0o755)
    return path


def test_blender_is_told_to_exit_nonzero_when_python_fails_and_its_error_is_shown(tmp_path, monkeypatch):
    folder = fx.write(tmp_path / "a")
    monkeypatch.setenv("FAB_BLENDER", str(fake_blender(tmp_path, 'echo "RuntimeError: the real cause" >&2\nexit 1')))
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.run_blender(folder)
    assert "exited with 1" in str(err.value) and "the real cause" in str(err.value)
    assert "--python-exit-code 1" in (tmp_path / "args.txt").read_text()


def test_a_blender_run_without_a_report_is_a_failure(tmp_path, monkeypatch):
    folder = fx.write(tmp_path / "a")
    monkeypatch.setenv("FAB_BLENDER", str(fake_blender(tmp_path, "exit 0")))
    with pytest.raises(sbuild.BuildError, match="wrote no report"):
        sbuild.run_blender(folder)


def test_a_failed_run_leaves_no_output_of_an_earlier_build(tmp_path, monkeypatch):
    folder = fx.write(tmp_path / "a")
    out = folder / "build"
    out.mkdir()
    for name in sbuild.STALE_FILES:
        (out / name).write_text('{"errors": []}')
    (out / "meshes").mkdir()
    (out / "meshes" / "old.obj").write_text("v 0 0 0")
    monkeypatch.setenv("FAB_BLENDER", str(fake_blender(tmp_path, "exit 3")))
    with pytest.raises(sbuild.BuildError):
        sbuild.run_blender(folder)
    assert [n for n in sbuild.STALE_FILES if (out / n).exists()] == []
    assert not (out / "meshes").exists()


def test_a_blender_run_that_takes_too_long_is_a_build_error(tmp_path, monkeypatch):
    folder = fx.write(tmp_path / "a")
    monkeypatch.setenv("FAB_BLENDER", str(fake_blender(tmp_path, "exec sleep 60")))
    monkeypatch.setattr(sbuild, "MAX_BLENDER_SECONDS", 1)
    with pytest.raises(sbuild.BuildError, match="did not finish within 1 s"):
        sbuild.run_blender(folder)


@needs_blender
def test_a_script_error_does_not_reuse_an_earlier_good_build(tmp_path):
    folder = fx.write(tmp_path / "a")
    build_asset(folder)
    assert (folder / "build" / "asset.xml").is_file()
    broken = fx.ASSET_PY.replace('box["texture_px"] = 64', 'box["texture_px"] = 64\n    box["bake_extrusion"] = "abc"')
    assert broken != fx.ASSET_PY
    (folder / "asset.py").write_text(broken)
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.build(folder)
    assert "bake_extrusion" in str(err.value)
    for name in ("asset.xml", "scene.xml", "build.json", "manifest.json", "asset.glb", "report.json"):
        assert not (folder / "build" / name).exists(), name


@needs_blender
def test_an_exception_inside_the_blender_run_is_reported_with_its_traceback(tmp_path):
    patch = ('def build(asset):\n    import sys\n    def boom(*a, **k):\n        raise RuntimeError("bake exploded")\n'
             '    sys._getframe(1).f_globals["bake_object"] = boom\n')
    folder = fx.write(tmp_path / "a", asset_py=fx.ASSET_PY.replace("def build(asset):\n", patch))
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.build(folder)
    assert "bake exploded" in str(err.value) and "Traceback" in str(err.value)
    assert not (folder / "build" / "asset.xml").exists()


# --- mass properties, winding, overlap --------------------------------------------------------------------------

def write_two_boxes(meshes: Path, flip_second=False, lift=0.2):
    meshes.mkdir(parents=True, exist_ok=True)
    write_box_obj(meshes / "a.obj", (0.1, 0.1, 0.1))
    write_box_obj(meshes / "b.obj", (0.1, 0.1, 0.1))
    lines = []
    for line in (meshes / "b.obj").read_text().splitlines():
        if line.startswith("v "):
            x, y, z = map(float, line.split()[1:])
            line = f"v {x} {y} {z + lift}"
        elif line.startswith("f ") and flip_second:
            line = "f " + " ".join(reversed(line.split()[1:]))
        lines.append(line)
    (meshes / "b.obj").write_text("\n".join(lines) + "\n")
    write_box_obj(meshes / "hull.obj", (0.1, 0.1, 0.3))


def two_box_asset():
    return {"mass_kg": {"value": 3.0}, "parts": [{"name": "a", "density_kg_m3": 1000}, {"name": "b", "density_kg_m3": 3000}]}


def test_orient_makes_a_closed_mesh_consistently_outward():
    from fab_agent.simasset import meshgeom
    v = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    quads = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    t = np.array([[q[0] - 1, q[k] - 1, q[k + 1] - 1] for q in quads for k in (1, 2)])
    fixed, info = meshgeom.orient(v, t)
    assert info == {"closed": True, "consistent": True, "flipped": 0, "volume_m3": pytest.approx(1.0)}
    inverted, info = meshgeom.orient(v, t[:, [0, 2, 1]])
    assert info["flipped"] == len(t) and info["volume_m3"] == pytest.approx(1.0) and meshgeom.signed_volume(v, inverted) > 0
    mixed = t.copy()
    mixed[[0, 5, 9]] = mixed[[0, 5, 9]][:, [0, 2, 1]]  # three triangles reversed
    fixed, info = meshgeom.orient(v, mixed)
    assert info["consistent"] and info["closed"] and meshgeom.signed_volume(v, fixed) == pytest.approx(1.0)
    open_mesh, info = meshgeom.orient(v, t[:-2])
    assert info["closed"] is False


def test_an_inverted_part_does_not_change_the_mass_split(tmp_path):
    write_two_boxes(tmp_path / "build" / "meshes")
    report = {"objects": {"a": {"closed": True}, "b": {"closed": True}}, "collision": {"hull": {}}}
    right = sbuild.mass_properties(tmp_path, two_box_asset(), report)
    write_two_boxes(tmp_path / "build" / "meshes", flip_second=True)
    flipped = sbuild.mass_properties(tmp_path, two_box_asset(), report)
    assert right["method"] == flipped["method"] == "parts"
    assert right["com_m"][2] == pytest.approx((1000 * 0.05 + 3000 * 0.25) / 4000)  # densities 1:3 over the two cubes
    assert flipped["com_m"] == pytest.approx(right["com_m"]) and np.array(flipped["inertia_kg_m2"]) == pytest.approx(np.array(right["inertia_kg_m2"]))
    assert flipped["winding_fixed"] == ["b"] and any("winding" in w for w in flipped["warnings"])


def test_overlapping_parts_and_hulls_are_reported(tmp_path):
    report = {"objects": {"a": {"closed": True}, "b": {"closed": True}}, "collision": {"hull": {}}}
    write_two_boxes(tmp_path / "build" / "meshes")
    assert sbuild.mass_properties(tmp_path, two_box_asset(), report)["overlap_fraction"] == pytest.approx(0.0, abs=1e-6)
    write_two_boxes(tmp_path / "build" / "meshes", lift=0.05)  # the second cube spans z = 0.05..0.15, the first 0..0.1
    props = sbuild.mass_properties(tmp_path, two_box_asset(), report)
    assert props["overlap_fraction"] == pytest.approx(0.25, abs=0.03)  # half of one of the two equal cubes
    assert any("overlap" in w for w in props["warnings"])


# --- checks that read only asset.json and files: they run without MuJoCo --------------------------------------------

def stub_context(folder: Path, asset: dict):
    import types
    return types.SimpleNamespace(asset=asset, folder=folder)


def test_sources_reject_placeholders_and_unnamed_assumptions(tmp_path):
    from fab_agent.simasset import check
    base = json.loads((fx.write(tmp_path / "a") / "asset.json").read_text())

    def run(**edits):
        a = json.loads(json.dumps(base))
        for key, value in edits.items():
            if key == "mass_source":
                a["mass_kg"]["source"] = value
            else:
                a[key] = value
        return check.check_sources(stub_context(tmp_path / "a", a))

    assert run()["passed"]
    for bad in ("TODO", "todo: find it", "x", "?", "unknown", "N/A", "-", "", "  ", "tbd", "a"):
        assert not run(mass_source=bad)["passed"], bad
    assert run(mass_source="data sheet, page 2")["passed"]
    assert not run(mass_source="assumed")["passed"]  # not named in `assumed`
    assert run(mass_source="Assumed", assumed=["mass_kg: no data sheet"])["passed"]
    assert run(mass_source="assumed: typical for the class", assumed=["The MASS_KG is a guess"])["passed"]
    assert not run(mass_source="assumed", assumed=["mass_kgs"])["passed"]
    assert not run(mass_source="assumed", assumed=["friction"])["passed"]  # names another item
    assert not run(unseen=[])["passed"]
    assert not run(unseen=["none"])["passed"]
    assert not run(unseen=["none:"])["passed"]
    assert not run(unseen=["none: all sides seen", "the underside"])["passed"]
    assert not run(unseen=["x"])["passed"]
    assert run(unseen=["the underside", "the inside"])["passed"]
    missing = json.loads(json.dumps(base))
    del missing["unseen"]
    assert not check.check_sources(stub_context(tmp_path / "a", missing))["passed"]


def test_the_held_out_photo_is_exactly_one_file_inside_the_folder(tmp_path):
    from fab_agent.simasset import check
    folder = fx.write(tmp_path / "a")
    outside = tmp_path / "outside.png"
    png.write_rgb(outside, np.full((8, 8, 3), 90, np.uint8))
    png.write_rgb(folder / "photos" / "other.png", np.full((8, 8, 3), 60, np.uint8))
    one = {"file": "photos/held.png", "held_out": True, "shows": "a"}
    other = {"file": "photos/other.png", "held_out": False, "shows": "b"}

    def run(photos):
        return check.check_held_out(stub_context(folder, {"photos": photos}))

    ok = run([one, other])  # a valid file that has not been compared with posed views is not run, and never passes
    assert ok["status"] == "not_run" and not ok["passed"] and "no posed views" in ok["reason"]
    assert not run([other])["passed"]  # none held out
    assert not run([one, {**other, "held_out": True}])["passed"]  # two held out
    assert not run([one, other, dict(other)])["passed"]  # listed twice
    assert not run([one, {**other, "file": "photos/../photos/other.png"}, other])["passed"]  # the same file under another spelling
    assert not run([{"file": "../outside.png", "held_out": True, "shows": "x"}])["passed"]
    assert not run([{"file": "photos/missing.png", "held_out": True, "shows": "x"}])["passed"]
    (folder / "photos" / "broken.png").write_bytes(b"not an image")
    assert not run([{"file": "photos/broken.png", "held_out": True, "shows": "x"}])["passed"]


def test_collision_hulls_that_approximate_a_round_body_stay_close_to_it():
    from fab_agent.simasset import meshgeom
    n, r, h = 96, 0.03, 0.04
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    v = np.concatenate([np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, h)]])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[i, j, n + j], [i, n + j, n + i]]
    t += [[0, k + 1, k] for k in range(1, n - 1)] + [[n, n + k, n + k + 1] for k in range(1, n - 1)]
    t, info = meshgeom.orient(v, np.array(t))
    assert info["closed"] and info["consistent"]
    sectors = []  # four convex pieces that meet inside the body
    for q in range(4):
        arc = ring[q * 24:q * 24 + 25 if q < 3 else n].tolist() + ([ring[0].tolist()] if q == 3 else [])
        pts = [[0, 0]] + arc
        sectors.append(np.array([[x, y, z] for x, y in pts for z in (0.0, h)]))
    d = meshgeom.surface_distances([(v, t)], sectors)
    assert d["visual_to_collision"]["max_m"] < 5e-4 and d["collision_to_visual"]["max_m"] < 5e-4
    wedge = np.array([(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0), (-r, -r, h), (-r, r, h)])
    far = meshgeom.surface_distances([(v, t)], [wedge])
    assert far["visual_to_collision"]["max_m"] > 5e-3 or far["collision_to_visual"]["max_m"] > 5e-3


# --- the studio light, rendered -----------------------------------------------------------------------------------

_SHOOT = """
import json, sys
from pathlib import Path
import numpy as np
from fab_agent.simasset import render, stage
job = json.load(open(sys.argv[1]))
if not job["spots"]:
    stage.STUDIO_LIGHTS = ()
folder = Path(job["folder"])
cam = render.Filament(folder / "m.xml", job["light"], job["exposure"])
for i, c in enumerate(job["cameras"]):
    np.save(folder / f"shot{i}.npy", cam.shoot(c["pos"], c["target"], job["fov"], job["size"], up=c.get("up")))
"""


def shoot(folder: Path, xml: str, cameras, env=None, light="studio", exposure=0.0, spots=True, size=(96, 96), fov=24.0):
    """Render `xml` (a model without lights or floor) from the cameras in the stage of `fab simasset render`.

    `env` is the path of the KTX file to use as the studio environment (default: the one `build` writes). Without `spots`,
    only the image light shines. Returns one uint8 (H, W, 3) picture per camera.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "m.xml").write_text(xml)
    (folder / "textures").mkdir(exist_ok=True)
    shutil.copy(env, folder / stage.ENV_TEXTURE)
    job = {"folder": str(folder), "light": light, "exposure": exposure, "spots": spots, "size": list(size), "fov": fov,
           "cameras": [{"pos": list(map(float, c[0])), "target": list(map(float, c[1])), **({"up": list(c[2])} if len(c) > 2 else {})}
                       for c in cameras]}
    (folder / "job.json").write_text(json.dumps(job))
    done = subprocess.run([*SIM_CMD, "-c", _SHOOT, str(folder / "job.json")], cwd=ROOT, capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise AssertionError(done.stderr[-3000:])
    return [np.load(folder / f"shot{i}.npy") for i in range(len(cameras))]


def sphere_disc(size, fov_deg, distance, radius, shrink=0.85):
    """Boolean mask of the pixels well inside a sphere of `radius` seen from `distance` at the centre of the picture."""
    f = (size[1] / 2) / np.tan(np.radians(fov_deg) / 2)
    r = f * np.tan(np.arcsin(radius / distance)) * shrink
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    return (xs + 0.5 - size[0] / 2) ** 2 + (ys + 0.5 - size[1] / 2) ** 2 < r * r


def srgb8(linear):
    x = np.asarray(linear, float)
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def lin(level):
    x = np.asarray(level, float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def spheres_xml(materials, centre=(0.0, 0.0, 0.5), radius=0.05):
    """A scene of one sphere per material (name, rgba, roughness, metallic), one metre apart along X, each `centre` high."""
    assets = "".join(f'<material name="{n}" rgba="{c} {c} {c} 1" roughness="{r}" metallic="{m}"/>' for n, c, r, m in materials)
    geoms = "".join(f'<geom type="sphere" size="{radius}" pos="{centre[0] + i} {centre[1]} {centre[2]}" material="{n}"/>'
                    for i, (n, *_rest) in enumerate(materials))
    return f"<mujoco><asset>{assets}</asset><worldbody>{geoms}</worldbody></mujoco>"


def around(centre, distance=0.5):
    """Six cameras at `distance` from `centre` along +X, -X, +Y, -Y, +Z and -Z, looking at it, each with a sensible up."""
    c = np.array(centre, float)
    out = []
    for axis in range(3):
        for sign in (1, -1):
            off = np.zeros(3)
            off[axis] = sign * distance
            out.append((c + off, c) if axis != 2 else (c + off, c, (1, 0, 0)))
    return out


@needs_sim
def test_grey_spheres_render_neutral_everywhere_in_the_studio_light(studio_file, tmp_path):
    materials = [("matt", 0.5, 1.0, 0.0), ("satin", 0.5, 0.45, 0.0), ("metal", 0.5, 0.3, 1.0)]
    for i, (name, *_rest) in enumerate(materials):
        centre = (i, 0.0, 0.5)
        xml = spheres_xml(materials)
        shots = shoot(tmp_path / name, xml, around(centre), env=studio_file)
        disc = sphere_disc((96, 96), 24.0, 0.5, 0.05)
        for k, img in enumerate(shots):
            spread = img[disc].astype(int).max(axis=1) - img[disc].astype(int).min(axis=1)
            assert spread.max() <= 2, f"{name} seen from camera {k}: channels differ by {spread.max()} levels"
            assert img[disc].mean() > 20, f"{name} from camera {k} is black"


@needs_sim
def test_an_18_and_a_90_percent_patch_come_out_at_sensible_levels_and_are_not_clipped(studio_file, tmp_path):
    reflectances = (0.18, 0.90)
    materials = "".join(f'<material name="p{k}" rgba="{c} {c} {c} 1" roughness="1" metallic="0"/>'
                        for k, c in enumerate(srgb8(reflectances) / 255))
    boxes = "".join(f'<geom type="box" size="0.04 0.04 0.005" pos="{-0.05 + 0.1 * k} 0 0.006" material="p{k}"/>' for k in range(2))
    xml = f"<mujoco><asset>{materials}</asset><worldbody>{boxes}</worldbody></mujoco>"
    img, = shoot(tmp_path, xml, [((0.0, -0.01, 0.55), (0.0, 0.0, 0.0))], env=studio_file, size=(160, 80), fov=20.0)
    f = (80 / 2) / np.tan(np.radians(10.0))
    patches = []
    for k in range(2):
        cx = 80 + (-0.05 + 0.1 * k) * f / 0.55
        patches.append(img[30:50, int(cx) - 8:int(cx) + 8].reshape(-1, 3))
    dark, light = patches
    assert 105 <= dark.mean() <= 135, f"an 18 % patch shows {dark.mean():.0f}, sRGB 118 is its reflectance"
    assert 232 <= light.mean() <= 252 and light.max() < 255, f"a 90 % patch shows {light.mean():.0f} (max {light.max()})"
    assert 4.3 < lin(light.mean()) / lin(dark.mean()) < 5.7  # 0.9 / 0.18 = 5
    assert dark.std() < 6 and light.std() < 6


@needs_sim
def test_the_environment_is_oriented_on_all_three_axes(tmp_path):
    strength = {(0, 1): 4.0, (0, -1): 1.0, (1, 1): 9.0, (1, -1): 2.0, (2, 1): 16.0, (2, -1): 0.5}  # (axis, sign): radiance

    def lobes(d):
        out = np.full(d.shape[:-1], 0.02)
        for (axis, sign), s in strength.items():
            v = np.zeros(3)
            v[axis] = sign
            out = out + s * np.clip((d @ v - 0.7) / 0.3, 0, 1)
        return out

    env = envlight.write(tmp_path / "asym.ktx", lobes, size=32, samples=64)
    xml = spheres_xml([("w", 0.9, 1.0, 0.0)])
    shots = shoot(tmp_path / "s", xml, around((0.0, 0.0, 0.5)), env=env, spots=False)
    disc = sphere_disc((96, 96), 24.0, 0.5, 0.05, shrink=0.3)  # the pole that faces the camera
    seen = [lin(img[disc]).mean() for img in shots]
    keys = [(a, s) for a in range(3) for s in (1, -1)]  # the camera order of `around`
    order = [k for _, k in sorted(zip(seen, keys))]
    assert order == sorted(strength, key=strength.get), f"poles lit in the order {order}"


def _world_radiance_integral(radiance, normals, rows=720):
    """E(n) / pi = the integral of radiance(w) max(0, n.w) over the sphere, divided by pi, on a latitude-longitude grid.

    Written without the cube maps or the spherical harmonics of `envlight`; `radiance` takes world directions (..., 3).
    """
    lat = (np.arange(rows) + 0.5) / rows * np.pi
    lon = (np.arange(2 * rows) + 0.5) / rows * np.pi
    polar, azimuth = np.meshgrid(lat, lon, indexing="ij")
    w = np.stack([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)], axis=-1).reshape(-1, 3)
    weight = (np.sin(polar) * (np.pi / rows) ** 2).reshape(-1) * radiance(w)
    return np.array([(weight * np.maximum(w @ n, 0.0)).sum() / np.pi for n in normals])


def _visible_normals(position, centre, size, fov, radius, up=(0.0, 0.0, 1.0)):
    """For every pixel of a picture from `position` looking at a sphere at `centre`: (mask of its inner part, unit normal)."""
    position, centre = np.asarray(position, float), np.asarray(centre, float)
    forward = (centre - position) / np.linalg.norm(centre - position)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    f = (size[1] / 2) / np.tan(np.radians(fov) / 2)
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    rays = forward + ((xs + 0.5 - size[0] / 2) / f)[..., None] * right - ((ys + 0.5 - size[1] / 2) / f)[..., None] * up
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    offset = position - centre
    b = rays @ offset
    disc = b * b - (offset @ offset - radius * radius)
    hit = disc > 0
    t = -b - np.sqrt(np.where(hit, disc, 0.0))
    normal = (position + rays * t[..., None] - centre) / radius
    return hit & (normal @ -forward > 0.5), normal


@needs_sim
def test_one_off_axis_light_makes_its_highlight_on_a_chrome_sphere_where_the_geometry_puts_it(tmp_path):
    """A mirrored cube face or a swapped axis moves the highlight: it sits where the reflection law says."""
    lobe_axis = np.array([0.4, 0.55, 0.73]) / np.linalg.norm([0.4, 0.55, 0.73])

    def lobe(d):
        return 0.02 + 30 * np.clip((d @ lobe_axis - 0.97) / 0.03, 0, 1)

    env = envlight.write(tmp_path / "lobe.ktx", lobe, size=64, samples=64)
    size, fov, distance, radius = (128, 128), 24.0, 0.5, 0.05
    centre = np.array([0.0, 0.0, 0.5])
    views = [centre + [distance, 0, 0], centre + [0, -distance, 0]]
    shots = shoot(tmp_path / "s", spheres_xml([("chrome", 0.9, 0.05, 1.0)]), [(v, centre) for v in views], env=env, spots=False,
                  size=size, fov=fov)
    f = (size[1] / 2) / np.tan(np.radians(fov) / 2)
    scale = f * np.tan(np.arcsin(radius / distance))  # pixels per unit of sphere radius at the centre of the picture
    disc = sphere_disc(size, fov, distance, radius, shrink=0.9)
    for view, img in zip(views, shots):
        to_camera = (view - centre) / distance
        right = np.cross(-to_camera, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        v = lin(img).mean(axis=2)
        ys, xs = np.nonzero(disc & (v >= np.percentile(v[disc], 97)))
        seen = np.array([(xs.mean() + 0.5 - size[0] / 2) / scale, -(ys.mean() + 0.5 - size[1] / 2) / scale])

        def expected(axis):  # where the mirror normal that reflects `axis` into the camera shows on the disc
            n = axis + to_camera
            n /= np.linalg.norm(n)
            return np.array([n @ right, n[2]])

        off = {flips: float(np.linalg.norm(expected(lobe_axis * flips) - seen)) for flips in
               [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]}
        assert off[(1, 1, 1)] < 0.12, f"the highlight is {off[(1, 1, 1)]:.2f} sphere radii from where the geometry puts it"
        assert min(d for k, d in off.items() if k != (1, 1, 1)) > 0.25, off


@needs_sim
def test_a_matt_sphere_is_shaded_like_an_independent_irradiance_integral_of_the_environment(tmp_path):
    """Rendered radiance against E(n) / pi from a brute-force integral of the environment's own function, from five sides."""
    centre, size, fov, distance, radius = np.array([0.0, 0.0, 0.5]), (128, 128), 24.0, 0.5, 0.05
    views = [centre + o for o in ([distance, 0, 0], [-distance, 0, 0], [0, distance, 0], [0, -distance, 0], [0, 0, distance])]
    ups = [(0.0, 0.0, 1.0)] * 4 + [(1.0, 0.0, 0.0)]
    broad = [(np.array(a) / np.linalg.norm(a), w) for a, w in (((1, 0, 1), 6.0), ((1, 1, 0), 5.0), ((0, -1, 1), 4.0), ((-1, 1, -1), 3.0))]

    def radiance(d):  # the studio and broad lobes on the diagonals, so that every second-order term is large; dim enough not to clip
        return 0.4 * (envlight.studio(d) + sum(w * np.clip((d @ a - 0.2) / 0.8, 0, 1) ** 2 for a, w in broad))

    env = envlight.write(tmp_path / "rich.ktx", radiance, size=64, samples=64)
    shots = shoot(tmp_path / "s", spheres_xml([("w", 0.9, 1.0, 0.0)]), [(v, centre, u) for v, u in zip(views, ups)], env=env,
                  spots=False, size=size, fov=fov)
    normals, rendered = [], []
    for view, up, img in zip(views, ups, shots):
        mask, n = _visible_normals(view, centre, size, fov, radius, up)
        normals.append(n[mask])
        rendered.append(lin(img[mask]).mean(axis=1))
    normals, rendered = np.concatenate(normals), np.concatenate(rendered)
    assert rendered.max() < 0.97, "the picture clips, which the comparison cannot take"
    pick = np.random.default_rng(5).choice(len(rendered), 1500, replace=False)
    truth = _world_radiance_integral(radiance, normals[pick])
    design = np.stack([truth, np.ones_like(truth)], axis=1)
    (gain, offset), *_ = np.linalg.lstsq(design, rendered[pick], rcond=None)
    residual = np.sqrt(np.mean((rendered[pick] - design @ [gain, offset]) ** 2)) / rendered[pick].mean()
    print("matt sphere: gain", gain, "offset", offset, "relative rms residual", residual)
    assert gain > 0 and abs(offset) < 0.1 * rendered[pick].mean(), f"gain {gain:.3f}, offset {offset:.3f}"
    assert residual < 0.03, f"the shading differs from the integral by {residual:.3f} (relative rms)"


@needs_sim
def test_the_top_of_a_sphere_is_lit_by_the_soft_box_and_the_bottom_is_not(studio_file, tmp_path):
    xml = spheres_xml([("w", 0.6, 1.0, 0.0)])
    side = [((0.5, 0.0, 0.5), (0.0, 0.0, 0.5)), ((0.0, -0.5, 0.5), (0.0, 0.0, 0.5))]
    for img in shoot(tmp_path, xml, side, env=studio_file, spots=False):
        disc = sphere_disc((96, 96), 24.0, 0.5, 0.05)
        ys = np.nonzero(disc)[0]
        top = lin(img[disc & (np.arange(96)[:, None] < ys.min() + 0.3 * (ys.max() - ys.min()))]).mean()
        bottom = lin(img[disc & (np.arange(96)[:, None] > ys.max() - 0.3 * (ys.max() - ys.min()))]).mean()
        assert top > 2.0 * bottom, f"top {top:.3f}, bottom {bottom:.3f}"


@needs_sim
def test_a_rough_metal_sphere_shows_soft_wide_reflections_and_a_smooth_one_sharp_bright_ones(studio_file, tmp_path):
    materials = [("smooth", 0.9, 0.1, 1.0), ("rough", 0.9, 0.6, 1.0)]
    stats = []
    for i, (name, *_rest) in enumerate(materials):
        img, = shoot(tmp_path / name, spheres_xml(materials), [((i + 0.5, 0.0, 0.5), (i, 0.0, 0.5))], env=studio_file, spots=False)
        disc = sphere_disc((96, 96), 24.0, 0.5, 0.05, shrink=0.8)
        v = lin(img).mean(axis=2)
        steps = np.r_[np.abs(np.diff(v, axis=1))[disc[:, 1:] & disc[:, :-1]], np.abs(np.diff(v, axis=0))[disc[1:] & disc[:-1]]]
        stats.append((v[disc].max(), float((v[disc] > 0.25).mean()), v[disc].mean(), np.percentile(steps, 99)))
    (peak_s, area_s, mean_s, edge_s), (peak_r, area_r, mean_r, edge_r) = stats
    assert edge_s > 3 * edge_r, f"sharpest steps {edge_s:.3f} (smooth) and {edge_r:.3f} (rough)"
    assert peak_s > 1.1 * peak_r, f"peaks {peak_s:.2f} (smooth) and {peak_r:.2f} (rough)"
    assert area_r > 1.25 * area_s, f"areas above a quarter of white {area_s:.3f} (smooth) and {area_r:.3f} (rough)"
    assert 0.6 < mean_r / mean_s < 1.6  # the same metal reflects about the same light overall


# --- comparing renders with photos ---------------------------------------------------------------------------------

def test_the_match_numbers_measure_overlap_and_colour_after_matching_exposure():
    from fab_agent.simasset import render
    rng = np.random.default_rng(3)
    photo = rng.integers(60, 200, (40, 60, 3), dtype=np.uint8)
    poly = np.array([[10, 8], [50, 8], [50, 32], [10, 32]], float)
    mask = render.polygon_mask(poly, (40, 60))
    assert mask.sum() == 40 * 24
    same = render.match_numbers(photo, photo, mask, mask)
    assert same["silhouette_iou"] == 1.0 and same["mean_colour_difference_0_255"] < 1e-6 and same["exposure_gain"] == pytest.approx(1)
    dark = (render._srgb(render._linear(photo) * 0.5)).round().astype(np.uint8)  # the same picture at half the exposure
    out = render.match_numbers(photo, dark, mask, mask)
    assert out["exposure_gain"] == pytest.approx(2.0, rel=0.05) and out["mean_colour_difference_0_255"] < 2.5
    shifted = render.polygon_mask(poly + [20, 0], (40, 60))
    assert render.match_numbers(photo, photo, mask, shifted)["silhouette_iou"] == pytest.approx(10 * 24 / (60 * 24 - 10 * 24 + 0), abs=0.2)
    other = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    assert render.match_numbers(photo, other, mask, mask)["mean_colour_difference_0_255"] > 20
    assert "pass mark" in same["note"]
    with pytest.raises(render.RenderError, match="at least three"):
        render._mask_polygon({"mask": [[0, 0], [1, 1]]})


def test_dispatch_needs_mujoco_4_2_with_filament(monkeypatch):
    import importlib.metadata
    import importlib.util
    from fab_agent.simasset import dispatch
    monkeypatch.delenv("FAB_SIMASSET_PYTHON", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.2.7")
    assert dispatch.python_command()[:1] == ["pixi"]  # an older mujoco is not enough
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "4.2.0")
    assert dispatch.python_command() == [sys.executable]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if "filament" in name else object())
    assert dispatch.python_command()[:1] == ["pixi"]  # mujoco 4.2 without the Filament renderer is not enough
    monkeypatch.setenv("FAB_SIMASSET_PYTHON", "/x/python")
    assert dispatch.python_command() == ["/x/python"]


# --- with MuJoCo --------------------------------------------------------------------------------------------------

@needs_blender
@needs_sim
def test_the_assets_friction_decides_on_floors_of_any_friction(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    code = '''
import json, sys, mujoco
out = {}
for mu in (0.0, 0.4, 1.0):
    (__import__("pathlib").Path(sys.argv[1]) / "build" / "floor.xml").write_text(
        f'<mujoco><include file="asset.xml"/><worldbody><geom name="floor" type="plane" size="2 2 0.05" '
        f'friction="{mu} 0.005 0.0001"/></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_path(sys.argv[1] + "/build/floor.xml")
    d = mujoco.MjData(m)
    d.qpos[2] = -0.0005
    mujoco.mj_forward(m, d)
    out[mu] = [float(c.friction[0]) for c in d.contact]
print(json.dumps(out))
'''
    out = subprocess.run(SIM_CMD + ["-c", code, str(folder)], cwd=ROOT, capture_output=True, text=True, check=True)
    used = json.loads(out.stdout.strip().splitlines()[-1])
    for mu, values in used.items():
        assert values and all(v == pytest.approx(0.4) for v in values), (mu, values)


@needs_blender
@needs_sim
def test_asset_xml_leaves_the_time_step_to_the_scene_and_can_be_attached(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    text = (folder / "build" / "asset.xml").read_text()
    assert "<option" not in text
    assert 'name="friction_slide_range" data="0.3 0.5"' in text
    assert '<option timestep="0.002"/>' in (folder / "build" / "scene.xml").read_text()
    (folder / "build" / "other.xml").write_text('<mujoco><option timestep="0.005"/><include file="asset.xml"/></mujoco>')
    code = '''
import json, sys, mujoco
b = sys.argv[1] + "/build/"
out = {"scene": mujoco.MjModel.from_xml_path(b + "scene.xml").opt.timestep,
       "other": mujoco.MjModel.from_xml_path(b + "other.xml").opt.timestep}
child = mujoco.MjSpec.from_file(b + "asset.xml")
parent = mujoco.MjSpec()
parent.option.timestep = 0.004
parent.worldbody.add_frame().attach_body(child.body("testbox"), "p_", "")
model = parent.compile()
out.update(attached=model.opt.timestep, geoms=model.ngeom, ranges=model.nnumeric)
print(json.dumps(out))
'''
    out = subprocess.run(SIM_CMD + ["-c", code, str(folder)], cwd=ROOT, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"scene": 0.002, "other": 0.005, "attached": 0.004, "geoms": 2, "ranges": 1}


@needs_blender
@needs_sim
def test_a_slide_test_that_cannot_run_is_counted_apart_from_failures(tmp_path):
    # a 4 cm cube on a slope of 46 degrees (friction 0.7) tips before it slides
    folder = fx.write(tmp_path / "cube", size_m={"x": 0.04, "y": 0.04, "z": 0.04, "source": "test fixture"},
                      mass_kg={"value": 0.0672, "source": "test fixture"}, friction={"slide": [0.5, 0.7, 0.9], "source": "test fixture"})
    build_asset(folder)
    out = sim("check", folder, check=False)
    report = json.loads((folder / "build" / "report.json").read_text())
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["slide_test"]["status"] == "not_run" and checks["slide_test"]["passed"] is False
    assert [k for k, v in checks.items() if v["status"] == "fail"] == []
    unseen_views = ["held_out_photo", "view_alignment", "view_depth", "view_position", "view_extra", "view_missing", "view_coverage", "view_clear"]
    assert report["passed"] is True and report["result"] == f"passed, {1 + len(unseen_views)} not run; no comparison with pictures"
    assert report["counts"] == {"pass": len(checks) - 1 - len(unseen_views), "fail": 0, "not_run": 1 + len(unseen_views)}
    assert [n["name"] for n in report["not_run"]] == ["slide_test", *unseen_views] and "tips" in report["not_run"][0]["reason"]
    assert out.returncode == 0


@needs_blender
@needs_sim
def test_compare_refuses_the_held_out_photo_until_final_and_records_its_use(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=(640, 480))
    render_to(folder, folder / "photos" / "held.png", **cam)  # the held-out photo is a render from a known camera
    pts = box_corners()
    pairs = {"photo": "photos/held.png", "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, project(pts, **cam))]}
    (folder / "pairs.json").write_text(json.dumps(pairs))
    refused = sim("compare", folder, folder / "pairs.json", check=False)
    assert refused.returncode == 1 and "held-out photo" in refused.stderr and "--final" in refused.stderr
    assert not (folder / "build" / "report.json").exists() or "held_out_photo_used" not in (folder / "build" / "report.json").read_text()
    done = sim("compare", folder, folder / "pairs.json", "--final")
    assert json.loads(done.stdout)["held_out"] is True
    assert "not how realistic" in done.stderr or "does not measure how realistic" in done.stderr
    used = json.loads((folder / "build" / "report.json").read_text())["held_out_photo_used"]
    assert used["photo"] == "photos/held.png" and used["reprojection_px"] < 0.5
    sim("check", folder, check=False)  # a later check keeps the record
    report = json.loads((folder / "build" / "report.json").read_text())
    assert report["held_out_photo_used"]["photo"] == "photos/held.png"
    held = {c["name"]: c for c in report["checks"]}["held_out_photo"]
    assert held["measured"]["used_in_final_comparison"]["photo"] == "photos/held.png"


@needs_blender
@needs_sim
def test_compare_with_a_mask_reports_overlap_and_colour_numbers(built, tmp_path):
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=(640, 480))
    render_to(folder, folder / "photos" / "view.png", **cam)
    edit_json("asset.json", lambda a: a["photos"].append({"file": "photos/view.png", "held_out": False, "shows": "a render"}))(folder)
    pts = box_corners()
    uv = project(pts, **cam)
    from scipy.spatial import ConvexHull
    hull = uv[ConvexHull(uv).vertices]
    pairs = {"photo": "photos/view.png", "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, uv)],
             "mask": hull.tolist()}
    (folder / "pairs.json").write_text(json.dumps(pairs))
    match = json.loads(sim("compare", folder, folder / "pairs.json").stdout)["match"]
    assert match["silhouette_iou"] > 0.93 and match["mean_colour_difference_0_255"] < 6 and match["pixels_compared"] > 5000
    assert "pass mark" in match["note"]
    pairs["mask"] = (hull + [150, 0]).tolist()  # an outline in the wrong place
    (folder / "pairs.json").write_text(json.dumps(pairs))
    moved = json.loads(sim("compare", folder, folder / "pairs.json").stdout)["match"]
    assert moved["silhouette_iou"] < 0.5 * match["silhouette_iou"]
    del pairs["mask"]
    (folder / "pairs.json").write_text(json.dumps(pairs))
    assert json.loads(sim("compare", folder, folder / "pairs.json").stdout)["match"] is None


@needs_blender
@needs_sim
@pytest.mark.parametrize("how", ["portrait", "exif_rotated"])
def test_compare_fits_portrait_and_exif_rotated_photos(built, tmp_path, how):
    from PIL import Image
    folder = tmp_path / "f"
    shutil.copytree(built, folder)
    cam = dict(pos=(0.16, -0.17, 0.12), target=(0, 0, 0.02), fov=38, size=(480, 640))
    shown = render_to(folder, folder / "shown.png", **cam)  # 480 wide, 640 tall
    assert shown.shape == (640, 480, 3)
    if how == "portrait":
        name = "photos/view.png"
        Image.fromarray(shown).save(folder / name)
    else:  # stored sideways, with the EXIF orientation that turns it upright
        name = "photos/view.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.fromarray(np.ascontiguousarray(np.rot90(shown, k=1))).save(folder / name, quality=95, exif=exif)
    edit_json("asset.json", lambda a: a["photos"].append({"file": name, "held_out": False, "shows": "a render"}))(folder)
    pts = box_corners()
    pairs = {"photo": name, "pairs": [{"xyz": list(p), "uv": list(map(float, q))} for p, q in zip(pts, project(pts, **cam))]}
    (folder / "pairs.json").write_text(json.dumps(pairs))
    out = json.loads(sim("compare", folder, folder / "pairs.json").stdout)
    assert out["size_px"] == [480, 640] and out["reprojection_px"]["max"] < 0.5
    assert out["focal_px"] == pytest.approx(320 / np.tan(np.radians(19)), rel=0.01)


# --- see-through parts ------------------------------------------------------------------------------------------

LENS_BUILD = '''
def build(asset):
    scene = bpy.context.scene
    c = {n: bpy.data.collections.new(n) for n in ("visual", "collision", "highres")}
    for x in c.values():
        scene.collection.children.link(x)
    box = _box("box", c["visual"], (0.1, 0.06, 0.04))
    box["texture_px"] = 64
    _unwrap(box)
    box.data.materials.append(_material())
    _box("box__high", c["highres"], (0.1, 0.06, 0.04), bevel=0.004)
    lens = _box("lens", c["visual"], (0.1, 0.06, 0.002))
    lens.location.z = 0.0415
    bpy.context.view_layer.update()
    lens["texture_px"] = 64
    _unwrap(lens)
    mat = bpy.data.materials.new("clear")
    mat.use_nodes = True
    pb = mat.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.55, 0.45, 0.70, 1)
    pb.inputs["Roughness"].default_value = 0.05
    __ALPHA__
    lens.data.materials.append(mat)
    _box("hull", c["collision"], (0.1, 0.06, 0.0435))
'''


def lens_asset(tmp_path, alpha_code="pb.inputs['Alpha'].default_value = 0.3", name="a"):
    body = LENS_BUILD.replace("__ALPHA__", alpha_code.replace("\n", "\n    "))
    return fx.write(tmp_path / name, asset_py=fx.HELPERS + body, size_m={"x": 0.1, "y": 0.06, "z": 0.0435, "source": "test"}, parts=[])


@pytest.fixture(scope="module")
def see_through(tmp_path_factory):
    if BLENDER_REASON is not None:
        pytest.skip(f"Blender: {BLENDER_REASON}")
    folder = lens_asset(tmp_path_factory.mktemp("lens"))
    build_asset(folder)
    return folder


def test_asset_xml_gives_a_see_through_material_its_alpha_and_an_opaque_one_none(tmp_path):
    import xml.etree.ElementTree as ET
    fx.write(tmp_path / "a")
    asset = json.loads((tmp_path / "a" / "asset.json").read_text())
    props = {"mass_kg": 0.25, "com_m": [0, 0, 0.02], "inertia_kg_m2": np.diag([1e-4, 2e-4, 2.5e-4]).tolist()}
    plain = sbuild.asset_xml(asset, box_report(), props)
    opaque = box_report()
    opaque["objects"]["box"]["alpha"] = 1.0
    assert sbuild.asset_xml(asset, opaque, props) == plain and "rgba" not in plain.split("<mesh")[0]
    clear = box_report()
    clear["objects"]["box"]["alpha"] = 0.3
    mat = ET.fromstring(sbuild.asset_xml(asset, clear, props)).find("asset/material")
    assert [float(x) for x in mat.get("rgba").split()] == [1, 1, 1, 0.3]
    assert [la.get("role") for la in mat.findall("layer")] == ["rgb", "normal", "orm"]
    geom = ET.fromstring(sbuild.asset_xml(asset, clear, props)).find(".//geom[@name='v_box']")
    assert geom.get("rgba") is None  # a geom colour would override the material's alpha


@needs_blender
@pytest.mark.parametrize("code, message", [
    ("pb.inputs['Alpha'].default_value = 0.0", "greater than 0"),
    ("pb.inputs['Alpha'].default_value = 4e-7", "greater than 0"),
    ("pb.inputs['Alpha'].default_value = 1.5", "at most 1"),
    ("pb.inputs['Alpha'].default_value = -0.2", "greater than 0"),
    ("n = mat.node_tree.nodes.new('ShaderNodeTexNoise')\nmat.node_tree.links.new(n.outputs['Fac'], pb.inputs['Alpha'])",
     "unlink it and set the Alpha value"),
])
def test_an_alpha_that_is_textured_or_out_of_range_is_refused_with_what_to_do(tmp_path, code, message):
    folder = lens_asset(tmp_path, code)
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.build(folder)
    assert "lens:" in str(err.value) and message in str(err.value)
    assert not (folder / "build" / "asset.xml").exists()


@needs_blender
def test_a_see_through_build_reports_and_writes_the_alpha_and_leaves_opaque_parts_alone(see_through):
    b = see_through / "build"
    report = json.loads((b / "blender_report.json").read_text())["objects"]
    assert report["lens"]["alpha"] == pytest.approx(0.3) and report["box"]["alpha"] == 1.0
    assert json.loads((b / "build.json").read_text())["alpha"] == {"lens": pytest.approx(0.3)}
    import xml.etree.ElementTree as ET
    mats = {m.get("name"): m for m in ET.parse(b / "asset.xml").getroot().iter("material")}
    assert mats["lens_mat"].get("rgba").split()[3] == "0.3" and mats["box_mat"].get("rgba") is None


@needs_blender
def test_a_fully_opaque_build_has_no_alpha_anywhere(built):
    assert "alpha" not in json.loads((built / "build" / "build.json").read_text())
    assert 'rgba="1 1 1' not in (built / "build" / "asset.xml").read_text()
    glb = (built / "build" / "asset.glb").read_bytes()
    gltf = json.loads(glb[20:20 + struct.unpack("<I", glb[12:16])[0]])
    assert all(m.get("alphaMode", "OPAQUE") == "OPAQUE" for m in gltf["materials"])


@needs_blender
def test_the_glb_carries_the_alpha_as_a_blended_material(see_through):
    glb = (see_through / "build" / "asset.glb").read_bytes()
    gltf = json.loads(glb[20:20 + struct.unpack("<I", glb[12:16])[0]])
    by_name = {m["name"]: m for m in gltf["materials"]}
    lens = by_name["lens_baked"]
    assert lens["alphaMode"] == "BLEND" and lens["pbrMetallicRoughness"]["baseColorFactor"][3] == pytest.approx(0.3, abs=1e-3)
    assert by_name["box_baked"].get("alphaMode", "OPAQUE") == "OPAQUE"


@needs_blender
def test_the_layers_of_a_see_through_part_are_baked_as_for_an_opaque_one(see_through, tmp_path):
    from PIL import Image
    opaque = lens_asset(tmp_path, "pb.inputs['Alpha'].default_value = 1.0", name="opaque")
    sbuild.run_blender(opaque)
    for role in ("basecolor", "normal", "orm"):
        a = np.array(Image.open(see_through / "build" / "textures" / f"lens_{role}.png")).astype(int)
        b = np.array(Image.open(opaque / "build" / "textures" / f"lens_{role}.png")).astype(int)
        assert np.abs(a - b).max() <= 1, role  # the lens bakes on itself: no sampling noise, alpha changes nothing
    base = np.array(Image.open(see_through / "build" / "textures" / "lens_basecolor.png")).astype(float)
    colour = (0.55, 0.45, 0.70)
    lin = json.loads((see_through / "build" / "blender_report.json").read_text())["objects"]["lens"]["mean_basecolor_linear"]
    assert lin == pytest.approx(colour, abs=0.01) and base.mean() > 100  # not black, not mixed with what lies behind


@needs_blender
def test_a_see_through_part_does_not_darken_the_occlusion_of_the_parts_under_it(see_through, tmp_path):
    from PIL import Image
    def occlusion(folder):
        orm = np.array(Image.open(folder / "build" / "textures" / "box_orm.png")).astype(float)
        return orm[:, :, 0].mean()
    clearer = lens_asset(tmp_path, "pb.inputs['Alpha'].default_value = 0.9", name="clearer")
    opaque = lens_asset(tmp_path, "pb.inputs['Alpha'].default_value = 1.0", name="opaque")
    sbuild.run_blender(clearer)
    sbuild.run_blender(opaque)
    assert occlusion(opaque) < occlusion(see_through) - 5  # an opaque lens 1.5 mm above the box does shade it
    assert occlusion(clearer) == pytest.approx(occlusion(see_through), abs=0.5)


@needs_blender
def test_a_see_through_part_that_bakes_first_still_does_not_darken_the_others(see_through, tmp_path):
    from PIL import Image
    first = lens_asset(tmp_path, name="first")
    script = first / "asset.py"
    script.write_text(script.read_text().replace('_box("lens"', '_box("a_lens"'))  # objects bake in the order of their names
    sbuild.run_blender(first)
    means = [np.array(Image.open(f / "build" / "textures" / "box_orm.png")).astype(float)[:, :, 0].mean() for f in (first, see_through)]
    assert (first / "build" / "textures" / "a_lens_orm.png").is_file() and means[0] == pytest.approx(means[1], abs=0.5)


@needs_blender
def test_a_textured_alpha_on_a_bake_source_is_refused(tmp_path):
    folder = lens_asset(tmp_path)
    script = folder / "asset.py"
    script.write_text(script.read_text() + """
    twin = _box("lens__high", c["highres"], (0.1, 0.06, 0.002))
    twin.location.z = 0.0415
    own = mat.copy()
    n = own.node_tree.nodes.new("ShaderNodeTexNoise")
    own.node_tree.links.new(n.outputs["Fac"], own.node_tree.nodes["Principled BSDF"].inputs["Alpha"])
    twin.data.materials.append(own)
""")
    with pytest.raises(sbuild.BuildError) as err:
        sbuild.build(folder)
    assert "lens__high:" in str(err.value) and "unlink it" in str(err.value)


@needs_blender
@needs_sim
def test_every_check_passes_on_a_see_through_asset(see_through):
    checks = run_check(see_through)
    assert {k: v["status"] for k, v in checks.items() if v["status"] == "fail"} == {}
    assert "textures_lens" in checks and "textures_box" in checks and checks["files_match_manifest"]["passed"]


@needs_blender
@needs_sim
def test_the_renderer_shows_what_lies_behind_a_see_through_part(see_through, tmp_path):
    opaque = lens_asset(tmp_path, "pb.inputs['Alpha'].default_value = 1.0", name="opaque")
    build_asset(opaque)
    pos, target = (0.0, -0.001, 0.30), (0.0, 0.0, 0.04)
    shots = {}
    for name, folder in (("clear", see_through), ("opaque", opaque)):
        shots[name] = render_to(folder, tmp_path / f"{name}.png", pos, target, 20, size=(160, 120), up=(1, 0, 0)).astype(float)
    inner = (slice(40, 80), slice(50, 110))
    # the checker under the lens: its contrast survives only when the lens is see-through
    assert shots["clear"][inner].std(axis=(0, 1)).mean() > 3 * shots["opaque"][inner].std(axis=(0, 1)).mean()
