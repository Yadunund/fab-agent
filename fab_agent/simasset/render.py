"""Headless Filament renders (Vulkan) of scene.xml or asset.xml, and the photo comparison. Runs in the simasset environment.

  python -m fab_agent.simasset.render FOLDER [--file scene.xml|asset.xml] [--pos X Y Z] [--target X Y Z] [--fov DEG]
                                      [--up X Y Z] [--size W H] [--light studio|room] [--exposure STOPS] [--out PNG]
  python -m fab_agent.simasset.render compare FOLDER PAIRS.json [--file ...] [--light ...] [--exposure ...] [--out PNG] [--final]

PAIRS.json: {"photo": "photos/NAME.jpg", "pairs": [{"xyz": [x, y, z], "uv": [u, v], "label": "..."}, ...],
"mask": [[u, v], ...], "focal_px": F} with xyz in the asset frame (metres) and uv in photo pixels, at least six pairs, not all
in one plane. `focal_px` is optional: the focal length in pixels of the full photo as displayed. When given, only the pose is
fitted with that focal length, from at least four pairs, and the result says `"focal_given": true`.
`mask` is optional: a polygon around the object in the photo, in photo pixels as displayed. The held-out photo is fitted only
with --final.

The reprojection error says how well one camera fits the point pairs. It does not say how realistic the model looks. With a
mask, compare also reports the silhouette overlap and the colour difference between photo and render; they have no pass mark.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import datetime
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from fab_agent.simasset import envlight, fit, png, stage

MAX_SIZE = (1280, 960)
DEFAULT_SIZE = (1024, 768)
ZNEAR = 0.01


class RenderError(Exception):
    pass


@contextlib.contextmanager
def native_logs_to_stderr():
    """Filament writes engine and driver messages to the process's stdout; send them to stderr so stdout holds the result."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def _import_mujoco():
    try:
        import mujoco
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer
    except ImportError as err:
        raise RenderError(
            "mujoco 4 with the Filament renderer (mujoco-studio) is not importable here; run this in the simasset "
            f"environment: pixi run --frozen -e simasset python -m fab_agent.simasset.render ... ({err})") from err
    return mujoco, mjrf, model_scene, renderer


REPROJECTION_MEANING = ("reprojection_px measures how well one camera fits the point pairs; it does not measure how realistic "
                        "the model looks")


def add_stage(spec, mujoco, light: str, exposure: float, env_file: Path) -> None:
    """Lights and Filament settings of the chosen lighting, replacing those of the model; a floor too, if it has none."""
    stage.check_mode(light)
    for lamp in list(spec.lights):
        spec.delete(lamp)
    for element in [*spec.texts, *spec.numerics]:
        if element.name.startswith("filament."):
            spec.delete(element)
    for texture in list(spec.textures):
        if texture.name == stage.ENV_NAME:
            spec.delete(texture)
    for k, v in stage.text(light).items():
        spec.add_text(name=k, data=v)
    for k, v in stage.numeric(light, exposure).items():
        spec.add_numeric(name=k, data=[v])
    if not any(g.name == "floor" for g in spec.geoms):
        material = spec.add_material(name="floor", rgba=list(stage.FLOOR_RGBA))
        material.roughness, material.metallic = stage.FLOOR_ROUGHNESS, 0.0
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], material="floor")
    if light == "studio":
        spec.add_texture(name=stage.ENV_NAME, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(env_file))
        image = spec.worldbody.add_light(name=stage.ENV_NAME)
        image.type, image.texture, image.intensity = mujoco.mjtLightType.mjLIGHT_IMAGE, stage.ENV_NAME, stage.STUDIO_ENV_LUX
    for pos, strength, candela, shadow in stage.spots(light):
        spot = spec.worldbody.add_light(pos=list(pos), dir=stage.light_dir(pos))
        spot.type = mujoco.mjtLightType.mjLIGHT_SPOT
        spot.cutoff, spot.castshadow, spot.diffuse, spot.bulbradius = stage.SPOT_CUTOFF, shadow, [strength] * 3, stage.BULB_RADIUS
        spot.intensity = candela


def assert_filament(info) -> None:
    """Raise unless `info` (the context's renderer info) says Filament over Vulkan."""
    if info.renderer != "filament" or info.backend != "vulkan":
        raise RenderError(f"the renderer is {info.renderer} over {info.backend}, not Filament over Vulkan")


class Filament:
    """One Filament context and the model drawn in it. Refuses to run on anything but Filament over Vulkan."""

    def __init__(self, xml: Path, light: str = stage.DEFAULT_MODE, exposure: float = 0.0):
        mujoco, mjrf, model_scene, renderer = _import_mujoco()
        self.mujoco = mujoco
        spec = mujoco.MjSpec.from_file(str(xml))
        env_file = xml.parent / stage.ENV_TEXTURE
        with tempfile.TemporaryDirectory() as scratch:
            if light == "studio" and not env_file.is_file():  # no environment file in the folder: the per-user cache has one
                try:
                    env_file = envlight.cached_studio()
                except OSError:
                    env_file = envlight.write(Path(scratch) / "studio_env.ktx")
            add_stage(spec, mujoco, light, exposure, env_file)
            self.model = spec.compile()
        self.model.vis.map.znear = ZNEAR
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        try:
            context = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN))
        except ValueError as err:
            raise RenderError("no Vulkan device: rendering needs libvulkan.so.1 and a Vulkan driver (the graphics card's, "
                              f"or Mesa's lavapipe) ({err})") from err
        info = mujoco._render.MjrRendererInfo()
        context.get_renderer_info(info)
        self.info = {"renderer": info.renderer, "backend": info.backend, "mujoco": mujoco.__version__}
        self.lighting = {"light": light, "exposure": exposure}
        assert_filament(info)
        self.renderer = renderer.Renderer(context)
        if not type(self.renderer).__module__.startswith("mujoco.rendering.filament"):
            raise RenderError(f"{type(self.renderer).__module__} is not the Filament renderer")
        self.renderer.context.set_clear_color(list(stage.BACKGROUND))
        self.view = renderer.View
        try:
            self.scene = model_scene.ModelScene(context, self.model, self.renderer.scene("asset"))
        except RuntimeError as err:
            raise RenderError(f"Filament cannot load the model's textures or lights; {env_file} or another texture may be damaged: "
                              f"build the asset again ({err})") from err

    def shoot(self, position, target, fovy_deg, size, up=None) -> np.ndarray:
        """RGB uint8 (H, W, 3). `up` defaults to world +Z; a camera with an explicit `up` keeps its roll."""
        w, h = size
        if w > MAX_SIZE[0] or h > MAX_SIZE[1]:
            raise RenderError(f"{w}x{h} exceeds the {MAX_SIZE[0]}x{MAX_SIZE[1]} limit")
        position, target = np.asarray(position, float), np.asarray(target, float)
        fwd = target - position
        dist = float(np.linalg.norm(fwd))
        if dist < 1e-6:
            raise RenderError("camera position and target coincide")
        fwd /= dist
        mj = self.mujoco
        self.model.vis.global_.fovy = fovy_deg
        cam = mj.MjvCamera()
        cam.lookat[:], cam.distance = target, dist
        cam.azimuth, cam.elevation = math.degrees(math.atan2(fwd[1], fwd[0])), math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
        gl = mj.mjv_camera2GLCamera(self.model, self.data, cam)
        gl.pos[:] = position
        gl.forward[:] = fwd
        if up is not None:
            up = np.asarray(up, float)
            up = up - fwd * (up @ fwd)
            if np.linalg.norm(up) < 1e-9:
                raise RenderError("the up direction is parallel to the viewing direction")
            gl.up[:] = up / np.linalg.norm(up)
        self.scene.update(self.data)
        pixels = np.empty((h, w, 3), dtype=np.uint8)
        self.renderer.target("picture", pixels)
        self.renderer.render([self.view(scene="asset", target="picture", camera=gl, skybox=False)])
        return pixels.copy()


    def silhouette(self, position, target, fovy_deg, size, up=None) -> np.ndarray:
        """Boolean (H, W): the pixels the model covers, without the floor.

        The model is drawn twice against two clear colours; a pixel is the model's where both pictures agree.
        """
        mj = self.mujoco
        floor = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "floor")
        if floor >= 0:  # the scene reads the geom positions of the data, so the floor is moved there
            self.data.geom_xpos[floor, 2] -= 100.0
        try:
            shots = []
            for colour in ((1.0, 0.0, 1.0), (0.0, 1.0, 0.0)):
                self.renderer.context.set_clear_color(list(colour))
                shots.append(self.shoot(position, target, fovy_deg, size, up=up).astype(int))
        finally:
            self.renderer.context.set_clear_color(list(stage.BACKGROUND))
            if floor >= 0:
                self.data.geom_xpos[floor, 2] += 100.0
        gap = np.abs(shots[0] - shots[1]).sum(axis=2)
        return gap < 0.5 * max(int(gap.max()), 1) if gap.max() > 100 else np.ones(gap.shape, bool)


def default_camera(folder: Path):
    """A three-quarter view from the +X side that frames the bounding box of the asset."""
    box = _bounds(folder)
    centre = (box[0] + box[1]) / 2
    radius = float(np.linalg.norm(box[1] - box[0])) / 2
    d = radius / math.sin(math.radians(20)) * 1.05
    direction = np.array([0.8, -0.55, 0.45])
    return centre + d * direction / np.linalg.norm(direction), centre, 40.0


def _bounds(folder: Path):
    from fab_agent.simasset.build import read_obj
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for p in (folder / "build" / "meshes").glob("*.obj"):
        v, _ = read_obj(p)
        lo, hi = np.minimum(lo, v.min(axis=0)), np.maximum(hi, v.max(axis=0))
    if not np.isfinite(lo).all():
        raise RenderError(f"no meshes in {folder / 'build' / 'meshes'}: run build first")
    return lo, hi


def write_png(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    png.write_rgb(path, pixels, srgb=True)


def read_photo(path: Path) -> np.ndarray:
    """RGB uint8 of a photo, rotated as its EXIF orientation says."""
    try:
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RenderError(f"cannot read the photo {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except ImportError:
        pass
    try:
        from PIL import Image, ImageOps
    except ImportError as err:
        raise RenderError("reading photos needs opencv or pillow in this environment") from err
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def resize(img: np.ndarray, size) -> np.ndarray:
    w, h = size
    try:
        import cv2
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    except ImportError:
        ys = (np.arange(h) * img.shape[0] / h).astype(int)
        xs = (np.arange(w) * img.shape[1] / w).astype(int)
        return img[ys][:, xs]


def mark(img: np.ndarray, uv, colour, r=5) -> None:
    for u, v in uv:
        x, y = int(round(u)), int(round(v))
        for d in range(-r, r + 1):
            for xx, yy in ((x + d, y), (x, y + d)):
                if 0 <= xx < img.shape[1] and 0 <= yy < img.shape[0]:
                    img[yy, xx] = colour


def _mask_polygon(spec: dict):
    poly = spec.get("mask")
    if poly is None:
        return None
    try:
        arr = np.array(poly, float)
    except (TypeError, ValueError) as err:
        raise RenderError(f"mask must be a list of [u, v] pixel positions: {err}") from err
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or not np.isfinite(arr).all():
        raise RenderError("mask must be a polygon of at least three [u, v] pixel positions")
    return arr


def polygon_mask(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Boolean (H, W): the pixel centres inside the polygon (even-odd rule); `poly` is in pixels."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs + 0.5, ys + 0.5
    inside = np.zeros(shape, bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if y1 == y2:
            continue
        crosses = (y1 > py) != (y2 > py)
        inside ^= crosses & (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1)
    return inside


def _linear(img: np.ndarray) -> np.ndarray:
    x = img.astype(float) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    return 255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def match_numbers(photo: np.ndarray, render: np.ndarray, render_mask: np.ndarray, photo_mask: np.ndarray) -> dict:
    """How well a render matches a photo of the object: silhouette overlap and colour difference. No pass mark.

    `photo` and `render` are RGB uint8 of one size; the masks mark the object in each. The colour difference is the mean
    absolute difference per channel (0..255) over the pixels both masks cover, after one gain matches the render's mean
    linear brightness there to the photo's.
    """
    union = int((render_mask | photo_mask).sum())
    both = render_mask & photo_mask
    out = {"silhouette_iou": float((render_mask & photo_mask).sum() / union) if union else None,
           "render_silhouette_px": int(render_mask.sum()), "mask_px": int(photo_mask.sum()), "pixels_compared": int(both.sum()),
           "note": "no pass mark: the person judges these numbers and the picture"}
    if both.sum() == 0:
        out.update(mean_colour_difference_0_255=None, exposure_gain=None)
        return out
    p, r = _linear(photo[both]), _linear(render[both])
    gain = float(p.mean() / max(r.mean(), 1e-9))
    matched = _srgb(r * gain)
    diff = np.abs(matched - _srgb(p))
    out.update(mean_colour_difference_0_255=float(diff.mean()), per_channel_0_255=diff.mean(axis=0).tolist(), exposure_gain=gain)
    return out


def compare(folder: Path, pairs_file: Path, xml: Path, out: Path, final: bool = False, light: str = stage.DEFAULT_MODE,
            exposure: float = 0.0) -> dict:
    spec = json.loads(pairs_file.read_text())
    photo_path = (folder / spec["photo"]).resolve()
    held_out = any(p.get("held_out") and (folder / p["file"]).resolve() == photo_path for p in _asset(folder).get("photos", []))
    if held_out and not final:
        raise RenderError(f"{spec['photo']} is the held-out photo: it is fitted once, when the model is finished; run compare "
                          "with --final then")
    mask = _mask_polygon(spec)
    photo = read_photo(photo_path)
    ph, pw = photo.shape[:2]
    pairs = spec["pairs"]
    xyz = np.array([p["xyz"] for p in pairs], float)
    uv = np.array([p["uv"] for p in pairs], float)
    if "focal_px" in spec and spec["focal_px"] is None:
        raise RenderError("focal_px must be a finite number of pixels greater than 0, not null: leave the key out to fit the focal length")
    try:
        solution = fit.fit(xyz, uv, (pw, ph), focal_px=spec.get("focal_px"))
    except fit.FitError as err:
        raise RenderError(f"camera fit failed: {err}") from err
    scale = min(1.0, MAX_SIZE[0] / pw, MAX_SIZE[1] / ph)
    size = (max(1, int(round(pw * scale))), max(1, int(round(ph * scale))))
    cam = Filament(xml, light, exposure)
    position = np.array(solution["position"])
    forward = np.array(solution["forward"])
    image = cam.shoot(position, position + forward, solution["fovy_deg"], size, up=solution["up"])
    left = resize(photo, size)
    match = None
    if mask is not None:
        silhouette = cam.silhouette(position, position + forward, solution["fovy_deg"], size, up=solution["up"])
        match = match_numbers(left, image, silhouette, polygon_mask(mask * scale, (size[1], size[0])))
    proj = np.array(solution["projected_uv"]) * scale
    mark(left, uv * scale, (0, 255, 0))
    mark(left, proj, (255, 0, 0))
    mark(image, proj, (255, 0, 0))
    write_png(out, np.concatenate([left, image], axis=1))
    result = {"photo": spec["photo"], "held_out": held_out, "image": str(out), "size_px": list(size),
              "renderer": cam.info, "lighting": cam.lighting, "pairs": len(pairs), "focal_px": solution["focal_px"], "focal_given": solution["focal_given"],
              "fovy_deg": solution["fovy_deg"], "camera_position": solution["position"],
              "camera_forward": solution["forward"], "reprojection_px": {k: v for k, v in solution["reprojection_px"].items()},
              "reprojection_meaning": REPROJECTION_MEANING, "match": match, "scale_to_photo": 1 / scale}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    if held_out:
        record_held_out_use(folder, result)
    return result


def record_held_out_use(folder: Path, result: dict) -> None:
    """Note in build/report.json that the held-out photo was fitted, and with what result."""
    path = folder / "build" / "report.json"
    try:
        report = json.loads(path.read_text()) if path.is_file() else {}
    except json.JSONDecodeError:
        report = {}
    report["held_out_photo_used"] = {"photo": result["photo"], "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                                     "reprojection_px": result["reprojection_px"]["mean"], "match": result["match"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))


def _asset(folder: Path) -> dict:
    p = folder / "asset.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="fab simasset render")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("render", "compare"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name == "compare":
            p.add_argument("pairs", type=Path)
            p.add_argument("--final", action="store_true", help="allow fitting the held-out photo (once, when the model is finished)")
        p.add_argument("--file", default="scene.xml", help="scene.xml or asset.xml in FOLDER/build")
        p.add_argument("--light", choices=stage.MODES, default=stage.DEFAULT_MODE,
                       help="studio: the grey studio environment and two shadow-casting spots; room: MuJoCo's own light")
        p.add_argument("--exposure", type=stage.exposure_stops, default=0.0,
                       help="exposure compensation in stops, a finite number (x2 per stop in the linear studio light)")
        p.add_argument("--out", type=Path)
        if name == "render":
            p.add_argument("--pos", type=float, nargs=3)
            p.add_argument("--target", type=float, nargs=3)
            p.add_argument("--fov", type=float, help="vertical field of view in degrees")
            p.add_argument("--up", type=float, nargs=3, help="direction drawn upward (default world +Z); rolls the camera")
            p.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_SIZE), metavar=("W", "H"))
    if argv[:1] not in (["render"], ["compare"]):
        argv = ["render"] + argv
    a = ap.parse_args(argv)
    folder = a.folder.resolve()
    xml = folder / "build" / a.file
    try:
        if not xml.is_file():
            raise RenderError(f"{xml} is missing: run `fab simasset build {folder}` first")
        with native_logs_to_stderr():
            result = _run(a, folder, xml)
    except RenderError as err:
        print(f"render failed: {err}", file=sys.stderr)
        return 1
    if a.cmd == "compare":
        print(f"note: {REPROJECTION_MEANING}", file=sys.stderr)
    print(json.dumps(result, indent=2))
    return 0


def _run(a, folder: Path, xml: Path) -> dict:
    if a.cmd == "compare":
        out = (a.out or folder / "build" / "renders" / f"compare_{Path(a.pairs).stem}.png").resolve()
        return compare(folder, a.pairs.resolve(), xml, out, final=a.final, light=a.light, exposure=a.exposure)
    pos, target, fov = default_camera(folder)
    pos = np.array(a.pos) if a.pos else pos
    target = np.array(a.target) if a.target else target
    fov = a.fov or fov
    cam = Filament(xml, a.light, a.exposure)
    image = cam.shoot(pos, target, fov, tuple(a.size), up=a.up)
    out = (a.out or folder / "build" / "renders" / "render.png").resolve()
    write_png(out, image)
    return {"image": str(out), "size_px": list(a.size), "renderer": cam.info, "lighting": cam.lighting, "position": list(map(float, pos)),
            "target": list(map(float, target)), "fovy_deg": fov}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
