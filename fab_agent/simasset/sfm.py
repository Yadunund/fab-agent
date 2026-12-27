"""COLMAP as a program: structure from motion, undistortion, dense stereo and fusion, and reading its models.

Every step is one `colmap` command with a fixed seed and thread count. The sparse model is read from COLMAP's text export.
Camera: X_cam = R X + t (COLMAP's `cam_from_world`), x right, y down, z forward; SIMPLE_RADIAL is f, cx, cy, k with
x_d = x (1 + k r^2) in normalised coordinates.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 0
PINHOLE_ID = 1  # COLMAP's number of the PINHOLE model (fx, fy, cx, cy) in binary files
SFM_THREADS = 1  # with more threads COLMAP's matching and mapping order varies between runs (80 pictures registered both times but 4618 and 4621 points); one thread repeats to the bit and takes about twice as long
DENSE_MAX_SIDE = 1280  # longest side of the undistorted pictures the dense stereo and the views use
CACHE_GB = 4  # COLMAP's cache for depth maps and fusion
MIN_FUSED_PIXELS = 4  # a fused point is seen consistently in this many pictures
STEREO_PIXEL_CENTRE = 0.5  # COLMAP's stereo and fusion put the centre of pixel (0, 0) at (0, 0); its cameras, and every camera here, put it at (0.5, 0.5)


SHIFTED_MARK = ".principal-points-shifted"  # in a dense workspace once its cameras have the stereo's pixel centres


def cpu_count() -> int:
    """Cores this process may use (its CPU affinity)."""
    return len(os.sched_getaffinity(0))


class ColmapError(Exception):
    pass


def colmap_binary() -> str | None:
    """`colmap` on PATH, else next to the running interpreter."""
    found = shutil.which("colmap")
    if found:
        return found
    sibling = Path(os.sys.executable).parent / "colmap"
    return str(sibling) if sibling.is_file() else None


def colmap_has_cuda(binary: str) -> bool:
    """Whether `binary` is a COLMAP built with CUDA (its banner says "with CUDA" or "without CUDA"); a second at most."""
    try:
        r = subprocess.run([binary, "-h"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    banner = (r.stdout + r.stderr).splitlines()[:1]
    return bool(banner) and "with CUDA" in banner[0] and "without CUDA" not in banner[0]


def run(args: list[str], log: Path) -> None:
    """Run `colmap ARGS`, keeping its output in `log`; raises ColmapError with the end of the log on failure."""
    binary = colmap_binary()
    if binary is None:
        raise ColmapError("colmap not found: run `pixi install -e scan`")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as fh:
        fh.write(("$ colmap " + " ".join(args) + "\n").encode())
        fh.flush()
        r = subprocess.run([binary, *args], stdout=fh, stderr=subprocess.STDOUT, cwd=log.parent)
    if r.returncode != 0:
        tail = log.read_text(errors="replace").strip().splitlines()[-6:]
        raise ColmapError(f"colmap {args[0]} failed (exit {r.returncode}): " + " | ".join(tail))


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    @property
    def focal(self) -> float:
        return float(self.params[0])

    def K(self) -> np.ndarray:
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            f, cx, cy = self.params[:3]
            return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        fx, fy, cx, cy = self.params[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def radial(self) -> tuple[float, float]:
        if self.model == "SIMPLE_RADIAL":
            return float(self.params[3]), 0.0
        if self.model == "RADIAL":
            return float(self.params[3]), float(self.params[4])
        return 0.0, 0.0

    def normalise(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of this camera's picture -> undistorted normalised coordinates (n, 2), by fixed-point inversion of the radial model."""
        K = self.K()
        k1, k2 = self.radial()
        pts = np.asarray(uv, np.float64).reshape(-1, 2)
        xd = np.stack([(pts[:, 0] - K[0, 2]) / K[0, 0], (pts[:, 1] - K[1, 2]) / K[1, 1]], axis=1)
        x = xd.copy()
        for _ in range(30):
            r2 = (x ** 2).sum(axis=1, keepdims=True)
            x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
        return x

    def pixels(self, xn: np.ndarray) -> np.ndarray:
        """Undistorted normalised coordinates (n, 2) -> pixels, with the lens distortion applied."""
        k1, k2 = self.radial()
        r2 = (xn ** 2).sum(axis=1, keepdims=True)
        xd = xn * (1 + k1 * r2 + k2 * r2 ** 2)
        K = self.K()
        return np.stack([K[0, 0] * xd[:, 0] + K[0, 2], K[1, 1] * xd[:, 1] + K[1, 2]], axis=1)


@dataclass
class Image:
    id: int
    name: str
    camera: int
    R: np.ndarray
    t: np.ndarray
    reproj_px: float = float("nan")  # rms reprojection error of its sparse points
    n_points: int = 0

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t


@dataclass
class Model:
    cameras: dict[int, Camera]
    images: dict[str, Image]
    points: np.ndarray  # (n, 3) sparse points
    point_errors: np.ndarray  # (n,) mean reprojection error of each point, pixels
    folder: Path | None = None

    @property
    def mean_reprojection_px(self) -> float:
        return float(np.mean(self.point_errors)) if len(self.point_errors) else float("nan")


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_text_model(folder: Path) -> Model:
    """A COLMAP model exported as text (`cameras.txt`, `images.txt`, `points3D.txt`)."""
    cams: dict[int, Camera] = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        cams[int(f[0])] = Camera(int(f[0]), f[1], int(f[2]), int(f[3]), np.array(f[4:], float))
    lines = [ln for ln in (folder / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    images: dict[str, Image] = {}
    obs: dict[str, np.ndarray] = {}
    for head, pts in zip(lines[0::2], lines[1::2]):
        f = head.split()
        img = Image(int(f[0]), f[9], int(f[8]), _quat_to_matrix(np.array(f[1:5], float)), np.array(f[5:8], float))
        images[img.name] = img
        a = np.array(pts.split(), float).reshape(-1, 3) if pts.strip() else np.zeros((0, 3))
        obs[img.name] = a[a[:, 2] >= 0]
    ids, xyz, err, index = [], [], [], {}
    for line in (folder / "points3D.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        index[int(f[0])] = len(xyz)
        xyz.append([float(v) for v in f[1:4]])
        err.append(float(f[7]))
    points = np.array(xyz).reshape(-1, 3)
    for name, img in images.items():
        o = obs[name]
        sel = [index[int(i)] for i in o[:, 2] if int(i) in index]
        if not sel:
            continue
        keep = np.array([int(i) in index for i in o[:, 2]])
        cam = cams[img.camera]
        xc = points[sel] @ img.R.T + img.t
        good = xc[:, 2] > 0
        proj = cam.pixels(xc[good, :2] / xc[good, 2:3])
        d = proj - o[keep][good][:, :2]
        img.reproj_px = float(np.sqrt(np.mean((d ** 2).sum(axis=1)))) if len(d) else float("nan")
        img.n_points = int(good.sum())
    return Model(cams, images, points, np.array(err), folder)


def database_features(db: Path) -> dict[str, int]:
    """image name -> number of SIFT keypoints extracted."""
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute("SELECT images.name, keypoints.rows FROM images JOIN keypoints ON images.image_id = keypoints.image_id").fetchall()
    finally:
        con.close()
    return {n: int(r) for n, r in rows}


def reconstruct(images: Path, work: Path, threads: int = SFM_THREADS) -> tuple[Model, dict[str, int]]:
    """Sparse reconstruction of the pictures below `images` (one sub-folder per camera): SIFT on the CPU, exhaustive matching and
    incremental mapping with fixed seeds, one shared lens model per folder. Returns the largest model and the keypoints per picture."""
    db = work / "database.db"
    db.unlink(missing_ok=True)
    log = work / "colmap.log"
    t = str(threads)
    run(["feature_extractor", "--database_path", str(db), "--image_path", str(images), "--ImageReader.camera_model", "SIMPLE_RADIAL",
         "--ImageReader.single_camera_per_folder", "1", "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", t,
         "--default_random_seed", str(SEED)], log)
    features = database_features(db)
    run(["exhaustive_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads", t,
         "--default_random_seed", str(SEED)], log)
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    run(["mapper", "--database_path", str(db), "--image_path", str(images), "--output_path", str(sparse), "--Mapper.num_threads", t,
         "--Mapper.random_seed", str(SEED), "--default_random_seed", str(SEED)], log)
    models = sorted(p for p in sparse.iterdir() if p.is_dir())
    if not models:
        raise ColmapError("COLMAP could not register enough pictures to start a reconstruction")
    best, count = None, -1
    for m in models:
        n = _registered(m)
        if n > count:
            best, count = m, n
    txt = work / "model_txt"
    shutil.rmtree(txt, ignore_errors=True)
    txt.mkdir()
    run(["model_converter", "--input_path", str(best), "--output_path", str(txt), "--output_type", "TXT"], log)
    model = read_text_model(txt)
    model.folder = best
    return model, features


def _registered(model: Path) -> int:
    """Number of registered pictures of a binary model: the first eight bytes of images.bin."""
    return struct.unpack("<Q", (model / "images.bin").read_bytes()[:8])[0]


def keep_only(model_dir: Path, names: list[str], out: Path, work: Path) -> None:
    """A copy of the binary model `model_dir` that registers only the pictures `names`."""
    all_names = [n for n in _all_names(model_dir, work)]
    drop = [n for n in all_names if n not in set(names)]
    listing = work / (out.name + "_drop.txt")
    listing.write_text("\n".join(drop) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    run(["image_deleter", "--input_path", str(model_dir), "--output_path", str(out), "--image_names_path", str(listing)], work / "colmap.log")


def _all_names(model_dir: Path, work: Path) -> list[str]:
    txt = work / "names_txt"
    shutil.rmtree(txt, ignore_errors=True)
    txt.mkdir()
    run(["model_converter", "--input_path", str(model_dir), "--output_path", str(txt), "--output_type", "TXT"], work / "colmap.log")
    lines = [ln for ln in (txt / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    return [h.split()[9] for h in lines[0::2]]


def undistort(images: Path, model_dir: Path, out: Path, names: list[str], work: Path) -> Model:
    """Undistort `names` (pictures of the model) to pinhole pictures of at most DENSE_MAX_SIDE pixels into `out`; returns the undistorted model."""
    shutil.rmtree(out, ignore_errors=True)
    listing = work / (out.name + "_list.txt")
    listing.write_text("\n".join(names) + "\n")
    log = work / "colmap.log"
    run(["image_undistorter", "--image_path", str(images), "--input_path", str(model_dir), "--output_path", str(out), "--output_type", "COLMAP",
         "--image_list_path", str(listing), "--max_image_size", str(DENSE_MAX_SIDE)], log)
    txt = out / "sparse_txt"
    txt.mkdir()
    run(["model_converter", "--input_path", str(out / "sparse"), "--output_path", str(txt), "--output_type", "TXT"], log)
    return read_text_model(txt)


def shift_principal_points(cameras_bin: Path, pixels: float) -> None:
    """Add `pixels` to both coordinates of the principal point of every (pinhole) camera of a binary COLMAP model, in place."""
    data = bytearray(cameras_bin.read_bytes())
    count, at = struct.unpack_from("<Q", data)[0], 8
    for _ in range(count):
        model = struct.unpack_from("<i", data, at + 4)[0]
        if model != PINHOLE_ID:
            raise ColmapError(f"{cameras_bin.name}: camera model {model} where the undistorted pictures have pinhole cameras")
        cx, cy = struct.unpack_from("<2d", data, at + 24 + 16)
        struct.pack_into("<2d", data, at + 24 + 16, cx + pixels, cy + pixels)
        at += 24 + 32
    cameras_bin.write_bytes(bytes(data))


def dense_cloud(workspace: Path, work: Path) -> Path:
    """Patch-match stereo (photometric, then geometric) on the CUDA GPU and fusion with normals; returns the fused PLY. The workspace's cameras
    are given the stereo's pixel centres first: without that every surface lies half a pixel up the pictures (a quarter of a millimetre on a
    surface that faces up, for pixels of 0.3 mm), in both scans alike."""
    log = work / "colmap.log"
    shifted = workspace / SHIFTED_MARK
    if not shifted.exists():  # the cameras are shifted once, whatever the number of calls on a workspace
        shift_principal_points(workspace / "sparse" / "cameras.bin", -STEREO_PIXEL_CENTRE)
        shifted.touch()
    for geom in ("0", "1"):
        run(["patch_match_stereo", "--workspace_path", str(workspace), "--PatchMatchStereo.gpu_index", "0",
             "--PatchMatchStereo.cache_size", str(CACHE_GB), "--PatchMatchStereo.geom_consistency", geom], log)
    ply = workspace / "fused.ply"
    run(["stereo_fusion", "--workspace_path", str(workspace), "--output_path", str(ply), "--StereoFusion.num_threads", str(cpu_count()),
         "--StereoFusion.cache_size", str(CACHE_GB), "--StereoFusion.min_num_pixels", str(MIN_FUSED_PIXELS)], log)
    return ply


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals) of a binary little-endian COLMAP PLY with x y z nx ny nz and colour."""
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode().splitlines()
    n = int(next(ln.split()[-1] for ln in head if ln.startswith("element vertex")))
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4", "float32": "<f4"}
    fields = [(ln.split()[2], types[ln.split()[1]]) for ln in head if ln.startswith("property")]
    arr = np.frombuffer(data[end:], np.dtype(fields), count=n)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    nrm = np.stack([arr["nx"], arr["ny"], arr["nz"]], axis=1).astype(np.float64)
    return pts, nrm
