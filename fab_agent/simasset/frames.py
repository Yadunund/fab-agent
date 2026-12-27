"""The pictures of a capture: sharp, distinct frames of the videos and the photos, as upright JPEGs of limited size.

Frames: ffmpeg decodes a video (it turns a rotated phone video upright). The path of the camera, measured by the change between
neighbouring frames, is cut into `FRAMES_PER_VIDEO` stretches of equal length and the sharpest frame of each stretch is kept (a video of that many frames or fewer keeps them all) (variance
of the Laplacian of a reduced copy); a frame whose reduced copy differs from the last kept one by under `DUPLICATE_LEVELS` grey levels
is dropped as a near-duplicate. Photos are read with their EXIF turn applied. Every picture is written with at most `MAX_SIDE` pixels on its long side.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_SIDE = 2000  # long side of the pictures given to the reconstruction
SHARPNESS_WIDTH = 480  # width of the copy whose Laplacian measures sharpness
THUMB_WIDTH = 96
FRAMES_PER_VIDEO = 100  # pictures per video: dense stereo time grows with the count; 100 pictures give about 50 per half scan, a few degrees of orbit apart
DUPLICATE_LEVELS = 1.5  # mean absolute grey-level difference of the 96 px copies under which two frames show the same view (sensor noise is under 1)
JPEG_QUALITY = 95


class FrameError(Exception):
    pass


@dataclass
class Picture:
    path: Path  # the written JPEG
    source: str  # capture file name (relative to the capture folder)
    kind: str  # "video" or "photo"
    group: str  # pictures of one group share a camera model in the reconstruction
    scale: float = 1.0  # written size / source size (after the EXIF turn)
    source_size: tuple[int, int] = (0, 0)  # (width, height) of the source, upright
    frame: int | None = None  # frame number in the video
    seconds: float | None = None
    sharpness: float = 0.0


@dataclass
class Refused:
    source: str
    reason: str


@dataclass
class Gathered:
    pictures: list[Picture] = field(default_factory=list)
    refused: list[Refused] = field(default_factory=list)


def target_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    f = min(1.0, max_side / max(width, height))
    return max(2, int(round(width * f / 2)) * 2), max(2, int(round(height * f / 2)) * 2)


def sharpness(gray: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def choose_frames(sharp: np.ndarray, thumbs: np.ndarray, fps: float) -> tuple[list[int], dict[int, str]]:
    """Frame numbers to keep, and the reason for every chosen frame that was dropped.
    `sharp` has one sharpness per frame and `thumbs` one small grey copy per frame, (n, h, w); `fps` is not used: the spacing follows the camera's motion.

    The path the camera takes through the pictures is measured by the sum of the grey-level changes between neighbouring frames. It is cut into
    `FRAMES_PER_VIDEO` stretches of equal path, and the sharpest frame of each stretch is kept, so neighbours overlap as much along a fast part
    of the video as along a slow one and a pause adds no pictures."""
    n = len(sharp)
    if n == 0:
        return [], {}
    t = thumbs.astype(np.float32)
    step = np.abs(np.diff(t, axis=0)).mean(axis=(1, 2)) if n > 1 else np.zeros(0)
    path = np.concatenate([[0.0], np.cumsum(step)])
    if n <= FRAMES_PER_VIDEO:
        picks = list(range(n))  # no thinning is needed
    else:
        cut = np.zeros(n, int) if path[-1] <= 0 else np.minimum((path / path[-1] * FRAMES_PER_VIDEO).astype(int), FRAMES_PER_VIDEO - 1)
        picks = []
        for k in range(FRAMES_PER_VIDEO):
            idx = np.nonzero(cut == k)[0]
            if len(idx):
                picks.append(int(idx[np.argmax(sharp[idx])]))
    kept: list[int] = []
    dropped: dict[int, str] = {}
    for f in picks:
        if kept and float(np.mean(np.abs(t[f] - t[kept[-1]]))) < DUPLICATE_LEVELS:
            dropped[f] = "near-duplicate of the previous frame kept"
            continue
        kept.append(f)
    return kept, dropped


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, **kw)
    except FileNotFoundError as err:
        raise FrameError(f"{cmd[0]} not found: install it and put it on PATH") from err


def probe_video(video: Path) -> tuple[int, int, float]:
    """(width, height, frames per second) of the upright video."""
    import cv2
    r = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(video)])
    if r.returncode != 0:
        raise FrameError(f"{video.name}: ffprobe cannot read it ({r.stderr.decode(errors='replace').strip()[:200]})")
    streams = json.loads(r.stdout or b"{}").get("streams", [])
    if not streams:
        raise FrameError(f"{video.name}: no video stream")
    num, _, den = (streams[0].get("avg_frame_rate") or streams[0].get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    f = _run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
    img = cv2.imdecode(np.frombuffer(f.stdout, np.uint8), cv2.IMREAD_COLOR) if f.returncode == 0 else None
    if img is None:
        raise FrameError(f"{video.name}: ffmpeg cannot decode a frame")
    return img.shape[1], img.shape[0], fps or 30.0


def _scan_video(video: Path, width: int, height: int):
    """(sharpness per frame, thumbnails (n, h, w)) from one decoding pass of reduced grey frames."""
    import cv2
    sw = SHARPNESS_WIDTH
    sh = max(2, int(round(height * sw / width)))
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"scale={sw}:{sh},format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    tw = THUMB_WIDTH
    th = max(2, int(round(height * tw / width)))
    sharp, thumbs = [], []
    size = sw * sh
    with tempfile.TemporaryFile() as errlog:  # a file, not a pipe: ffmpeg's messages cannot fill a pipe that is read only after the frames
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errlog)
        except FileNotFoundError as err:
            raise FrameError("ffmpeg not found: install it and put it on PATH") from err
        with proc:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                g = np.frombuffer(buf, np.uint8).reshape(sh, sw)
                sharp.append(sharpness(g))
                thumbs.append(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA))
        errlog.seek(0)
        err = errlog.read()
    if proc.returncode != 0 and not sharp:
        raise FrameError(f"{video.name}: ffmpeg failed ({err.decode(errors='replace').strip()[:200]})")
    return np.array(sharp), np.array(thumbs)


def extract_video(video: Path, source: str, out: Path, index: int) -> tuple[list[Picture], list[Refused]]:
    width, height, fps = probe_video(video)
    sharp, thumbs = _scan_video(video, width, height)
    if len(sharp) == 0:
        raise FrameError(f"{source}: no frames could be decoded")
    kept, dropped = choose_frames(sharp, thumbs, fps)
    tw, th = target_size(width, height)
    out.mkdir(parents=True, exist_ok=True)
    select = "+".join(f"eq(n\\,{f})" for f in kept)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"select='{select}',scale={tw}:{th}", "-fps_mode", "passthrough",
           "-q:v", "2", str(out / "tmp%05d.jpg")]
    r = _run(cmd)
    written = sorted(out.glob("tmp*.jpg"))
    if r.returncode != 0 or len(written) != len(kept):
        raise FrameError(f"{source}: ffmpeg wrote {len(written)} of {len(kept)} frames ({r.stderr.decode(errors='replace').strip()[:200]})")
    pics = []
    for f, p in zip(kept, written):
        final = out / f"v{index}_{f:06d}.jpg"
        p.rename(final)
        pics.append(Picture(final, source, "video", f"video{index}", tw / width, (width, height), f, f / fps, float(sharp[f])))
    return pics, [Refused(f"{source} frame {f}", why) for f, why in sorted(dropped.items())]


def _camera_key(path: Path, size: tuple[int, int]) -> str:
    """Photos with the same make, model, focal length and size share a camera in the reconstruction."""
    try:
        from PIL import Image
        exif = Image.open(path).getexif()
        sub = exif.get_ifd(0x8769)
        key = (exif.get(0x010F, ""), exif.get(0x0110, ""), str(sub.get(0xA405, sub.get(0x920A, ""))))
    except Exception:  # a picture without readable EXIF is its own kind of camera
        key = ("", "", "")
    return "|".join(map(str, key)) + f"|{size[0]}x{size[1]}"


def prepare_photo(photo: Path, source: str, out: Path, index: int) -> Picture | Refused:
    import cv2
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)  # applies the EXIF orientation
    if img is None:
        return Refused(source, "cannot be read as a picture")
    h, w = img.shape[:2]
    if min(h, w) < 200:
        return Refused(source, f"only {w}x{h} pixels: too small to match")
    tw, th = target_size(w, h)
    small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) if (tw, th) != (w, h) else img
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"p{index:02d}.jpg"  # the working name has no spaces: COLMAP's text files split on them; `source` keeps the capture's name
    cv2.imwrite(str(dest), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    sw = SHARPNESS_WIDTH
    g = cv2.cvtColor(cv2.resize(img, (sw, max(2, int(round(h * sw / w)))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return Picture(dest, source, "photo", "photo:" + _camera_key(photo, (w, h)), tw / w, (w, h), None, None, sharpness(g))


def gather(videos: list[tuple[Path, str]], photos: list[tuple[Path, str]], out: Path) -> Gathered:
    """Write the pictures of a capture below `out` and list what was refused. `videos` and `photos` hold (path, name in the capture)."""
    g = Gathered()
    for i, (path, name) in enumerate(videos):
        pics, refused = extract_video(path, name, out / f"video{i}", i)
        g.pictures += pics
        g.refused += refused
    for i, (path, name) in enumerate(photos):
        r = prepare_photo(path, name, out / "photos", i)
        (g.refused if isinstance(r, Refused) else g.pictures).append(r)
    return g
