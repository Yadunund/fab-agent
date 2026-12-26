"""A neutral studio environment, written as the KTX cube map that MuJoCo's Filament renderer takes as an image light.

The environment is a function from world directions (Z up) to a grey radiance. `write` samples it into the file layout that
Filament's own `cmgen` tool produces:

- a KTX1 bundle of six cube faces per mip level, RGBA16F (half floats, so a grey stays exactly grey), base level first;
- level 0 is the environment itself; level k holds the radiance filtered with a GGX lobe whose perceptual roughness is the
  inverse of Filament's roughness-to-level mapping `level = (n - 1) * p * (2 - p)`, with n levels;
- the key `sh` holds the irradiance of the environment, convolved with the cosine lobe and divided by pi, as second-order spherical
  harmonics in the polynomial form the shader evaluates: nine RGB lines for 1, y, z, x, xy, yz, 3z^2-1, zx, x^2-y^2.

The cube faces follow Filament's cube-map convention (`ibl/Cubemap.h`: Y up, X right, image rows from the top). MuJoCo turns the
light by 90 degrees about X, so cube +Y is world +Z. Only numpy is needed and the output is deterministic.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

FACE_SIZE = 256  # px; the base level
MIN_SIZE = 16  # px; the smallest level
SAMPLES = 384  # GGX samples per texel of the first filtered level; each smaller level takes twice as many
PREFILTER_BUDGET = 1 << 19  # (direction, sample) pairs filtered at once: about 12 MB per working array
KTX_IDENTIFIER = b"\xabKTX 11\xbb\r\n\x1a\n"
GL_HALF_FLOAT = 0x140B
GL_RGBA = 0x1908
GL_RGBA16F = 0x881A
# cube space (Y up) to world space (Z up): a quarter turn about X
CUBE_TO_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def panel(d: np.ndarray, axis, half_width: float, half_height: float, edge: float) -> np.ndarray:
    """1 inside a rectangle of the plane at unit distance along `axis`, 0 outside, with a smooth edge `edge` wide.

    The rectangle's height runs along the part of world +Z orthogonal to the axis (along world X when the axis is vertical).
    `d` holds unit directions (..., 3); half sizes are tangents of the angles seen from the origin.
    """
    axis = _unit(axis)
    up = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    up = _unit(up) if np.linalg.norm(up) > 1e-6 else np.array([1.0, 0.0, 0.0])
    right = np.cross(axis, up)
    along = d @ axis
    ahead = along > 1e-3
    safe = np.where(ahead, along, 1.0)
    u, v = (d @ right) / safe, (d @ up) / safe
    inside = _smooth((half_width + edge - np.abs(u)) / edge) * _smooth((half_height + edge - np.abs(v)) / edge)
    return np.where(ahead, inside, 0.0)


def studio(d: np.ndarray) -> np.ndarray:
    """Grey radiance of the studio for unit world directions (..., 3): a room, a soft box, a strip light and a fill.

    The room is a mid-grey that is darker below the horizon. The soft box covers the sky above the object, the strip stands
    at upper left (-Y, a little toward +X, 37 degrees up) and the fill is a weaker panel on the other side, low.
    """
    z = d[..., 2]
    room = 0.75 + 0.25 * _smooth((z + 0.1) / 0.9)
    box = 3.0 * panel(d, (0.12, 0.0, 1.0), 0.95, 0.75, 0.35)
    strip = 9.0 * panel(d, (0.4, -0.8, 0.6), 0.10, 0.55, 0.08)
    fill = 1.5 * panel(d, (0.8, 0.5, 0.2), 0.7, 0.45, 0.3)
    return room + box + strip + fill


def cube_directions(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit directions in cube space, shape (6, size, size, 3), and the solid angle of one texel on each face (6, size, size).

    Faces are +X, -X, +Y, -Y, +Z, -Z; row index y counts down from the top of the image, column x to the right.
    """
    c = (np.arange(size) + 0.5) * (2.0 / size) - 1.0
    cx = np.broadcast_to(c[None, :], (size, size))
    cy = np.broadcast_to(-c[:, None], (size, size))
    one = np.ones((size, size))
    raw = np.stack([np.stack(t, axis=-1) for t in (
        (one, cy, -cx), (-one, cy, cx), (cx, one, -cy), (cx, -one, cy), (cx, cy, one), (-cx, cy, -one))])
    length = np.linalg.norm(raw, axis=-1, keepdims=True)
    solid_angle = (2.0 / size) ** 2 / length[..., 0] ** 3
    return raw / length, solid_angle


def ggx_samples(alpha: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Hammersley points mapped to GGX half vectors in a frame with +Z along the normal: (count, 3) halves and their phi."""
    i = np.arange(count)
    bits = i.astype(np.uint32)
    bits = ((bits << 16) | (bits >> 16)) & 0xFFFFFFFF
    bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
    bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
    bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
    bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
    u2 = bits.astype(float) / 4294967296.0
    u1 = (i + 0.5) / count
    phi = 2.0 * np.pi * u1
    cos_t = np.sqrt((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2))
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=-1), phi


def prefilter(radiance, directions: np.ndarray, alpha: float, samples: int = SAMPLES, budget: int = PREFILTER_BUDGET) -> np.ndarray:
    """GGX-filtered radiance (split-sum, view = normal = reflection) in the given cube-space directions (N, 3).

    `radiance` takes cube-space unit directions (..., 3) and returns (...,). A direction's sample set is the same for every
    texel, turned into the texel's tangent frame, so the result is smooth. Directions are taken in groups of
    `budget // samples`, so that the largest array holds `budget` values per component whatever the sample count.
    """
    half, _ = ggx_samples(alpha, samples)
    chunk = max(1, budget // samples)
    out = np.empty(len(directions))
    for a in range(0, len(directions), chunk):
        n = directions[a:a + chunk]
        helper = np.where(np.abs(n[:, 2:3]) < 0.999, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        t = np.cross(helper, n)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        b = np.cross(n, t)
        h = half[None, :, 0:1] * t[:, None, :] + half[None, :, 1:2] * b[:, None, :] + half[None, :, 2:3] * n[:, None, :]
        n_dot_h = half[None, :, 2]
        light = 2.0 * n_dot_h[..., None] * h - n[:, None, :]
        weight = np.maximum(np.einsum("nsk,nk->ns", light, n), 0.0)
        out[a:a + chunk] = (radiance(light) * weight).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-9)
    return out


def levels_for(size: int = FACE_SIZE, min_size: int = MIN_SIZE) -> list[int]:
    out = [size]
    while out[-1] > min_size:
        out.append(out[-1] // 2)
    return out


def level_roughness(level: int, count: int) -> float:
    """Perceptual roughness of a level: the inverse of Filament's `level = (count - 1) * p * (2 - p)`."""
    lod = level / (count - 1.0)
    return 0.0 if level == 0 else float(1.0 - np.sqrt(max(0.0, 1.0 - lod)))


def cube_levels(radiance, size: int = FACE_SIZE, min_size: int = MIN_SIZE, samples: int = SAMPLES) -> list[np.ndarray]:
    """The mip chain of the filtered cube map: a list of (6, s, s) grey arrays, base level first.

    `radiance` takes world directions (..., 3).
    """
    sizes = levels_for(size, min_size)

    def in_cube_space(c):
        return radiance(c @ CUBE_TO_WORLD.T)

    chain = []
    for level, s in enumerate(sizes):
        dirs, _ = cube_directions(s)
        flat = dirs.reshape(-1, 3)
        if level == 0:
            values = in_cube_space(flat)
        else:
            p = level_roughness(level, len(sizes))
            values = prefilter(in_cube_space, flat, p * p, samples << (level - 1))
        chain.append(values.reshape(6, s, s))
    return chain


SH_NORMALISATION = np.array([0.282095, 0.488603, 0.488603, 0.488603, 1.092548, 1.092548, 0.315392, 1.092548, 0.546274])
# cosine-lobe convolution per coefficient (A_l / pi) for the orders 0, 1, 1, 1, 2, 2, 2, 2, 2
SH_CONVOLUTION = np.array([1.0, 2 / 3, 2 / 3, 2 / 3, 1 / 4, 1 / 4, 1 / 4, 1 / 4, 1 / 4])


def sh_basis(d: np.ndarray) -> np.ndarray:
    """The nine polynomials the shader evaluates, for directions (..., 3): 1, y, z, x, xy, yz, 3z^2-1, zx, x^2-y^2."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, z * x, x * x - y * y], axis=-1)


def irradiance_sh(base: np.ndarray) -> np.ndarray:
    """The nine grey coefficients of the cosine-convolved radiance over pi, from the base level (6, s, s)."""
    dirs, omega = cube_directions(base.shape[1])
    projected = ((base * omega)[..., None] * (sh_basis(dirs) * SH_NORMALISATION)).sum(axis=(0, 1, 2))
    return SH_CONVOLUTION * SH_NORMALISATION * projected


def evaluate_sh(coefficients: np.ndarray, d: np.ndarray) -> np.ndarray:
    """What the shader computes for directions d (..., 3): the irradiance over pi."""
    return sh_basis(d) @ coefficients


def encode_texels(face: np.ndarray) -> bytes:
    """RGBA half floats of a grey face (s, s): the same value in R, G and B, alpha 1."""
    rgba = np.repeat(face[..., None], 4, axis=-1)
    rgba[..., 3] = 1.0
    return rgba.astype("<f2").tobytes()


def ktx_bytes(chain: list[np.ndarray], sh: np.ndarray) -> bytes:
    """The KTX1 bundle: header, the `sh` key and, per level, one size word and the six faces of packed texels."""
    text = "".join(f"{c:.7g} {c:.7g} {c:.7g}\n" for c in sh)
    entry = b"sh\x00" + text.encode()
    kv = struct.pack("<I", len(entry)) + entry
    kv += b"\x00" * (-len(kv) % 4)
    base = chain[0].shape[1]
    header = struct.pack("<13I", 0x04030201, GL_HALF_FLOAT, 2, GL_RGBA, GL_RGBA16F, GL_RGBA,
                         base, base, 0, 0, 6, len(chain), len(kv))
    body = bytearray()
    for level in chain:
        faces = [encode_texels(face) for face in level]
        body += struct.pack("<I", len(faces[0])) + b"".join(faces)
    return KTX_IDENTIFIER + header + kv + bytes(body)


def write(path: Path, radiance=studio, size: int = FACE_SIZE, samples: int = SAMPLES) -> Path:
    """Write the environment as a KTX1 file; the same bytes for the same arguments."""
    chain = cube_levels(radiance, size, MIN_SIZE if size > MIN_SIZE else size, samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ktx_bytes(chain, irradiance_sh(chain[0])))
    return path


def generator_key(radiance=studio, size: int = FACE_SIZE, samples: int = SAMPLES) -> str:
    """A name for the file `write` makes: a hash of the parameters and of this module's source, which is the generator."""
    source = Path(__file__).read_bytes()
    parameters = f"{size} {MIN_SIZE} {samples} {radiance.__module__}.{radiance.__qualname__}".encode()
    return hashlib.sha256(parameters + b"\0" + source).hexdigest()[:20]


def cache_dir() -> Path:
    """The per-user cache folder for generated environments: $XDG_CACHE_HOME/fab-agent/simasset, else ~/.cache/..."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "fab-agent" / "simasset"


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cached_studio() -> Path:
    """The studio environment file in the per-user cache; made once, then read back after its SHA-256 matches.

    The file is named by `generator_key`, so a change to the parameters or to this module makes a new one. A file whose hash
    differs from the one stored beside it, or that has none, is made again. Raises OSError when the cache cannot be written.
    """
    folder = cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"studio_env-{generator_key()}.ktx"
    sidecar = path.with_name(path.name + ".sha256")
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() == sidecar.read_text().strip():
            return path
    except OSError:
        pass
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        data = write(Path(scratch) / "studio_env.ktx").read_bytes()
    _atomic_write(path, data)
    _atomic_write(sidecar, (hashlib.sha256(data).hexdigest() + "\n").encode())
    return path


def studio_file(destination: Path) -> Path:
    """Put the studio environment at `destination`: a copy of the cached file, or a freshly made one when there is no cache."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(cached_studio(), destination)
    except OSError:
        write(destination)
    return destination


def read(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """The levels (6, s, s, 3) as floats and the nine SH lines (9, 3) of a file written by `write` (RGBA16F)."""
    data = Path(path).read_bytes()
    if data[:12] != KTX_IDENTIFIER:
        raise ValueError(f"{path} is not a KTX1 file")
    fields = struct.unpack("<13I", data[12:64])
    size, levels, kv_bytes = fields[6], fields[11], fields[12]
    kv = data[64:64 + kv_bytes]
    key, _, rest = kv[4:].partition(b"\x00")
    if key != b"sh":
        raise ValueError("the key-value data holds no 'sh' entry")
    sh = np.array(rest.rstrip(b"\x00").decode().split(), float).reshape(9, 3)
    offset, chain = 64 + kv_bytes, []
    for level in range(levels):
        face_bytes = struct.unpack("<I", data[offset:offset + 4])[0]
        offset += 4
        s = size >> level
        faces = []
        for _ in range(6):
            texels = np.frombuffer(data[offset:offset + face_bytes], "<f2").reshape(s, s, 4)
            faces.append(texels[..., :3].astype(float))
            offset += face_bytes
        chain.append(np.stack(faces))
    return chain, sh
