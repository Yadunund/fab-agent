"""Minimal PNG writer and header reader (numpy and zlib only), so Blender and the cad environment write the same bytes.

MuJoCo decodes 8-bit RGB PNGs with the three-channel layout its material layers expect.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def write_rgb(path: str | Path, pixels: np.ndarray, srgb: bool = False) -> None:
    """Write an (H, W, 3) uint8 array, top row first. `srgb` adds the sRGB chunk (rendering intent: perceptual)."""
    pixels = np.ascontiguousarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError(f"expected (H, W, 3) uint8, got {pixels.shape} {pixels.dtype}")
    h, w, _ = pixels.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), pixels.reshape(h, w * 3)], axis=1).tobytes()
    out = SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    if srgb:
        out += _chunk(b"sRGB", b"\x00")
    out += _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    Path(path).write_bytes(out)


def read_info(path: str | Path) -> dict:
    """Width, height, bit depth, colour type, channels and whether an sRGB chunk is present. Raises ValueError if not a PNG."""
    data = Path(path).read_bytes()
    if data[:8] != SIGNATURE:
        raise ValueError(f"{path} is not a PNG")
    pos, info, idat, srgb, end = 8, {}, 0, False, False
    while pos + 8 <= len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if len(body) != n or zlib.crc32(kind + body) & 0xFFFFFFFF != struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0]:
            raise ValueError(f"{path}: damaged {kind.decode('latin1')} chunk")
        if kind == b"IHDR":
            w, h, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            info = {"width": w, "height": h, "bit_depth": depth, "colour_type": colour, "interlaced": bool(interlace),
                    "channels": {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]}
        elif kind == b"IDAT":
            idat += n
        elif kind == b"sRGB":
            srgb = True
        elif kind == b"IEND":
            end = True
        pos += 12 + n
    if not info or not idat or not end:
        raise ValueError(f"{path}: incomplete PNG")
    info["srgb_chunk"] = srgb
    return info
