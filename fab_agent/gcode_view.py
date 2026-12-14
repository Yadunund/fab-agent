"""The print file as the review page draws it: every printed line at its real width and height, in print order.

Layout of the file, little-endian: the length of the JSON header as uint32, the header padded with spaces to a multiple
of 4, then three arrays with one entry per line piece: int16 x0, y0, x1, y1 and uint16 z and layer height in units of
`unit` mm; uint8 kind, width and 2 unused, with width in units of 0.01 mm.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import struct
import threading
import zipfile
from array import array

import numpy as np

from fab_agent.job import Job
from fab_agent.shape import moves

UNIT_MM = 0.02              # int16 then covers beds of up to 655 mm from the origin
ARC_ERROR_MM = 0.02
MAX_PIECES = 2_000_000      # more than this is too slow to turn on most computers
VERSION = 1                 # part of the file's name, so that a page never reads a cached file in another layout

# What the page calls the slicer's line types, in the order of its legend. The first pattern that matches counts.
KINDS = [("Outer wall", r"^(outer wall|external perimeter)"), ("Overhang wall", r"overhang"), ("Inner wall", r"inner wall|perimeter"),
         ("Top surface", r"top|ironing"), ("Bottom surface", r"bottom"), ("Bridge", r"bridge"), ("Solid infill", r"solid|gap"),
         ("Sparse infill", r"infill"), ("Brim", r"brim|skirt"), ("Support", r"support"), ("Other", r""), ("Travel", r"$^")]
TRAVEL = len(KINDS) - 1


def kind(feature: str) -> int:
    return next(k for k, (_, pattern) in enumerate(KINDS) if re.search(pattern, feature, re.I))


def pack(job: Job) -> bytes:
    settings = job.settings()
    nozzle = float(re.split("[,;]", settings["nozzle_diameter"] or "0.4")[0])
    ends, style, layers, kinds = array("f"), array("B"), [], {}
    volume = np.zeros(len(KINDS))
    for m in moves(job, ARC_ERROR_MM):
        if m.prints and (not layers or abs(m.z - layers[-1][0]) > 1e-3):
            if not layers or m.z > layers[-1][0]:
                layers.append([m.z, len(ends) // 6])                                 # its first piece
        if not layers:
            continue
        k = kinds.setdefault(m.feature, kind(m.feature)) if m.prints else TRAVEL
        width, height = m.width or nozzle * 1.1, m.height or 0.2
        for (x0, y0), (x1, y1) in zip(m.points, m.points[1:]):
            ends.extend((x0, y0, x1, y1, m.z, height))
            style.extend((k, min(255, round(width * 100)), 0, 0))
            if m.prints:
                volume[k] += math.hypot(x1 - x0, y1 - y0) * width * height
        if len(ends) > 6 * MAX_PIECES:
            raise ValueError("the print file has too many lines to draw")
    if not ends:
        raise ValueError("the print file has no printed lines")
    a = np.round(np.frombuffer(ends, dtype=np.float32).reshape(-1, 6) / UNIT_MM)
    if np.abs(a).max() > 32767:
        raise ValueError("the printer is too large to draw")
    bed = [[float(v) for v in p.split("x")] for p in (settings["printable_area"] or "").split(",") if p]
    share = volume / max(volume.sum(), 1e-9)
    head = json.dumps({"unit": UNIT_MM, "count": len(a), "bed": bed, "travel": TRAVEL,
                       "layers": [[round(z, 3), first] for z, first in layers],
                       "kinds": [{"name": n, "share": round(float(s), 4)} for (n, _), s in zip(KINDS, share)]}).encode()
    head += b" " * (-len(head) % 4)
    return (struct.pack("<I", len(head)) + head + a[:, :4].astype("<i2").tobytes() + a[:, 4:].astype("<u2").tobytes()
            + style.tobytes())


_ONE_AT_A_TIME = threading.Lock()


def build(job: Job) -> bytes | None:
    """The gzipped file, cached beside the job; None when the print file cannot be drawn."""
    out = job.path.parent / f"toolpath.v{VERSION}.gz"
    with _ONE_AT_A_TIME:
        if out.exists():
            return out.read_bytes()
        try:
            data = gzip.compress(pack(job), 6)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):     # the page then says so; the job can still be reviewed
            return None
        try:
            part = out.with_name(f".{out.name}.{os.getpid()}")          # whole or not at all, also for another server
            part.write_bytes(data)
            part.replace(out)
        except OSError:                                                 # not kept, only slower next time
            pass
        return data
