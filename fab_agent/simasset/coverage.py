"""Where the pictures of a reconstruction stand round the object: the split into two disjoint sets, and the directions no picture covers.

Directions are measured from the object's middle with the floor's up axis: azimuth about it (counter-clockwise seen from above, from
a fixed axis in the floor plane), elevation above the floor. For people the azimuth is given from the first picture: 0 is the side the
first picture was taken from, 90 is to its right, 180 is the opposite side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fab_agent.simasset import scan as scanmod

HELD_OUT_SHARE = 0.06
MIN_HELD_OUT = 3
ELEVATION_BANDS = 3  # the pictures are ordered in this many rings by height before they are dealt out to the two scans
AZIMUTH_STEP = 15.0
ELEVATION_STEP = 15.0
COVER_DEG = 30.0  # a direction is covered when a picture was taken within this angle of it: two of the checks' 15 degree bins
MIN_REGISTERED = 12


@dataclass
class Camera:
    name: str
    centre: np.ndarray
    axis: np.ndarray  # unit viewing direction
    down: np.ndarray  # unit image y axis (points down in the picture)


def up_from_cameras(cams: list[Camera]) -> np.ndarray:
    """The direction the cameras call up: against the mean of their image y axes."""
    up = -np.mean([c.down for c in cams], axis=0)
    return up / np.linalg.norm(up)


def look_at(cams: list[Camera]) -> np.ndarray:
    return scanmod.look_point(np.array([c.centre for c in cams]), np.array([c.axis for c in cams]))


def directions(cams: list[Camera], target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(azimuth, elevation) in degrees of each camera seen from `target`."""
    e1 = scanmod._floor_axis(up)
    e2 = np.cross(up, e1)
    d = np.array([c.centre - target for c in cams])
    az = np.degrees(np.arctan2(d @ e2, d @ e1))
    el = np.degrees(np.arctan2(d @ up, np.linalg.norm(d - np.outer(d @ up, up), axis=1)))
    return az, el


def split(cams: list[Camera], az: np.ndarray, el: np.ndarray, excluded: set[str] = frozenset()) -> tuple[list[str], list[str], list[str]]:
    """(scan A, scan B, held out): disjoint sets of picture names.

    Held out: a few pictures spread evenly in azimuth (not those in `excluded`). The rest is cut into rings by elevation and in each ring,
    in azimuth order, dealt alternately to A and B, so that both scans have pictures all round the object at every height.
    No picture is chosen by how it looks."""
    order = sorted(range(len(cams)), key=lambda i: (az[i], cams[i].name))
    eligible = [i for i in order if cams[i].name not in excluded]
    k = max(MIN_HELD_OUT, int(round(HELD_OUT_SHARE * len(cams))))
    k = min(k, max(len(eligible) - 2, 0))
    held = sorted({eligible[int((j + 0.5) * len(eligible) / k)] for j in range(k)}) if k else []
    rest = [i for i in range(len(cams)) if i not in set(held)]
    bands = np.quantile(el[rest], np.linspace(0, 1, ELEVATION_BANDS + 1)[1:-1]) if len(rest) >= ELEVATION_BANDS else []
    ring = {i: int(np.searchsorted(bands, el[i])) for i in rest}
    a, b = [], []
    for r in range(ELEVATION_BANDS):
        members = sorted((i for i in rest if ring[i] == r), key=lambda i: (az[i], cams[i].name))
        for n, i in enumerate(members):
            (a if n % 2 == 0 else b).append(i)
    return [cams[i].name for i in sorted(a)], [cams[i].name for i in sorted(b)], [cams[i].name for i in held]


def _label_azimuth(rel: float) -> str:
    names = ["the side of the first picture", "front right of the first picture", "right of the first picture", "back right",
             "the side opposite the first picture", "back left", "left of the first picture", "front left of the first picture"]
    return names[int(round((rel % 360) / 45.0)) % 8]


def _label_elevation(lo: float, hi: float) -> str:
    if hi <= 15.1:
        return "at floor level"
    if lo >= 74.9:
        return "from straight above"
    if hi <= 45.1:
        return "low"
    if lo >= 44.9:
        return "high"
    return "at heights between low and high"


def gaps(az: np.ndarray, el: np.ndarray, first_az: float) -> tuple[list[dict], float]:
    """(uncovered regions, share of the upper hemisphere's directions that are uncovered).
    A region is a run of grid directions (every `AZIMUTH_STEP` x `ELEVATION_STEP`) with no picture within `COVER_DEG`."""
    azs = np.arange(AZIMUTH_STEP / 2, 360, AZIMUTH_STEP)
    els = np.arange(ELEVATION_STEP / 2, 90, ELEVATION_STEP)
    cam = _unit(az, el)
    grid = np.zeros((len(els), len(azs)), bool)
    weight = np.zeros_like(grid, float)
    for i, e in enumerate(els):
        for j, a in enumerate(azs):
            ang = np.degrees(np.arccos(np.clip(cam @ _unit(np.array([a]), np.array([e]))[0], -1, 1)))
            grid[i, j] = ang.min() > COVER_DEG if len(ang) else True
            weight[i, j] = np.cos(np.radians(e))
    share = float((weight * grid).sum() / weight.sum())
    seen = np.zeros_like(grid)
    regions = []
    for i in range(len(els)):
        for j in range(len(azs)):
            if not grid[i, j] or seen[i, j]:
                continue
            stack, cells = [(i, j)], []
            seen[i, j] = True
            while stack:
                ci, cj = stack.pop()
                cells.append((ci, cj))
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = ci + di, (cj + dj) % len(azs)
                    if 0 <= ni < len(els) and grid[ni, nj] and not seen[ni, nj]:
                        seen[ni, nj] = True
                        stack.append((ni, nj))
            rel = np.array([(azs[cj] - first_az) % 360 for _, cj in cells])
            centre_rel = float(np.degrees(np.angle(np.exp(1j * np.radians(rel)).mean())) % 360)
            span = float(len(set(cj for _, cj in cells)) * AZIMUTH_STEP)
            lo_e, hi_e = min(els[ci] for ci, _ in cells) - ELEVATION_STEP / 2, max(els[ci] for ci, _ in cells) + ELEVATION_STEP / 2
            regions.append({"azimuth_from_first_picture_deg": round(centre_rel, 1), "azimuth_width_deg": min(span, 360.0),
                            "elevation_deg": [float(lo_e), float(hi_e)], "cells": len(cells),
                            "words": f"{_label_elevation(lo_e, hi_e)}, {_label_azimuth(centre_rel)} "
                                     f"(azimuth {centre_rel:.0f} degrees from the first picture, {min(span, 360.0):.0f} degrees wide; "
                                     f"elevation {lo_e:.0f} to {hi_e:.0f} degrees)"})
    regions.sort(key=lambda r: -r["cells"])
    return regions, share


def _unit(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1)
