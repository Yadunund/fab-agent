"""Fade the shadow in transparent render frames towards the frame's edges, leaving the coloured part untouched.

  python scripts/readme/fade_shadow.py IN_DIR OUT_DIR
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, dst = map(Path, sys.argv[1:3])
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.png")):
    a = np.asarray(Image.open(f).convert("RGBA")).astype(float)
    h, w = a.shape[:2]
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    edge = np.clip(np.minimum.reduce([x, 1 - x, y, 1 - y]) / 0.2, 0, 1)
    edge = edge * edge * (3 - 2 * edge)
    rgb = a[..., :3]
    coloured = np.clip((rgb.max(-1) - rgb.min(-1)) / 60, 0, 1)      # the part is orange, the shadow is grey
    a[..., 3] *= np.maximum(edge, coloured)
    Image.fromarray(a.round().astype(np.uint8)).save(dst / f.name)
