"""The lighting and renderer settings shared by `scene.xml` and by renders of `asset.xml`.

Filament reads its settings from `<text>` and `<numeric>` entries named `filament.*`. Lights are four spots aimed at the
origin; the first two cast soft shadows.
"""

from __future__ import annotations

import math

TEXT = {
    "filament.shadows.type": "pcss",
    "filament.ao.quality": "ultra",
    "filament.material.base_color_type": "srgb",
    "filament.cg.output_color_space": "srgb",
    "filament.cg.tone_mapping": "pbr_neutral",
}
NUMERIC = {
    "filament.fallback.scene_light_intensity": 250000,
    "filament.fallback.environment_light_intensity": 50000,
    "filament.fallback.head_light_intensity": 0,
}
# position, strength, casts a shadow
LIGHTS = (((-0.45, -0.55, 1.25), 1.0, True), ((0.5, 0.5, 1.25), 0.6, True),
          ((0.5, -0.6, 0.9), 0.5, False), ((-0.5, 0.6, 0.9), 0.5, False))
TIMESTEP = 0.002  # s; the contact parameters in asset.xml are stable at this step and at smaller ones
FLOOR_RGBA = (0.62, 0.62, 0.60, 1.0)
FLOOR_ROUGHNESS = 0.85
BACKGROUND = (0.80, 0.84, 0.86)


def light_dir(pos) -> list[float]:
    n = math.sqrt(sum(c * c for c in pos))
    return [-c / n for c in pos]


def scene_xml(name: str, friction: float) -> str:
    """scene.xml: asset.xml on a floor whose sliding friction equals the asset's, with lights, Filament settings and the time step."""
    lights = "\n".join(
        f'    <light type="spot" pos="{p[0]} {p[1]} {p[2]}" dir="{" ".join(f"{c:.5f}" for c in light_dir(p))}" cutoff="75" '
        f'diffuse="{s} {s} {s}" castshadow="{str(sh).lower()}" bulbradius="0.08"/>' for p, s, sh in LIGHTS)
    custom = "\n".join([f'    <text name="{k}" data="{v}"/>' for k, v in TEXT.items()]
                       + [f'    <numeric name="{k}" data="{v}"/>' for k, v in NUMERIC.items()])
    return f"""<mujoco model="{name}_scene">
  <option timestep="{TIMESTEP}"/>
  <include file="asset.xml"/>
  <custom>
{custom}
  </custom>
  <asset>
    <material name="floor" rgba="{' '.join(str(c) for c in FLOOR_RGBA)}" roughness="{FLOOR_ROUGHNESS}" metallic="0"/>
  </asset>
  <worldbody>
{lights}
    <geom name="floor" type="plane" size="2 2 0.05" material="floor" friction="{friction:g} 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""
