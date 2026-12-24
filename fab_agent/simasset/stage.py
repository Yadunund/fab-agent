"""The lighting and renderer settings shared by `scene.xml` and by renders of `asset.xml`.

Filament reads its settings from `<text>` and `<numeric>` entries named `filament.*`. There are two lightings:

- `studio` (the default): an image light, the grey studio environment of `envlight` written to `textures/studio_env.ktx`, and
  two spots that cast soft shadows. Every light has a physical intensity (spots in candela, the image light in lux), so
  MuJoCo's built-in environment is not used and the lighting has no colour cast.
- `room`: MuJoCo's own light. No light has an intensity, so MuJoCo adds its built-in indoor environment and shares the
  fallback intensities below among four spots.

`exposure` is a colour-grading exposure in stops on top of the fixed camera exposure. With the linear tone mapper of the studio
one stop doubles the linear light in the picture (and clips more of it); the room's PBR Neutral curve is not linear.

Staging replaces the lights and the `filament.*` settings that a model has with those of the chosen lighting.
"""

from __future__ import annotations

import math

MODES = ("studio", "room")
DEFAULT_MODE = "studio"
ENV_TEXTURE = "textures/studio_env.ktx"  # relative to build/
ENV_NAME = "studio_env"

TEXT = {
    "filament.shadows.type": "pcss",
    "filament.ao.quality": "ultra",
    "filament.material.base_color_type": "srgb",
    "filament.cg.output_color_space": "srgb",
}
# The studio lighting is linear: a surface of reflectance r under an illuminance factor e shows r * e, and anything above 1
# clips to white (the strongest highlights of glossy parts do). PBR Neutral subtracts the reflection of a bright white
# environment from every colour and darkens dark colours strongly (a reflectance of 4.4 % shows as about 1.5 % in linear
# light); the room lighting uses it.
TONE_MAPPING = {"studio": "linear", "room": "pbr_neutral"}
ROOM_NUMERIC = {
    "filament.fallback.scene_light_intensity": 250000,
    "filament.fallback.environment_light_intensity": 50000,
    "filament.fallback.head_light_intensity": 0,
}
STUDIO_ENV_LUX = 8500
# position, candela, casts a shadow
STUDIO_LIGHTS = (((0.7, -0.6, 1.0), 59000, True), ((-0.4, 0.7, 1.0), 25400, True))
# position, strength, casts a shadow
ROOM_LIGHTS = (((-0.45, -0.55, 1.25), 1.0, True), ((0.5, 0.5, 1.25), 0.6, True),
               ((0.5, -0.6, 0.9), 0.5, False), ((-0.5, 0.6, 0.9), 0.5, False))
SPOT_CUTOFF = 75
BULB_RADIUS = 0.08
TIMESTEP = 0.002  # s; the contact parameters in asset.xml are stable at this step and at smaller ones
FLOOR_RGBA = (0.62, 0.62, 0.60, 1.0)
FLOOR_ROUGHNESS = 0.85
BACKGROUND = (0.80, 0.84, 0.86)


def check_mode(light: str) -> str:
    if light not in MODES:
        raise ValueError(f"light must be one of {', '.join(MODES)}, not {light!r}")
    return light


def exposure_stops(value) -> float:
    """`value` as a finite number of stops; ValueError otherwise (also the argparse type of --exposure)."""
    try:
        stops = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"exposure must be a number of stops, not {value!r}") from None
    if not math.isfinite(stops):
        raise ValueError(f"exposure must be a finite number of stops, not {value!r}")
    return stops


def text(light: str = DEFAULT_MODE) -> dict:
    """The `filament.*` text entries of a lighting."""
    return {**TEXT, "filament.cg.tone_mapping": TONE_MAPPING[check_mode(light)]}


def numeric(light: str = DEFAULT_MODE, exposure: float = 0.0) -> dict:
    """The `filament.*` numerics of a lighting."""
    out = dict(ROOM_NUMERIC) if check_mode(light) == "room" else {}
    if exposure_stops(exposure):
        out["filament.cg.exposure"] = exposure_stops(exposure)
    return out


def light_dir(pos) -> list[float]:
    n = math.sqrt(sum(c * c for c in pos))
    return [-c / n for c in pos]


def spots(light: str = DEFAULT_MODE):
    """(position, diffuse colour factor, intensity in candela or 0, casts a shadow) for the spots of a lighting."""
    if check_mode(light) == "room":
        return [(p, s, 0, sh) for p, s, sh in ROOM_LIGHTS]
    return [(p, 1.0, cd, sh) for p, cd, sh in STUDIO_LIGHTS]


def scene_xml(name: str, friction: float, light: str = DEFAULT_MODE, exposure: float = 0.0) -> str:
    """scene.xml: asset.xml on a floor whose sliding friction equals the asset's, with lights, Filament settings and the time step."""
    lights = []
    if check_mode(light) == "studio":
        lights.append(f'    <light name="{ENV_NAME}" type="image" texture="{ENV_NAME}" intensity="{STUDIO_ENV_LUX}"/>')
    for p, s, cd, sh in spots(light):
        intensity = f' intensity="{cd}"' if cd else ""
        lights.append(f'    <light type="spot" pos="{p[0]} {p[1]} {p[2]}" dir="{" ".join(f"{c:.5f}" for c in light_dir(p))}" '
                      f'cutoff="{SPOT_CUTOFF}" diffuse="{s} {s} {s}"{intensity} castshadow="{str(sh).lower()}" bulbradius="{BULB_RADIUS}"/>')
    custom = "\n".join([f'    <text name="{k}" data="{v}"/>' for k, v in text(light).items()]
                       + [f'    <numeric name="{k}" data="{v}"/>' for k, v in numeric(light, exposure).items()])
    env = f'    <texture name="{ENV_NAME}" type="2d" file="{ENV_TEXTURE}"/>\n' if light == "studio" else ""
    return f"""<mujoco model="{name}_scene">
  <option timestep="{TIMESTEP}"/>
  <include file="asset.xml"/>
  <custom>
{custom}
  </custom>
  <asset>
{env}    <material name="floor" rgba="{' '.join(str(c) for c in FLOOR_RGBA)}" roughness="{FLOOR_ROUGHNESS}" metallic="0"/>
  </asset>
  <worldbody>
{chr(10).join(lights)}
    <geom name="floor" type="plane" size="2 2 0.05" material="floor" friction="{friction:g} 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""
