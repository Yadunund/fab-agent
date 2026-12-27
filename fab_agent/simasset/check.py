"""`fab simasset check FOLDER`: measures the built asset against asset.json and writes build/report.json.

Runs in the simasset environment (mujoco). Every entry of the report has `name`, `target`, `measured`, `passed` and a
`status` of pass, fail or not_run; a check that cannot run has passed false. Checks that were not run are listed apart.
The result reads:

- "failed": a check failed (exit code 1).
- "incomplete: N not run": nothing failed, but the folder has views/views.json and a picture check or the held-out photo was not run, so the
  asset was not fully compared with the pictures; the report does not pass (exit code 3).
- "passed, N not run; no comparison with pictures": nothing failed and the folder has no views/views.json.
- "passed, N not run" or "passed": nothing failed, and everything the pictures could judge was judged (exit code 0).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fab_agent.simasset import meshgeom, png, schema, viewcheck
from fab_agent.simasset.meshgeom import read_obj

SIZE_TOL_M, SIZE_TOL_REL = 1e-3, 0.01
MASS_BOOKKEEPING_TOL_REL = 0.02
DENSITY_RATIO_LIMITS = (0.5, 2.0)  # densities x volumes over the sourced mass
BULK_DENSITY_LIMITS = (20.0, 20000.0)  # kg/m3: from foam to the densest metals
INERTIA_TOL_REL = 0.01  # Frobenius norm of the tensor difference over the norm of the recomputed tensor
SHAPE_TOL_M, SHAPE_TOL_REL = 2e-3, 0.04  # largest surface distance: max(2 mm, 4 % of the visual bounding-box diagonal)
HULL_TOL_M, HULL_TOL_REL = 2e-3, 0.02  # each side of the collision bounds against the visual bounds
DROP_HEIGHT_M = 0.05
DROP_TILT_DEG = 3.3
DROP_TILT_AXES_DEG = tuple(range(0, 360, 45))  # directions of the tilt axis in the horizontal plane
DROP_SECONDS, DROP_UPRIGHT_DEG = 3.0, 1.0
REST_DRIFT_M, REST_DRIFT_DEG, REST_PENETRATION_M = 1e-3, 0.5, 1e-3
SLIDE_RATIO = 1.5  # the slope's tangent over the friction coefficient
SLIDE_TOL_REL = 0.1
NORMAL_MEAN_DEG, NORMAL_P99_DEG = 0.5, 2.0
FAINT_SHARE_STATED = 0.01  # of the surface: the result line names a pattern too faint to judge from here up
G = 9.81
PLACEHOLDER = re.compile(r"(todo|tbd|fixme|x+|\?+|-+|\.+|_+|unknown|unsourced|n/?a|none|null|nil|placeholder|source|\w)\W*", re.I)
PLACEHOLDER_START = re.compile(r"(todo|tbd|fixme|placeholder)\b", re.I)
ASSUMED_START = re.compile(r"assumed(?=\Z|[\s:;,.-])", re.I)
NONE_UNSEEN = re.compile(r"none\s*[:;-]\s*(.{10,})", re.I | re.S)


def entry(name, target, measured, passed, **extra) -> dict:
    return {"name": name, "target": target, "measured": measured, "passed": bool(passed),
            "status": "pass" if passed else "fail", **extra}


def not_run(name, target, reason) -> dict:
    return {"name": name, "target": target, "measured": None, "passed": False, "status": "not_run", "reason": reason}


def _relative(text: str, folder: Path) -> str:
    """`text` with the asset folder's path removed: a message names paths relative to the asset folder only."""
    for shown in (str(folder.resolve()), str(folder)):
        text = text.replace(shown + "/", "").replace(shown, ".")
    return text


def _num(x):
    return None if x is None else float(x)


class Context:
    def __init__(self, folder: Path):
        import mujoco
        self.mj = mujoco
        self.folder = folder
        self.build = folder / "build"
        self.asset = json.loads((folder / "asset.json").read_text())
        problems = schema.problems(self.asset)
        if problems:
            raise ValueError("asset.json is not valid: " + "; ".join(problems))
        self.xml = self.build / "asset.xml"
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.name = self.asset["name"]
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.name)
        if self.body < 0:
            raise ValueError(f"asset.xml has no body {self.name!r}")
        self.mu = float(self.asset["friction"]["slide"][1])
        self.meshes = self.build / "meshes"
        root = ET.parse(self.xml).getroot()
        self.visual = sorted(g.get("mesh") for g in root.iter("geom") if g.get("group") == "0")
        self.collision = sorted(g.get("mesh") for g in root.iter("geom") if g.get("group") == "3")

    def bounds(self, names):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for n in names:
            v, _ = read_obj(self.meshes / f"{n}.obj")
            lo, hi = np.minimum(lo, v.min(axis=0)), np.maximum(hi, v.max(axis=0))
        return lo, hi

    def floor_model(self, tilt_rad: float = 0.0, plane_friction: float | None = None):
        """The asset on a plane through the origin (tilted about Y by `tilt_rad`), with friction `plane_friction`."""
        mj = self.mj
        spec = mj.MjSpec.from_file(str(self.xml))
        mu = self.mu if plane_friction is None else plane_friction
        quat = [math.cos(tilt_rad / 2), 0, math.sin(tilt_rad / 2), 0]
        spec.worldbody.add_geom(name="check_plane", type=mj.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], quat=quat,
                                friction=[mu, 0.005, 0.0001], solref=[0.005, 1.0], group=5)
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.0
        return spec.compile(), quat


def check_size(c: Context) -> list[dict]:
    lo, hi = c.bounds(c.visual)
    out = []
    for i, ax in enumerate("xyz"):
        target = float(c.asset["size_m"][ax])
        measured = float(hi[i] - lo[i])
        tol = max(SIZE_TOL_M, SIZE_TOL_REL * target)
        out.append(entry(f"size_{ax}", target, measured, abs(measured - target) <= tol, tolerance_m=tol, unit="m"))
    return out


def check_mass(c: Context) -> list[dict]:
    """Two entries. The first only says the model carries the sourced mass (it is written from it). The second tests the
    sourced mass against the geometry: it can fail, but it is no measurement of the real object's mass."""
    target = float(c.asset["mass_kg"]["value"])
    measured = float(c.model.body_mass[c.body])
    out = [entry("model_mass_is_sourced_value", target, measured, abs(measured - target) <= MASS_BOOKKEEPING_TOL_REL * target,
                 tolerance_rel=MASS_BOOKKEEPING_TOL_REL, unit="kg")]
    densities = {p["name"]: p.get("density_kg_m3") for p in c.asset.get("parts", [])}
    volumes, open_names = {}, []
    for n in c.visual:
        v, t = read_obj(c.meshes / f"{n}.obj")
        _, info = meshgeom.orient(v, t)
        if info["closed"]:
            volumes[n] = info["volume_m3"]
        else:
            open_names.append(n)
    if c.visual and not open_names and all(densities.get(n) for n in c.visual):
        implied = sum(float(densities[n]) * volumes[n] for n in c.visual)
        ratio = implied / target
        lo, hi = DENSITY_RATIO_LIMITS
        out.append(entry("mass_plausible_from_part_densities",
                         f"part densities x closed visual volumes within a factor {1 / lo:g} of the sourced mass ({lo:g} to {hi:g} times it)",
                         {"densities_times_volumes_kg": implied, "sourced_mass_kg": target, "ratio": ratio}, lo <= ratio <= hi))
    else:
        if c.visual and not open_names:
            volume, basis = sum(volumes.values()), "closed visual volume"
        else:
            volume, basis = sum(abs(meshgeom.convex_solid(read_obj(c.meshes / f"{n}.obj")[0])[0]) for n in c.collision), "collision hull volume"
        rho = target / volume if volume > 0 else float("inf")
        lo, hi = BULK_DENSITY_LIMITS
        out.append(entry("mass_plausible_bulk_density", f"sourced mass over the {basis} between {lo:g} and {hi:g} kg/m3",
                         {"implied_bulk_density_kg_m3": rho, "volume_m3": volume, "basis": basis, "open_visual_meshes": open_names},
                         lo <= rho <= hi))
    return out


def _model_inertia(c: Context) -> np.ndarray:
    """The tensor of the compiled body in the body frame."""
    rot = np.zeros(9)
    c.mj.mju_quat2Mat(rot, np.array(c.model.body_iquat[c.body]))
    rot = rot.reshape(3, 3)
    return rot @ np.diag(c.model.body_inertia[c.body]) @ rot.T


def check_inertia(c: Context) -> list[dict]:
    m = c.model
    i = np.array(m.body_inertia[c.body])
    ok = bool((i > 0).all() and i[0] + i[1] >= i[2] * (1 - 1e-9) and i[1] + i[2] >= i[0] * (1 - 1e-9)
              and i[0] + i[2] >= i[1] * (1 - 1e-9))
    method = None
    info = c.build / "build.json"
    if info.is_file():
        method = json.loads(info.read_text())["inertia"]["method"]
    out = [entry("inertia_valid", "principal moments > 0 and satisfy the triangle inequality", i.tolist(), ok, method=method)]
    densities = {p["name"]: p.get("density_kg_m3") for p in c.asset.get("parts", [])}
    ref = meshgeom.body_properties(c.meshes, float(c.asset["mass_kg"]["value"]), densities, c.visual, c.collision)
    tensor, expected = _model_inertia(c), np.array(ref["inertia_kg_m2"])
    err = float(np.linalg.norm(tensor - expected) / np.linalg.norm(expected))
    out.append(entry("inertia_matches_geometry",
                     f"the tensor in asset.xml within {INERTIA_TOL_REL:.0%} (Frobenius norm) of the tensor recomputed here from the {ref['method']}",
                     {"relative_difference": err, "method": ref["method"], "asset_xml_kg_m2": tensor.tolist(),
                      "recomputed_kg_m2": expected.tolist()}, err <= INERTIA_TOL_REL))
    lo, hi = c.bounds(c.collision)
    com = np.array(m.body_ipos[c.body])
    inside = bool((com >= lo - 1e-6).all() and (com <= hi + 1e-6).all())
    out.append(entry("com_inside_collision_bounds", [lo.tolist(), hi.tolist()], com.tolist(), inside))
    return out


def check_collision_vs_visual(c: Context) -> dict:
    vlo, vhi = c.bounds(c.visual)
    clo, chi = c.bounds(c.collision)
    size = vhi - vlo
    tol = np.maximum(HULL_TOL_M, HULL_TOL_REL * size)
    dev = np.concatenate([np.abs(clo - vlo), np.abs(chi - vhi)])
    bounds_ok = bool((dev <= np.concatenate([tol, tol])).all())
    limit = max(SHAPE_TOL_M, SHAPE_TOL_REL * float(np.linalg.norm(size)))
    surface = meshgeom.surface_distances([read_obj(c.meshes / f"{n}.obj") for n in c.visual],
                                         [read_obj(c.meshes / f"{n}.obj")[0] for n in c.collision])
    way, worst = max(((k, surface[k]) for k in ("visual_to_collision", "collision_to_visual")), key=lambda kv: kv[1]["max_m"])
    surface["limit_m"] = limit
    surface["worst"] = {"direction": way, "distance_m": worst["max_m"], "at": worst["at"]}
    shape_ok = worst["max_m"] <= limit
    return entry("collision_matches_visual",
                 "collision bounds within max(2 mm, 2 %) of the visual bounds per side, and every sampled point of each surface "
                 f"within max({SHAPE_TOL_M * 1000:g} mm, {SHAPE_TOL_REL:.0%} of the visual bounding-box diagonal) of the other, both ways",
                 {"bounds": {"deviation_m": dev.tolist(), "limit_m": np.concatenate([tol, tol]).tolist()}, "surface": surface},
                 bounds_ok and shape_ok)


def _normal_map_error(c: Context, obj: str, pixels: np.ndarray, problems: list) -> dict:
    """Angle between the normals Filament lights the mesh with (the map decoded in its frame) and the baked normals."""
    from fab_agent.simasset import filament_normals as fn
    baked = c.build / "textures" / f"{obj}_normal_object.npy"
    if not baked.is_file():
        problems.append(f"{baked.name} is missing, so the normal map cannot be compared with the bake")
        return {}
    n_bake = fn.load_object_normals(baked)
    if n_bake.shape[:2] != pixels.shape[:2]:
        problems.append(f"the normal map is {pixels.shape[1]}x{pixels.shape[0]}, the bake {n_bake.shape[1]}x{n_bake.shape[0]}")
        return {}
    frames = fn.mesh_frames_for(c.model, obj)
    decoded, mask = fn.decode_map(frames, pixels)
    err = fn.angular_error_deg(decoded, n_bake)[mask]
    out = {"angle_deg_mean": float(err.mean()), "angle_deg_p99": float(np.percentile(err, 99)), "texels": int(mask.sum())}
    if not mask.any() or out["angle_deg_mean"] > NORMAL_MEAN_DEG or out["angle_deg_p99"] > NORMAL_P99_DEG:
        problems.append(f"the normal map lights the mesh {out['angle_deg_mean']:.2f} degrees (mean), {out['angle_deg_p99']:.2f} "
                        f"(99th percentile) away from the baked normals; limits {NORMAL_MEAN_DEG} and {NORMAL_P99_DEG}")
    return out


def check_filament_version(c: Context) -> dict:
    info = c.build / "build.json"
    made = json.loads(info.read_text()).get("mujoco_version") if info.is_file() else None
    return entry("normal_map_mujoco_version", "the MuJoCo version the normal maps were made for", {"made_for": made, "running": c.mj.__version__},
                 made == c.mj.__version__)


def check_textures(c: Context) -> list[dict]:
    mj, m = c.mj, c.model
    root = ET.parse(c.xml).getroot()
    layers = {}
    for mat in root.iter("material"):
        layers[mat.get("name")] = {la.get("role"): la.get("texture") for la in mat.findall("layer")}
    spaces = {t.get("name"): t.get("colorspace") for t in root.iter("texture")}
    files = {t.get("name"): t.get("file") for t in root.iter("texture")}
    want = {"rgb": "sRGB", "normal": "linear", "orm": "linear"}
    out = []
    for obj in c.visual:
        problems = []
        stats = {}
        mat_layers = layers.get(f"{obj}_mat", {})
        for role, space in want.items():
            tex = mat_layers.get(role)
            if tex is None:
                problems.append(f"material {obj}_mat has no {role} layer")
                continue
            if spaces.get(tex) != space:
                problems.append(f"{tex}: colorspace {spaces.get(tex)!r}, expected {space!r}")
            path = c.build / files[tex]
            try:
                info = png.read_info(path)
            except (OSError, ValueError) as err:
                problems.append(f"{path.name}: {err}")
                continue
            tid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_TEXTURE, tex)
            if tid < 0:
                problems.append(f"{tex}: not in the compiled model")
                continue
            if (info["bit_depth"], info["channels"]) != (8, 3):
                problems.append(f"{path.name}: {info['bit_depth']}-bit, {info['channels']} channels; expected 8-bit RGB")
            if (m.tex_width[tid], m.tex_height[tid]) != (info["width"], info["height"]):
                problems.append(f"{path.name}: MuJoCo decoded {m.tex_width[tid]}x{m.tex_height[tid]}, header says "
                                f"{info['width']}x{info['height']}")
            nch = int(m.tex_nchannel[tid])
            adr = int(m.tex_adr[tid])
            n = int(m.tex_width[tid] * m.tex_height[tid])
            px = np.array(m.tex_data[adr:adr + n * nch], dtype=np.uint8).reshape(n, nch)[:, :3].astype(float)
            stats[role] = {"size": [info["width"], info["height"]], "mean": px.mean(axis=0).round(2).tolist()}
            if role == "normal":
                stats[role].update(_normal_map_error(c, obj, px.reshape(int(m.tex_height[tid]), int(m.tex_width[tid]), 3), problems))
            if role == "rgb" and px.max() == 0:
                problems.append(f"{path.name}: all black")
        out.append(entry(f"textures_{obj}", "basecolor sRGB, normal and orm linear, 8-bit RGB PNGs MuJoCo decodes, normal map in Filament's frame", stats,
                         not problems, problems=problems))
    if not out:
        out.append(not_run("textures", "visual textures", "no visual geoms"))
    return out


def _lowest(c: Context, model, data) -> float:
    mj = c.mj
    low = np.inf
    for g in range(model.ngeom):
        if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or model.geom_group[g] != 3:
            continue
        mid = model.geom_dataid[g]
        adr, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        v = model.mesh_vert[adr:adr + n]
        w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        low = min(low, float(w[:, 2].min()))
    return low


def _rotvec_quat(rv) -> np.ndarray:
    a = float(np.linalg.norm(rv))
    if a == 0:
        return np.array([1.0, 0, 0, 0])
    axis = np.asarray(rv) / a
    return np.array([math.cos(a / 2), *(axis * math.sin(a / 2))])


def _drop_once(c: Context, model, axis_deg: float) -> dict:
    """Drop the asset from DROP_HEIGHT_M, tilted by DROP_TILT_DEG about a horizontal axis at `axis_deg`; its state at rest."""
    mj = c.mj
    data = mj.MjData(model)
    axis = math.radians(axis_deg)
    rv = math.radians(DROP_TILT_DEG) * np.array([math.cos(axis), math.sin(axis), 0.0])
    data.qpos[:] = model.qpos0
    data.qpos[0:3] = [0, 0, 0]
    data.qpos[3:7] = _rotvec_quat(rv)
    mj.mj_forward(model, data)
    data.qpos[2] = DROP_HEIGHT_M - _lowest(c, model, data)
    mj.mj_forward(model, data)
    b = c.body
    steps = int(DROP_SECONDS / model.opt.timestep)
    last = int(1.0 / model.opt.timestep)
    pos, zaxis, pen = [], [], []
    for _ in range(steps):
        mj.mj_step(model, data)
        pos.append(data.xpos[b].copy())
        zaxis.append(data.xmat[b].reshape(3, 3)[:, 2].copy())
        pen.append(max([-data.contact[i].dist for i in range(data.ncon)] + [0.0]))
    pos, zaxis, pen = np.array(pos), np.array(zaxis), np.array(pen)
    tilt = math.degrees(math.acos(np.clip(zaxis[-1][2], -1, 1)))
    drift = float(np.linalg.norm(pos[-1] - pos[-last]))
    spin = math.degrees(math.acos(np.clip(float(zaxis[-1] @ zaxis[-last]), -1, 1)))
    rest_pen = float(pen[-last:].max())
    ok = (tilt <= DROP_UPRIGHT_DEG and drift <= REST_DRIFT_M and spin <= REST_DRIFT_DEG and rest_pen < REST_PENETRATION_M
          and bool(np.isfinite(pos).all()))
    return {"tilt_axis_deg": axis_deg, "final_tilt_deg": tilt, "drift_last_second_m": drift, "rotation_last_second_deg": spin,
            "penetration_at_rest_m": rest_pen, "peak_penetration_m": float(pen.max()), "final_position_m": pos[-1].tolist(),
            "contacts_at_end": int(data.ncon), "passed": ok}


def check_drop(c: Context) -> dict:
    model, _ = c.floor_model(0.0)
    runs = [_drop_once(c, model, axis) for axis in DROP_TILT_AXES_DEG]
    worst = {"worst_final_tilt_deg": max(r["final_tilt_deg"] for r in runs),
             "worst_drift_last_second_m": max(r["drift_last_second_m"] for r in runs),
             "worst_rotation_last_second_deg": max(r["rotation_last_second_deg"] for r in runs),
             "worst_penetration_at_rest_m": max(r["penetration_at_rest_m"] for r in runs),
             "failed_axes_deg": [r["tilt_axis_deg"] for r in runs if not r["passed"]], "runs": runs}
    return entry("drop_test", {"drop_height_m": DROP_HEIGHT_M, "tilt_deg": DROP_TILT_DEG, "tilt_axes_deg": list(DROP_TILT_AXES_DEG),
                               "final_tilt_max_deg": DROP_UPRIGHT_DEG, "drift_max_m": REST_DRIFT_M,
                               "penetration_max_m": REST_PENETRATION_M}, worst, all(r["passed"] for r in runs))


def _slide_run(c: Context, ratio: float, seconds: float):
    """Run the asset on a slope with tan(slope) = ratio * mu; returns (acceleration along the slope, final tilt deg, travel)."""
    mj = c.mj
    theta = math.atan(ratio * c.mu)
    model, quat = c.floor_model(theta, plane_friction=0.0)
    data = mj.MjData(model)
    data.qpos[:] = model.qpos0
    data.qpos[3:7] = quat
    mj.mj_forward(model, data)
    down = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    b = c.body
    t, s = [], []
    start = data.xpos[b].copy()
    for _ in range(int(seconds / model.opt.timestep)):
        mj.mj_step(model, data)
        t.append(data.time)
        s.append(float((data.xpos[b] - start) @ down))
    normal = np.array([math.sin(theta), 0.0, math.cos(theta)])
    tilt = math.degrees(math.acos(np.clip(float(data.xmat[b].reshape(3, 3)[:, 2] @ normal), -1, 1)))
    t, s = np.array(t), np.array(s)
    sel = t >= 0.3 * seconds
    acc = 2 * np.polyfit(t[sel], s[sel], 2)[0]
    return theta, float(acc), tilt, float(s[-1])


def check_slide(c: Context) -> dict:
    target = {"mu_nominal": c.mu, "slope_tangent_over_mu": SLIDE_RATIO, "acceleration_within_rel": SLIDE_TOL_REL}
    g = c.model.opt.gravity
    grav = float(np.linalg.norm(g))
    theta, acc, tilt, travel = _slide_run(c, SLIDE_RATIO, 1.0)
    if tilt > 5.0:
        return not_run("slide_test", target, f"the asset tips ({tilt:.1f} degrees off the slope) before it slides at "
                                             f"{math.degrees(theta):.1f} degrees; the friction cannot be measured by sliding")
    expected = grav * (math.sin(theta) - c.mu * math.cos(theta))
    mu_est = math.tan(theta) - acc / (grav * math.cos(theta))
    # below the friction angle the asset must stay put
    _, acc_hold, _, travel_hold = _slide_run(c, 0.7, 1.0)
    ok = abs(acc - expected) <= SLIDE_TOL_REL * expected and abs(travel_hold) <= 5e-3
    return entry("slide_test", target, {"slope_deg": math.degrees(theta), "acceleration": acc, "expected_acceleration": expected,
                                        "mu_estimated": mu_est, "travel_below_friction_angle_m": travel_hold}, ok)


def source_state(src) -> str:
    """`missing`, `placeholder`, `assumed` (the word, optionally followed by a reason) or `ok`."""
    if not isinstance(src, str) or not src.strip():
        return "missing"
    text = src.strip()
    if ASSUMED_START.match(text):
        return "assumed"
    if PLACEHOLDER.fullmatch(text) or PLACEHOLDER_START.match(text):
        return "placeholder"
    return "ok"


def names_item(entries, item: str) -> bool:
    """Whether an entry of `assumed` names `item` (for example `mass_kg` or `parts.shell`) as a whole word."""
    pattern = re.compile(rf"(?<![\w.]){re.escape(item)}(?!\w)", re.I)
    return any(isinstance(e, str) and pattern.search(e) for e in entries)


def check_sources(c: Context) -> dict:
    a = c.asset
    sources = {}

    def need(label, node):
        sources[label] = node.get("source") if isinstance(node, dict) else None

    need("size_m", a.get("size_m"))
    need("mass_kg", a.get("mass_kg"))
    need("friction", a.get("friction"))
    if a.get("com_m"):
        need("com_m", a["com_m"])
    for p in a.get("parts", []):
        if p.get("density_kg_m3") is not None:
            need(f"parts.{p.get('name')}", p)
    state = {k: source_state(v) for k, v in sources.items()}
    listed = a.get("assumed")
    listed = listed if isinstance(listed, list) else []
    missing = [k for k, s in state.items() if s == "missing"]
    placeholders = [k for k, s in state.items() if s == "placeholder"]
    assumed = [k for k, s in state.items() if s == "assumed"]
    unnamed = [k for k in assumed if not names_item(listed, k)]
    unseen = a.get("unseen")
    unseen_problem = None
    if not isinstance(unseen, list):
        unseen_problem = "`unseen` is missing: list what the photos do not show"
    elif not unseen:
        unseen_problem = ("`unseen` is empty: list what no photo shows, or write one entry \"none: <why every side was seen>\"")
    else:
        for e in unseen:
            if not isinstance(e, str) or source_state(e) in ("missing", "placeholder") or len(e.strip()) < 4:
                unseen_problem = f"`unseen` has an entry that says nothing: {e!r}"
        if any(isinstance(e, str) and re.match(r"none\b", e.strip(), re.I) for e in unseen):
            if len(unseen) != 1 or not NONE_UNSEEN.fullmatch(unseen[0].strip()):
                unseen_problem = "`unseen` that says \"none\" is a single entry \"none: <why every side was seen>\" with a reason"
    ok = not (missing or placeholders or unnamed or unseen_problem)
    return entry("sources", "every size, mass and friction (and centre of mass, part density) has a real source; an \"assumed\" one is "
                 "named in `assumed`; `unseen` lists what no photo shows",
                 {"sources": sources, "missing": missing, "placeholders": placeholders, "assumed": assumed,
                  "assumed_but_not_named_in_assumed": unnamed, "unseen_problem": unseen_problem}, ok)


def _decodes(path: Path) -> bool:
    try:
        try:
            import cv2
            return path.is_file() and cv2.imread(str(path)) is not None
        except ImportError:
            from PIL import Image
            with Image.open(path) as im:
                im.convert("RGB")
            return True
    except Exception:
        return False


def _previous_report(folder: Path) -> dict:
    path = folder / "build" / "report.json"
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except json.JSONDecodeError:
        return {}


def check_held_out(c: Context, views_result: dict | None = None) -> dict:
    """The held-out photo must be a valid file listed once, and must have been compared: it is `not_run` until it is one of the
    posed views and `fail` when it does not register there. It never passes unregistered."""
    photos = c.asset.get("photos", [])
    root = c.folder.resolve()
    problems = []
    resolved = [(c.folder / p["file"]).resolve() for p in photos]
    for path in sorted({p for p in resolved if resolved.count(p) > 1}):
        problems.append(f"{path.name} is listed more than once")
    held = [(p, r) for p, r in zip(photos, resolved) if p.get("held_out")]
    if len(held) != 1:
        problems.append(f"exactly one photo must be held out, found {len(held)}")
    for p, r in held:
        if not r.is_relative_to(root):
            problems.append(f"{p['file']} is outside the asset folder")
        elif not _decodes(r):
            problems.append(f"{p['file']} is missing or does not decode")
    used = _previous_report(c.folder).get("held_out_photo_used")
    target = ("exactly one held-out photo, listed once, inside the asset folder, that decodes, and registered against the scan as a "
              "posed view (not_run until it has been compared)")
    measured = {"photos": len(photos), "held_out": len(held), "problems": problems, "used_in_final_comparison": used}
    if problems:
        return entry("held_out_photo", target, measured, False)
    state, info = viewcheck.photo_registration(c.folder, c.asset, views_result)
    measured["registration"] = info
    if state == "not_run":
        return {**not_run("held_out_photo", target, info["reason"]), "measured": measured}
    if state == "fail":
        measured["problems"] = info["problems"]
    return entry("held_out_photo", target, measured, state == "pass")


def check_manifest(c: Context) -> dict:
    target = "sha256 of every file build wrote, as recorded by build (detects accidental change, not tampering)"
    path = c.build / "manifest.json"
    if not path.is_file():
        return entry("files_match_manifest", target, "build/manifest.json is missing: run build again", False)
    recorded = json.loads(path.read_text())
    bad = []
    for rel, digest in recorded.items():
        f = c.build / rel
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return entry("files_match_manifest", target, {"files": len(recorded), "changed": bad}, not bad)


def _analyse_views(folder: Path):
    """(analysis, error): the measurements against posed views, None without views.json, or the error that stopped them."""
    from fab_agent.simasset import views as views_module
    if not views_module.exists(folder):
        return None, None
    try:
        result = viewcheck.analyse(folder)
        if "problems" not in result:
            result["written"] = viewcheck.write_reports(folder, result)
        return result, None
    except Exception as err:
        return None, _relative(f"{type(err).__name__}: {err}", folder)


def _view_entries(folder: Path, result, error) -> list:
    return viewcheck.view_entries(folder, {"error": error} if error else result)


def run(folder: Path) -> dict:
    folder = folder.resolve()
    checks = []
    try:
        c = Context(folder)
    except Exception as err:  # the asset cannot even load: every check fails
        checks.append(entry("asset_loads", "build/asset.xml compiles in MuJoCo and asset.json is valid", _relative(str(err), folder), False))
        return _finish(folder, checks, None)
    checks.append(entry("asset_loads", "build/asset.xml compiles in MuJoCo and asset.json is valid", c.mj.__version__, True))
    views_result, views_error = _analyse_views(folder)
    steps = [check_manifest, check_size, check_mass, check_inertia, check_collision_vs_visual, check_textures, check_filament_version, check_drop,
             check_slide, check_sources, lambda ctx: check_held_out(ctx, views_result)]
    names = [f.__name__ for f in steps[:-1]] + ["check_held_out"]
    for step, name in zip(steps, names):
        try:
            r = step(c)
        except Exception as err:
            r = entry(name.removeprefix("check_"), "the check runs", _relative(f"{type(err).__name__}: {err}", folder), False)
        checks.extend(r if isinstance(r, list) else [r])
    checks.extend(_view_entries(folder, views_result, views_error))
    return _finish(folder, checks, c.mj.__version__)


def _finish(folder: Path, checks: list, version) -> dict:
    from fab_agent.simasset import views as views_module
    counts = {s: sum(k["status"] == s for k in checks) for s in ("pass", "fail", "not_run")}
    has_views = views_module.exists(folder)
    unrun_views = [k["name"] for k in checks if k["status"] == "not_run" and (k["name"] in (*viewcheck.PICTURE_CHECKS, "held_out_photo"))]
    incomplete = counts["fail"] == 0 and has_views and bool(unrun_views)
    passed = counts["fail"] == 0 and not incomplete
    if counts["fail"]:
        result = "failed"
    elif incomplete:
        result = f"incomplete: {counts['not_run']} not run"
    else:
        result = f"passed, {counts['not_run']} not run" if counts["not_run"] else "passed"
        if not has_views:
            result += "; no comparison with pictures"
    stated = next((k["measured"] for k in checks if k["name"] in ("view_depth", "view_coverage") and isinstance(k.get("measured"), dict)
                   and "smallest_provable_defect" in k["measured"]), None)
    if stated:
        d = stated["smallest_provable_defect"]
        result += (f" (smallest provable defect: {d['offset_mm']:.1f} mm off the surface ({d['offset_plain_mm']:.1f} mm on a plain spot), over a patch {d['patch_mm']:.0f} mm wide, more than {d['above_floor_mm']:.1f} mm above the floor; "
                   f"a uniform size error of up to {d['size_error_mm']:.1f} mm over the object's size is accepted)")
        dropped = stated.get("overruled_total", {"pieces": 0})
        if dropped["pieces"]:
            result += f" ({dropped['area_cm2']:.1f} cm2 of scan surface that the asset lacks was set aside: the pictures deny it, or cannot tell and it is within that limit)"
    faint = next((k["measured"]["faint_pattern"] for k in checks if k["name"] == "view_extra" and isinstance(k.get("measured"), dict)
                  and "faint_pattern" in k["measured"]), None)
    if faint and faint["share"] >= FAINT_SHARE_STATED:
        result += (f" (not judged: whether the pictures show the asset's faint pattern, contrast {faint['contrast'][0]:.0%} to {faint['contrast'][1]:.0%}, "
                   f"on {faint['share']:.0%} of the surface: {', '.join(faint['parts'])})")
    report = {"asset": folder.name, "mujoco": version, "passed": passed, "incomplete": incomplete, "result": result,
              "not_run": [{"name": k["name"], "reason": k.get("reason")} for k in checks if k["status"] == "not_run"],
              "counts": counts, "checks": checks}
    used = _previous_report(folder).get("held_out_photo_used")
    if used:
        report["held_out_photo_used"] = used
    (folder / "build").mkdir(exist_ok=True)
    (folder / "build" / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: fab simasset check FOLDER", file=sys.stderr)
        return 2
    report = run(Path(argv[0]))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else (3 if report["incomplete"] else 1)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
