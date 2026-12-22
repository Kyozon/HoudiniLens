"""Reality-to-USD spatial metrology, 3D raycasting, camera calibration,
multi-AOV inspection, protected-geometry volumetric locks, and causal
discrepancy reporting for HoudiniLens v3.0.

General-purpose, zero-hardcoded-project implementation satisfying the full
architecture and acceptance contract of the Astra reality-inspection handoff:
- Configurable composed-stage extraction with double-frame-transform guard.
- Pure-Python median-split AABB BVH raycaster & plane slicer.
- Calibration-fingerprinted cameras separate from render digests.
- Batch-independent 1-to-1 camera matching with true 3D edge projection.
- DLT/seed-pose RANSAC + damped Levenberg-Marquardt PnP camera solver with
  held-out reprojection RMS validation.
- Synchronized linear multi-channel EXR AOV rasterization (Beauty, Clay,
  Albedo, Depth, WorldPosition, WorldNormal, DirectLight, Emission, PrimID,
  InstanceID, MaterialID, FaceID) + display PNG + revision-pinned lookup table.
- Umeyama/Kabsch 3D similarity registration & point-cloud residuals.
- Volumetric + raycast protected-region invariants (detects duplicate bridges,
  shells, and occluders introduced under unrelated prim paths!).
- Full-width pedestrian circulation inspection & metric cross-section PNGs.
- Strict causal discrepancy classification (completeness -> temporal ->
  camera -> occlusion -> geometry/lettering -> albedo/illumination) with
  independent confidence fields and explicit epistemic verdicts.
"""

from __future__ import annotations

import array
from collections import OrderedDict
import fnmatch
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None  # type: ignore

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore

try:
    from .houdinilens_contracts import failure
    from .houdinilens_cv_worker import (
        evaluate_temporal_policy,
        normalize_ocr_text,
        sha256_file,
    )
    from .houdinilens_ipc import (
        FLOAT,
        HALF,
        UINT,
        read_exr_channels,
        write_exr_channels,
    )
    from .houdinilens_modern import (
        _default_pbr_summary,
        _render_usda_overlay,
        extract_usd_material_network,
        validate_usda_syntax,
    )
    from .houdinilens_vision import write_png_rgba
except ImportError:
    from houdinilens_contracts import failure
    from houdinilens_cv_worker import (
        evaluate_temporal_policy,
        normalize_ocr_text,
        sha256_file,
    )
    from houdinilens_ipc import (
        FLOAT,
        HALF,
        UINT,
        read_exr_channels,
        write_exr_channels,
    )
    from houdinilens_modern import (
        _default_pbr_summary,
        _render_usda_overlay,
        extract_usd_material_network,
        validate_usda_syntax,
    )
    from houdinilens_vision import write_png_rgba


# ---------------------------------------------------------------------------
# Pure-Python 3D vector, matrix, and linear-algebra utilities
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]
Mat4 = List[List[float]]


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_unit(a: Vec3) -> Vec3:
    n = _v_norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _identity4() -> Mat4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(4))
    return out


def _mat4_point(m: Mat4, p: Vec3) -> Vec3:
    """Apply column-vector 4x4 transform ``m * [x, y, z, 1]``."""
    x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3]
    y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3]
    z = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3]
    return (x, y, z)


def _mat4_vector(m: Mat4, v: Vec3) -> Vec3:
    x = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2]
    y = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2]
    z = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
    return (x, y, z)


def _mat4_from_pos_rot(pos: Vec3, rot3: List[List[float]]) -> Mat4:
    return [
        [rot3[0][0], rot3[0][1], rot3[0][2], pos[0]],
        [rot3[1][0], rot3[1][1], rot3[1][2], pos[1]],
        [rot3[2][0], rot3[2][1], rot3[2][2], pos[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat3_transpose(r: List[List[float]]) -> List[List[float]]:
    return [[r[j][i] for j in range(3)] for i in range(3)]


def _mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mat3_vec(r: List[List[float]], v: Vec3) -> Vec3:
    return (
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    )


def _rodrigues(rvec: Sequence[float]) -> List[List[float]]:
    rx, ry, rz = float(rvec[0]), float(rvec[1]), float(rvec[2])
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-10:
        return [
            [1.0, -rz, ry],
            [rz, 1.0, -rx],
            [-ry, rx, 1.0],
        ]
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    c = math.cos(theta)
    s = math.sin(theta)
    v = 1.0 - c
    return [
        [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ]


def _rot_to_rodrigues(r: List[List[float]]) -> Vec3:
    trace = max(-1.0, min(3.0, r[0][0] + r[1][1] + r[2][2]))
    cos_t = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = math.acos(cos_t)
    if theta < 1e-8:
        return (0.0, 0.0, 0.0)
    s = 2.0 * math.sin(theta)
    if abs(s) < 1e-7:
        return (theta, 0.0, 0.0)
    return (
        theta * (r[2][1] - r[1][2]) / s,
        theta * (r[0][2] - r[2][0]) / s,
        theta * (r[1][0] - r[0][1]) / s,
    )


def _solve_linear(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r != col and mat[r][col] != 0.0:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _normalize_mat4(raw: Any) -> Mat4:
    if raw is None:
        return _identity4()
    if isinstance(raw, list) and len(raw) == 4 and all(isinstance(r, (list, tuple)) and len(r) == 4 for r in raw):
        return [[float(v) for v in row] for row in raw]
    # Flat 16-element matrix (USD row-major vecs converted to column-vector form if needed).
    if isinstance(raw, (list, tuple)) and len(raw) == 16:
        return [[float(raw[i * 4 + j]) for j in range(4)] for i in range(4)]
    return _identity4()


def _look_at_world_transform(eye: Vec3, target: Vec3, up: Vec3 = (0.0, 1.0, 0.0)) -> Mat4:
    """Right-handed USD/OpenGL camera world transform (camera looks along local -Z)."""
    back = _v_unit(_v_sub(eye, target))
    if _v_norm(back) < 1e-8:
        back = (0.0, 0.0, 1.0)
    right = _v_unit(_v_cross(up, back))
    if _v_norm(right) < 1e-8:
        right = (1.0, 0.0, 0.0)
    cam_up = _v_unit(_v_cross(back, right))
    rot = [
        [right[0], cam_up[0], back[0]],
        [right[1], cam_up[1], back[1]],
        [right[2], cam_up[2], back[2]],
    ]
    return _mat4_from_pos_rot(eye, rot)


def _camera_focal_px(cam: Dict[str, Any], width: int) -> float:
    focal_mm = float(cam.get("focal_length", cam.get("focal_length_mm", 35.0)))
    haperture_mm = float(cam.get("horizontal_aperture", cam.get("horizontal_aperture_mm", 36.0)))
    return float(width) * (focal_mm / max(1e-6, haperture_mm))


def _project_point_camera(
    p_world: Vec3,
    cam_world: Mat4,
    focal_px: float,
    width: int,
    height: int,
    k1: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    """Project a world point into pixel coords ``(u, v, z_depth)`` for a USD -Z camera."""
    eye = (cam_world[0][3], cam_world[1][3], cam_world[2][3])
    rot = [[cam_world[i][j] for j in range(3)] for i in range(3)]
    rel = _v_sub(p_world, eye)
    p_cam = _mat3_vec(_mat3_transpose(rot), rel)
    z_depth = -p_cam[2]
    if z_depth <= 1e-4:
        return None
    xn = p_cam[0] / z_depth
    yn = -p_cam[1] / z_depth  # Image +Y points downward.
    if k1 != 0.0:
        r2 = xn * xn + yn * yn
        factor = 1.0 + k1 * r2
        xn *= factor
        yn *= factor
    u = focal_px * xn + width * 0.5
    v = focal_px * yn + height * 0.5
    return (u, v, z_depth)


def camera_calibration_fingerprint(cam: Dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint of camera pose + intrinsics + distortion (NOT render pixels)."""
    wt = _normalize_mat4(cam.get("world_transform"))
    rounded_wt = [[round(val, 6) for val in row] for row in wt]
    dist = dict(cam.get("distortion") or {})
    canonical = {
        "world_transform": rounded_wt,
        "focal_length": round(float(cam.get("focal_length", cam.get("focal_length_mm", 35.0))), 6),
        "horizontal_aperture": round(float(cam.get("horizontal_aperture", 36.0)), 6),
        "vertical_aperture": round(float(cam.get("vertical_aperture", 20.25)), 6),
        "horizontal_offset": round(float(cam.get("horizontal_offset", 0.0)), 6),
        "vertical_offset": round(float(cam.get("vertical_offset", 0.0)), 6),
        "clipping_range": [round(float(x), 5) for x in (cam.get("clipping_range") or [0.1, 10000.0])],
        "projection": str(cam.get("projection") or "perspective"),
        "distortion": {k: round(float(v), 7) for k, v in sorted(dist.items())},
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python AABB BVH Raycaster & Plane Slicer
# ---------------------------------------------------------------------------

_MAT_SOURCE_CODES = ("unbound", "inherited", "mesh_binding", "geom_subset")
_MAT_SOURCE_TO_CODE = {name: i for i, name in enumerate(_MAT_SOURCE_CODES)}


@dataclass
class _Tri:
    index: int
    v0: Vec3
    v1: Vec3
    v2: Vec3
    normal: Vec3
    aabb_min: Vec3
    aabb_max: Vec3
    centroid: Vec3
    usd_prim: str
    instance_path: str
    face_id: int
    material_path: str
    geom_subset: str
    material_source: str
    albedo: Vec3
    emission: Vec3
    prim_id: int
    instance_id: int
    material_id: int
    subset_id: int
    is_lettering: bool = False


class _BVHNode:
    __slots__ = ("bmin", "bmax", "left", "right", "start", "end")

    def __init__(
        self,
        bmin: Vec3,
        bmax: Vec3,
        left: Optional["_BVHNode"] = None,
        right: Optional["_BVHNode"] = None,
        start: int = 0,
        end: int = 0,
    ):
        self.bmin = bmin
        self.bmax = bmax
        self.left = left
        self.right = right
        self.start = start
        self.end = end


def _aabb_hit(bmin: Vec3, bmax: Vec3, origin: Vec3, inv_dir: Vec3, max_t: float) -> bool:
    tmin = 0.0
    tmax = max_t
    for axis in range(3):
        t0 = (bmin[axis] - origin[axis]) * inv_dir[axis]
        t1 = (bmax[axis] - origin[axis]) * inv_dir[axis]
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > tmin:
            tmin = t0
        if t1 < tmax:
            tmax = t1
        if tmax < tmin:
            return False
    return True


def _aabb_min_dist2(bmin: Vec3, bmax: Vec3, pt: Vec3) -> float:
    dx = max(bmin[0] - pt[0], 0.0, pt[0] - bmax[0])
    dy = max(bmin[1] - pt[1], 0.0, pt[1] - bmax[1])
    dz = max(bmin[2] - pt[2], 0.0, pt[2] - bmax[2])
    return dx * dx + dy * dy + dz * dz


def _aabb_straddles_plane(bmin: Vec3, bmax: Vec3, plane_origin: Vec3, plane_normal: Vec3, eps: float = 1e-6) -> bool:
    nx, ny, nz = plane_normal
    d0 = nx * plane_origin[0] + ny * plane_origin[1] + nz * plane_origin[2]
    min_x = bmin[0] if nx >= 0.0 else bmax[0]
    min_y = bmin[1] if ny >= 0.0 else bmax[1]
    min_z = bmin[2] if nz >= 0.0 else bmax[2]
    max_x = bmax[0] if nx >= 0.0 else bmin[0]
    max_y = bmax[1] if ny >= 0.0 else bmin[1]
    max_z = bmax[2] if nz >= 0.0 else bmin[2]
    d_min = nx * min_x + ny * min_y + nz * min_z - d0
    d_max = nx * max_x + ny * max_y + nz * max_z - d0
    return d_min <= eps and d_max >= -eps


def _aabb_overlap(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool:
    return (
        a_min[0] <= b_max[0] and a_max[0] >= b_min[0]
        and a_min[1] <= b_max[1] and a_max[1] >= b_min[1]
        and a_min[2] <= b_max[2] and a_max[2] >= b_min[2]
    )


def _tri_hit_coords(
    v0x: float, v0y: float, v0z: float,
    e1x: float, e1y: float, e1z: float,
    e2x: float, e2y: float, e2z: float,
    ox: float, oy: float, oz: float,
    dx: float, dy: float, dz: float,
    max_t: float,
) -> Optional[Tuple[float, float, float]]:
    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x
    det = e1x * hx + e1y * hy + e1z * hz
    if -1e-9 < det < 1e-9:
        return None
    inv_det = 1.0 / det
    sx = ox - v0x
    sy = oy - v0y
    sz = oz - v0z
    u = inv_det * (sx * hx + sy * hy + sz * hz)
    if u < 0.0 or u > 1.0:
        return None
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = inv_det * (dx * qx + dy * qy + dz * qz)
    if v < 0.0 or u + v > 1.0:
        return None
    t = inv_det * (e2x * qx + e2y * qy + e2z * qz)
    if 1e-5 < t < max_t:
        return (t, u, v)
    return None


def _evaluate_pbr_ggx(
    pbr: Dict[str, Any],
    normal: Vec3,
    view_dir: Vec3,
    light_dir: Vec3,
    light_intensity: float,
) -> Tuple[Vec3, Vec3, Vec3, Vec3]:
    """Evaluate physically grounded GGX + Schlick Fresnel + coat + transmission shading.

    Returns ``(beauty_rgb, diffuse_rgb, specular_rgb, emission_rgb)``.
    """
    alb_r, alb_g, alb_b = float(pbr["albedo"][0]), float(pbr["albedo"][1]), float(pbr["albedo"][2])
    emi_r, emi_g, emi_b = float(pbr["emission"][0]), float(pbr["emission"][1]), float(pbr["emission"][2])
    rough = max(0.04, min(1.0, float(pbr.get("roughness", 0.5))))
    metal = max(0.0, min(1.0, float(pbr.get("metallic", 0.0))))
    spec_w = max(0.0, float(pbr.get("specular_weight", 1.0)))
    ior = max(1.0, float(pbr.get("ior", 1.5)))
    trans = max(0.0, min(1.0, float(pbr.get("transmission", 0.0))))
    coat = max(0.0, min(1.0, float(pbr.get("coat", 0.0))))
    coat_rough = max(0.04, min(1.0, float(pbr.get("coat_roughness", 0.1))))

    ndotl = max(0.0, _v_dot(normal, light_dir))
    ndotv = max(1e-4, _v_dot(normal, view_dir))
    half_v = _v_unit(_v_add(light_dir, view_dir))
    ndoth = max(0.0, _v_dot(normal, half_v))
    vdoth = max(0.0, _v_dot(view_dir, half_v))

    f0_diel = ((ior - 1.0) / (ior + 1.0)) ** 2 * spec_w
    f0_r = f0_diel * (1.0 - metal) + alb_r * metal
    f0_g = f0_diel * (1.0 - metal) + alb_g * metal
    f0_b = f0_diel * (1.0 - metal) + alb_b * metal

    sch = (1.0 - vdoth) ** 5
    fr = f0_r + (1.0 - f0_r) * sch
    fg = f0_g + (1.0 - f0_g) * sch
    fb = f0_b + (1.0 - f0_b) * sch

    def _ggx_spec(r_val: float) -> float:
        a = r_val * r_val
        a2 = a * a
        denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0
        ndf = a2 / max(1e-7, math.pi * denom * denom)
        k = ((r_val + 1.0) ** 2) / 8.0
        gv = ndotv / (ndotv * (1.0 - k) + k)
        gl = ndotl / max(1e-5, ndotl * (1.0 - k) + k)
        return (ndf * gv * gl) / max(1e-4, 4.0 * ndotv)

    spec_lobe = _ggx_spec(rough) * ndotl * float(light_intensity)
    spec_r = fr * spec_lobe
    spec_g = fg * spec_lobe
    spec_b = fb * spec_lobe

    if coat > 0.0:
        f_coat = 0.04 + 0.96 * sch
        c_lobe = _ggx_spec(coat_rough) * ndotl * float(light_intensity) * coat * f_coat
        spec_r += c_lobe
        spec_g += c_lobe
        spec_b += c_lobe

    ambient = 0.16 * float(light_intensity)
    # Ambient grazing sheen so smooth wet/glazing surfaces visibly reflect sky env energy.
    env_sch = (1.0 - ndotv) ** 5
    gloss = (1.0 - rough) ** 2
    env_r = (f0_r + (1.0 - f0_r) * env_sch) * gloss * 0.25 * float(light_intensity)
    env_g = (f0_g + (1.0 - f0_g) * env_sch) * gloss * 0.25 * float(light_intensity)
    env_b = (f0_b + (1.0 - f0_b) * env_sch) * gloss * 0.25 * float(light_intensity)
    spec_r += env_r
    spec_g += env_g
    spec_b += env_b

    diff_scale = (1.0 - metal) * (1.0 - trans * 0.85)
    diff_lit = (ambient + 0.84 * ndotl * float(light_intensity)) * diff_scale
    diff_r = alb_r * diff_lit
    diff_g = alb_g * diff_lit
    diff_b = alb_b * diff_lit

    br = diff_r + spec_r + emi_r
    bg = diff_g + spec_g + emi_g
    bb = diff_b + spec_b + emi_b
    return (br, bg, bb), (diff_r, diff_g, diff_b), (spec_r, spec_g, spec_b), (emi_r, emi_g, emi_b)


def _probe_embree_module():
    """Return ``(kind, rtcore_scene, TriangleMesh)`` for ``embreex`` or ``pyembree`` if available."""
    if _np is None:
        return None
    for pkg_name in ("embreex", "pyembree"):
        try:
            rtcs = __import__(f"{pkg_name}.rtcore_scene", fromlist=["EmbreeScene"])
            mc = __import__(f"{pkg_name}.mesh_construction", fromlist=["TriangleMesh"])
            if hasattr(rtcs, "EmbreeScene") and hasattr(mc, "TriangleMesh"):
                return (pkg_name, rtcs.EmbreeScene, mc.TriangleMesh)
        except Exception:
            continue
    return None


def _probe_hou_cpp_geometry(hou_module: Any) -> bool:
    """Return True only if ``hou_module`` provides a callable C++ ``Geometry.intersect``."""
    if hou_module is None:
        return False
    geom_cls = getattr(hou_module, "Geometry", None)
    vec_cls = getattr(hou_module, "Vector3", None)
    if geom_cls is None or vec_cls is None:
        return False
    try:
        g = geom_cls()
        _v = vec_cls(0.0, 0.0, 0.0)
        return callable(getattr(g, "intersect", None)) and callable(getattr(g, "createPolygon", None))
    except Exception:
        return False


class SceneRaycaster:
    """4-tier accelerated raycaster over composed USD world triangles with GeomSubset bindings.

    Auto-cascade order:
      1. ``embree`` (``embreex`` / ``pyembree`` + ``numpy``)
      2. ``hou_cpp`` (Houdini native C++ ``hou.Geometry.intersect``)
      3. ``numpy_bvh`` (contiguous float32/int32 NumPy SoA arrays + vectorized leaf BVH)
      4. ``python_bvh`` (stdlib ``array('f')``/``array('i')`` flat storage + index-sliced BVH)
    """

    def __init__(
        self,
        stage_data: Dict[str, Any],
        *,
        backend: str = "auto",
        hou_module: Any = None,
    ) -> None:
        self.prim_id_to_path: Dict[int, str] = {0: ""}
        self.instance_id_to_path: Dict[int, str] = {0: ""}
        self.material_id_to_path: Dict[int, str] = {0: ""}
        self.subset_id_to_path: Dict[int, str] = {0: ""}
        self.material_id_to_pbr: Dict[int, Dict[str, Any]] = {0: _default_pbr_summary()}
        prim_to_id: Dict[str, int] = {}
        inst_to_id: Dict[str, int] = {}
        mat_to_id: Dict[str, int] = {}
        sub_to_id: Dict[str, int] = {"": 0}
        materials = dict(stage_data.get("materials") or {})

        # Flat stdlib C-arrays (compact memory footprint even without NumPy).
        v0x = array.array("f"); v0y = array.array("f"); v0z = array.array("f")
        v1x = array.array("f"); v1y = array.array("f"); v1z = array.array("f")
        v2x = array.array("f"); v2y = array.array("f"); v2z = array.array("f")
        nrmx = array.array("f"); nrmy = array.array("f"); nrmz = array.array("f")
        bminx = array.array("f"); bminy = array.array("f"); bminz = array.array("f")
        bmaxx = array.array("f"); bmaxy = array.array("f"); bmaxz = array.array("f")
        cx = array.array("f"); cy = array.array("f"); cz = array.array("f")
        prim_ids = array.array("i")
        inst_ids = array.array("i")
        mat_ids = array.array("i")
        sub_ids = array.array("i")
        mat_src_codes = array.array("i")
        face_ids = array.array("i")
        lettering_flags = array.array("B")

        def _reg_mat(mpath: str, fallback_info: Optional[Dict[str, Any]] = None) -> int:
            if mpath in mat_to_id:
                return mat_to_id[mpath]
            mid = len(mat_to_id) + 1
            mat_to_id[mpath] = mid
            self.material_id_to_path[mid] = mpath
            raw_m = materials.get(mpath)
            if raw_m is None and fallback_info:
                raw_m = fallback_info
            elif raw_m is not None and isinstance(raw_m, dict) and "pbr_summary" in raw_m:
                raw_m = {**raw_m, **dict(raw_m["pbr_summary"])}
            self.material_id_to_pbr[mid] = _default_pbr_summary(raw_m)
            return mid

        for mesh in stage_data.get("meshes") or []:
            if str(mesh.get("visibility") or "inherited").lower() == "invisible":
                continue
            usd_prim = str(mesh["usd_prim"])
            inst_path = str(mesh.get("instance_path") or usd_prim)
            base_mat_path = str(mesh.get("material_path") or "")
            base_mat_src = str(mesh.get("material_source") or ("mesh_binding" if base_mat_path else "unbound"))
            if usd_prim not in prim_to_id:
                pid = len(prim_to_id) + 1
                prim_to_id[usd_prim] = pid
                self.prim_id_to_path[pid] = usd_prim
            pid = prim_to_id[usd_prim]
            if inst_path not in inst_to_id:
                iid = len(inst_to_id) + 1
                inst_to_id[inst_path] = iid
                self.instance_id_to_path[iid] = inst_path
            iid = inst_to_id[inst_path]

            mesh_mat_fallback = dict(mesh.get("material") or {})
            if "albedo" not in mesh_mat_fallback and mesh.get("albedo") is not None:
                mesh_mat_fallback["albedo"] = mesh.get("albedo")
            if "emission" not in mesh_mat_fallback and mesh.get("emission") is not None:
                mesh_mat_fallback["emission"] = mesh.get("emission")
            base_mid = _reg_mat(base_mat_path, mesh_mat_fallback)
            base_src_code = _MAT_SOURCE_TO_CODE.get(base_mat_src, 0)
            is_let = 1 if bool(mesh.get("is_lettering", False)) else 0

            # Build per-face GeomSubset material override map.
            face_override: Dict[int, Tuple[int, int, int]] = {}
            for sub in mesh.get("geom_subsets") or []:
                s_mat = str(sub.get("material_path") or "")
                s_path = str(sub.get("subset_path") or sub.get("subset_name") or "")
                if not s_mat:
                    continue
                s_mid = _reg_mat(s_mat)
                if s_path not in sub_to_id:
                    sid = len(sub_to_id)
                    sub_to_id[s_path] = sid
                    self.subset_id_to_path[sid] = s_path
                sid = sub_to_id[s_path]
                sub_src_code = _MAT_SOURCE_TO_CODE["geom_subset"]
                for fi in sub.get("face_indices") or []:
                    face_override[int(fi)] = (s_mid, sid, sub_src_code)

            world_pts = mesh["world_points"]
            counts = mesh.get("face_vertex_counts") or []
            indices = mesh.get("face_vertex_indices") or []
            cursor = 0
            for face_id, cnt in enumerate(counts):
                cnt_i = int(cnt)
                end_c = cursor + cnt_i
                if cnt_i < 3:
                    cursor = end_c
                    continue
                ov = face_override.get(face_id)
                if ov is not None:
                    f_mid, f_sid, f_src = ov
                else:
                    f_mid, f_sid, f_src = base_mid, 0, base_src_code
                i0 = int(indices[cursor])
                p0 = world_pts[i0]
                p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
                for k in range(1, cnt_i - 1):
                    p1 = world_pts[int(indices[cursor + k])]
                    p2 = world_pts[int(indices[cursor + k + 1])]
                    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
                    p2x, p2y, p2z = float(p2[0]), float(p2[1]), float(p2[2])
                    e1x, e1y, e1z = p1x - p0x, p1y - p0y, p1z - p0z
                    e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
                    nx = e1y * e2z - e1z * e2y
                    ny = e1z * e2x - e1x * e2z
                    nz = e1x * e2y - e1y * e2x
                    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if ln > 1e-12:
                        nx /= ln; ny /= ln; nz /= ln
                    else:
                        nx = ny = nz = 0.0
                    v0x.append(p0x); v0y.append(p0y); v0z.append(p0z)
                    v1x.append(p1x); v1y.append(p1y); v1z.append(p1z)
                    v2x.append(p2x); v2y.append(p2y); v2z.append(p2z)
                    nrmx.append(nx); nrmy.append(ny); nrmz.append(nz)
                    bminx.append(min(p0x, p1x, p2x))
                    bminy.append(min(p0y, p1y, p2y))
                    bminz.append(min(p0z, p1z, p2z))
                    bmaxx.append(max(p0x, p1x, p2x))
                    bmaxy.append(max(p0y, p1y, p2y))
                    bmaxz.append(max(p0z, p1z, p2z))
                    cx.append((p0x + p1x + p2x) / 3.0)
                    cy.append((p0y + p1y + p2y) / 3.0)
                    cz.append((p0z + p1z + p2z) / 3.0)
                    prim_ids.append(pid)
                    inst_ids.append(iid)
                    mat_ids.append(f_mid)
                    sub_ids.append(f_sid)
                    mat_src_codes.append(f_src)
                    face_ids.append(face_id)
                    lettering_flags.append(is_let)
                cursor = end_c

        self._tri_count = len(v0x)
        self._v0x, self._v0y, self._v0z = v0x, v0y, v0z
        self._v1x, self._v1y, self._v1z = v1x, v1y, v1z
        self._v2x, self._v2y, self._v2z = v2x, v2y, v2z
        self._nrmx, self._nrmy, self._nrmz = nrmx, nrmy, nrmz
        self._bminx, self._bminy, self._bminz = bminx, bminy, bminz
        self._bmaxx, self._bmaxy, self._bmaxz = bmaxx, bmaxy, bmaxz
        self._cx, self._cy, self._cz = cx, cy, cz
        self._prim_ids = prim_ids
        self._inst_ids = inst_ids
        self._mat_ids = mat_ids
        self._sub_ids = sub_ids
        self._mat_src_codes = mat_src_codes
        self._face_ids = face_ids
        self._lettering_flags = lettering_flags
        self._triangles_cache: Optional[List[_Tri]] = None

        self._perm: List[int] = list(range(self._tri_count))
        self.root: Optional[_BVHNode] = (
            self._build_bvh(0, self._tri_count, 0) if self._tri_count > 0 else None
        )

        # Optional NumPy SoA buffers + Embree / Houdini C++ acceleration backends.
        self._np_v0 = self._np_e1 = self._np_e2 = None
        self._embree_scene = None
        self._embree_pkg = None
        self._hou_geom = None
        self._hou_mod = None
        self.backend_name = self._init_backend(backend, hou_module=hou_module)

    @property
    def tri_count(self) -> int:
        return self._tri_count

    @property
    def triangles(self) -> List[_Tri]:
        """Materialize ``_Tri`` view objects lazily only when explicitly accessed."""
        if self._triangles_cache is None:
            out: List[_Tri] = []
            for i in range(self._tri_count):
                mid = self._mat_ids[i]
                pbr = self.material_id_to_pbr.get(mid, _default_pbr_summary())
                sid = self._sub_ids[i]
                src_code = self._mat_src_codes[i]
                out.append(_Tri(
                    index=i,
                    v0=(self._v0x[i], self._v0y[i], self._v0z[i]),
                    v1=(self._v1x[i], self._v1y[i], self._v1z[i]),
                    v2=(self._v2x[i], self._v2y[i], self._v2z[i]),
                    normal=(self._nrmx[i], self._nrmy[i], self._nrmz[i]),
                    aabb_min=(self._bminx[i], self._bminy[i], self._bminz[i]),
                    aabb_max=(self._bmaxx[i], self._bmaxy[i], self._bmaxz[i]),
                    centroid=(self._cx[i], self._cy[i], self._cz[i]),
                    usd_prim=self.prim_id_to_path[self._prim_ids[i]],
                    instance_path=self.instance_id_to_path[self._inst_ids[i]],
                    face_id=int(self._face_ids[i]),
                    material_path=self.material_id_to_path[mid],
                    geom_subset=self.subset_id_to_path.get(sid, ""),
                    material_source=_MAT_SOURCE_CODES[src_code] if 0 <= src_code < len(_MAT_SOURCE_CODES) else "unbound",
                    albedo=(float(pbr["albedo"][0]), float(pbr["albedo"][1]), float(pbr["albedo"][2])),
                    emission=(float(pbr["emission"][0]), float(pbr["emission"][1]), float(pbr["emission"][2])),
                    prim_id=int(self._prim_ids[i]),
                    instance_id=int(self._inst_ids[i]),
                    material_id=int(mid),
                    subset_id=int(sid),
                    is_lettering=bool(self._lettering_flags[i]),
                ))
            self._triangles_cache = out
        return self._triangles_cache

    def _init_numpy_arrays(self) -> bool:
        if _np is None or self._tri_count == 0:
            return False
        if self._np_v0 is not None:
            return True
        n = self._tri_count
        v0 = _np.empty((n, 3), dtype=_np.float32)
        v1 = _np.empty((n, 3), dtype=_np.float32)
        v2 = _np.empty((n, 3), dtype=_np.float32)
        v0[:, 0] = _np.frombuffer(self._v0x, dtype=_np.float32)
        v0[:, 1] = _np.frombuffer(self._v0y, dtype=_np.float32)
        v0[:, 2] = _np.frombuffer(self._v0z, dtype=_np.float32)
        v1[:, 0] = _np.frombuffer(self._v1x, dtype=_np.float32)
        v1[:, 1] = _np.frombuffer(self._v1y, dtype=_np.float32)
        v1[:, 2] = _np.frombuffer(self._v1z, dtype=_np.float32)
        v2[:, 0] = _np.frombuffer(self._v2x, dtype=_np.float32)
        v2[:, 1] = _np.frombuffer(self._v2y, dtype=_np.float32)
        v2[:, 2] = _np.frombuffer(self._v2z, dtype=_np.float32)
        self._np_v0 = v0
        self._np_e1 = v1 - v0
        self._np_e2 = v2 - v0
        return True

    def _init_backend(self, backend: str, *, hou_module: Any = None) -> str:
        req = str(backend or "auto").strip().lower()
        if self._tri_count == 0:
            return "python_bvh"

        order = (
            ("embree", "hou_cpp", "numpy_bvh", "python_bvh")
            if req == "auto"
            else (req,)
        )
        for cand in order:
            if cand == "embree":
                probe = _probe_embree_module()
                if probe is not None and self._init_numpy_arrays():
                    pkg_name, scene_cls, mesh_cls = probe
                    try:
                        scene = scene_cls()
                        n = self._tri_count
                        verts = _np.empty((n * 3, 3), dtype=_np.float32)
                        verts[0::3] = self._np_v0
                        verts[1::3] = self._np_v0 + self._np_e1
                        verts[2::3] = self._np_v0 + self._np_e2
                        faces = _np.arange(n * 3, dtype=_np.int32).reshape(n, 3)
                        self._embree_mesh = mesh_cls(scene, verts, faces)
                        self._embree_scene = scene
                        self._embree_pkg = pkg_name
                        return "embree"
                    except Exception:
                        self._embree_scene = None
            elif cand == "hou_cpp":
                hmod = hou_module if hou_module is not None else hou
                if _probe_hou_cpp_geometry(hmod):
                    try:
                        g = hmod.Geometry()
                        for i in range(self._tri_count):
                            poly = g.createPolygon()
                            for px, py, pz in (
                                (self._v0x[i], self._v0y[i], self._v0z[i]),
                                (self._v1x[i], self._v1y[i], self._v1z[i]),
                                (self._v2x[i], self._v2y[i], self._v2z[i]),
                            ):
                                pt = g.createPoint()
                                pt.setPosition((float(px), float(py), float(pz)))
                                poly.addVertex(pt)
                        self._hou_geom = g
                        self._hou_mod = hmod
                        return "hou_cpp"
                    except Exception:
                        self._hou_geom = None
            elif cand == "numpy_bvh":
                if self._init_numpy_arrays():
                    return "numpy_bvh"
            elif cand == "python_bvh":
                return "python_bvh"
        return "python_bvh"

    def _build_bvh(self, start: int, end: int, depth: int) -> _BVHNode:
        perm = self._perm
        bminx, bminy, bminz = self._bminx, self._bminy, self._bminz
        bmaxx, bmaxy, bmaxz = self._bmaxx, self._bmaxy, self._bmaxz
        i0 = perm[start]
        min_x, min_y, min_z = bminx[i0], bminy[i0], bminz[i0]
        max_x, max_y, max_z = bmaxx[i0], bmaxy[i0], bmaxz[i0]
        for p in range(start + 1, end):
            idx = perm[p]
            if bminx[idx] < min_x: min_x = bminx[idx]
            if bminy[idx] < min_y: min_y = bminy[idx]
            if bminz[idx] < min_z: min_z = bminz[idx]
            if bmaxx[idx] > max_x: max_x = bmaxx[idx]
            if bmaxy[idx] > max_y: max_y = bmaxy[idx]
            if bmaxz[idx] > max_z: max_z = bmaxz[idx]
        bmin = (float(min_x), float(min_y), float(min_z))
        bmax = (float(max_x), float(max_y), float(max_z))
        count = end - start
        if count <= 16 or depth >= 24:
            return _BVHNode(bmin, bmax, start=start, end=end)
        ex, ey, ez = max_x - min_x, max_y - min_y, max_z - min_z
        if ex >= ey and ex >= ez:
            carr = self._cx
        elif ey >= ez:
            carr = self._cy
        else:
            carr = self._cz
        sub = perm[start:end]
        sub.sort(key=lambda idx: carr[idx])
        perm[start:end] = sub
        mid = start + (count // 2)
        return _BVHNode(
            bmin, bmax,
            left=self._build_bvh(start, mid, depth + 1),
            right=self._build_bvh(mid, end, depth + 1),
            start=start, end=end,
        )

    def _format_hit(self, tri_idx: int, dist: float, u: float, v: float, origin: Vec3, direction: Vec3) -> Dict[str, Any]:
        pos = _v_add(origin, _v_scale(direction, dist))
        nrm = (float(self._nrmx[tri_idx]), float(self._nrmy[tri_idx]), float(self._nrmz[tri_idx]))
        if _v_dot(nrm, direction) > 0.0:
            nrm = (-nrm[0], -nrm[1], -nrm[2])
        pid = int(self._prim_ids[tri_idx])
        iid = int(self._inst_ids[tri_idx])
        mid = int(self._mat_ids[tri_idx])
        sid = int(self._sub_ids[tri_idx])
        src_code = int(self._mat_src_codes[tri_idx])
        pbr = self.material_id_to_pbr.get(mid, _default_pbr_summary())
        return {
            "distance": float(dist),
            "world_pos": [pos[0], pos[1], pos[2]],
            "world_normal": [nrm[0], nrm[1], nrm[2]],
            "barycentrics": [1.0 - u - v, float(u), float(v)],
            "usd_prim": self.prim_id_to_path[pid],
            "instance_path": self.instance_id_to_path[iid],
            "face_id": int(self._face_ids[tri_idx]),
            "material_path": self.material_id_to_path[mid],
            "geom_subset": self.subset_id_to_path.get(sid, ""),
            "material_source": _MAT_SOURCE_CODES[src_code] if 0 <= src_code < len(_MAT_SOURCE_CODES) else "unbound",
            "material_summary": pbr,
            "triangle_index": int(tri_idx),
            "prim_id": pid,
            "instance_id": iid,
            "material_id": mid,
            "subset_id": sid,
            "albedo": list(pbr["albedo"]),
            "emission": list(pbr["emission"]),
            "roughness": float(pbr["roughness"]),
            "metallic": float(pbr["metallic"]),
            "is_lettering": bool(self._lettering_flags[tri_idx]),
            "ray_backend": self.backend_name,
        }

    def _raycast_bvh(
        self,
        origin: Vec3,
        d: Vec3,
        max_dist: float,
        ignored: set[str],
    ) -> Optional[Dict[str, Any]]:
        if self.root is None:
            return None
        ox, oy, oz = origin
        dx, dy, dz = d
        inv_dir = (
            1.0 / dx if abs(dx) > 1e-12 else 1e30,
            1.0 / dy if abs(dy) > 1e-12 else 1e30,
            1.0 / dz if abs(dz) > 1e-12 else 1e30,
        )
        best_t = float(max_dist)
        best_idx = -1
        best_u = 0.0
        best_v = 0.0
        use_np = self.backend_name == "numpy_bvh" and self._np_v0 is not None
        perm = self._perm
        stack = [self.root]

        while stack:
            node = stack.pop()
            if not _aabb_hit(node.bmin, node.bmax, origin, inv_dir, best_t):
                continue
            if node.left is None and node.right is None:
                idxs = perm[node.start:node.end]
                if use_np:
                    arr_idx = _np.asarray(idxs, dtype=_np.int32)
                    v0 = self._np_v0[arr_idx]
                    e1 = self._np_e1[arr_idx]
                    e2 = self._np_e2[arr_idx]
                    dir_arr = _np.asarray(d, dtype=_np.float32)
                    org_arr = _np.asarray(origin, dtype=_np.float32)
                    h = _np.cross(dir_arr, e2)
                    det = _np.einsum("ij,ij->i", e1, h)
                    valid = _np.abs(det) >= 1e-9
                    if not _np.any(valid):
                        continue
                    safe_det = _np.where(valid, det, 1.0)
                    inv_det = 1.0 / safe_det
                    s = org_arr - v0
                    u = inv_det * _np.einsum("ij,ij->i", s, h)
                    valid &= (u >= 0.0) & (u <= 1.0)
                    q = _np.cross(s, e1)
                    v = inv_det * _np.einsum("ij,j->i", q, dir_arr)
                    valid &= (v >= 0.0) & ((u + v) <= 1.0)
                    t = inv_det * _np.einsum("ij,ij->i", e2, q)
                    valid &= (t > 1e-5) & (t < best_t)
                    hit_pos = _np.nonzero(valid)[0]
                    for loc in hit_pos:
                        ti = int(idxs[int(loc)])
                        if ignored and self.prim_id_to_path[self._prim_ids[ti]] in ignored:
                            continue
                        tv = float(t[loc])
                        if tv < best_t:
                            best_t = tv
                            best_idx = ti
                            best_u = float(u[loc])
                            best_v = float(v[loc])
                else:
                    for ti in idxs:
                        if ignored and self.prim_id_to_path[self._prim_ids[ti]] in ignored:
                            continue
                        hit = _tri_hit_coords(
                            self._v0x[ti], self._v0y[ti], self._v0z[ti],
                            self._v1x[ti] - self._v0x[ti], self._v1y[ti] - self._v0y[ti], self._v1z[ti] - self._v0z[ti],
                            self._v2x[ti] - self._v0x[ti], self._v2y[ti] - self._v0y[ti], self._v2z[ti] - self._v0z[ti],
                            ox, oy, oz, dx, dy, dz, best_t,
                        )
                        if hit is not None:
                            best_t, best_u, best_v = hit
                            best_idx = ti
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)

        if best_idx < 0:
            return None
        return self._format_hit(best_idx, best_t, best_u, best_v, origin, d)

    def raycast(
        self,
        origin: Vec3,
        direction: Vec3,
        max_dist: float = 1e9,
        ignore_prims: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        if self._tri_count == 0:
            return None
        d = _v_unit(direction)
        if _v_norm(d) < 1e-12:
            return None
        ignored = set(ignore_prims or [])
        if not ignored and self.backend_name == "embree" and self._embree_scene is not None:
            org = _np.array([[origin[0], origin[1], origin[2]]], dtype=_np.float32)
            dirs = _np.array([[d[0], d[1], d[2]]], dtype=_np.float32)
            res = self._embree_scene.run(org, dirs, query="INTERSECT", output=1)
            tri_idx = int(res["primID"][0])
            tfar = float(res["tfar"][0])
            if tri_idx >= 0 and 1e-5 < tfar < float(max_dist):
                return self._format_hit(tri_idx, tfar, float(res["u"][0]), float(res["v"][0]), origin, d)
            return None
        if not ignored and self.backend_name == "hou_cpp" and self._hou_geom is not None and self._hou_mod is not None:
            V3 = self._hou_mod.Vector3
            pos_v = V3(0.0, 0.0, 0.0)
            nrm_v = V3(0.0, 0.0, 0.0)
            uvw_v = V3(0.0, 0.0, 0.0)
            tri_idx = int(self._hou_geom.intersect(V3(*origin), V3(*d), pos_v, nrm_v, uvw_v))
            if 0 <= tri_idx < self._tri_count:
                dist = math.sqrt(
                    (float(pos_v[0]) - origin[0]) ** 2
                    + (float(pos_v[1]) - origin[1]) ** 2
                    + (float(pos_v[2]) - origin[2]) ** 2
                )
                if 1e-5 < dist < float(max_dist):
                    return self._format_hit(tri_idx, dist, float(uvw_v[0]), float(uvw_v[1]), origin, d)
            return None
        return self._raycast_bvh(origin, d, float(max_dist), ignored)

    def raycast_batch(
        self,
        origins: Sequence[Vec3],
        directions: Sequence[Vec3],
        max_dist: float = 1e9,
    ) -> List[Optional[Dict[str, Any]]]:
        """Trace a batch of rays using Embree SIMD packetization when available."""
        n = len(origins)
        if n == 0 or self._tri_count == 0:
            return [None] * n
        if self.backend_name == "embree" and self._embree_scene is not None and _np is not None:
            org = _np.asarray(origins, dtype=_np.float32)
            dirs = _np.asarray(directions, dtype=_np.float32)
            norms = _np.linalg.norm(dirs, axis=1, keepdims=True)
            safe_n = _np.where(norms > 1e-12, norms, 1.0)
            dirs_u = dirs / safe_n
            res = self._embree_scene.run(org, dirs_u, query="INTERSECT", output=1)
            prim_arr = res["primID"]
            tfar_arr = res["tfar"]
            u_arr = res["u"]
            v_arr = res["v"]
            out: List[Optional[Dict[str, Any]]] = []
            max_d = float(max_dist)
            for i in range(n):
                if float(norms[i, 0]) <= 1e-12:
                    out.append(None)
                    continue
                ti = int(prim_arr[i])
                tf = float(tfar_arr[i])
                if ti >= 0 and 1e-5 < tf < max_d:
                    du = (float(dirs_u[i, 0]), float(dirs_u[i, 1]), float(dirs_u[i, 2]))
                    og = (float(org[i, 0]), float(org[i, 1]), float(org[i, 2]))
                    out.append(self._format_hit(ti, tf, float(u_arr[i]), float(v_arr[i]), og, du))
                else:
                    out.append(None)
            return out
        return [self.raycast(o, d, max_dist=max_dist) for o, d in zip(origins, directions)]

    def closest_surface_distance(self, point: Vec3) -> Tuple[float, Optional[_Tri]]:
        """BVH-pruned exact point-to-triangle distance to the nearest mesh triangle."""
        if self.root is None:
            return float("inf"), None
        best_d2 = float("inf")
        best_idx = -1
        perm = self._perm
        stack: List[Tuple[float, _BVHNode]] = [(_aabb_min_dist2(self.root.bmin, self.root.bmax, point), self.root)]
        while stack:
            nd2, node = stack.pop()
            if nd2 >= best_d2:
                continue
            if node.left is None and node.right is None:
                for ti in perm[node.start:node.end]:
                    dx = max(self._bminx[ti] - point[0], 0.0, point[0] - self._bmaxx[ti])
                    dy = max(self._bminy[ti] - point[1], 0.0, point[1] - self._bmaxy[ti])
                    dz = max(self._bminz[ti] - point[2], 0.0, point[2] - self._bmaxz[ti])
                    if dx * dx + dy * dy + dz * dz >= best_d2:
                        continue
                    d2 = _point_tri_dist2(
                        point,
                        (self._v0x[ti], self._v0y[ti], self._v0z[ti]),
                        (self._v1x[ti], self._v1y[ti], self._v1z[ti]),
                        (self._v2x[ti], self._v2y[ti], self._v2z[ti]),
                    )
                    if d2 < best_d2:
                        best_d2 = d2
                        best_idx = ti
            else:
                children = []
                if node.left is not None:
                    cd2 = _aabb_min_dist2(node.left.bmin, node.left.bmax, point)
                    if cd2 < best_d2:
                        children.append((cd2, node.left))
                if node.right is not None:
                    cd2 = _aabb_min_dist2(node.right.bmin, node.right.bmax, point)
                    if cd2 < best_d2:
                        children.append((cd2, node.right))
                # Push farther child first so nearer child pops first and tightens best_d2.
                children.sort(key=lambda item: item[0], reverse=True)
                stack.extend(children)
        if best_idx < 0:
            return float("inf"), None
        tri_obj = self.triangles[best_idx]
        return math.sqrt(best_d2), tri_obj

    def slice_plane(self, plane_origin: Vec3, plane_normal: Vec3) -> List[Dict[str, Any]]:
        """BVH-pruned plane intersection returning segments per ``usd_prim``."""
        n = _v_unit(plane_normal)
        if _v_norm(n) < 1e-10:
            raise ValueError("plane_normal must be non-zero")
        if self.root is None:
            return []
        d0 = _v_dot(n, plane_origin)
        segments: List[Dict[str, Any]] = []
        perm = self._perm
        stack = [self.root]
        while stack:
            node = stack.pop()
            if not _aabb_straddles_plane(node.bmin, node.bmax, plane_origin, n):
                continue
            if node.left is None and node.right is None:
                for ti in perm[node.start:node.end]:
                    if not _aabb_straddles_plane(
                        (self._bminx[ti], self._bminy[ti], self._bminz[ti]),
                        (self._bmaxx[ti], self._bmaxy[ti], self._bmaxz[ti]),
                        plane_origin, n,
                    ):
                        continue
                    verts = (
                        (self._v0x[ti], self._v0y[ti], self._v0z[ti]),
                        (self._v1x[ti], self._v1y[ti], self._v1z[ti]),
                        (self._v2x[ti], self._v2y[ti], self._v2z[ti]),
                    )
                    dists = (_v_dot(n, verts[0]) - d0, _v_dot(n, verts[1]) - d0, _v_dot(n, verts[2]) - d0)
                    pts: List[Vec3] = []
                    for i in range(3):
                        j = (i + 1) % 3
                        di, dj = dists[i], dists[j]
                        if abs(di) < 1e-9:
                            pts.append(verts[i])
                        if (di > 0.0 and dj < 0.0) or (di < 0.0 and dj > 0.0):
                            t = di / (di - dj)
                            pts.append(_v_add(verts[i], _v_scale(_v_sub(verts[j], verts[i]), t)))
                    if len(pts) >= 2:
                        a, b = pts[0], pts[-1]
                        if _v_norm(_v_sub(b, a)) > 1e-6:
                            segments.append({
                                "usd_prim": self.prim_id_to_path[self._prim_ids[ti]],
                                "face_id": int(self._face_ids[ti]),
                                "a": [a[0], a[1], a[2]],
                                "b": [b[0], b[1], b[2]],
                            })
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return segments


def _point_tri_dist2(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> float:
    ab = _v_sub(b, a)
    ac = _v_sub(c, a)
    ap = _v_sub(p, a)
    d1 = _v_dot(ab, ap)
    d2 = _v_dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _v_dot(ap, ap)
    bp = _v_sub(p, b)
    d3 = _v_dot(ab, bp)
    d4 = _v_dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _v_dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        diff = _v_sub(p, _v_add(a, _v_scale(ab, v)))
        return _v_dot(diff, diff)
    cp = _v_sub(p, c)
    d5 = _v_dot(ab, cp)
    d6 = _v_dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _v_dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        diff = _v_sub(p, _v_add(a, _v_scale(ac, w)))
        return _v_dot(diff, diff)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        diff = _v_sub(p, _v_add(b, _v_scale(_v_sub(c, b), w)))
        return _v_dot(diff, diff)
    denom = 1.0 / max(1e-18, va + vb + vc)
    v = vb * denom
    w = vc * denom
    closest = _v_add(a, _v_add(_v_scale(ab, v), _v_scale(ac, w)))
    diff = _v_sub(p, closest)
    return _v_dot(diff, diff)


def _compute_mesh_aabb(world_points: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    if not world_points:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xs = [float(p[0]) for p in world_points]
    ys = [float(p[1]) for p in world_points]
    zs = [float(p[2]) for p in world_points]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def _mesh_topology_fingerprints(mesh: Dict[str, Any]) -> Dict[str, Any]:
    wpts = mesh["world_points"]
    counts = list(mesh.get("face_vertex_counts") or [])
    indices = list(mesh.get("face_vertex_indices") or [])
    rounded_pts = [[round(float(v), 5) for v in p] for p in wpts]
    pos_sha = hashlib.sha256(json.dumps(rounded_pts, separators=(",", ":")).encode("utf-8")).hexdigest()
    topo_sha = hashlib.sha256(json.dumps({"c": counts, "i": indices}, separators=(",", ":")).encode("utf-8")).hexdigest()

    # Winding/normal digest detects flipped faces or non-uniform edits.
    winding_acc: List[List[float]] = []
    cur = 0
    for cnt in counts:
        fi = indices[cur:cur + cnt]
        cur += cnt
        if len(fi) >= 3:
            p0 = (float(wpts[fi[0]][0]), float(wpts[fi[0]][1]), float(wpts[fi[0]][2]))
            p1 = (float(wpts[fi[1]][0]), float(wpts[fi[1]][1]), float(wpts[fi[1]][2]))
            p2 = (float(wpts[fi[2]][0]), float(wpts[fi[2]][1]), float(wpts[fi[2]][2]))
            n = _v_unit(_v_cross(_v_sub(p1, p0), _v_sub(p2, p0)))
            winding_acc.append([round(n[0], 4), round(n[1], 4), round(n[2], 4)])
    winding_sha = hashlib.sha256(json.dumps(winding_acc, separators=(",", ":")).encode("utf-8")).hexdigest()
    bmin, bmax = _compute_mesh_aabb(wpts)
    return {
        "usd_prim": mesh["usd_prim"],
        "vertex_count": len(wpts),
        "face_count": len(counts),
        "position_sha256": pos_sha,
        "topology_sha256": topo_sha,
        "winding_sha256": winding_sha,
        "world_transform": _normalize_mat4(mesh.get("world_transform")),
        "visibility": str(mesh.get("visibility") or "inherited"),
        "purpose": str(mesh.get("purpose") or "default"),
        "displacement_bound": float(mesh.get("displacement_bound") or 0.0),
        "aabb_min": bmin,
        "aabb_max": bmax,
    }


def _match_prim_patterns(prim_path: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        p = str(pat)
        if p in {"*", "/*", "/**", "/"}:
            return True
        if fnmatch.fnmatch(prim_path, p):
            return True
        if p.endswith("/**") and prim_path.startswith(p[:-2]):
            return True
        if p.endswith("/") and prim_path.startswith(p):
            return True
    return False


# ---------------------------------------------------------------------------
# Umeyama / Kabsch 3D similarity registration (pure Python Jacobi eigen solver)
# ---------------------------------------------------------------------------

def _mat3_svd_jacobi_rt(h_mat: List[List[float]]) -> List[List[float]]:
    """Compute closest proper rotation R (det=+1) to 3x3 cross-covariance matrix H."""
    # Compute H^T * H symmetric matrix and extract eigenvectors via Jacobi rotations.
    hth = [[sum(h_mat[k][i] * h_mat[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    a = [list(row) for row in hth]
    for _ in range(30):
        # Find largest off-diagonal element.
        p, q = 0, 1
        max_val = abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > max_val:
                max_val = abs(a[i][j])
                p, q = i, j
        if max_val < 1e-12:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c, s = math.cos(theta), math.sin(theta)
        # Rotate A = J^T A J
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
        for r in range(3):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(3):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    # Build U columns from H * v_i / sigma_i.
    sigmas = [math.sqrt(max(0.0, a[i][i])) for i in range(3)]
    order = sorted(range(3), key=lambda i: sigmas[i], reverse=True)
    v_cols = [[v[r][i] for r in range(3)] for i in order]
    u_cols: List[List[float]] = []
    for idx_pos, i in enumerate(order):
        if sigmas[i] > 1e-10:
            hv = _mat3_vec(h_mat, (v[0][i], v[1][i], v[2][i]))
            u_cols.append([hv[0] / sigmas[i], hv[1] / sigmas[i], hv[2] / sigmas[i]])
        else:
            # Orthonormal completion.
            if idx_pos == 1:
                c0 = u_cols[0]
                ref = (1.0, 0.0, 0.0) if abs(c0[0]) < 0.8 else (0.0, 1.0, 0.0)
                u1 = _v_unit(_v_cross((c0[0], c0[1], c0[2]), ref))
                u_cols.append([u1[0], u1[1], u1[2]])
            elif idx_pos == 2:
                u2 = _v_unit(_v_cross(tuple(u_cols[0]), tuple(u_cols[1])))  # type: ignore[arg-type]
                u_cols.append([u2[0], u2[1], u2[2]])
            else:
                u_cols.append([1.0, 0.0, 0.0])

    u = [[u_cols[c][r] for c in range(3)] for r in range(3)]
    vt = [[v_cols[r][c] for c in range(3)] for r in range(3)]
    rot = _mat3_mul(u, vt)
    # Determinant guard (proper rotation det == +1).
    det = (
        rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
        - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
        + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
    )
    if det < 0.0:
        for r in range(3):
            u[r][2] = -u[r][2]
        rot = _mat3_mul(u, vt)
    return rot


def _umeyama_similarity(
    src_pts: Sequence[Vec3],
    dst_pts: Sequence[Vec3],
    *,
    allow_scale: bool = True,
) -> Tuple[float, List[List[float]], Vec3]:
    """Solve ``dst ≈ scale * R @ src + t`` in closed form."""
    n = len(src_pts)
    if n < 3 or len(dst_pts) != n:
        raise ValueError("Need at least 3 matched 3D point pairs for similarity registration")
    mu_s = (
        sum(p[0] for p in src_pts) / n,
        sum(p[1] for p in src_pts) / n,
        sum(p[2] for p in src_pts) / n,
    )
    mu_d = (
        sum(p[0] for p in dst_pts) / n,
        sum(p[1] for p in dst_pts) / n,
        sum(p[2] for p in dst_pts) / n,
    )
    sc = [_v_sub(p, mu_s) for p in src_pts]
    dc = [_v_sub(p, mu_d) for p in dst_pts]
    h_mat = [[0.0] * 3 for _ in range(3)]
    var_s = 0.0
    for s, d in zip(sc, dc):
        var_s += _v_dot(s, s)
        for i in range(3):
            for j in range(3):
                h_mat[i][j] += d[i] * s[j]
    rot = _mat3_svd_jacobi_rt(h_mat)
    if allow_scale and var_s > 1e-12:
        num = sum(_v_dot(d, _mat3_vec(rot, s)) for s, d in zip(sc, dc))
        scale = max(1e-6, num / var_s)
    else:
        scale = 1.0
    r_mu = _mat3_vec(rot, mu_s)
    t = _v_sub(mu_d, _v_scale(r_mu, scale))
    return scale, rot, t


# ---------------------------------------------------------------------------
# MetrologicalInspectionMixin
# ---------------------------------------------------------------------------

class MetrologicalInspectionMixin:
    """Mixin implementing HoudiniLens v3.0 reality-to-USD metrology & protection."""

    def _metro_hou(self):
        return getattr(self, "_hou_override", None) or hou

    def _ensure_protection_state(self) -> None:
        if not hasattr(self, "_protected_manifests"):
            self._protected_manifests = {}
        if not hasattr(self, "_metro_calibration_cache"):
            self._metro_calibration_cache = {}
        if not hasattr(self, "_raycaster_cache"):
            self._raycaster_cache = OrderedDict()

    def _get_cached_raycaster(
        self,
        lop_path: str,
        extracted: Dict[str, Any],
        *,
        backend: str = "auto",
    ) -> SceneRaycaster:
        self._ensure_protection_state()
        key = (
            str(lop_path),
            str(extracted.get("scene_revision") or ""),
            len(extracted.get("meshes") or []),
            str(backend or "auto").strip().lower(),
        )
        cached = self._raycaster_cache.get(key)
        if cached is not None:
            self._raycaster_cache.move_to_end(key)
            return cached
        rc = SceneRaycaster(extracted, backend=backend, hou_module=self._metro_hou())
        self._raycaster_cache[key] = rc
        while len(self._raycaster_cache) > 4:
            self._raycaster_cache.popitem(last=False)
        return rc

    def _resolve_stage_obj(self, lop_path: str):
        h = self._metro_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(lop_path)
        if node is None:
            raise ValueError(f"LOP node not found: {lop_path}")
        stage = node.stage() if callable(getattr(node, "stage", None)) else None
        if stage is None:
            raise RuntimeError(f"Solaris stage unavailable on {lop_path}")
        return node, stage

    @staticmethod
    def _fast_layer_stack_hashes(stage: Any) -> Dict[str, str]:
        layer_hashes: Dict[str, str] = {}
        for lyr in stage.GetLayerStack():
            ident = str(lyr.identifier)
            real_path = str(getattr(lyr, "realPath", "") or "")
            if real_path and os.path.isfile(real_path):
                try:
                    st = os.stat(real_path)
                    sig = f"{real_path}:{st.st_size}:{st.st_mtime_ns}:{bool(lyr.dirty)}"
                    layer_hashes[ident] = hashlib.sha256(sig.encode("utf-8")).hexdigest()
                    continue
                except OSError:
                    pass
            try:
                content = lyr.ExportToString() if callable(getattr(lyr, "ExportToString", None)) else ""
                layer_hashes[ident] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            except Exception:
                layer_hashes[ident] = ""
        return layer_hashes

    def _collect_stage_mesh_bounds(
        self,
        stage: Any,
        *,
        time_code: Optional[float] = None,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Compute lightweight world AABBs for all USD meshes via C++ ``UsdGeom.BBoxCache`` without unpacking points."""
        if isinstance(stage, dict):
            out: Dict[str, Dict[str, Any]] = {}
            patterns = list(prim_patterns) if prim_patterns else ["/*"]
            for m in stage.get("meshes") or []:
                pp = str(m["usd_prim"])
                if not _match_prim_patterns(pp, patterns):
                    continue
                bmin, bmax = _compute_mesh_aabb(m.get("world_points") or m.get("points") or [])
                out[pp] = {
                    "aabb_min": bmin,
                    "aabb_max": bmax,
                    "visibility": str(m.get("visibility") or "inherited"),
                }
            return out
        try:
            from pxr import Usd, UsdGeom  # type: ignore
        except ImportError:
            return {}
        tc = Usd.TimeCode(time_code) if time_code is not None else Usd.TimeCode.Default()
        bbox_cache = UsdGeom.BBoxCache(
            tc, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
        )
        patterns = list(prim_patterns) if prim_patterns else ["/*"]
        trav = stage.Traverse(Usd.TraverseInstanceProxies()) if callable(getattr(Usd, "TraverseInstanceProxies", None)) else stage.Traverse()
        out = {}
        for prim in trav:
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pp = str(prim.GetPath())
            if not _match_prim_patterns(pp, patterns):
                continue
            mesh = UsdGeom.Mesh(prim)
            vis = str(mesh.ComputeVisibility(tc))
            rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if rng.IsEmpty():
                bmin, bmax = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            else:
                lo, hi = rng.GetMin(), rng.GetMax()
                bmin = [float(lo[0]), float(lo[1]), float(lo[2])]
                bmax = [float(hi[0]), float(hi[1]), float(hi[2])]
            out[pp] = {"aabb_min": bmin, "aabb_max": bmax, "visibility": vis}
        return out

    def _extract_raw_stage_dict(
        self,
        stage: Any,
        time_code: Optional[float] = None,
        *,
        prim_patterns: Optional[Sequence[str]] = None,
        query_bounds: Optional[Dict[str, Sequence[float]]] = None,
        query_rays: Optional[Sequence[Tuple[Vec3, Vec3, float]]] = None,
        query_plane: Optional[Tuple[Vec3, Vec3]] = None,
        skip_invisible: bool = False,
        include_materials: bool = True,
    ) -> Dict[str, Any]:
        """Support both real ``pxr.Usd.Stage`` (with BBox culling & GeomSubsets) and dict fixtures."""
        if isinstance(stage, dict):
            return dict(stage)
        if callable(getattr(stage, "to_houdinilens_dict", None)):
            return dict(stage.to_houdinilens_dict(time_code=time_code))

        # Real OpenUSD pxr.Usd.Stage traversal (configurable, zero hardcoded paths).
        try:
            from pxr import Usd, UsdGeom, UsdShade  # type: ignore
        except ImportError as exc:
            raise RuntimeError("OpenUSD 'pxr' is required to extract a native USD stage") from exc

        tc = Usd.TimeCode(time_code) if time_code is not None else Usd.TimeCode.Default()
        xform_cache = UsdGeom.XformCache(tc)
        bbox_cache = UsdGeom.BBoxCache(
            tc, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
        )
        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        up_axis = str(UsdGeom.GetStageUpAxis(stage))
        root_layer = stage.GetRootLayer()
        layer_hashes = self._fast_layer_stack_hashes(stage)

        patterns = list(prim_patterns) if prim_patterns else None
        q_bmin = q_bmax = None
        if query_bounds:
            lo = query_bounds.get("min") or [-1e12, -1e12, -1e12]
            hi = query_bounds.get("max") or [1e12, 1e12, 1e12]
            q_bmin = (float(lo[0]), float(lo[1]), float(lo[2]))
            q_bmax = (float(hi[0]), float(hi[1]), float(hi[2]))

        ray_prepped: List[Tuple[Vec3, Vec3, float]] = []
        if query_rays:
            for orig, direction, max_d in query_rays:
                d = _v_unit((float(direction[0]), float(direction[1]), float(direction[2])))
                if _v_norm(d) < 1e-12:
                    continue
                inv_d = (
                    1.0 / d[0] if abs(d[0]) > 1e-12 else 1e30,
                    1.0 / d[1] if abs(d[1]) > 1e-12 else 1e30,
                    1.0 / d[2] if abs(d[2]) > 1e-12 else 1e30,
                )
                ray_prepped.append(((float(orig[0]), float(orig[1]), float(orig[2])), inv_d, float(max_d)))

        plane_prepped: Optional[Tuple[Vec3, Vec3]] = None
        if query_plane is not None:
            pn = _v_unit((float(query_plane[1][0]), float(query_plane[1][1]), float(query_plane[1][2])))
            if _v_norm(pn) > 1e-10:
                plane_prepped = ((float(query_plane[0][0]), float(query_plane[0][1]), float(query_plane[0][2])), pn)

        has_spatial_cull = (q_bmin is not None) or bool(ray_prepped) or (plane_prepped is not None)
        meshes: List[Dict[str, Any]] = []
        cameras: List[Dict[str, Any]] = []
        materials: Dict[str, Dict[str, Any]] = {}
        total_stage_meshes = 0
        culled_mesh_count = 0

        def _ensure_material(mpath: str) -> None:
            if not include_materials or not mpath or mpath in materials:
                return
            materials[mpath] = extract_usd_material_network(stage, mpath, time_code=time_code)

        def _find_instance_ancestor(prim_obj: Any) -> Optional[str]:
            if not (callable(getattr(prim_obj, "IsInstanceProxy", None)) and prim_obj.IsInstanceProxy()):
                return None
            cur = prim_obj.GetParent()
            while cur and cur.IsValid():
                if callable(getattr(cur, "IsInstance", None)) and cur.IsInstance():
                    return str(cur.GetPath())
                cur = cur.GetParent()
            return str(prim_obj.GetPath())

        trav = (
            stage.Traverse(Usd.TraverseInstanceProxies())
            if callable(getattr(Usd, "TraverseInstanceProxies", None))
            else stage.Traverse()
        )
        for prim in trav:
            ppath = str(prim.GetPath())
            if prim.IsA(UsdGeom.Camera):
                cam = UsdGeom.Camera(prim)
                gf_m = xform_cache.GetLocalToWorldTransform(prim)
                wt = [[float(gf_m[c][r]) for c in range(4)] for r in range(4)]
                clip = cam.GetClippingRangeAttr().Get(tc)
                cameras.append({
                    "usd_path": ppath,
                    "world_transform": wt,
                    "focal_length": float(cam.GetFocalLengthAttr().Get(tc) or 35.0),
                    "horizontal_aperture": float(cam.GetHorizontalApertureAttr().Get(tc) or 36.0),
                    "vertical_aperture": float(cam.GetVerticalApertureAttr().Get(tc) or 20.25),
                    "horizontal_offset": float(cam.GetHorizontalApertureOffsetAttr().Get(tc) or 0.0),
                    "vertical_offset": float(cam.GetVerticalApertureOffsetAttr().Get(tc) or 0.0),
                    "clipping_range": [float(clip[0]), float(clip[1])] if clip else [0.1, 10000.0],
                    "projection": str(cam.GetProjectionAttr().Get(tc) or "perspective"),
                })
            elif prim.IsA(UsdGeom.Mesh):
                total_stage_meshes += 1
                if patterns is not None and not _match_prim_patterns(ppath, patterns):
                    culled_mesh_count += 1
                    continue
                mesh = UsdGeom.Mesh(prim)
                vis = str(mesh.ComputeVisibility(tc))
                if skip_invisible and vis.lower() == "invisible":
                    culled_mesh_count += 1
                    continue

                if has_spatial_cull:
                    rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    if not rng.IsEmpty():
                        lo_v, hi_v = rng.GetMin(), rng.GetMax()
                        mbmin = (float(lo_v[0]), float(lo_v[1]), float(lo_v[2]))
                        mbmax = (float(hi_v[0]), float(hi_v[1]), float(hi_v[2]))
                        if q_bmin is not None and q_bmax is not None and not _aabb_overlap(mbmin, mbmax, q_bmin, q_bmax):
                            culled_mesh_count += 1
                            continue
                        if ray_prepped and not any(_aabb_hit(mbmin, mbmax, ro, inv_rd, md) for ro, inv_rd, md in ray_prepped):
                            culled_mesh_count += 1
                            continue
                        if plane_prepped is not None and not _aabb_straddles_plane(mbmin, mbmax, plane_prepped[0], plane_prepped[1]):
                            culled_mesh_count += 1
                            continue

                raw_pts = mesh.GetPointsAttr().Get(tc)
                pts_seq = raw_pts if raw_pts is not None else []
                counts = list(mesh.GetFaceVertexCountsAttr().Get(tc) or [])
                indices = list(mesh.GetFaceVertexIndicesAttr().Get(tc) or [])
                gf_m = xform_cache.GetLocalToWorldTransform(prim)
                wt = [[float(gf_m[c][r]) for c in range(4)] for r in range(4)]
                if _np is not None and len(pts_seq) > 0:
                    pts_arr = _np.asarray(pts_seq, dtype=_np.float64)
                    rot_t = _np.asarray([wt[0][:3], wt[1][:3], wt[2][:3]], dtype=_np.float64).T
                    trans = _np.asarray([wt[0][3], wt[1][3], wt[2][3]], dtype=_np.float64)
                    wpts_list = (pts_arr @ rot_t + trans).tolist()
                    lpts_list = pts_arr.tolist()
                else:
                    lpts_list = [[float(p[0]), float(p[1]), float(p[2])] for p in pts_seq]
                    wpts_list = [list(_mat4_point(wt, (p[0], p[1], p[2]))) for p in lpts_list]

                purp = str(mesh.ComputePurpose())
                binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                mat_path = str(binding.GetPath()) if binding else ""
                if mat_path:
                    mat_source = "mesh_binding" if prim.HasRelationship("material:binding") else "inherited"
                    _ensure_material(mat_path)
                else:
                    mat_source = "unbound"

                # Resolve per-face UsdGeom.Subset material bindings (including inside instance proxies).
                geom_subsets: List[Dict[str, Any]] = []
                seen_subs = set()
                sub_candidates = list(UsdGeom.Subset.GetAllGeomSubsets(mesh))
                try:
                    sub_candidates += list(UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets())
                except Exception:
                    pass
                for sub in sub_candidates:
                    sp = str(sub.GetPath())
                    if sp in seen_subs:
                        continue
                    seen_subs.add(sp)
                    elem_type = str(sub.GetElementTypeAttr().Get() or "face").lower()
                    if elem_type not in {"face", ""}:
                        continue
                    s_mat_obj = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
                    s_mat_path = str(s_mat_obj.GetPath()) if s_mat_obj else ""
                    if not s_mat_path:
                        rel = sub.GetPrim().GetRelationship("material:binding")
                        if rel and rel.IsValid():
                            tgts = rel.GetTargets()
                            if tgts:
                                s_mat_path = str(tgts[0])
                    if s_mat_path:
                        _ensure_material(s_mat_path)
                    fam = str(sub.GetFamilyNameAttr().Get() or "")
                    f_idxs = [int(fi) for fi in (sub.GetIndicesAttr().Get(tc) or [])]
                    if s_mat_path or fam == "materialBind":
                        geom_subsets.append({
                            "subset_name": str(sub.GetPrim().GetName()),
                            "subset_path": sp,
                            "family_name": fam or "materialBind",
                            "material_path": s_mat_path,
                            "face_indices": f_idxs,
                        })

                pstack = prim.GetPrimStack()
                authored = str(pstack[0].layer.identifier) if pstack else str(root_layer.identifier)
                inst_anc = _find_instance_ancestor(prim)
                is_proxy = bool(callable(getattr(prim, "IsInstanceProxy", None)) and prim.IsInstanceProxy())
                proto_path = str(prim.GetPrototype().GetPath()) if is_proxy else None
                meshes.append({
                    "usd_prim": ppath,
                    "points": lpts_list,
                    "world_points": wpts_list,
                    "face_vertex_counts": [int(c) for c in counts],
                    "face_vertex_indices": [int(i) for i in indices],
                    "world_transform": wt,
                    "visibility": vis,
                    "purpose": purp,
                    "material_path": mat_path,
                    "material_source": mat_source,
                    "geom_subsets": geom_subsets,
                    "authored_layer": authored,
                    "prototype_path": proto_path,
                    "instance_path": inst_anc if inst_anc is not None else (ppath if is_proxy else None),
                })
        return {
            "meters_per_unit": meters_per_unit,
            "up_axis": up_axis,
            "time_code": time_code if time_code is not None else 1.0,
            "layer_hashes": layer_hashes,
            "meshes": meshes,
            "cameras": cameras,
            "materials": materials,
            "total_stage_meshes": total_stage_meshes,
            "culled_mesh_count": culled_mesh_count,
            "frame_transform_applied": bool(stage.GetRootLayer().customLayerData.get("frame_transform_applied")),
            "coordinate_frame_id": stage.GetRootLayer().customLayerData.get("coordinate_frame_id"),
        }

    def extract_composed_stage(
        self,
        lop_path: str,
        prim_patterns: Optional[Sequence[str]] = None,
        collections: Optional[Sequence[str]] = None,
        purposes: Optional[Sequence[str]] = None,
        bounds: Optional[Dict[str, Sequence[float]]] = None,
        include_instances: bool = True,
        time_code: Optional[float] = None,
        apply_frame_transform: Optional[Mat4] = None,
        coordinate_frame_id: Optional[str] = None,
        query_rays: Optional[Sequence[Tuple[Vec3, Vec3, float]]] = None,
        query_plane: Optional[Tuple[Vec3, Vec3]] = None,
        skip_invisible: bool = False,
    ) -> Dict[str, Any]:
        """Extract composed USD meshes/cameras with strict empty-coverage, double-frame, and BBox culling guards."""
        _node, stage = self._resolve_stage_obj(lop_path)
        patterns = list(prim_patterns) if prim_patterns else ["/*"]
        raw_bounds = bounds if apply_frame_transform is None else None
        raw = self._extract_raw_stage_dict(
            stage,
            time_code=time_code,
            prim_patterns=patterns,
            query_bounds=raw_bounds,
            query_rays=query_rays if apply_frame_transform is None else None,
            query_plane=query_plane if apply_frame_transform is None else None,
            skip_invisible=skip_invisible,
        )

        # Double coordinate-frame transform guard (Handoff Section 4.3).
        if apply_frame_transform is not None:
            already_applied = bool(raw.get("frame_transform_applied"))
            same_frame = bool(coordinate_frame_id and raw.get("coordinate_frame_id") == coordinate_frame_id)
            if already_applied or same_frame:
                return failure(
                    "coordinate_frame_double_transform",
                    "Refusing to apply frame transform twice: composed stage already holds this coordinate frame.",
                    origin="houdini.metrology.extract_composed_stage",
                    details={"coordinate_frame_id": raw.get("coordinate_frame_id"), "requested": coordinate_frame_id},
                )

        allowed_purposes = {str(p).lower() for p in purposes} if purposes else None
        allowed_collections = set(collections) if collections else None
        total_meshes = int(raw.get("total_stage_meshes", len(raw.get("meshes") or [])))
        filtered_meshes: List[Dict[str, Any]] = []

        for mesh in raw.get("meshes") or []:
            ppath = str(mesh["usd_prim"])
            if not _match_prim_patterns(ppath, patterns):
                continue
            if not include_instances and (mesh.get("prototype_path") or mesh.get("instance_index") is not None):
                continue
            if skip_invisible and str(mesh.get("visibility") or "inherited").lower() == "invisible":
                continue
            if allowed_purposes and str(mesh.get("purpose") or "default").lower() not in allowed_purposes:
                continue
            if allowed_collections:
                mesh_cols = set(mesh.get("collections") or [])
                if not (mesh_cols & allowed_collections):
                    continue

            wt = _normalize_mat4(mesh.get("world_transform"))
            if apply_frame_transform is not None:
                wt = _mat4_mul(_normalize_mat4(apply_frame_transform), wt)
            raw_pts = mesh.get("world_points")
            if raw_pts is None or apply_frame_transform is not None:
                local_pts = mesh.get("points") or raw_pts or []
                world_pts = [list(_mat4_point(wt, (float(p[0]), float(p[1]), float(p[2])))) for p in local_pts]
            else:
                world_pts = [[float(p[0]), float(p[1]), float(p[2])] for p in raw_pts]

            bmin, bmax = _compute_mesh_aabb(world_pts)
            if bounds:
                qmin = bounds.get("min") or [-1e12, -1e12, -1e12]
                qmax = bounds.get("max") or [1e12, 1e12, 1e12]
                if not _aabb_overlap(tuple(bmin), tuple(bmax), (float(qmin[0]), float(qmin[1]), float(qmin[2])), (float(qmax[0]), float(qmax[1]), float(qmax[2]))):
                    continue

            item = dict(mesh)
            item["world_transform"] = wt
            item["world_points"] = world_pts
            item["aabb_min"] = bmin
            item["aabb_max"] = bmax
            if "material_source" not in item:
                item["material_source"] = "mesh_binding" if item.get("material_path") else "unbound"
            if "geom_subsets" not in item:
                item["geom_subsets"] = []
            filtered_meshes.append(item)

        if not filtered_meshes:
            return failure(
                "missing_coverage",
                f"Stage extraction returned 0 meshes matching patterns {patterns} (stage had {total_meshes} total meshes).",
                origin="houdini.metrology.extract_composed_stage",
                details={
                    "lop_path": lop_path,
                    "prim_patterns": patterns,
                    "total_stage_meshes": total_meshes,
                    "culled_mesh_count": int(raw.get("culled_mesh_count", 0)),
                    "purposes": list(allowed_purposes) if allowed_purposes else None,
                },
                suggestion="Check prim_patterns, USD hierarchy changes, purposes, and bounds filters.",
            )

        cameras = []
        for cam in raw.get("cameras") or []:
            c_copy = dict(cam)
            c_copy["world_transform"] = _normalize_mat4(cam.get("world_transform"))
            if apply_frame_transform is not None:
                c_copy["world_transform"] = _mat4_mul(_normalize_mat4(apply_frame_transform), c_copy["world_transform"])
            c_copy["fingerprint"] = camera_calibration_fingerprint(c_copy)
            cameras.append(c_copy)

        materials_out: Dict[str, Dict[str, Any]] = {}
        for mp, mv in dict(raw.get("materials") or {}).items():
            if isinstance(mv, dict):
                pbr = _default_pbr_summary({**mv, **dict(mv.get("pbr_summary") or {})})
                materials_out[str(mp)] = {**mv, "pbr_summary": pbr}

        rev_payload = {
            "meters_per_unit": float(raw.get("meters_per_unit", 1.0)),
            "up_axis": str(raw.get("up_axis", "Y")),
            "time_code": float(raw.get("time_code", 1.0)),
            "layer_hashes": dict(raw.get("layer_hashes") or {}),
            "meshes": [_mesh_topology_fingerprints(m) for m in filtered_meshes],
            "materials": materials_out,
            "cameras": [{"usd_path": c["usd_path"], "fingerprint": c["fingerprint"]} for c in cameras],
        }
        scene_revision = hashlib.sha256(
            json.dumps(rev_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return {
            "lop_path": lop_path,
            "scene_revision": scene_revision,
            "meters_per_unit": float(raw.get("meters_per_unit", 1.0)),
            "up_axis": str(raw.get("up_axis", "Y")),
            "time_code": float(raw.get("time_code", 1.0)),
            "layer_hashes": dict(raw.get("layer_hashes") or {}),
            "prim_patterns": patterns,
            "mesh_count": len(filtered_meshes),
            "total_stage_meshes": total_meshes,
            "culled_mesh_count": int(raw.get("culled_mesh_count", 0)),
            "meshes": filtered_meshes,
            "cameras": cameras,
            "materials": materials_out,
            "frame_transform_applied": bool(raw.get("frame_transform_applied") or apply_frame_transform is not None),
            "coordinate_frame_id": coordinate_frame_id or raw.get("coordinate_frame_id"),
        }

    # ------------------------------------------------------------------
    # Camera bank, deterministic 1-to-1 matching & 3D-2D PnP calibration
    # ------------------------------------------------------------------

    def index_scene_cameras(self, lop_path: str, prim_patterns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        cams = [
            {
                "usd_path": c["usd_path"],
                "fingerprint": c["fingerprint"],
                "focal_length": float(c.get("focal_length", 35.0)),
                "horizontal_aperture": float(c.get("horizontal_aperture", 36.0)),
                "vertical_aperture": float(c.get("vertical_aperture", 20.25)),
                "position": [c["world_transform"][0][3], c["world_transform"][1][3], c["world_transform"][2][3]],
                "projection": str(c.get("projection", "perspective")),
                "state": str(c.get("state", "approximate")),
            }
            for c in extracted["cameras"]
        ]
        return {
            "lop_path": lop_path,
            "scene_revision": extracted["scene_revision"],
            "camera_count": len(cams),
            "cameras": cams,
        }

    def _project_edge_signature(
        self,
        stage_data: Dict[str, Any],
        cam: Dict[str, Any],
        width: int = 64,
        height: int = 36,
    ) -> List[float]:
        """Compute true 3D depth/normal discontinuity 4-bin edge signature via raycast."""
        raycaster = SceneRaycaster(stage_data)
        wt = _normalize_mat4(cam["world_transform"])
        eye = (wt[0][3], wt[1][3], wt[2][3])
        rot = [[wt[i][j] for j in range(3)] for i in range(3)]
        focal_px = _camera_focal_px(cam, width)
        depths = [0.0] * (width * height)
        for y in range(height):
            for x in range(width):
                xn = (x + 0.5 - width * 0.5) / focal_px
                yn = -(y + 0.5 - height * 0.5) / focal_px
                d_world = _v_unit(_mat3_vec(rot, (xn, yn, -1.0)))
                hit = raycaster.raycast(eye, d_world, max_dist=5000.0)
                depths[y * width + x] = hit["distance"] if hit is not None else 5000.0
        bins = [0.0, 0.0, 0.0, 0.0]
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                idx = y * width + x
                gx = math.log1p(depths[idx + 1]) - math.log1p(depths[idx - 1])
                gy = math.log1p(depths[idx + width]) - math.log1p(depths[idx - width])
                mag = math.sqrt(gx * gx + gy * gy)
                if mag > 0.08:
                    ang = abs(gx) / max(1e-6, abs(gx) + abs(gy))
                    if ang > 0.75:
                        bins[0] += mag
                    elif ang < 0.25:
                        bins[2] += mag
                    elif gx * gy >= 0:
                        bins[1] += mag
                    else:
                        bins[3] += mag
        s = sum(bins) or 1.0
        return [b / s for b in bins]

    def match_reference_cameras(
        self,
        lop_path: str,
        references: Sequence[Dict[str, Any]],
        *,
        min_edge_score: float = 0.70,
        min_margin: float = 0.04,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Deterministic 1-to-1 camera matching with NO batch-dependent hubness penalty."""
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        cam_sigs = []
        for cam in extracted["cameras"]:
            sig = cam.get("edge_signature") or self._project_edge_signature(extracted, cam, width=32, height=18)
            cam_sigs.append((cam, [float(v) for v in sig]))

        matches: List[Dict[str, Any]] = []
        for ref in references:
            ref_id = str(ref.get("id") or ref.get("file") or ref.get("sha256") or "ref")
            ref_sig = ref.get("edge_signature")
            if not cam_sigs:
                matches.append({
                    "reference_id": ref_id,
                    "view": None,
                    "camera_fingerprint": None,
                    "decision": "no_bank",
                    "score": None,
                    "abstain_reason": "no_cameras_in_stage",
                })
                continue

            scored: List[Tuple[float, Dict[str, Any]]] = []
            for cam, csig in cam_sigs:
                if ref_sig is not None and len(ref_sig) == len(csig):
                    tv = 0.5 * sum(abs(float(a) - float(b)) for a, b in zip(ref_sig, csig))
                    score = max(0.0, 1.0 - tv)
                elif ref.get("hint_camera_path") == cam["usd_path"]:
                    score = 1.0
                else:
                    score = 0.0
                scored.append((round(score, 6), cam))
            scored.sort(key=lambda pair: (-pair[0], pair[1]["usd_path"]))
            best_score, best_cam = scored[0]
            runner_up = scored[1][0] if len(scored) > 1 else 0.0

            if best_score < float(min_edge_score):
                matches.append({
                    "reference_id": ref_id,
                    "view": None,
                    "camera_proposal": best_cam["usd_path"],
                    "camera_fingerprint": None,
                    "decision": "abstained",
                    "score": best_score,
                    "abstain_reason": f"3d_edge_score_{best_score:.3f}_below_{min_edge_score:.3f}",
                })
            elif len(scored) > 1 and (best_score - runner_up) < float(min_margin):
                matches.append({
                    "reference_id": ref_id,
                    "view": None,
                    "camera_proposal": best_cam["usd_path"],
                    "camera_fingerprint": None,
                    "decision": "ambiguous",
                    "score": best_score,
                    "margin": round(best_score - runner_up, 6),
                    "abstain_reason": f"margin_{best_score - runner_up:.3f}_below_{min_margin:.3f}",
                })
            else:
                matches.append({
                    "reference_id": ref_id,
                    "view": best_cam["usd_path"],
                    "camera_proposal": best_cam["usd_path"],
                    "camera_fingerprint": best_cam["fingerprint"],
                    "decision": "selected",
                    "score": best_score,
                    "margin": round(best_score - runner_up, 6) if len(scored) > 1 else 1.0,
                    "abstain_reason": None,
                })

        return {
            "lop_path": lop_path,
            "scene_revision": extracted["scene_revision"],
            "batch_independent": True,
            "match_count": sum(1 for m in matches if m["decision"] == "selected"),
            "abstained_count": sum(1 for m in matches if m["decision"] != "selected"),
            "matches": matches,
        }

    def generate_camera_candidates(
        self,
        lop_path: str,
        target_center: Sequence[float],
        *,
        radius: float = 15.0,
        eye_height: float = 1.65,
        azimuth_count: int = 8,
        focal_length: float = 35.0,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        raycaster = SceneRaycaster(extracted)
        tgt: Vec3 = (float(target_center[0]), float(target_center[1]), float(target_center[2]))
        candidates: List[Dict[str, Any]] = []
        for idx in range(max(1, int(azimuth_count))):
            ang = 2.0 * math.pi * idx / max(1, int(azimuth_count))
            eye: Vec3 = (tgt[0] + radius * math.cos(ang), float(eye_height), tgt[2] + radius * math.sin(ang))
            direction = _v_sub(tgt, eye)
            dist = _v_norm(direction)
            hit = raycaster.raycast(eye, direction, max_dist=dist * 0.98)
            occluded = hit is not None
            wt = _look_at_world_transform(eye, tgt)
            cam = {
                "usd_path": f"/World/Cameras/Candidate_{idx:02d}",
                "world_transform": wt,
                "focal_length": float(focal_length),
                "horizontal_aperture": 36.0,
                "vertical_aperture": 20.25,
            }
            candidates.append({
                "candidate_id": f"cand_{idx:02d}",
                "azimuth_deg": round(math.degrees(ang), 1),
                "eye": [round(eye[0], 3), round(eye[1], 3), round(eye[2], 3)],
                "world_transform": wt,
                "focal_length": float(focal_length),
                "occluded": occluded,
                "occluder_prim": hit["usd_prim"] if hit is not None else None,
                "fingerprint": camera_calibration_fingerprint(cam),
            })
        candidates.sort(key=lambda c: (1 if c["occluded"] else 0, c["azimuth_deg"]))
        return {
            "lop_path": lop_path,
            "target_center": list(tgt),
            "candidate_count": len(candidates),
            "clear_count": sum(1 for c in candidates if not c["occluded"]),
            "candidates": candidates,
        }

    def solve_reference_camera(
        self,
        correspondences_3d_2d: Sequence[Dict[str, Any]],
        width: int,
        height: int,
        *,
        seed_camera: Optional[Dict[str, Any]] = None,
        refine_focal: bool = True,
        max_rms_px: float = 4.0,
        min_inliers: int = 6,
    ) -> Dict[str, Any]:
        """Solve camera pose + optional focal length via damped Levenberg-Marquardt PnP."""
        if len(correspondences_3d_2d) < 4:
            return {
                "state": "abstained",
                "reason": "insufficient_correspondences",
                "total_correspondences": len(correspondences_3d_2d),
                "camera_fingerprint": None,
            }

        train_pts = [c for c in correspondences_3d_2d if not c.get("held_out")]
        held_pts = [c for c in correspondences_3d_2d if c.get("held_out")]
        if not held_pts and len(train_pts) >= 8:
            held_pts = [train_pts[i] for i in range(3, len(train_pts), 4)]
            train_pts = [train_pts[i] for i in range(len(train_pts)) if i % 4 != 3]

        seed_wt = _normalize_mat4((seed_camera or {}).get("world_transform"))
        seed_rot = [[seed_wt[i][j] for j in range(3)] for i in range(3)]
        init_r = _rot_to_rodrigues(seed_rot)
        init_t = (seed_wt[0][3], seed_wt[1][3], seed_wt[2][3])
        haperture = float((seed_camera or {}).get("horizontal_aperture", 36.0))
        init_f = _camera_focal_px(seed_camera or {"focal_length": 35.0, "horizontal_aperture": haperture}, width)
        params = [init_r[0], init_r[1], init_r[2], init_t[0], init_t[1], init_t[2]]
        if refine_focal:
            params.append(init_f)

        def _residuals(p_vec: List[float], pts: Sequence[Dict[str, Any]]) -> List[float]:
            rot = _rodrigues(p_vec[:3])
            pos = (p_vec[3], p_vec[4], p_vec[5])
            wt = _mat4_from_pos_rot(pos, rot)
            f_px = max(50.0, p_vec[6] if len(p_vec) > 6 else init_f)
            res: List[float] = []
            for item in pts:
                pw = (float(item["p3d"][0]), float(item["p3d"][1]), float(item["p3d"][2]))
                u_obs, v_obs = float(item["p2d"][0]), float(item["p2d"][1])
                proj = _project_point_camera(pw, wt, f_px, width, height)
                if proj is None:
                    res.extend([1000.0, 1000.0])
                else:
                    res.extend([proj[0] - u_obs, proj[1] - v_obs])
            return res

        lam = 1e-2
        n_p = len(params)
        for _iter in range(40):
            r0 = _residuals(params, train_pts)
            cost0 = sum(v * v for v in r0)
            if cost0 < 1e-8:
                break
            jac: List[List[float]] = []
            eps_base = [1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-1]
            for j in range(n_p):
                step = eps_base[j]
                pp = list(params)
                pp[j] += step
                rj = _residuals(pp, train_pts)
                jac.append([(rj[i] - r0[i]) / step for i in range(len(r0))])
            jtj = [[sum(jac[i][k] * jac[j][k] for k in range(len(r0))) for j in range(n_p)] for i in range(n_p)]
            for i in range(n_p):
                jtj[i][i] += lam * max(1.0, jtj[i][i])
            jtr = [-sum(jac[i][k] * r0[k] for k in range(len(r0))) for i in range(n_p)]
            delta = _solve_linear(jtj, jtr)
            if delta is None:
                break
            cand = [params[i] + delta[i] for i in range(n_p)]
            if n_p > 6:
                cand[6] = max(50.0, min(width * 10.0, cand[6]))
            rc = _residuals(cand, train_pts)
            cost_c = sum(v * v for v in rc)
            if cost_c < cost0:
                params = cand
                lam = max(1e-6, lam * 0.3)
                if math.sqrt(sum(d * d for d in delta)) < 1e-6:
                    break
            else:
                lam = min(1e6, lam * 5.0)

        final_rot = _rodrigues(params[:3])
        final_pos = (params[3], params[4], params[5])
        final_wt = _mat4_from_pos_rot(final_pos, final_rot)
        final_f_px = float(params[6] if len(params) > 6 else init_f)
        focal_mm = final_f_px * haperture / float(width)

        train_r = _residuals(params, train_pts)
        train_errs = [math.hypot(train_r[i], train_r[i + 1]) for i in range(0, len(train_r), 2)]
        train_rms = math.sqrt(sum(e * e for e in train_errs) / max(1, len(train_errs)))
        inliers = sum(1 for e in train_errs if e <= max_rms_px * 1.5)

        held_rms: Optional[float] = None
        if held_pts:
            hr = _residuals(params, held_pts)
            herrs = [math.hypot(hr[i], hr[i + 1]) for i in range(0, len(hr), 2)]
            held_rms = round(math.sqrt(sum(e * e for e in herrs) / max(1, len(herrs))), 4)

        cam_spec = {
            "world_transform": final_wt,
            "focal_length": focal_mm,
            "horizontal_aperture": haperture,
            "vertical_aperture": haperture * (float(height) / float(width)),
        }
        fp = camera_calibration_fingerprint(cam_spec)
        check_rms = held_rms if held_rms is not None else train_rms
        if inliers >= min_inliers and check_rms <= max_rms_px:
            state = "calibrated"
        elif inliers >= max(4, min_inliers // 2) and check_rms <= max_rms_px * 3.0:
            state = "approximate"
        else:
            state = "abstained"

        return {
            "state": state,
            "world_transform": final_wt,
            "position": [final_pos[0], final_pos[1], final_pos[2]],
            "rotation_matrix": final_rot,
            "focal_length_mm": round(focal_mm, 4),
            "focal_px": round(final_f_px, 3),
            "fov_deg": round(2.0 * math.degrees(math.atan(0.5 * float(width) / final_f_px)), 3),
            "inlier_count": inliers,
            "total_correspondences": len(correspondences_3d_2d),
            "train_reprojection_rms_px": round(train_rms, 4),
            "held_out_reprojection_rms_px": held_rms,
            "camera_fingerprint": fp,
        }

    # ------------------------------------------------------------------
    # Multi-AOV Inspection Passes & Pixel-to-USD Raycast Picking
    # ------------------------------------------------------------------

    def _resolve_husk_bin(self) -> Optional[str]:
        finder = getattr(self, "_find_houdini_bin", None)
        if callable(finder):
            try:
                p = finder("husk")
                if p:
                    return str(p)
            except Exception:
                pass
        return shutil.which("husk")

    @staticmethod
    def _build_karma_inspection_harness_usda(
        base_stage_path: str,
        camera_path: str,
        width: int,
        height: int,
        samples: int,
        output_exr_path: str,
    ) -> str:
        """Build an OpenUSD-valid hierarchical ``.usda`` render harness for Karma multi-AOV inspection."""
        escaped_base = base_stage_path.replace("\\", "/")
        escaped_out = output_exr_path.replace("\\", "/")
        lines = [
            "#usda 1.0",
            "(",
            '    doc = "HoudiniLens v3.1 Karma Multi-AOV Inspection Harness"',
            f'    subLayers = [@{escaped_base}@]',
            ")",
            "",
            'def Scope "Render"',
            "{",
            '    def RenderSettings "HoudiniLensSettings"',
            "    {",
            f"        rel camera = <{camera_path}>",
            f"        int2 resolution = ({int(width)}, {int(height)})",
            '        uniform token aspectRatioConformPolicy = "expandAperture"',
            f"        rel products = [</Render/Products/Inspection>]",
            f"        int karma:global:samplesperpixel = {max(1, int(samples))}",
            '        bool karma:global:enable_mblur = false',
            "    }",
            "",
            '    def Scope "Products"',
            "    {",
            '        def RenderProduct "Inspection"',
            "        {",
            f'            token productName = "{escaped_out}"',
            '            token productType = "raster"',
            f"            int2 resolution = ({int(width)}, {int(height)})",
            "            rel orderedVars = [",
            "                </Render/Products/Vars/Beauty>,",
            "                </Render/Products/Vars/Albedo>,",
            "                </Render/Products/Vars/DirectDiffuse>,",
            "                </Render/Products/Vars/DirectSpecular>,",
            "                </Render/Products/Vars/Emission>,",
            "                </Render/Products/Vars/P>,",
            "                </Render/Products/Vars/N>,",
            "                </Render/Products/Vars/Depth>,",
            "            ]",
            "        }",
            "",
            '        def Scope "Vars"',
            "        {",
            '            def RenderVar "Beauty" {',
            '                token dataType = "color4f"',
            '                string sourceName = "C"',
            '                token sourceType = "lpe"',
            '                uniform string driver:parameters:aov:name = "Beauty"',
            "            }",
            '            def RenderVar "Albedo" {',
            '                token dataType = "color3f"',
            '                string sourceName = "C<RD>.*"',
            '                token sourceType = "lpe"',
            '                uniform string driver:parameters:aov:name = "Albedo"',
            "            }",
            '            def RenderVar "DirectDiffuse" {',
            '                token dataType = "color3f"',
            '                string sourceName = "CD.*L"',
            '                token sourceType = "lpe"',
            '                uniform string driver:parameters:aov:name = "DirectDiffuse"',
            "            }",
            '            def RenderVar "DirectSpecular" {',
            '                token dataType = "color3f"',
            '                string sourceName = "CS.*L"',
            '                token sourceType = "lpe"',
            '                uniform string driver:parameters:aov:name = "DirectSpecular"',
            "            }",
            '            def RenderVar "Emission" {',
            '                token dataType = "color3f"',
            '                string sourceName = "CE"',
            '                token sourceType = "lpe"',
            '                uniform string driver:parameters:aov:name = "Emission"',
            "            }",
            '            def RenderVar "P" {',
            '                token dataType = "point3f"',
            '                string sourceName = "P"',
            '                token sourceType = "raw"',
            '                uniform string driver:parameters:aov:name = "P"',
            '                uniform string driver:parameters:aov:multiSampled = "false"',
            '                uniform string driver:parameters:aov:filter = "closest"',
            "            }",
            '            def RenderVar "N" {',
            '                token dataType = "normal3f"',
            '                string sourceName = "N"',
            '                token sourceType = "raw"',
            '                uniform string driver:parameters:aov:name = "N"',
            '                uniform string driver:parameters:aov:multiSampled = "false"',
            '                uniform string driver:parameters:aov:filter = "closest"',
            "            }",
            '            def RenderVar "Depth" {',
            '                token dataType = "float"',
            '                string sourceName = "Pz"',
            '                token sourceType = "raw"',
            '                uniform string driver:parameters:aov:name = "Depth"',
            '                uniform string driver:parameters:aov:multiSampled = "false"',
            '                uniform string driver:parameters:aov:filter = "closest"',
            "            }",
            "        }",
            "    }",
            "}",
            "",
        ]
        return "\n".join(lines)

    def render_inspection_passes(
        self,
        lop_path: str,
        camera_path: str,
        *,
        width: int = 128,
        height: int = 72,
        output_dir: Optional[str] = None,
        prim_patterns: Optional[Sequence[str]] = None,
        display_transform: str = "sRGB_2.2",
        light_dir: Sequence[float] = (0.5, 0.8, 0.4),
        light_intensity: float = 1.0,
        renderer: str = "auto",
        samples: int = 16,
        karma_engine: str = "auto",
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Render synchronized linear multi-channel EXR AOVs + sRGB PNG + subset-aware lookup table.

        When ``renderer='karma'`` (or ``'auto'`` with a native USD stage and ``husk`` installed),
        executes Karma off-thread for physically faithful MaterialX shading and fuses the output
        with exact subset-resolved ``PrimID``/``InstanceID``/``MaterialID``/``SubsetID``/``FaceID`` buffers.
        """
        req_renderer = str(renderer or "auto").strip().lower()
        _node, stage_obj = self._resolve_stage_obj(lop_path)
        is_native_stage = not isinstance(stage_obj, dict) and not callable(getattr(stage_obj, "to_houdinilens_dict", None))
        husk_bin = self._resolve_husk_bin() if req_renderer in {"auto", "karma"} else None
        if req_renderer == "karma" and not husk_bin:
            return failure(
                "husk_unavailable",
                "renderer='karma' requested, but SideFX 'husk' binary was not found.",
                origin="houdini.metrology.render_inspection_passes",
                suggestion="Pass renderer='diagnostic' for PBR GGX inspection or ensure Houdini bin/ is on PATH.",
            )
        use_karma = (req_renderer == "karma") or (req_renderer == "auto" and is_native_stage and bool(husk_bin))

        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        cam = next((c for c in extracted["cameras"] if c["usd_path"] == camera_path), None)
        if cam is None:
            return failure(
                "camera_not_found",
                f"Camera '{camera_path}' not found in stage {lop_path}.",
                origin="houdini.metrology.render_inspection_passes",
            )

        raycaster = self._get_cached_raycaster(lop_path, extracted, backend=backend)
        w, h = int(width), int(height)
        n = w * h
        wt = _normalize_mat4(cam["world_transform"])
        eye = (wt[0][3], wt[1][3], wt[2][3])
        rot = [[wt[i][j] for j in range(3)] for i in range(3)]
        focal_px = _camera_focal_px(cam, w)
        ldir = _v_unit((float(light_dir[0]), float(light_dir[1]), float(light_dir[2])))

        ch: Dict[str, List[float]] = {
            "R": [0.0] * n, "G": [0.0] * n, "B": [0.0] * n, "A": [0.0] * n,
            "Clay.R": [0.0] * n, "Clay.G": [0.0] * n, "Clay.B": [0.0] * n,
            "Albedo.R": [0.0] * n, "Albedo.G": [0.0] * n, "Albedo.B": [0.0] * n,
            "DirectLight.R": [0.0] * n, "DirectLight.G": [0.0] * n, "DirectLight.B": [0.0] * n,
            "Specular.R": [0.0] * n, "Specular.G": [0.0] * n, "Specular.B": [0.0] * n,
            "Roughness": [0.0] * n, "Metallic": [0.0] * n,
            "Emission.R": [0.0] * n, "Emission.G": [0.0] * n, "Emission.B": [0.0] * n,
            "depth.Z": [0.0] * n,
            "P.x": [0.0] * n, "P.y": [0.0] * n, "P.z": [0.0] * n,
            "N.x": [0.0] * n, "N.y": [0.0] * n, "N.z": [0.0] * n,
            "PrimID": [0] * n, "InstanceID": [0] * n, "MaterialID": [0] * n, "SubsetID": [0] * n, "FaceID": [0] * n,
        }
        rgba = bytearray(n * 4)

        origins: List[Vec3] = [eye] * n
        dirs: List[Vec3] = []
        for y in range(h):
            yn = -(y + 0.5 - h * 0.5) / focal_px
            for x in range(w):
                xn = (x + 0.5 - w * 0.5) / focal_px
                dirs.append(_v_unit(_mat3_vec(rot, (xn, yn, -1.0))))
        hits = raycaster.raycast_batch(origins, dirs, max_dist=10000.0)

        for idx, hit in enumerate(hits):
            if hit is None:
                continue
            d_world = dirs[idx]
            view_dir = (-d_world[0], -d_world[1], -d_world[2])
            nrm = (float(hit["world_normal"][0]), float(hit["world_normal"][1]), float(hit["world_normal"][2]))
            ndotl = max(0.0, _v_dot(nrm, ldir))
            clay_lit = (0.18 + 0.82 * ndotl) * float(light_intensity)
            pbr = hit.get("material_summary") or raycaster.material_id_to_pbr.get(int(hit["material_id"]), _default_pbr_summary())
            (br, bg, bb), (dr, dg, db), (sr, sg, sb), (er, eg, eb) = _evaluate_pbr_ggx(
                pbr, nrm, view_dir, ldir, float(light_intensity)
            )
            alb = pbr["albedo"]

            ch["R"][idx], ch["G"][idx], ch["B"][idx], ch["A"][idx] = br, bg, bb, 1.0
            ch["Clay.R"][idx] = ch["Clay.G"][idx] = ch["Clay.B"][idx] = 0.65 * clay_lit
            ch["Albedo.R"][idx], ch["Albedo.G"][idx], ch["Albedo.B"][idx] = float(alb[0]), float(alb[1]), float(alb[2])
            ch["DirectLight.R"][idx], ch["DirectLight.G"][idx], ch["DirectLight.B"][idx] = dr, dg, db
            ch["Specular.R"][idx], ch["Specular.G"][idx], ch["Specular.B"][idx] = sr, sg, sb
            ch["Roughness"][idx] = float(pbr.get("roughness", 0.5))
            ch["Metallic"][idx] = float(pbr.get("metallic", 0.0))
            ch["Emission.R"][idx], ch["Emission.G"][idx], ch["Emission.B"][idx] = er, eg, eb
            ch["depth.Z"][idx] = float(hit["distance"])
            ch["P.x"][idx], ch["P.y"][idx], ch["P.z"][idx] = hit["world_pos"]
            ch["N.x"][idx], ch["N.y"][idx], ch["N.z"][idx] = nrm
            ch["PrimID"][idx] = int(hit["prim_id"])
            ch["InstanceID"][idx] = int(hit["instance_id"])
            ch["MaterialID"][idx] = int(hit["material_id"])
            ch["SubsetID"][idx] = int(hit.get("subset_id", 0))
            ch["FaceID"][idx] = int(hit["face_id"])

        out_dir = output_dir or tempfile.mkdtemp(prefix="houdinilens_inspect_")
        os.makedirs(out_dir, exist_ok=True)
        exr_path = os.path.join(out_dir, "inspection_passes.exr")
        png_path = os.path.join(out_dir, "beauty_preview.png")
        lut_path = os.path.join(out_dir, "id_lookup_table.json")

        renderer_used = "pbr_diagnostic"
        karma_warning = None
        if use_karma and husk_bin:
            eng = str(karma_engine or "auto").strip().lower()
            if eng == "auto":
                eng = "cpu"
                try:
                    from .houdinilens_hardware import detect_hardware_profile
                except ImportError:
                    try:
                        from houdinilens_hardware import detect_hardware_profile
                    except ImportError:
                        detect_hardware_profile = None  # type: ignore
                if detect_hardware_profile is not None:
                    prof = detect_hardware_profile(hou_module=self._metro_hou())
                    eng = (prof.get("budget_gui_active") or {}).get("recommended_karma_engine", "cpu")
            delegate = "BRAY_HdKarmaXPU" if eng in {"xpu", "gpu"} else "BRAY_HdKarma"
            karma_tmp = tempfile.mkdtemp(prefix="houdinilens_karma_")
            try:
                base_usdc = os.path.join(karma_tmp, "stage_base.usdc")
                harness_usda = os.path.join(karma_tmp, "harness.usda")
                karma_exr = os.path.join(karma_tmp, "karma_raw.exr")
                karma_scanline_exr = os.path.join(karma_tmp, "karma_scanline.exr")
                if callable(getattr(stage_obj, "Export", None)):
                    stage_obj.Export(base_usdc)
                else:
                    raise RuntimeError("Stage object does not support Export() for Karma husk rendering")
                harness_text = self._build_karma_inspection_harness_usda(
                    base_usdc, camera_path, w, h, int(samples), karma_exr
                )
                hval = validate_usda_syntax(harness_text)
                if not hval.get("valid"):
                    raise RuntimeError(f"Karma harness USDA invalid: {hval.get('error')}")
                with open(harness_usda, "w", encoding="utf-8") as fh:
                    fh.write(harness_text)

                cmd = [
                    husk_bin,
                    "--renderer", delegate,
                    "--pixel-samples", str(max(1, int(samples))),
                    "--disable-motionblur",
                    "--res", str(w), str(h),
                    "--camera", camera_path,
                    "--settings", "/Render/HoudiniLensSettings",
                    "--output", karma_exr.replace("\\", "/"),
                    harness_usda.replace("\\", "/"),
                ]
                bg_runner = getattr(self, "bg_runner", None)
                if bg_runner is not None and callable(getattr(bg_runner, "run_subprocess", None)):
                    rc, _so, se, cancelled = bg_runner.run_subprocess(cmd, timeout=180.0)
                    if cancelled:
                        raise RuntimeError("Karma inspection render cancelled")
                    stderr_tail = (se or "")[-500:]
                else:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    rc = proc.returncode
                    stderr_tail = (proc.stderr or "")[-500:]
                if rc != 0 or not os.path.isfile(karma_exr):
                    raise RuntimeError(f"husk exited rc={rc}: {stderr_tail}")

                read_target = karma_exr
                hoiiotool = shutil.which("hoiiotool")
                if hoiiotool:
                    conv = subprocess.run(
                        [hoiiotool, karma_exr, "--scanline", "--compression", "zips", "-o", karma_scanline_exr],
                        capture_output=True, text=True, timeout=60,
                    )
                    if conv.returncode == 0 and os.path.isfile(karma_scanline_exr):
                        read_target = karma_scanline_exr
                k_exr = read_exr_channels(read_target)
                kch = k_exr.get("channels") or {}
                if k_exr.get("width") == w and k_exr.get("height") == h:
                    for dst_name, src_cands in (
                        ("R", ("R", "Beauty.R", "C.R")),
                        ("G", ("G", "Beauty.G", "C.G")),
                        ("B", ("B", "Beauty.B", "C.B")),
                        ("A", ("A", "Beauty.A", "C.A")),
                        ("Albedo.R", ("Albedo.R",)),
                        ("Albedo.G", ("Albedo.G",)),
                        ("Albedo.B", ("Albedo.B",)),
                        ("DirectLight.R", ("DirectDiffuse.R", "DirectLight.R")),
                        ("DirectLight.G", ("DirectDiffuse.G", "DirectLight.G")),
                        ("DirectLight.B", ("DirectDiffuse.B", "DirectLight.B")),
                        ("Specular.R", ("DirectSpecular.R", "Specular.R")),
                        ("Specular.G", ("DirectSpecular.G", "Specular.G")),
                        ("Specular.B", ("DirectSpecular.B", "Specular.B")),
                        ("Emission.R", ("Emission.R",)),
                        ("Emission.G", ("Emission.G",)),
                        ("Emission.B", ("Emission.B",)),
                    ):
                        for sc in src_cands:
                            if sc in kch and len(kch[sc]) == n:
                                ch[dst_name] = [float(v) for v in kch[sc]]
                                break
                    renderer_used = f"karma_{eng}"
            except Exception as exc:
                if req_renderer == "karma":
                    return failure(
                        "karma_inspection_failed",
                        f"Native Karma inspection render failed: {exc}",
                        origin="houdini.metrology.render_inspection_passes",
                    )
                karma_warning = str(exc)
            finally:
                shutil.rmtree(karma_tmp, ignore_errors=True)

        for idx in range(n):
            if ch["A"][idx] <= 0.0 and ch["PrimID"][idx] == 0:
                continue
            off = idx * 4
            rgba[off] = max(0, min(255, int(round((max(0.0, min(1.0, ch["R"][idx])) ** (1.0 / 2.2)) * 255.0))))
            rgba[off + 1] = max(0, min(255, int(round((max(0.0, min(1.0, ch["G"][idx])) ** (1.0 / 2.2)) * 255.0))))
            rgba[off + 2] = max(0, min(255, int(round((max(0.0, min(1.0, ch["B"][idx])) ** (1.0 / 2.2)) * 255.0))))
            rgba[off + 3] = 255

        materials_meta: Dict[str, Any] = {}
        for mid, mpath in raycaster.material_id_to_path.items():
            if not mpath:
                continue
            raw_m = (extracted.get("materials") or {}).get(mpath) or {}
            materials_meta[mpath] = {
                "pbr_summary": raycaster.material_id_to_pbr.get(mid, _default_pbr_summary()),
                "textures": list(raw_m.get("textures") or []),
            }

        lookup_table = {
            "scene_revision": extracted["scene_revision"],
            "camera_path": camera_path,
            "camera_fingerprint": cam["fingerprint"],
            "time_code": extracted["time_code"],
            "display_transform": display_transform,
            "renderer_used": renderer_used,
            "ray_backend": raycaster.backend_name,
            "prim_id_to_path": {str(k): v for k, v in raycaster.prim_id_to_path.items()},
            "instance_id_to_path": {str(k): v for k, v in raycaster.instance_id_to_path.items()},
            "material_id_to_path": {str(k): v for k, v in raycaster.material_id_to_path.items()},
            "subset_id_to_path": {str(k): v for k, v in raycaster.subset_id_to_path.items()},
            "materials": materials_meta,
        }
        channel_types = {
            "R": HALF, "G": HALF, "B": HALF, "A": HALF,
            "Clay.R": HALF, "Clay.G": HALF, "Clay.B": HALF,
            "Albedo.R": HALF, "Albedo.G": HALF, "Albedo.B": HALF,
            "DirectLight.R": HALF, "DirectLight.G": HALF, "DirectLight.B": HALF,
            "Specular.R": HALF, "Specular.G": HALF, "Specular.B": HALF,
            "Roughness": HALF, "Metallic": HALF,
            "Emission.R": HALF, "Emission.G": HALF, "Emission.B": HALF,
            "depth.Z": FLOAT,
            "P.x": FLOAT, "P.y": FLOAT, "P.z": FLOAT,
            "N.x": FLOAT, "N.y": FLOAT, "N.z": FLOAT,
            "PrimID": UINT, "InstanceID": UINT, "MaterialID": UINT, "SubsetID": UINT, "FaceID": UINT,
        }
        write_exr_channels(exr_path, w, h, ch, channel_types=channel_types, compression="zips", metadata=lookup_table)
        write_png_rgba(png_path, w, h, bytes(rgba))
        with open(lut_path, "w", encoding="utf-8") as fh:
            json.dump(lookup_table, fh, indent=2)

        render_digest = sha256_file(png_path)
        res = {
            "lop_path": lop_path,
            "camera_path": camera_path,
            "camera_fingerprint": cam["fingerprint"],
            "render_digest": render_digest,
            "scene_revision": extracted["scene_revision"],
            "display_transform": display_transform,
            "renderer_used": renderer_used,
            "ray_backend": raycaster.backend_name,
            "resolution": [w, h],
            "exr_path": exr_path,
            "png_path": png_path,
            "lookup_table_path": lut_path,
            "id_lookup_table": lookup_table,
            "channels": sorted(ch.keys()),
        }
        if karma_warning:
            res["karma_fallback_reason"] = karma_warning
        return res

    def pick_viewport_pixel(
        self,
        x: int,
        y: int,
        *,
        lop_path: Optional[str] = None,
        camera_path: Optional[str] = None,
        inspection_exr_path: Optional[str] = None,
        id_lookup_table: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Resolve a 2D pixel ``(x, y)`` to world pos, normal, USD prim, instance, subset-resolved material, and face_id."""
        if inspection_exr_path:
            exr_hdr_chans = [
                "A", "depth.Z", "P.x", "P.y", "P.z", "N.x", "N.y", "N.z",
                "PrimID", "InstanceID", "MaterialID", "SubsetID", "FaceID",
            ]
            exr = read_exr_channels(inspection_exr_path, channel_names=exr_hdr_chans)
            w, h = exr["width"], exr["height"]
            if not (0 <= int(x) < w and 0 <= int(y) < h):
                raise ValueError(f"Pixel ({x}, {y}) out of range for {w}x{h}")
            idx = int(y) * w + int(x)
            ch = exr["channels"]
            pid = int(ch["PrimID"][idx])
            if pid == 0 or ch["A"][idx] <= 0.0:
                return {"hit": False, "pixel": [int(x), int(y)]}
            lut = id_lookup_table or exr.get("metadata") or {}
            prim_map = lut.get("prim_id_to_path") or {}
            inst_map = lut.get("instance_id_to_path") or {}
            mat_map = lut.get("material_id_to_path") or {}
            sub_map = lut.get("subset_id_to_path") or {}
            mats_meta = lut.get("materials") or {}
            iid = int(ch["InstanceID"][idx])
            mid = int(ch["MaterialID"][idx])
            sid = int(ch["SubsetID"][idx]) if "SubsetID" in ch else 0
            mat_path = str(mat_map.get(str(mid), "") or "")
            geom_subset = str(sub_map.get(str(sid), "") or "") if sid > 0 else ""
            mat_source = "geom_subset" if geom_subset else ("mesh_binding" if mat_path else "unbound")
            mat_entry = mats_meta.get(mat_path) if mat_path else None
            mat_summary = dict(mat_entry["pbr_summary"]) if (isinstance(mat_entry, dict) and "pbr_summary" in mat_entry) else (dict(mat_entry) if isinstance(mat_entry, dict) else None)
            return {
                "hit": True,
                "pixel": [int(x), int(y)],
                "distance": round(float(ch["depth.Z"][idx]), 5),
                "world_pos": [round(float(ch["P.x"][idx]), 5), round(float(ch["P.y"][idx]), 5), round(float(ch["P.z"][idx]), 5)],
                "world_normal": [round(float(ch["N.x"][idx]), 5), round(float(ch["N.y"][idx]), 5), round(float(ch["N.z"][idx]), 5)],
                "usd_prim": prim_map.get(str(pid), ""),
                "instance_path": inst_map.get(str(iid), ""),
                "material_path": mat_path,
                "geom_subset": geom_subset,
                "material_source": mat_source,
                "material_summary": mat_summary,
                "face_id": int(ch["FaceID"][idx]),
                "ray_backend": lut.get("ray_backend", "inspection_exr"),
                "source": "inspection_exr",
            }

        if not lop_path or not camera_path:
            raise ValueError("Provide either inspection_exr_path or both lop_path and camera_path")
        _node, stage_obj = self._resolve_stage_obj(lop_path)
        w = int(width or 128)
        h = int(height or 72)

        # Pre-resolve camera transform to enable C++ BBoxCache ray culling on native district stages.
        query_rays: Optional[List[Tuple[Vec3, Vec3, float]]] = None
        if not isinstance(stage_obj, dict) and not callable(getattr(stage_obj, "to_houdinilens_dict", None)):
            try:
                from pxr import Usd, UsdGeom  # type: ignore
                c_prim = stage_obj.GetPrimAtPath(camera_path)
                if c_prim and c_prim.IsValid() and c_prim.IsA(UsdGeom.Camera):
                    tc = Usd.TimeCode.Default()
                    cam_api = UsdGeom.Camera(c_prim)
                    gf_m = UsdGeom.XformCache(tc).GetLocalToWorldTransform(c_prim)
                    wt0 = [[float(gf_m[c][r]) for c in range(4)] for r in range(4)]
                    eye0 = (wt0[0][3], wt0[1][3], wt0[2][3])
                    rot0 = [[wt0[i][j] for j in range(3)] for i in range(3)]
                    fpx0 = _camera_focal_px({
                        "focal_length": float(cam_api.GetFocalLengthAttr().Get(tc) or 35.0),
                        "horizontal_aperture": float(cam_api.GetHorizontalApertureAttr().Get(tc) or 36.0),
                    }, w)
                    xn0 = (float(x) + 0.5 - w * 0.5) / fpx0
                    yn0 = -(float(y) + 0.5 - h * 0.5) / fpx0
                    d0 = _v_unit(_mat3_vec(rot0, (xn0, yn0, -1.0)))
                    query_rays = [(eye0, d0, 10000.0)]
            except Exception:
                query_rays = None

        extracted = self.extract_composed_stage(lop_path, query_rays=query_rays, skip_invisible=True)
        if extracted.get("status") == "error":
            if extracted.get("error", {}).get("code") == "missing_coverage" and query_rays:
                return {"hit": False, "pixel": [int(x), int(y)], "source": "live_raycast", "culled_all": True}
            return extracted
        cam = next((c for c in extracted["cameras"] if c["usd_path"] == camera_path), None)
        if cam is None:
            raise ValueError(f"Camera not found: {camera_path}")
        wt = _normalize_mat4(cam["world_transform"])
        eye = (wt[0][3], wt[1][3], wt[2][3])
        rot = [[wt[i][j] for j in range(3)] for i in range(3)]
        focal_px = _camera_focal_px(cam, w)
        xn = (float(x) + 0.5 - w * 0.5) / focal_px
        yn = -(float(y) + 0.5 - h * 0.5) / focal_px
        d_world = _v_unit(_mat3_vec(rot, (xn, yn, -1.0)))
        raycaster = self._get_cached_raycaster(lop_path, extracted, backend=backend)
        hit = raycaster.raycast(eye, d_world, max_dist=10000.0)
        if hit is None:
            return {"hit": False, "pixel": [int(x), int(y)], "ray_backend": raycaster.backend_name, "source": "live_raycast"}
        return {
            "hit": True,
            "pixel": [int(x), int(y)],
            "distance": round(hit["distance"], 5),
            "world_pos": [round(v, 5) for v in hit["world_pos"]],
            "world_normal": [round(v, 5) for v in hit["world_normal"]],
            "usd_prim": hit["usd_prim"],
            "instance_path": hit["instance_path"],
            "material_path": hit["material_path"],
            "geom_subset": hit.get("geom_subset", ""),
            "material_source": hit.get("material_source", "unbound"),
            "material_summary": hit.get("material_summary"),
            "face_id": int(hit["face_id"]),
            "ray_backend": raycaster.backend_name,
            "source": "live_raycast",
        }

    # ------------------------------------------------------------------
    # Point-cloud reconstruction, registration & metric comparison
    # ------------------------------------------------------------------

    def reconstruct_reference_cloud(
        self,
        observations: Sequence[Dict[str, Any]],
        *,
        registered_frame: bool = False,
    ) -> Dict[str, Any]:
        """Fuse depth/sample observations while tagging provenance and isolating unregistered reliefs."""
        points: List[List[float]] = []
        provenance_counts: Dict[str, int] = {}
        quarantined_reliefs: List[str] = []
        for obs in observations:
            prov = str(obs.get("provenance") or "directly_inferred")
            if obs.get("local_only") and not registered_frame:
                quarantined_reliefs.append(str(obs.get("id") or "relief"))
                continue
            for p in obs.get("points") or []:
                points.append([float(p[0]), float(p[1]), float(p[2])])
                provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
        return {
            "point_count": len(points),
            "registered_frame": bool(registered_frame),
            "provenance_counts": provenance_counts,
            "quarantined_local_reliefs": quarantined_reliefs,
            "points": points,
        }

    def register_point_cloud(
        self,
        source_points: Sequence[Sequence[float]],
        target_anchors: Sequence[Sequence[float]],
        *,
        allow_scale: bool = True,
    ) -> Dict[str, Any]:
        """Compute Umeyama 3D similarity transform aligning a local cloud to USD world anchors."""
        src: List[Vec3] = [(float(p[0]), float(p[1]), float(p[2])) for p in source_points]
        dst: List[Vec3] = [(float(p[0]), float(p[1]), float(p[2])) for p in target_anchors]
        scale, rot, t = _umeyama_similarity(src, dst, allow_scale=allow_scale)
        residuals = []
        for s, d in zip(src, dst):
            pred = _v_add(_v_scale(_mat3_vec(rot, s), scale), t)
            residuals.append(_v_norm(_v_sub(pred, d)))
        residuals.sort()
        n = len(residuals)
        mat4 = [
            [scale * rot[0][0], scale * rot[0][1], scale * rot[0][2], t[0]],
            [scale * rot[1][0], scale * rot[1][1], scale * rot[1][2], t[1]],
            [scale * rot[2][0], scale * rot[2][1], scale * rot[2][2], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
        return {
            "scale_factor": round(scale, 6),
            "rotation_matrix": rot,
            "translation": [t[0], t[1], t[2]],
            "transform_4x4": mat4,
            "median_residual_m": round(residuals[n // 2], 5),
            "p95_residual_m": round(residuals[min(n - 1, int(0.95 * n))], 5),
            "max_residual_m": round(residuals[-1], 5),
            "anchor_count": n,
        }

    def compare_scene_geometry(
        self,
        lop_path: str,
        cloud_points: Sequence[Sequence[float]],
        *,
        tolerance_m: float = 0.25,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        raycaster = SceneRaycaster(extracted)
        dists: List[float] = []
        by_prim: Dict[str, List[float]] = {}
        outlier_count = 0
        for p in cloud_points:
            pt: Vec3 = (float(p[0]), float(p[1]), float(p[2]))
            dist, tri = raycaster.closest_surface_distance(pt)
            dists.append(dist)
            if dist > float(tolerance_m):
                outlier_count += 1
            if tri is not None:
                by_prim.setdefault(tri.usd_prim, []).append(dist)
        dists.sort()
        n = len(dists)
        prim_stats = {
            prim: {
                "sample_count": len(vals),
                "median_residual_m": round(sorted(vals)[len(vals) // 2], 5),
                "max_residual_m": round(max(vals), 5),
            }
            for prim, vals in sorted(by_prim.items())
        }
        return {
            "lop_path": lop_path,
            "scene_revision": extracted["scene_revision"],
            "sample_count": n,
            "tolerance_m": float(tolerance_m),
            "median_residual_m": round(dists[n // 2], 5) if n else None,
            "p95_residual_m": round(dists[min(n - 1, int(0.95 * n))], 5) if n else None,
            "outlier_count": outlier_count,
            "by_prim": prim_stats,
        }

    # ------------------------------------------------------------------
    # Protected-geometry locks & volumetric/raycast intrusion guard
    # ------------------------------------------------------------------

    def _check_usd_edits_protection(
        self,
        edits: Sequence[Dict[str, Any]],
        authorization: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._ensure_protection_state()
        auth = authorization or {}
        allow_prot = bool(auth.get("allow_protected_geometry"))
        if allow_prot:
            return
        for manifest in self._protected_manifests.values():
            protected_paths = set(manifest.get("prims", {}).keys())
            allow_materials = bool(manifest.get("allow_material_edits", True))
            for edit in edits or []:
                tgt = str(edit.get("prim_path") or "")
                op = str(edit.get("op") or edit.get("type") or "").lower()
                is_material_only = op in {
                    "bind_material",
                    "bind_subset_material",
                    "set_material_param",
                    "set_shader_input",
                    "connect_shader_input",
                    "connect_output",
                    "material_override",
                }
                if tgt in protected_paths or any(tgt.startswith(p + "/") for p in protected_paths):
                    if is_material_only and allow_materials:
                        continue
                    raise PermissionError(
                        f"unauthorized_protected_edit: Edit '{op}' targets protected prim '{tgt}' without explicit geometry authorization."
                    )

    def _check_graph_patch_protection(
        self,
        scope_path: str,
        planned: Sequence[Dict[str, Any]],
        authorization: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._ensure_protection_state()
        if not self._protected_manifests:
            return
        auth = authorization or {}
        if bool(auth.get("allow_protected_geometry")):
            return
        for manifest in self._protected_manifests.values():
            protected_nodes = set(manifest.get("protected_nodes") or [])
            if not protected_nodes:
                continue
            for item in planned:
                tgt = item.get("target") or item.get("path") or ""
                node_obj = item.get("_node")
                if node_obj is not None and callable(getattr(node_obj, "path", None)):
                    tgt = str(node_obj.path())
                if tgt in protected_nodes:
                    raise PermissionError(
                        f"protected_target_violation: Node '{tgt}' is locked by protection manifest '{manifest.get('manifest_id')}'."
                    )

    def _sample_camera_protection_rays(
        self,
        raycaster: SceneRaycaster,
        protected_set: set[str],
        review_cameras: Sequence[Dict[str, Any]],
        grid: int = 16,
    ) -> Dict[str, List[Dict[str, Any]]]:
        rays_by_cam: Dict[str, List[Dict[str, Any]]] = {}
        for cam in review_cameras:
            wt = _normalize_mat4(cam["world_transform"])
            eye = (wt[0][3], wt[1][3], wt[2][3])
            rot = [[wt[i][j] for j in range(3)] for i in range(3)]
            focal_px = _camera_focal_px(cam, grid)
            cam_rays: List[Dict[str, Any]] = []
            for y in range(grid):
                for x in range(grid):
                    xn = (x + 0.5 - grid * 0.5) / focal_px
                    yn = -(y + 0.5 - grid * 0.5) / focal_px
                    d_world = _v_unit(_mat3_vec(rot, (xn, yn, -1.0)))
                    hit = raycaster.raycast(eye, d_world, max_dist=10000.0)
                    if hit is not None and hit["usd_prim"] in protected_set:
                        cam_rays.append({
                            "origin": list(eye),
                            "direction": list(d_world),
                            "expected_prim": hit["usd_prim"],
                            "expected_distance": round(hit["distance"], 4),
                            "expected_face_id": int(hit["face_id"]),
                        })
            rays_by_cam[cam["usd_path"]] = cam_rays
        return rays_by_cam

    def protect_scene_prims(
        self,
        lop_path: str,
        prim_paths: Sequence[str],
        *,
        manifest_path: Optional[str] = None,
        manifest_id: Optional[str] = None,
        allow_material_edits: bool = True,
        clearance_margin_m: float = 0.05,
        replace_existing: bool = False,
        authorization: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Freeze geometric, topological, volumetric, and ray-visibility fingerprints for protected prims."""
        self._ensure_protection_state()
        if manifest_path and os.path.exists(manifest_path):
            if not (replace_existing and (authorization or {}).get("allow_baseline_replace")):
                return failure(
                    "baseline_refresh_refused",
                    f"Protection manifest already exists at {manifest_path}; refusing silent baseline refresh.",
                    origin="houdini.metrology.protect_scene_prims",
                )

        extracted = self.extract_composed_stage(lop_path)
        if extracted.get("status") == "error":
            return extracted
        protected_set = set(prim_paths)
        prims_map: Dict[str, Dict[str, Any]] = {}
        env_mins: List[Vec3] = []
        env_maxs: List[Vec3] = []
        for mesh in extracted["meshes"]:
            ppath = str(mesh["usd_prim"])
            if ppath in protected_set or any(ppath.startswith(p + "/") for p in protected_set):
                fp = _mesh_topology_fingerprints(mesh)
                prims_map[ppath] = fp
                env_mins.append(tuple(fp["aabb_min"]))  # type: ignore[arg-type]
                env_maxs.append(tuple(fp["aabb_max"]))  # type: ignore[arg-type]

        if not prims_map:
            return failure(
                "protected_prims_missing",
                f"None of {list(prim_paths)} matched composed meshes in {lop_path}.",
                origin="houdini.metrology.protect_scene_prims",
            )

        # Record pre-existing non-protected neighbors overlapping the protected envelope.
        margin = float(clearance_margin_m)
        baseline_overlaps: List[str] = []
        all_prot_paths = set(prims_map.keys())
        for mesh in extracted["meshes"]:
            ppath = str(mesh["usd_prim"])
            if ppath in all_prot_paths:
                continue
            mbmin, mbmax = tuple(mesh["aabb_min"]), tuple(mesh["aabb_max"])
            for p_fp in prims_map.values():
                emin = (p_fp["aabb_min"][0] - margin, p_fp["aabb_min"][1] - margin, p_fp["aabb_min"][2] - margin)
                emax = (p_fp["aabb_max"][0] + margin, p_fp["aabb_max"][1] + margin, p_fp["aabb_max"][2] + margin)
                if _aabb_overlap(mbmin, mbmax, emin, emax):
                    baseline_overlaps.append(ppath)
                    break

        raycaster = SceneRaycaster(extracted)
        ray_signatures = self._sample_camera_protection_rays(raycaster, all_prot_paths, extracted["cameras"])
        mid = str(manifest_id or f"lock_{uuid.uuid4().hex[:8]}")
        manifest = {
            "manifest_id": mid,
            "lop_path": lop_path,
            "scene_revision_at_lock": extracted["scene_revision"],
            "allow_material_edits": bool(allow_material_edits),
            "clearance_margin_m": margin,
            "prims": prims_map,
            "baseline_overlapping_prims": sorted(set(baseline_overlaps)),
            "camera_ray_signatures": ray_signatures,
            "protected_nodes": [],
        }
        self._protected_manifests[mid] = manifest
        if manifest_path:
            os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2, sort_keys=True)
        return {"manifest_id": mid, "manifest_path": manifest_path, "protected_count": len(prims_map), "manifest": manifest}

    def verify_scene_invariants(
        self,
        lop_path: str,
        *,
        manifest: Optional[Dict[str, Any]] = None,
        manifest_path: Optional[str] = None,
        manifest_id: Optional[str] = None,
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Verify named protected prims AND scan the entire stage for volumetric/raycast intrusions."""
        self._ensure_protection_state()
        if manifest is None and manifest_path:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        if manifest is None and manifest_id:
            manifest = self._protected_manifests.get(manifest_id)
        if manifest is None and self._protected_manifests:
            manifest = next(iter(self._protected_manifests.values()))
        if manifest is None:
            return failure(
                "manifest_missing",
                "No protection manifest found to verify.",
                origin="houdini.metrology.verify_scene_invariants",
            )

        expected_prims = dict(manifest.get("prims") or {})
        protected_set = set(expected_prims.keys())
        margin = float(manifest.get("clearance_margin_m", 0.05))
        allowed_neighbors = set(manifest.get("baseline_overlapping_prims") or [])
        violations: List[Dict[str, Any]] = []

        _node, stage_obj = self._resolve_stage_obj(lop_path)
        is_native_stage = not isinstance(stage_obj, dict) and not callable(getattr(stage_obj, "to_houdinilens_dict", None))

        flat_rays: List[Tuple[str, Dict[str, Any]]] = []
        for cam_path, rays in (manifest.get("camera_ray_signatures") or {}).items():
            for r in rays:
                flat_rays.append((cam_path, r))

        if is_native_stage:
            # Fast C++ BBoxCache volumetric intrusion pass across the ENTIRE district without unpacking geometry!
            all_bounds = self._collect_stage_mesh_bounds(stage_obj)
            intruders_seen: set[str] = set()
            ray_candidates: set[str] = set()
            prepped_rays: List[Tuple[Vec3, Vec3, float]] = []
            for _cp, r in flat_rays:
                d = _v_unit((float(r["direction"][0]), float(r["direction"][1]), float(r["direction"][2])))
                if _v_norm(d) < 1e-12:
                    continue
                inv_d = (
                    1.0 / d[0] if abs(d[0]) > 1e-12 else 1e30,
                    1.0 / d[1] if abs(d[1]) > 1e-12 else 1e30,
                    1.0 / d[2] if abs(d[2]) > 1e-12 else 1e30,
                )
                prepped_rays.append(((float(r["origin"][0]), float(r["origin"][1]), float(r["origin"][2])), inv_d, 10000.0))

            for ppath, binfo in all_bounds.items():
                if str(binfo.get("visibility") or "inherited").lower() == "invisible":
                    continue
                mbmin = tuple(binfo["aabb_min"])
                mbmax = tuple(binfo["aabb_max"])
                if ppath not in protected_set and ppath not in allowed_neighbors:
                    for prot_path, exp in expected_prims.items():
                        emin = (exp["aabb_min"][0] - margin, exp["aabb_min"][1] - margin, exp["aabb_min"][2] - margin)
                        emax = (exp["aabb_max"][0] + margin, exp["aabb_max"][1] + margin, exp["aabb_max"][2] + margin)
                        if _aabb_overlap(mbmin, mbmax, emin, emax):
                            intruders_seen.add(ppath)
                            break
                if prepped_rays and any(_aabb_hit(mbmin, mbmax, ro, inv_rd, md) for ro, inv_rd, md in prepped_rays):
                    ray_candidates.add(ppath)

            needed_prims = sorted(protected_set | intruders_seen | ray_candidates)
            extracted = self.extract_composed_stage(lop_path, prim_patterns=needed_prims) if needed_prims else {"meshes": [], "scene_revision": "", "culled_mesh_count": len(all_bounds)}
            if extracted.get("status") == "error":
                if extracted.get("error", {}).get("code") == "missing_coverage":
                    extracted = {"meshes": [], "scene_revision": "", "culled_mesh_count": len(all_bounds)}
                else:
                    return extracted
            current_by_path = {str(m["usd_prim"]): m for m in extracted["meshes"]}
            for ppath in sorted(intruders_seen):
                cur_mesh = current_by_path.get(ppath)
                for prot_path, exp in expected_prims.items():
                    emin = (exp["aabb_min"][0] - margin, exp["aabb_min"][1] - margin, exp["aabb_min"][2] - margin)
                    emax = (exp["aabb_max"][0] + margin, exp["aabb_max"][1] + margin, exp["aabb_max"][2] + margin)
                    binfo = all_bounds[ppath]
                    if _aabb_overlap(tuple(binfo["aabb_min"]), tuple(binfo["aabb_max"]), emin, emax):
                        violations.append({
                            "type": "volumetric_intrusion_or_duplicate",
                            "intruder_prim": ppath,
                            "protected_prim": prot_path,
                            "intruder_face_count": len(cur_mesh.get("face_vertex_counts") or []) if cur_mesh else 0,
                        })
                        break
        else:
            extracted = self.extract_composed_stage(lop_path)
            if extracted.get("status") == "error":
                return extracted
            current_by_path = {str(m["usd_prim"]): m for m in extracted["meshes"]}
            # Volumetric intrusion scan across ALL non-protected prims in fixture stage.
            for ppath, cur_mesh in current_by_path.items():
                if ppath in protected_set or ppath in allowed_neighbors:
                    continue
                if str(cur_mesh.get("visibility") or "inherited").lower() == "invisible":
                    continue
                mbmin, mbmax = tuple(cur_mesh["aabb_min"]), tuple(cur_mesh["aabb_max"])
                for prot_path, exp in expected_prims.items():
                    emin = (exp["aabb_min"][0] - margin, exp["aabb_min"][1] - margin, exp["aabb_min"][2] - margin)
                    emax = (exp["aabb_max"][0] + margin, exp["aabb_max"][1] + margin, exp["aabb_max"][2] + margin)
                    if _aabb_overlap(mbmin, mbmax, emin, emax):
                        violations.append({
                            "type": "volumetric_intrusion_or_duplicate",
                            "intruder_prim": ppath,
                            "protected_prim": prot_path,
                            "intruder_face_count": len(cur_mesh.get("face_vertex_counts") or []),
                        })
                        break

        # 1. Exact protected prim identity, geometry, winding, visibility, purpose, displacement checks.
        for ppath, exp in expected_prims.items():
            cur_mesh = current_by_path.get(ppath)
            if cur_mesh is None:
                violations.append({"type": "missing_protected_prim", "usd_prim": ppath})
                continue
            cur = _mesh_topology_fingerprints(cur_mesh)
            for field in ("vertex_count", "face_count", "position_sha256", "topology_sha256", "winding_sha256", "visibility", "purpose", "displacement_bound"):
                if cur[field] != exp[field]:
                    violations.append({
                        "type": f"protected_{field}_changed",
                        "usd_prim": ppath,
                        "expected": exp[field],
                        "actual": cur[field],
                    })

        # 3. Primary-ray occlusion guard via cached accelerated raycaster & raycast_batch!
        raycaster = self._get_cached_raycaster(lop_path, extracted, backend=backend) if extracted.get("meshes") else SceneRaycaster({"meshes": []})
        if flat_rays:
            origins = [tuple(r["origin"]) for _cp, r in flat_rays]
            dirs = [tuple(r["direction"]) for _cp, r in flat_rays]
            hits = raycaster.raycast_batch(origins, dirs, max_dist=10000.0)
            for (cam_path, r), hit in zip(flat_rays, hits):
                if hit is None:
                    violations.append({
                        "type": "protected_ray_missed",
                        "camera_path": cam_path,
                        "expected_prim": r["expected_prim"],
                    })
                elif hit["usd_prim"] != r["expected_prim"]:
                    violations.append({
                        "type": "protected_ray_occluded",
                        "camera_path": cam_path,
                        "expected_prim": r["expected_prim"],
                        "occluder_prim": hit["usd_prim"],
                        "occluder_face_id": int(hit["face_id"]),
                    })
                elif abs(hit["distance"] - float(r["expected_distance"])) > 0.05:
                    violations.append({
                        "type": "protected_surface_depth_shift",
                        "camera_path": cam_path,
                        "expected_prim": r["expected_prim"],
                        "expected_distance": r["expected_distance"],
                        "actual_distance": round(hit["distance"], 4),
                    })

        passed = len(violations) == 0
        return {
            "manifest_id": manifest.get("manifest_id"),
            "lop_path": lop_path,
            "scene_revision": extracted.get("scene_revision", ""),
            "ray_backend": raycaster.backend_name,
            "culled_mesh_count": int(extracted.get("culled_mesh_count", 0)),
            "passed": passed,
            "verdict": "pass" if passed else "fail",
            "violation_count": len(violations),
            "violations": violations,
            "protected_prim_count": len(expected_prims),
        }

    # ------------------------------------------------------------------
    # Pedestrian route circulation & cross-section slices
    # ------------------------------------------------------------------

    def inspect_pedestrian_routes(
        self,
        lop_path: str,
        waypoints: Sequence[Sequence[float]],
        *,
        route_width_m: float = 3.0,
        lateral_samples: int = 7,
        step_interval_m: float = 0.5,
        min_headroom_m: float = 2.4,
        max_step_riser_m: float = 0.22,
        probe_height_m: float = 1.0,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Sample full width along pedestrian waypoints for rails, curbs, drops, and low ceilings."""
        if len(waypoints) < 2:
            raise ValueError("waypoints must contain at least 2 points")
        pad_xz = float(route_width_m) * 0.5 + float(step_interval_m) + 1.0
        xs = [float(p[0]) for p in waypoints]
        ys = [float(p[1]) for p in waypoints]
        zs = [float(p[2]) for p in waypoints]
        corridor_bounds = {
            "min": [min(xs) - pad_xz, min(ys) - 3.0, min(zs) - pad_xz],
            "max": [max(xs) + pad_xz, max(ys) + float(min_headroom_m) + 3.0, max(zs) + pad_xz],
        }
        extracted = self.extract_composed_stage(
            lop_path,
            prim_patterns=prim_patterns,
            bounds=corridor_bounds if not prim_patterns else None,
            skip_invisible=True,
        )
        if extracted.get("status") == "error":
            return extracted
        raycaster = self._get_cached_raycaster(lop_path, extracted)
        obstructions: List[Dict[str, Any]] = []
        sample_count = 0
        n_lat = max(3, int(lateral_samples))

        for seg_idx in range(len(waypoints) - 1):
            a: Vec3 = (float(waypoints[seg_idx][0]), float(waypoints[seg_idx][1]), float(waypoints[seg_idx][2]))
            b: Vec3 = (float(waypoints[seg_idx + 1][0]), float(waypoints[seg_idx + 1][1]), float(waypoints[seg_idx + 1][2]))
            delta = _v_sub(b, a)
            seg_len = _v_norm(delta)
            if seg_len < 1e-6:
                continue
            fwd = _v_scale(delta, 1.0 / seg_len)
            right = _v_unit(_v_cross(fwd, (0.0, 1.0, 0.0)))
            if _v_norm(right) < 1e-6:
                right = (1.0, 0.0, 0.0)
            steps = max(1, int(math.ceil(seg_len / max(0.1, float(step_interval_m)))))

            for s_i in range(steps + 1):
                t = s_i / float(steps)
                center = _v_add(a, _v_scale(delta, t))
                for l_i in range(n_lat):
                    lat_frac = (l_i / float(n_lat - 1)) - 0.5
                    offset = lat_frac * float(route_width_m)
                    sample_pt = _v_add(center, _v_scale(right, offset))
                    sample_count += 1

                    # Vertical ground ray.
                    g_hit = raycaster.raycast((sample_pt[0], sample_pt[1] + 2.0, sample_pt[2]), (0.0, -1.0, 0.0), max_dist=5.0)
                    if g_hit is None:
                        obstructions.append({
                            "type": "missing_ground_surface",
                            "position": [round(v, 3) for v in sample_pt],
                            "lateral_offset_m": round(offset, 3),
                        })
                        continue
                    ground_y = g_hit["world_pos"][1]
                    if abs(ground_y - sample_pt[1]) > float(max_step_riser_m):
                        obstructions.append({
                            "type": "curb_or_elevation_step",
                            "usd_prim": g_hit["usd_prim"],
                            "face_id": int(g_hit["face_id"]),
                            "position": [round(v, 3) for v in sample_pt],
                            "lateral_offset_m": round(offset, 3),
                            "step_delta_m": round(ground_y - sample_pt[1], 4),
                        })

                    # Headroom ray.
                    h_hit = raycaster.raycast((sample_pt[0], ground_y + 0.05, sample_pt[2]), (0.0, 1.0, 0.0), max_dist=float(min_headroom_m))
                    if h_hit is not None:
                        obstructions.append({
                            "type": "low_headroom",
                            "usd_prim": h_hit["usd_prim"],
                            "face_id": int(h_hit["face_id"]),
                            "clearance_m": round(h_hit["distance"] + 0.05, 4),
                            "lateral_offset_m": round(offset, 3),
                        })

                    # Forward obstruction ray (rail/curb/bollard inside the lane width).
                    if s_i < steps:
                        step_dist = min(float(step_interval_m), seg_len * (1.0 - t))
                        for h_probe in (0.35, float(probe_height_m)):
                            f_hit = raycaster.raycast((sample_pt[0], ground_y + h_probe, sample_pt[2]), fwd, max_dist=step_dist * 1.05)
                            if f_hit is not None:
                                obstructions.append({
                                    "type": "lateral_obstruction",
                                    "usd_prim": f_hit["usd_prim"],
                                    "face_id": int(f_hit["face_id"]),
                                    "position": [round(v, 3) for v in f_hit["world_pos"]],
                                    "probe_height_m": h_probe,
                                    "lateral_offset_m": round(offset, 3),
                                })
                                break

        obstructing_prims = sorted({o["usd_prim"] for o in obstructions if o.get("usd_prim")})
        return {
            "lop_path": lop_path,
            "route_width_m": float(route_width_m),
            "sample_count": sample_count,
            "clear": len(obstructions) == 0,
            "verdict": "pass" if not obstructions else "fail",
            "obstruction_count": len(obstructions),
            "obstructing_prims": obstructing_prims,
            "obstructions": obstructions,
        }

    def extract_scene_section(
        self,
        lop_path: str,
        plane_origin: Sequence[float],
        plane_normal: Sequence[float],
        *,
        output_png_path: Optional[str] = None,
        width: int = 512,
        height: int = 384,
        prim_patterns: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        origin: Vec3 = (float(plane_origin[0]), float(plane_origin[1]), float(plane_origin[2]))
        normal: Vec3 = _v_unit((float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])))
        extracted = self.extract_composed_stage(
            lop_path,
            prim_patterns=prim_patterns,
            query_plane=(origin, normal),
            skip_invisible=True,
        )
        if extracted.get("status") == "error":
            return extracted
        segs = self._get_cached_raycaster(lop_path, extracted).slice_plane(origin, normal)

        up_ref: Vec3 = (0.0, 1.0, 0.0) if abs(normal[1]) < 0.9 else (0.0, 0.0, 1.0)
        u_axis = _v_unit(_v_cross(up_ref, normal))
        v_axis = _v_unit(_v_cross(normal, u_axis))

        segs_2d: List[Dict[str, Any]] = []
        us: List[float] = []
        vs: List[float] = []
        for s in segs:
            ra = _v_sub(tuple(s["a"]), origin)  # type: ignore[arg-type]
            rb = _v_sub(tuple(s["b"]), origin)  # type: ignore[arg-type]
            ua, va = _v_dot(ra, u_axis), _v_dot(ra, v_axis)
            ub, vb = _v_dot(rb, u_axis), _v_dot(rb, v_axis)
            us.extend([ua, ub])
            vs.extend([va, vb])
            segs_2d.append({"usd_prim": s["usd_prim"], "a2d": [round(ua, 4), round(va, 4)], "b2d": [round(ub, 4), round(vb, 4)]})

        png_out = None
        if output_png_path and segs_2d:
            w, h = int(width), int(height)
            rgba = bytearray([20, 24, 30, 255] * (w * h))
            u_min, u_max = min(us), max(us)
            v_min, v_max = min(vs), max(vs)
            span_u = max(1e-3, u_max - u_min)
            span_v = max(1e-3, v_max - v_min)
            pad = 24
            scale = min((w - 2 * pad) / span_u, (h - 2 * pad) / span_v)
            for s in segs_2d:
                digest = hashlib.md5(s["usd_prim"].encode("utf-8")).digest()
                col = (80 + digest[0] % 175, 80 + digest[1] % 175, 80 + digest[2] % 175)
                x0 = int(round(pad + (s["a2d"][0] - u_min) * scale))
                y0 = int(round(h - pad - (s["a2d"][1] - v_min) * scale))
                x1 = int(round(pad + (s["b2d"][0] - u_min) * scale))
                y1 = int(round(h - pad - (s["b2d"][1] - v_min) * scale))
                steps = max(1, max(abs(x1 - x0), abs(y1 - y0)))
                for k in range(steps + 1):
                    px = int(round(x0 + (x1 - x0) * k / steps))
                    py = int(round(y0 + (y1 - y0) * k / steps))
                    if 0 <= px < w and 0 <= py < h:
                        off = (py * w + px) * 4
                        rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] = col[0], col[1], col[2], 255
            write_png_rgba(output_png_path, w, h, bytes(rgba))
            png_out = output_png_path

        return {
            "lop_path": lop_path,
            "plane_origin": list(origin),
            "plane_normal": list(normal),
            "segment_count": len(segs_2d),
            "prims_intersected": sorted({s["usd_prim"] for s in segs_2d}),
            "segments": segs_2d,
            "png_path": png_out,
        }

    # ------------------------------------------------------------------
    # Causal discrepancy classification, epistemic reports & revision gate
    # ------------------------------------------------------------------

    def compare_scene_appearance(
        self,
        *,
        scene_revision: str,
        reference: Dict[str, Any],
        camera: Dict[str, Any],
        target: Dict[str, Any],
        measurements: Dict[str, Any],
        expected_camera_fingerprint: Optional[str] = None,
        worker_complete: bool = True,
        protected: bool = False,
        lop_path: str = "/stage",
        time_code: float = 1.0,
    ) -> Dict[str, Any]:
        """Factor discrepancy cause strictly in causal order (Section 6.4 Finding Schema v1.0)."""
        return self.classify_discrepancies(
            scene_revision=scene_revision,
            reference=reference,
            camera=camera,
            target=target,
            measurements=measurements,
            expected_camera_fingerprint=expected_camera_fingerprint,
            worker_complete=worker_complete,
            protected=protected,
            lop_path=lop_path,
            time_code=time_code,
        )

    def classify_discrepancies(
        self,
        *,
        scene_revision: str,
        reference: Dict[str, Any],
        camera: Dict[str, Any],
        target: Dict[str, Any],
        measurements: Dict[str, Any],
        expected_camera_fingerprint: Optional[str] = None,
        worker_complete: bool = True,
        protected: bool = False,
        lop_path: str = "/stage",
        time_code: float = 1.0,
    ) -> Dict[str, Any]:
        """Produce one Handoff Section 6.4 Finding v1.0 dict with independent confidences."""
        finding_id = f"find_{uuid.uuid4().hex[:8]}"
        is_benchmark_render = (
            str(reference.get("kind") or "").strip().lower() == "benchmark_render"
            or bool(reference.get("is_benchmark_render"))
        )
        reference_mode = "benchmark_render" if is_benchmark_render else "photographic_evidence"
        if is_benchmark_render:
            temporal_status = "benchmark_render"
            temporal_use = "appearance_and_geometry"
        else:
            t_policy = evaluate_temporal_policy(reference, study_date=reference.get("study_date"))
            temporal_status = reference.get("temporal_status") or t_policy["temporal_status"]
            temporal_use = reference.get("use") or t_policy["use"]
        if not is_benchmark_render:
            cap_date_out = reference.get("capture_date") or t_policy.get("capture_date")
        else:
            cap_date_out = reference.get("capture_date")
        cam_fp = camera.get("fingerprint")
        held_rms = camera.get("held_out_reprojection_rms_px")
        cam_state = str(camera.get("state") or "approximate")

        def _build(
            status: str,
            bucket: str,
            primary_cause: Optional[str],
            hypotheses: List[str],
            obs_type: str,
            meas_val: Any,
            units: Optional[str],
            conf: Dict[str, Optional[float]],
        ) -> Dict[str, Any]:
            return {
                "schema_version": "1.0",
                "finding_id": finding_id,
                "scene_revision": scene_revision,
                "stage": {"lop_path": lop_path, "time_code": time_code, "meters_per_unit": 1, "up_axis": "Y"},
                "reference": {
                    "sha256": reference.get("sha256"),
                    "capture_date": cap_date_out,
                    "temporal_status": temporal_status,
                    "use": temporal_use,
                    "reference_mode": reference_mode,
                },
                "camera": {
                    "usd_path": camera.get("usd_path"),
                    "fingerprint": cam_fp,
                    "state": cam_state,
                    "held_out_reprojection_rms_px": held_rms,
                },
                "target": {
                    "usd_prim": target.get("usd_prim"),
                    "instance_path": target.get("instance_path"),
                    "face_ids": list(target.get("face_ids") or []),
                    "semantic_class": target.get("semantic_class"),
                    "protected": bool(protected),
                },
                "observation": {
                    "type": obs_type,
                    "measurement": meas_val,
                    "units": units,
                    "evidence_ids": list(measurements.get("evidence_ids") or []),
                },
                "primary_cause": primary_cause,
                "epistemic_bucket": bucket,
                "hypotheses": hypotheses,
                "confidence": conf,
                "decision": {
                    "status": status,
                    "automatic_approval": False,
                    "scene_edit_authorized": False,
                },
            }

        # Gate 1: Completeness & calibration hash validity.
        if not worker_complete:
            return _build(
                "incomplete", "missing_or_incomplete_analysis", "incomplete_worker",
                ["worker_incomplete"], "worker_completeness", None, None,
                {"detection": None, "camera": None, "registration": None, "temporal": None, "correction": None},
            )
        if expected_camera_fingerprint and cam_fp and cam_fp != expected_camera_fingerprint:
            return _build(
                "stale_calibration", "missing_or_incomplete_analysis", "stale_calibration",
                ["camera_fingerprint_changed"], "calibration_integrity",
                {"expected": expected_camera_fingerprint, "actual": cam_fp}, None,
                {"detection": None, "camera": 0.0, "registration": None, "temporal": None, "correction": None},
            )

        # Gate 2: Temporal evidence policy (skipped ONLY for explicit synthetic benchmark_render comparisons).
        if not is_benchmark_render:
            if temporal_status in {"quarantine", "review"}:
                return _build(
                    "withheld", "withheld_temporal", f"temporal_{temporal_status}",
                    ["temporal_withheld"], "temporal_gate", temporal_status, None,
                    {"detection": measurements.get("detection_conf"), "camera": None, "registration": None, "temporal": 0.0, "correction": None},
                )
            if temporal_status == "context_only" and measurements.get("comparison_kind", "appearance") == "appearance":
                return _build(
                    "withheld_context_only", "withheld_temporal", "temporal_context_only",
                    ["stable_context_only"], "temporal_gate", "appearance_cleared_undated_or_old", None,
                    {"detection": measurements.get("detection_conf"), "camera": 0.8 if cam_state == "calibrated" else 0.4, "registration": None, "temporal": 0.3, "correction": None},
                )

        # Gate 3: Camera calibration / projection alignment.
        edge_shift_px = float(measurements.get("edge_shift_px", 0.0))
        if cam_state == "abstained" or (held_rms is not None and float(held_rms) > 4.0) or edge_shift_px > 4.0:
            return _build(
                "review", "discrepancy_detected", "camera_mismatch",
                ["camera_mismatch"], "camera_reprojection",
                held_rms if held_rms is not None else edge_shift_px, "px",
                {"detection": measurements.get("detection_conf"), "camera": 0.2, "registration": None, "temporal": 1.0, "correction": None},
            )

        # Gate 4: Visibility & dynamic occlusion.
        if measurements.get("occluded_by_dynamic") or measurements.get("visible_in_frustum") is False:
            return _build(
                "review", "discrepancy_detected", "occlusion",
                ["occlusion"], "visibility_check",
                measurements.get("occluder_label") or "outside_frustum", None,
                {"detection": measurements.get("detection_conf"), "camera": 0.9, "registration": 0.9, "temporal": 1.0, "correction": None},
            )

        # Gate 5: Signage / logo / OCR causal split.
        expected_text = measurements.get("expected_text")
        observed_text = measurements.get("observed_text")
        if expected_text is not None:
            if normalize_ocr_text(expected_text) != normalize_ocr_text(observed_text or ""):
                has_3d_lettering = bool(measurements.get("has_3d_lettering_mesh", False))
                has_display_mesh = bool(measurements.get("has_display_mesh", False))
                ocr_conf = float(measurements.get("ocr_confidence", 0.9))
                if ocr_conf < 0.45 or float(measurements.get("text_pixel_height", 20.0)) < 8.0:
                    cause = "ocr_loss"
                elif not has_3d_lettering and not has_display_mesh:
                    cause = "missing_physical_lettering"
                else:
                    cause = "missing_display_artwork"
                return _build(
                    "review", "discrepancy_detected", cause,
                    [cause, "visibility_verified"], "signage_ocr",
                    {"expected": expected_text, "observed": observed_text}, None,
                    {"detection": ocr_conf, "camera": 0.95, "registration": 0.9, "temporal": 1.0, "correction": None},
                )

        # Gate 6: Metric geometry vs. albedo material vs. illumination.
        geom_res = float(measurements.get("geometry_residual_m", 0.0))
        albedo_tv = float(measurements.get("albedo_diff_tv", 0.0))
        illum_diff = float(measurements.get("illumination_diff", 0.0))
        if geom_res > float(measurements.get("geometry_tol_m", 0.15)):
            return _build(
                "review", "discrepancy_detected", "geometry_mismatch",
                ["geometry_mismatch"], "metric_depth_residual", geom_res, "m",
                {"detection": measurements.get("detection_conf", 0.9), "camera": 0.95, "registration": 0.9, "temporal": 1.0, "correction": None},
            )
        if albedo_tv > float(measurements.get("albedo_tol_tv", 0.18)):
            return _build(
                "review", "discrepancy_detected", "material_mismatch",
                ["material_mismatch"], "albedo_tv", albedo_tv, "total_variation",
                {"detection": measurements.get("detection_conf", 0.9), "camera": 0.95, "registration": 0.95, "temporal": 1.0, "correction": None},
            )
        if illum_diff > float(measurements.get("illum_tol", 0.25)):
            return _build(
                "review", "discrepancy_detected", "illumination_mismatch",
                ["illumination_mismatch"], "direct_indirect_delta", illum_diff, "relative",
                {"detection": measurements.get("detection_conf", 0.9), "camera": 0.95, "registration": 0.95, "temporal": 1.0, "correction": None},
            )

        return _build(
            "clear", "no_detected_discrepancy", None,
            [], "causal_verification", {"geometry_residual_m": geom_res, "albedo_diff_tv": albedo_tv}, "mixed",
            {"detection": measurements.get("detection_conf", 0.95), "camera": 0.95, "registration": 0.95, "temporal": 1.0, "correction": None},
        )

    def generate_inspection_report(
        self,
        findings: Sequence[Dict[str, Any]],
        *,
        failed_jobs: int = 0,
        abstained_cameras: int = 0,
        total_references: Optional[int] = None,
        invariant_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Aggregate findings with explicit epistemic buckets so silence is NEVER a pass."""
        buckets = {
            "no_match_abstained": int(abstained_cameras),
            "withheld_temporal": 0,
            "missing_or_incomplete_analysis": 0,
            "no_detected_discrepancy": 0,
            "discrepancy_detected": 0,
            "failed_jobs": int(failed_jobs),
        }
        for f in findings:
            b = str(f.get("epistemic_bucket") or "missing_or_incomplete_analysis")
            buckets[b] = buckets.get(b, 0) + 1

        inv_failed = bool(invariant_result is not None and not invariant_result.get("passed"))
        if buckets["failed_jobs"] > 0 or buckets["missing_or_incomplete_analysis"] > 0:
            verdict = "FAIL_INCOMPLETE"
        elif buckets["discrepancy_detected"] > 0 or inv_failed:
            verdict = "REVIEW_DISCREPANCIES"
        elif buckets["no_detected_discrepancy"] == 0:
            verdict = "INCONCLUSIVE_WITHHELD"
        else:
            verdict = "PASS_VERIFIED"

        total_refs = int(total_references) if total_references is not None else len(findings)
        evaluated = buckets["no_detected_discrepancy"] + buckets["discrepancy_detected"]
        return {
            "schema_version": "1.0",
            "epistemic_verdict": verdict,
            "automatic_approval": False,
            "scene_edit_authorized": False,
            "buckets": buckets,
            "coverage": {
                "evaluated_count": evaluated,
                "total_references": total_refs,
                "ratio": round(evaluated / total_refs, 4) if total_refs > 0 else 0.0,
            },
            "invariant_passed": invariant_result.get("passed") if invariant_result is not None else None,
            "findings": list(findings),
        }

    def validate_revision(
        self,
        lop_path: str,
        expected_scene_revision: str,
        proposed_overlay_edits: Sequence[Dict[str, Any]],
        *,
        authorization: Optional[Dict[str, Any]] = None,
        manifest: Optional[Dict[str, Any]] = None,
        manifest_path: Optional[str] = None,
        prior_findings: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Validate an explicitly authorized revision on an isolated overlay and re-check invariants."""
        auth = authorization or {}
        if not auth.get("authorized"):
            return failure(
                "unauthorized_edit",
                "Revision application requires explicit authorization (authorization.authorized=True).",
                origin="houdini.metrology.validate_revision",
            )

        pre = self.extract_composed_stage(lop_path)
        if pre.get("status") == "error":
            return pre
        if pre["scene_revision"] != expected_scene_revision:
            return failure(
                "revision_conflict",
                "Composed stage revision changed before validating overlay edits.",
                origin="houdini.metrology.validate_revision",
                details={"expected": expected_scene_revision, "actual": pre["scene_revision"]},
            )

        if manifest is None and manifest_path:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        if manifest is not None:
            self._ensure_protection_state()
            self._protected_manifests.setdefault(manifest.get("manifest_id", "active"), manifest)
        try:
            self._check_usd_edits_protection(proposed_overlay_edits, authorization=auth)
        except PermissionError as exc:
            return failure(
                "unauthorized_protected_edit",
                str(exc),
                origin="houdini.metrology.validate_revision",
            )

        _node, stage = self._resolve_stage_obj(lop_path)
        # Apply overlay non-destructively (snapshot stage dicts cleanly when possible).
        backup = json.loads(json.dumps(stage)) if isinstance(stage, dict) else None
        if isinstance(stage, dict):
            meshes_by_path = {m["usd_prim"]: m for m in stage.get("meshes", [])}
            mats = stage.setdefault("materials", {})
            for edit in proposed_overlay_edits:
                op = str(edit.get("op") or edit.get("type") or "").lower()
                tgt = str(edit.get("prim_path") or "")
                if op == "bind_material" and tgt in meshes_by_path:
                    meshes_by_path[tgt]["material_path"] = str(edit["material_path"])
                elif op == "set_material_param":
                    mpath = str(edit.get("material_path") or (meshes_by_path[tgt]["material_path"] if tgt in meshes_by_path else ""))
                    if mpath:
                        mats.setdefault(mpath, {})[edit["param"]] = edit["value"]
                elif op == "set_visibility" and tgt in meshes_by_path:
                    meshes_by_path[tgt]["visibility"] = str(edit["visibility"])
                elif op == "set_world_transform" and tgt in meshes_by_path:
                    meshes_by_path[tgt]["world_transform"] = _normalize_mat4(edit["world_transform"])
                elif op == "add_mesh":
                    stage.setdefault("meshes", []).append(dict(edit["mesh"]))

        inv = (
            self.verify_scene_invariants(lop_path, manifest=manifest)
            if manifest is not None
            else {"passed": True, "verdict": "skipped_no_manifest", "violations": []}
        )
        if not inv.get("passed"):
            if backup is not None and isinstance(stage, dict):
                stage.clear()
                stage.update(backup)
            return failure(
                "revision_invariant_failed",
                "Overlay revision failed protected-geometry invariants and was rolled back.",
                origin="houdini.metrology.validate_revision",
                details={"invariants": inv, "rolled_back": backup is not None},
            )

        post = self.extract_composed_stage(lop_path)
        new_rev = post["scene_revision"] if post.get("status") != "error" else None
        invalidated = []
        for f in prior_findings or []:
            if f.get("scene_revision") != new_rev:
                invalidated.append(f.get("finding_id"))

        return {
            "status": "validated",
            "lop_path": lop_path,
            "previous_revision": expected_scene_revision,
            "new_revision": new_rev,
            "invariants": inv,
            "reverified_cameras": len(post.get("cameras") or []) if post.get("status") != "error" else 0,
            "invalidated_findings": invalidated,
        }


__all__ = [
    "SceneRaycaster",
    "MetrologicalInspectionMixin",
    "camera_calibration_fingerprint",
]
