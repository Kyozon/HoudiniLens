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

import fnmatch
import hashlib
import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    albedo: Vec3
    emission: Vec3
    prim_id: int
    instance_id: int
    material_id: int
    is_lettering: bool = False


class _BVHNode:
    __slots__ = ("bmin", "bmax", "left", "right", "tris")

    def __init__(self, bmin: Vec3, bmax: Vec3, left: Optional["_BVHNode"] = None, right: Optional["_BVHNode"] = None, tris: Optional[List[_Tri]] = None):
        self.bmin = bmin
        self.bmax = bmax
        self.left = left
        self.right = right
        self.tris = tris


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


def _tri_hit(tri: _Tri, origin: Vec3, direction: Vec3, max_t: float) -> Optional[Tuple[float, float, float]]:
    """Möller-Trumbore ray-triangle intersection returning ``(t, u, v)``."""
    e1 = _v_sub(tri.v1, tri.v0)
    e2 = _v_sub(tri.v2, tri.v0)
    h = _v_cross(direction, e2)
    det = _v_dot(e1, h)
    if -1e-9 < det < 1e-9:
        return None
    inv_det = 1.0 / det
    s = _v_sub(origin, tri.v0)
    u = inv_det * _v_dot(s, h)
    if u < 0.0 or u > 1.0:
        return None
    q = _v_cross(s, e1)
    v = inv_det * _v_dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return None
    t = inv_det * _v_dot(e2, q)
    if 1e-5 < t < max_t:
        return (t, u, v)
    return None


def _aabb_overlap(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool:
    return (
        a_min[0] <= b_max[0] and a_max[0] >= b_min[0]
        and a_min[1] <= b_max[1] and a_max[1] >= b_min[1]
        and a_min[2] <= b_max[2] and a_max[2] >= b_min[2]
    )


class SceneRaycaster:
    """Median-split AABB BVH raycaster over composed USD world triangles."""

    def __init__(self, stage_data: Dict[str, Any]) -> None:
        self.triangles: List[_Tri] = []
        self.prim_id_to_path: Dict[int, str] = {0: ""}
        self.instance_id_to_path: Dict[int, str] = {0: ""}
        self.material_id_to_path: Dict[int, str] = {0: ""}
        prim_to_id: Dict[str, int] = {}
        inst_to_id: Dict[str, int] = {}
        mat_to_id: Dict[str, int] = {}
        materials = dict(stage_data.get("materials") or {})

        for mesh in stage_data.get("meshes") or []:
            if str(mesh.get("visibility") or "inherited").lower() == "invisible":
                continue
            usd_prim = str(mesh["usd_prim"])
            inst_path = str(mesh.get("instance_path") or usd_prim)
            mat_path = str(mesh.get("material_path") or "")
            if usd_prim not in prim_to_id:
                pid = len(prim_to_id) + 1
                prim_to_id[usd_prim] = pid
                self.prim_id_to_path[pid] = usd_prim
            if inst_path not in inst_to_id:
                iid = len(inst_to_id) + 1
                inst_to_id[inst_path] = iid
                self.instance_id_to_path[iid] = inst_path
            if mat_path not in mat_to_id:
                mid = len(mat_to_id) + 1
                mat_to_id[mat_path] = mid
                self.material_id_to_path[mid] = mat_path

            mat_info = dict(materials.get(mat_path) or mesh.get("material") or {})
            alb_raw = mat_info.get("albedo") or mesh.get("albedo") or [0.7, 0.7, 0.7]
            emi_raw = mat_info.get("emission") or mesh.get("emission") or [0.0, 0.0, 0.0]
            albedo: Vec3 = (float(alb_raw[0]), float(alb_raw[1]), float(alb_raw[2]))
            emission: Vec3 = (float(emi_raw[0]), float(emi_raw[1]), float(emi_raw[2]))
            is_lettering = bool(mesh.get("is_lettering", False))

            world_pts: List[Vec3] = [
                (float(p[0]), float(p[1]), float(p[2])) for p in mesh["world_points"]
            ]
            counts = list(mesh.get("face_vertex_counts") or [])
            indices = list(mesh.get("face_vertex_indices") or [])
            cursor = 0
            for face_id, cnt in enumerate(counts):
                face_idx = indices[cursor:cursor + cnt]
                cursor += cnt
                if len(face_idx) < 3:
                    continue
                p0 = world_pts[face_idx[0]]
                for k in range(1, len(face_idx) - 1):
                    p1 = world_pts[face_idx[k]]
                    p2 = world_pts[face_idx[k + 1]]
                    nrm = _v_unit(_v_cross(_v_sub(p1, p0), _v_sub(p2, p0)))
                    bmin = (min(p0[0], p1[0], p2[0]), min(p0[1], p1[1], p2[1]), min(p0[2], p1[2], p2[2]))
                    bmax = (max(p0[0], p1[0], p2[0]), max(p0[1], p1[1], p2[1]), max(p0[2], p1[2], p2[2]))
                    cent = ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0)
                    self.triangles.append(_Tri(
                        index=len(self.triangles),
                        v0=p0, v1=p1, v2=p2,
                        normal=nrm,
                        aabb_min=bmin, aabb_max=bmax,
                        centroid=cent,
                        usd_prim=usd_prim,
                        instance_path=inst_path,
                        face_id=face_id,
                        material_path=mat_path,
                        albedo=albedo,
                        emission=emission,
                        prim_id=prim_to_id[usd_prim],
                        instance_id=inst_to_id[inst_path],
                        material_id=mat_to_id[mat_path],
                        is_lettering=is_lettering,
                    ))

        self.root: Optional[_BVHNode] = self._build(list(self.triangles)) if self.triangles else None

    def _build(self, tris: List[_Tri], depth: int = 0) -> _BVHNode:
        bmin = (
            min(t.aabb_min[0] for t in tris),
            min(t.aabb_min[1] for t in tris),
            min(t.aabb_min[2] for t in tris),
        )
        bmax = (
            max(t.aabb_max[0] for t in tris),
            max(t.aabb_max[1] for t in tris),
            max(t.aabb_max[2] for t in tris),
        )
        if len(tris) <= 8 or depth >= 20:
            return _BVHNode(bmin, bmax, tris=tris)
        ext = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
        axis = max(range(3), key=lambda a: ext[a])
        tris.sort(key=lambda t: t.centroid[axis])
        mid = len(tris) // 2
        return _BVHNode(
            bmin, bmax,
            left=self._build(tris[:mid], depth + 1),
            right=self._build(tris[mid:], depth + 1),
        )

    def raycast(
        self,
        origin: Vec3,
        direction: Vec3,
        max_dist: float = 1e9,
        ignore_prims: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.root is None:
            return None
        d = _v_unit(direction)
        if _v_norm(d) < 1e-12:
            return None
        inv_dir = (
            1.0 / d[0] if abs(d[0]) > 1e-12 else 1e30,
            1.0 / d[1] if abs(d[1]) > 1e-12 else 1e30,
            1.0 / d[2] if abs(d[2]) > 1e-12 else 1e30,
        )
        ignored = set(ignore_prims or [])
        best_t = float(max_dist)
        best_hit: Optional[Tuple[_Tri, float, float]] = None

        stack = [self.root]
        while stack:
            node = stack.pop()
            if not _aabb_hit(node.bmin, node.bmax, origin, inv_dir, best_t):
                continue
            if node.tris is not None:
                for tri in node.tris:
                    if ignored and tri.usd_prim in ignored:
                        continue
                    hit = _tri_hit(tri, origin, d, best_t)
                    if hit is not None:
                        best_t = hit[0]
                        best_hit = (tri, hit[1], hit[2])
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)

        if best_hit is None:
            return None
        tri, u, v = best_hit
        pos = _v_add(origin, _v_scale(d, best_t))
        nrm = tri.normal
        if _v_dot(nrm, d) > 0:
            nrm = _v_scale(nrm, -1.0)
        return {
            "distance": best_t,
            "world_pos": [pos[0], pos[1], pos[2]],
            "world_normal": [nrm[0], nrm[1], nrm[2]],
            "barycentrics": [1.0 - u - v, u, v],
            "usd_prim": tri.usd_prim,
            "instance_path": tri.instance_path,
            "face_id": tri.face_id,
            "material_path": tri.material_path,
            "triangle_index": tri.index,
            "prim_id": tri.prim_id,
            "instance_id": tri.instance_id,
            "material_id": tri.material_id,
            "albedo": list(tri.albedo),
            "emission": list(tri.emission),
            "is_lettering": tri.is_lettering,
        }

    def closest_surface_distance(self, point: Vec3) -> Tuple[float, Optional[_Tri]]:
        """Compute exact point-to-triangle distance to the nearest mesh triangle."""
        best_d2 = float("inf")
        best_tri: Optional[_Tri] = None
        for tri in self.triangles:
            # Fast AABB lower-bound reject.
            dx = max(tri.aabb_min[0] - point[0], 0.0, point[0] - tri.aabb_max[0])
            dy = max(tri.aabb_min[1] - point[1], 0.0, point[1] - tri.aabb_max[1])
            dz = max(tri.aabb_min[2] - point[2], 0.0, point[2] - tri.aabb_max[2])
            if dx * dx + dy * dy + dz * dz >= best_d2:
                continue
            d2 = _point_tri_dist2(point, tri.v0, tri.v1, tri.v2)
            if d2 < best_d2:
                best_d2 = d2
                best_tri = tri
        return math.sqrt(best_d2) if best_tri is not None else float("inf"), best_tri

    def slice_plane(self, plane_origin: Vec3, plane_normal: Vec3) -> List[Dict[str, Any]]:
        """Intersect all stage triangles with a plane and return segments per ``usd_prim``."""
        n = _v_unit(plane_normal)
        if _v_norm(n) < 1e-10:
            raise ValueError("plane_normal must be non-zero")
        d0 = _v_dot(n, plane_origin)
        segments: List[Dict[str, Any]] = []
        for tri in self.triangles:
            verts = (tri.v0, tri.v1, tri.v2)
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
                        "usd_prim": tri.usd_prim,
                        "face_id": tri.face_id,
                        "a": [a[0], a[1], a[2]],
                        "b": [b[0], b[1], b[2]],
                    })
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

    def _extract_raw_stage_dict(self, stage: Any, time_code: Optional[float] = None) -> Dict[str, Any]:
        """Support both real ``pxr.Usd.Stage`` and structured Python stage fixtures."""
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
        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        up_axis = str(UsdGeom.GetStageUpAxis(stage))
        root_layer = stage.GetRootLayer()
        layer_hashes: Dict[str, str] = {}
        for lyr in stage.GetLayerStack():
            ident = str(lyr.identifier)
            try:
                content = lyr.ExportToString() if callable(getattr(lyr, "ExportToString", None)) else ""
                layer_hashes[ident] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            except Exception:
                layer_hashes[ident] = ""

        meshes: List[Dict[str, Any]] = []
        cameras: List[Dict[str, Any]] = []
        materials: Dict[str, Dict[str, Any]] = {}
        for prim in stage.Traverse():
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
                mesh = UsdGeom.Mesh(prim)
                pts = list(mesh.GetPointsAttr().Get(tc) or [])
                counts = list(mesh.GetFaceVertexCountsAttr().Get(tc) or [])
                indices = list(mesh.GetFaceVertexIndicesAttr().Get(tc) or [])
                gf_m = xform_cache.GetLocalToWorldTransform(prim)
                wt = [[float(gf_m[c][r]) for c in range(4)] for r in range(4)]
                wpts = [_mat4_point(wt, (float(p[0]), float(p[1]), float(p[2]))) for p in pts]
                vis = str(mesh.ComputeVisibility(tc))
                purp = str(mesh.ComputePurpose())
                binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                mat_path = str(binding.GetPath()) if binding else ""
                if mat_path and mat_path not in materials:
                    materials[mat_path] = {"albedo": [0.7, 0.7, 0.7], "emission": [0.0, 0.0, 0.0]}
                authored = str(prim.GetPrimStack()[0].layer.identifier) if prim.GetPrimStack() else str(root_layer.identifier)
                meshes.append({
                    "usd_prim": ppath,
                    "points": [[float(p[0]), float(p[1]), float(p[2])] for p in pts],
                    "world_points": [[p[0], p[1], p[2]] for p in wpts],
                    "face_vertex_counts": [int(c) for c in counts],
                    "face_vertex_indices": [int(i) for i in indices],
                    "world_transform": wt,
                    "visibility": vis,
                    "purpose": purp,
                    "material_path": mat_path,
                    "authored_layer": authored,
                    "prototype_path": str(prim.GetPrototype().GetPath()) if prim.IsInstanceProxy() else None,
                    "instance_path": ppath if prim.IsInstanceProxy() else None,
                })
        return {
            "meters_per_unit": meters_per_unit,
            "up_axis": up_axis,
            "time_code": time_code if time_code is not None else 1.0,
            "layer_hashes": layer_hashes,
            "meshes": meshes,
            "cameras": cameras,
            "materials": materials,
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
    ) -> Dict[str, Any]:
        """Extract composed USD meshes/cameras with strict empty-coverage and double-frame guards."""
        _node, stage = self._resolve_stage_obj(lop_path)
        raw = self._extract_raw_stage_dict(stage, time_code=time_code)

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

        patterns = list(prim_patterns) if prim_patterns else ["/*"]
        allowed_purposes = {str(p).lower() for p in purposes} if purposes else None
        allowed_collections = set(collections) if collections else None
        total_meshes = len(raw.get("meshes") or [])
        filtered_meshes: List[Dict[str, Any]] = []

        for mesh in raw.get("meshes") or []:
            ppath = str(mesh["usd_prim"])
            if not _match_prim_patterns(ppath, patterns):
                continue
            if not include_instances and (mesh.get("prototype_path") or mesh.get("instance_index") is not None):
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

        rev_payload = {
            "meters_per_unit": float(raw.get("meters_per_unit", 1.0)),
            "up_axis": str(raw.get("up_axis", "Y")),
            "time_code": float(raw.get("time_code", 1.0)),
            "layer_hashes": dict(raw.get("layer_hashes") or {}),
            "meshes": [_mesh_topology_fingerprints(m) for m in filtered_meshes],
            "materials": dict(raw.get("materials") or {}),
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
            "meshes": filtered_meshes,
            "cameras": cameras,
            "materials": dict(raw.get("materials") or {}),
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
    ) -> Dict[str, Any]:
        """Render synchronized linear multi-channel EXR AOVs + sRGB PNG + lookup table."""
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

        raycaster = SceneRaycaster(extracted)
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
            "Emission.R": [0.0] * n, "Emission.G": [0.0] * n, "Emission.B": [0.0] * n,
            "depth.Z": [0.0] * n,
            "P.x": [0.0] * n, "P.y": [0.0] * n, "P.z": [0.0] * n,
            "N.x": [0.0] * n, "N.y": [0.0] * n, "N.z": [0.0] * n,
            "PrimID": [0] * n, "InstanceID": [0] * n, "MaterialID": [0] * n, "FaceID": [0] * n,
        }
        rgba = bytearray(n * 4)

        for y in range(h):
            for x in range(w):
                idx = y * w + x
                xn = (x + 0.5 - w * 0.5) / focal_px
                yn = -(y + 0.5 - h * 0.5) / focal_px
                d_world = _v_unit(_mat3_vec(rot, (xn, yn, -1.0)))
                hit = raycaster.raycast(eye, d_world, max_dist=10000.0)
                if hit is None:
                    # Background alpha 0
                    continue
                nrm = tuple(hit["world_normal"])
                ndotl = max(0.0, _v_dot(nrm, ldir))
                lit = (0.18 + 0.82 * ndotl) * float(light_intensity)
                alb = hit["albedo"]
                emi = hit["emission"]
                br = alb[0] * lit + emi[0]
                bg = alb[1] * lit + emi[1]
                bb = alb[2] * lit + emi[2]

                ch["R"][idx], ch["G"][idx], ch["B"][idx], ch["A"][idx] = br, bg, bb, 1.0
                ch["Clay.R"][idx] = ch["Clay.G"][idx] = ch["Clay.B"][idx] = 0.65 * lit
                ch["Albedo.R"][idx], ch["Albedo.G"][idx], ch["Albedo.B"][idx] = alb[0], alb[1], alb[2]
                ch["DirectLight.R"][idx] = ch["DirectLight.G"][idx] = ch["DirectLight.B"][idx] = lit
                ch["Emission.R"][idx], ch["Emission.G"][idx], ch["Emission.B"][idx] = emi[0], emi[1], emi[2]
                ch["depth.Z"][idx] = float(hit["distance"])
                ch["P.x"][idx], ch["P.y"][idx], ch["P.z"][idx] = hit["world_pos"]
                ch["N.x"][idx], ch["N.y"][idx], ch["N.z"][idx] = nrm
                ch["PrimID"][idx] = int(hit["prim_id"])
                ch["InstanceID"][idx] = int(hit["instance_id"])
                ch["MaterialID"][idx] = int(hit["material_id"])
                ch["FaceID"][idx] = int(hit["face_id"])

                off = idx * 4
                rgba[off] = max(0, min(255, int(round((max(0.0, min(1.0, br)) ** (1.0 / 2.2)) * 255.0))))
                rgba[off + 1] = max(0, min(255, int(round((max(0.0, min(1.0, bg)) ** (1.0 / 2.2)) * 255.0))))
                rgba[off + 2] = max(0, min(255, int(round((max(0.0, min(1.0, bb)) ** (1.0 / 2.2)) * 255.0))))
                rgba[off + 3] = 255

        out_dir = output_dir or tempfile.mkdtemp(prefix="houdinilens_inspect_")
        os.makedirs(out_dir, exist_ok=True)
        exr_path = os.path.join(out_dir, "inspection_passes.exr")
        png_path = os.path.join(out_dir, "beauty_preview.png")
        lut_path = os.path.join(out_dir, "id_lookup_table.json")

        lookup_table = {
            "scene_revision": extracted["scene_revision"],
            "camera_path": camera_path,
            "camera_fingerprint": cam["fingerprint"],
            "time_code": extracted["time_code"],
            "display_transform": display_transform,
            "prim_id_to_path": {str(k): v for k, v in raycaster.prim_id_to_path.items()},
            "instance_id_to_path": {str(k): v for k, v in raycaster.instance_id_to_path.items()},
            "material_id_to_path": {str(k): v for k, v in raycaster.material_id_to_path.items()},
        }
        channel_types = {
            "R": HALF, "G": HALF, "B": HALF, "A": HALF,
            "Clay.R": HALF, "Clay.G": HALF, "Clay.B": HALF,
            "Albedo.R": HALF, "Albedo.G": HALF, "Albedo.B": HALF,
            "DirectLight.R": HALF, "DirectLight.G": HALF, "DirectLight.B": HALF,
            "Emission.R": HALF, "Emission.G": HALF, "Emission.B": HALF,
            "depth.Z": FLOAT,
            "P.x": FLOAT, "P.y": FLOAT, "P.z": FLOAT,
            "N.x": FLOAT, "N.y": FLOAT, "N.z": FLOAT,
            "PrimID": UINT, "InstanceID": UINT, "MaterialID": UINT, "FaceID": UINT,
        }
        write_exr_channels(exr_path, w, h, ch, channel_types=channel_types, compression="zips", metadata=lookup_table)
        write_png_rgba(png_path, w, h, bytes(rgba))
        with open(lut_path, "w", encoding="utf-8") as fh:
            json.dump(lookup_table, fh, indent=2)

        render_digest = sha256_file(png_path)
        return {
            "lop_path": lop_path,
            "camera_path": camera_path,
            "camera_fingerprint": cam["fingerprint"],
            "render_digest": render_digest,
            "scene_revision": extracted["scene_revision"],
            "display_transform": display_transform,
            "resolution": [w, h],
            "exr_path": exr_path,
            "png_path": png_path,
            "lookup_table_path": lut_path,
            "id_lookup_table": lookup_table,
            "channels": sorted(ch.keys()),
        }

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
    ) -> Dict[str, Any]:
        """Resolve a 2D pixel ``(x, y)`` to 3D world pos, normal, USD prim, instance, and face_id."""
        if inspection_exr_path:
            exr = read_exr_channels(
                inspection_exr_path,
                channel_names=["A", "depth.Z", "P.x", "P.y", "P.z", "N.x", "N.y", "N.z", "PrimID", "InstanceID", "MaterialID", "FaceID"],
            )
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
            iid = int(ch["InstanceID"][idx])
            mid = int(ch["MaterialID"][idx])
            return {
                "hit": True,
                "pixel": [int(x), int(y)],
                "distance": round(float(ch["depth.Z"][idx]), 5),
                "world_pos": [round(float(ch["P.x"][idx]), 5), round(float(ch["P.y"][idx]), 5), round(float(ch["P.z"][idx]), 5)],
                "world_normal": [round(float(ch["N.x"][idx]), 5), round(float(ch["N.y"][idx]), 5), round(float(ch["N.z"][idx]), 5)],
                "usd_prim": prim_map.get(str(pid), ""),
                "instance_path": inst_map.get(str(iid), ""),
                "material_path": mat_map.get(str(mid), ""),
                "face_id": int(ch["FaceID"][idx]),
                "source": "inspection_exr",
            }

        if not lop_path or not camera_path:
            raise ValueError("Provide either inspection_exr_path or both lop_path and camera_path")
        extracted = self.extract_composed_stage(lop_path)
        if extracted.get("status") == "error":
            return extracted
        cam = next((c for c in extracted["cameras"] if c["usd_path"] == camera_path), None)
        if cam is None:
            raise ValueError(f"Camera not found: {camera_path}")
        w = int(width or 128)
        h = int(height or 72)
        wt = _normalize_mat4(cam["world_transform"])
        eye = (wt[0][3], wt[1][3], wt[2][3])
        rot = [[wt[i][j] for j in range(3)] for i in range(3)]
        focal_px = _camera_focal_px(cam, w)
        xn = (float(x) + 0.5 - w * 0.5) / focal_px
        yn = -(float(y) + 0.5 - h * 0.5) / focal_px
        d_world = _v_unit(_mat3_vec(rot, (xn, yn, -1.0)))
        hit = SceneRaycaster(extracted).raycast(eye, d_world, max_dist=10000.0)
        if hit is None:
            return {"hit": False, "pixel": [int(x), int(y)], "source": "live_raycast"}
        return {
            "hit": True,
            "pixel": [int(x), int(y)],
            "distance": round(hit["distance"], 5),
            "world_pos": [round(v, 5) for v in hit["world_pos"]],
            "world_normal": [round(v, 5) for v in hit["world_normal"]],
            "usd_prim": hit["usd_prim"],
            "instance_path": hit["instance_path"],
            "material_path": hit["material_path"],
            "face_id": int(hit["face_id"]),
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
                is_material_only = op in {"bind_material", "set_material_param", "material_override"}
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

        extracted = self.extract_composed_stage(lop_path)
        if extracted.get("status") == "error":
            return extracted
        current_by_path = {str(m["usd_prim"]): m for m in extracted["meshes"]}
        expected_prims = dict(manifest.get("prims") or {})
        protected_set = set(expected_prims.keys())
        margin = float(manifest.get("clearance_margin_m", 0.05))
        allowed_neighbors = set(manifest.get("baseline_overlapping_prims") or [])
        violations: List[Dict[str, Any]] = []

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

        # 2. Volumetric intrusion scan across ALL non-protected prims in the stage!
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

        # 3. Primary-ray occlusion guard (detects proxy shells / holdout masks blocking protected faces!).
        raycaster = SceneRaycaster(extracted)
        for cam_path, rays in (manifest.get("camera_ray_signatures") or {}).items():
            for r in rays:
                hit = raycaster.raycast(tuple(r["origin"]), tuple(r["direction"]), max_dist=10000.0)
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
            "scene_revision": extracted["scene_revision"],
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
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        raycaster = SceneRaycaster(extracted)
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
        extracted = self.extract_composed_stage(lop_path, prim_patterns=prim_patterns)
        if extracted.get("status") == "error":
            return extracted
        origin: Vec3 = (float(plane_origin[0]), float(plane_origin[1]), float(plane_origin[2]))
        normal: Vec3 = _v_unit((float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])))
        segs = SceneRaycaster(extracted).slice_plane(origin, normal)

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
        t_policy = evaluate_temporal_policy(reference, study_date=reference.get("study_date"))
        temporal_status = reference.get("temporal_status") or t_policy["temporal_status"]
        temporal_use = reference.get("use") or t_policy["use"]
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
                    "capture_date": reference.get("capture_date") or t_policy.get("capture_date"),
                    "temporal_status": temporal_status,
                    "use": temporal_use,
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

        # Gate 2: Temporal evidence policy.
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
