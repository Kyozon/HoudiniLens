"""4D temporal walk cameras, simulation blowup guardrails, and motion-strip
rendering for HoudiniLens v3.0.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore

try:
    from .houdinilens_contracts import failure
    from .houdinilens_metrology import camera_calibration_fingerprint
    from .houdinilens_vision import compare_images, compose_contact_sheet
except ImportError:
    from houdinilens_contracts import failure
    from houdinilens_metrology import camera_calibration_fingerprint
    from houdinilens_vision import compare_images, compose_contact_sheet


class TemporalSimulationMixin:
    """Mixin for 4D walk trajectories, strided sim validation, and motion strips."""

    def _temporal_hou(self):
        return getattr(self, "_hou_override", None) or hou

    def import_walk_trajectory_camera(
        self,
        target_parent_path: str,
        poses: Sequence[Dict[str, Any]],
        *,
        camera_name: str = "walk_cam",
        fps: float = 24.0,
        max_gap_s: float = 1.0,
        frame_transform_4x4: Optional[List[List[float]]] = None,
        parent_has_frame_transform: bool = False,
    ) -> Dict[str, Any]:
        """Author a time-sampled walk camera while flagging tracking gaps and refusing double transforms."""
        if frame_transform_4x4 is not None and parent_has_frame_transform:
            return failure(
                "coordinate_frame_double_transform",
                "Refusing to apply frame_transform_4x4 because target parent already carries a coordinate frame transform.",
                origin="houdini.temporal.import_walk_trajectory_camera",
            )
        if not poses:
            raise ValueError("poses must be a non-empty sequence")

        h = self._temporal_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        parent = h.node(target_parent_path)
        if parent is None:
            raise ValueError(f"target_parent_path not found: {target_parent_path}")

        ordered = sorted(poses, key=lambda p: float(p.get("timestamp_s", p.get("frame", 0.0))))
        unregistered_gaps: List[Dict[str, Any]] = []
        frame_samples: List[Dict[str, Any]] = []
        fingerprints: Dict[str, str] = {}
        rms_values: List[float] = []

        prev_ts: Optional[float] = None
        for idx, pose in enumerate(ordered):
            ts = float(pose.get("timestamp_s", idx / max(1e-6, float(fps))))
            frame_num = float(pose.get("frame", ts * float(fps) + 1.0))
            if prev_ts is not None and (ts - prev_ts) > float(max_gap_s):
                unregistered_gaps.append({
                    "start_s": round(prev_ts, 4),
                    "end_s": round(ts, 4),
                    "gap_duration_s": round(ts - prev_ts, 4),
                })
            prev_ts = ts
            cam_spec = {
                "world_transform": pose.get("world_transform"),
                "focal_length": float(pose.get("focal_length", 35.0)),
                "horizontal_aperture": float(pose.get("horizontal_aperture", 36.0)),
                "vertical_aperture": float(pose.get("vertical_aperture", 20.25)),
            }
            fp = camera_calibration_fingerprint(cam_spec)
            key = str(int(round(frame_num)))
            fingerprints[key] = fp
            if pose.get("reprojection_rms_px") is not None:
                rms_values.append(float(pose["reprojection_rms_px"]))
            frame_samples.append({
                "frame": round(frame_num, 3),
                "timestamp_s": round(ts, 4),
                "pose_provenance": str(pose.get("provenance") or "registered"),
                "fingerprint": fp,
            })

        cam_path = f"{target_parent_path.rstrip('/')}/{camera_name}"
        cam_node = h.node(cam_path)
        if cam_node is None and callable(getattr(parent, "createNode", None)):
            cam_type = "camera" if "stage" in target_parent_path.lower() else "cam"
            cam_node = parent.createNode(cam_type, camera_name)
            cam_path = str(cam_node.path())

        # Keyframe OBJ camera transforms when HOM keyframe API exists.
        if cam_node is not None and callable(getattr(cam_node, "parm", None)) and hasattr(h, "Keyframe"):
            for pose, sample in zip(ordered, frame_samples):
                wt = pose.get("world_transform")
                if isinstance(wt, list) and len(wt) == 4:
                    tx, ty, tz = float(wt[0][3]), float(wt[1][3]), float(wt[2][3])
                    for pname, val in (("tx", tx), ("ty", ty), ("tz", tz)):
                        parm = cam_node.parm(pname)
                        if parm is not None and callable(getattr(parm, "setKeyframe", None)):
                            kf = h.Keyframe()
                            kf.setFrame(sample["frame"])
                            kf.setValue(val)
                            parm.setKeyframe(kf)

        return {
            "camera_path": cam_path,
            "fps": float(fps),
            "registered_frame_count": len(ordered),
            "unregistered_gaps": unregistered_gaps,
            "gap_count": len(unregistered_gaps),
            "mean_reprojection_rms_px": round(sum(rms_values) / len(rms_values), 4) if rms_values else None,
            "camera_fingerprints": fingerprints,
            "frame_samples": frame_samples,
        }

    def validate_simulation(
        self,
        node_path: str,
        *,
        frames: Optional[Sequence[int]] = None,
        start_frame: int = 1,
        end_frame: int = 48,
        stride: int = 8,
        max_velocity: float = 250.0,
        max_bbox_growth_ratio: float = 8.0,
        max_volume_drift_pct: float = 35.0,
        max_vdb_ram_mb: float = 4096.0,
        ground_y: Optional[float] = None,
        abort_on_blowup: bool = True,
    ) -> Dict[str, Any]:
        """Step through strided frames catching NaN/velocity/bbox/volume/tunneling blowups early."""
        h = self._temporal_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(node_path)
        if node is None:
            raise ValueError(f"Simulation node not found: {node_path}")

        sample_frames = list(frames) if frames else list(range(int(start_frame), int(end_frame) + 1, max(1, int(stride))))
        if not sample_frames:
            raise ValueError("sample frames list must be non-empty")

        prev_frame = h.frame() if callable(getattr(h, "frame", None)) else None
        prev_mode = h.updateModeSetting() if callable(getattr(h, "updateModeSetting", None)) else None

        frame_metrics: List[Dict[str, Any]] = []
        failure_reasons: List[str] = []
        solver_hints: List[str] = []
        first_failure_frame: Optional[int] = None
        base_diag: Optional[float] = None
        base_vol: Optional[float] = None

        try:
            for f in sample_frames:
                if callable(getattr(h, "setFrame", None)):
                    h.setFrame(int(f))
                if callable(getattr(node, "cook", None)):
                    node.cook(force=True)
                geo = node.geometry() if callable(getattr(node, "geometry", None)) else None
                if geo is None:
                    failure_reasons.append(f"frame_{f}:geometry_unavailable")
                    first_failure_frame = first_failure_frame or int(f)
                    if abort_on_blowup:
                        break
                    continue

                f_issues: List[str] = []
                # 1. Numeric integrity (reuses server._numeric_integrity when available).
                if hasattr(self, "_numeric_integrity"):
                    ni = self._numeric_integrity(geo)
                    if ni.get("verdict") == "fail":
                        f_issues.append("non_finite_values")
                        solver_hints.append("Check divide-by-zero in force/VEX expressions or reduce substep CFL.")

                # 2. Bounding box growth & ground tunneling.
                bbox_diag = None
                min_y = None
                if callable(getattr(geo, "boundingBox", None)):
                    bb = geo.boundingBox()
                    bmin = bb.minvec()
                    bmax = bb.maxvec()
                    dx, dy, dz = float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1]), float(bmax[2] - bmin[2])
                    bbox_diag = math.sqrt(dx * dx + dy * dy + dz * dz)
                    min_y = float(bmin[1])
                    if base_diag is None and bbox_diag > 1e-6:
                        base_diag = bbox_diag
                    elif base_diag is not None and bbox_diag > base_diag * float(max_bbox_growth_ratio):
                        f_issues.append(f"bbox_blowup:{bbox_diag / base_diag:.2f}x")
                        solver_hints.append("Increase solver substeps, clamp max force/velocity, or check collider overlap.")
                    if ground_y is not None and min_y < float(ground_y) - 1e-3:
                        f_issues.append(f"ground_tunneling:{min_y:.3f}<{ground_y}")
                        solver_hints.append("Increase collision padding / substeps on static ground plane.")

                # 3. Velocity spike check.
                max_speed = None
                if callable(getattr(geo, "pointFloatAttribValues", None)) and callable(getattr(geo, "findPointAttrib", None)):
                    v_attr = geo.findPointAttrib("v")
                    if v_attr is not None:
                        vvals = list(geo.pointFloatAttribValues("v"))
                        max_speed = 0.0
                        for i in range(0, len(vvals) - 2, 3):
                            vx, vy, vz = float(vvals[i]), float(vvals[i + 1]), float(vvals[i + 2])
                            if math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz):
                                spd = math.sqrt(vx * vx + vy * vy + vz * vz)
                                if spd > max_speed:
                                    max_speed = spd
                        if max_speed > float(max_velocity):
                            f_issues.append(f"velocity_spike:{max_speed:.2f}>{max_velocity}")
                            solver_hints.append("Add velocity drag/clamping or raise solver substeps.")

                # 4. Volume / VDB active voxel drift & RAM estimate.
                vdb_ram_mb = None
                if callable(getattr(geo, "intrinsicValue", None)):
                    try:
                        vol_val = geo.intrinsicValue("volume")
                    except Exception:
                        vol_val = None
                    if isinstance(vol_val, (int, float)) and vol_val > 0:
                        if base_vol is None:
                            base_vol = float(vol_val)
                        else:
                            drift_pct = abs(float(vol_val) - base_vol) / max(1e-6, base_vol) * 100.0
                            if drift_pct > float(max_volume_drift_pct):
                                f_issues.append(f"volume_drift:{drift_pct:.1f}%")
                                solver_hints.append("Tighten divergence projection or reduce buoyancy/dissipation.")
                    try:
                        active_vox = geo.intrinsicValue("activevoxelcount")
                    except Exception:
                        active_vox = None
                    if isinstance(active_vox, (int, float)) and active_vox > 0:
                        vdb_ram_mb = round((float(active_vox) * 4.0) / (1024.0 * 1024.0), 3)
                        if vdb_ram_mb > float(max_vdb_ram_mb):
                            f_issues.append(f"vdb_ram_exceeded:{vdb_ram_mb:.1f}MB")
                            solver_hints.append("Increase voxel size or clamp fluid domain bounds.")

                frame_metrics.append({
                    "frame": int(f),
                    "bbox_diag": round(bbox_diag, 4) if bbox_diag is not None else None,
                    "min_y": round(min_y, 4) if min_y is not None else None,
                    "max_speed": round(max_speed, 4) if max_speed is not None else None,
                    "vdb_ram_mb": vdb_ram_mb,
                    "issues": f_issues,
                })
                if f_issues:
                    if first_failure_frame is None:
                        first_failure_frame = int(f)
                    for iss in f_issues:
                        failure_reasons.append(f"frame_{f}:{iss}")
                    if abort_on_blowup:
                        break
        finally:
            if prev_frame is not None and callable(getattr(h, "setFrame", None)):
                try:
                    h.setFrame(prev_frame)
                except Exception:
                    pass
            if prev_mode is not None and callable(getattr(h, "setUpdateMode", None)):
                try:
                    h.setUpdateMode(prev_mode)
                except Exception:
                    pass

        passed = len(failure_reasons) == 0
        return {
            "node_path": node_path,
            "sampled_frames": [m["frame"] for m in frame_metrics],
            "passed": passed,
            "verdict": "pass" if passed else "fail",
            "aborted_early": bool(abort_on_blowup and not passed and len(frame_metrics) < len(sample_frames)),
            "first_failure_frame": first_failure_frame,
            "failure_reasons": failure_reasons,
            "solver_hints": list(dict.fromkeys(solver_hints)),
            "frame_metrics": frame_metrics,
        }

    def render_temporal_strip(
        self,
        frames: Sequence[int],
        *,
        frame_renderer: Optional[Any] = None,
        camera_path: Optional[str] = None,
        lop_path: Optional[str] = None,
        columns: int = 4,
        tile_width: int = 320,
        tile_height: int = 240,
        output_path: Optional[str] = None,
        include_base64: bool = True,
    ) -> Dict[str, Any]:
        """Render sampled frames into one labeled contact strip and detect frozen sims."""
        if not frames:
            raise ValueError("frames must be non-empty")
        h = self._temporal_hou()
        prev_frame = h.frame() if (h is not None and callable(getattr(h, "frame", None))) else None
        out_dir = tempfile.mkdtemp(prefix="houdinilens_tstrip_")
        entries: List[Dict[str, Any]] = []
        frame_paths: List[str] = []

        try:
            for f in frames:
                if h is not None and callable(getattr(h, "setFrame", None)):
                    h.setFrame(int(f))
                fpath = os.path.join(out_dir, f"frame_{int(f):04d}.png")
                if callable(frame_renderer):
                    frame_renderer(int(f), fpath)
                elif lop_path and hasattr(self, "render_inspection_passes") and camera_path:
                    res = self.render_inspection_passes(lop_path, camera_path, width=tile_width, height=tile_height, output_dir=os.path.join(out_dir, f"f_{int(f)}"))
                    fpath = res["png_path"]
                elif hasattr(self, "handle_render_specific_camera") and camera_path:
                    res = self.handle_render_specific_camera(camera_path=camera_path, render_path=out_dir)
                    fpath = res.get("filepath", fpath)
                else:
                    raise RuntimeError("Provide frame_renderer or camera_path (+ lop_path) to render temporal strip.")
                frame_paths.append(fpath)
                entries.append({"path": fpath, "label": f"F{int(f):04d}", "status": "pass"})
        finally:
            if prev_frame is not None and h is not None and callable(getattr(h, "setFrame", None)):
                try:
                    h.setFrame(prev_frame)
                except Exception:
                    pass

        motion_deltas: List[float] = []
        for i in range(1, len(frame_paths)):
            diff = compare_images(frame_paths[i - 1], frame_paths[i], include_base64=False)
            motion_deltas.append(float(diff.get("mae", 0.0)))

        frozen = bool(len(motion_deltas) > 0 and max(motion_deltas) < 1e-5)
        strip = compose_contact_sheet(
            entries,
            columns=int(columns),
            tile_width=int(tile_width),
            tile_height=int(tile_height),
            output_path=output_path or os.path.join(out_dir, "temporal_strip.png"),
            include_base64=bool(include_base64),
        )
        strip["frames"] = [int(f) for f in frames]
        strip["motion_deltas_mae"] = [round(d, 6) for d in motion_deltas]
        strip["frozen_simulation_detected"] = frozen
        return strip


__all__ = ["TemporalSimulationMixin"]
