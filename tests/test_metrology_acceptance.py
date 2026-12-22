"""Full acceptance suite for HoudiniLens v3.0 Reality-to-USD Metrology.

Covers all 12 acceptance tests from HOUDINILENS_V3_HANDOFF.md Section 7.3 plus
the Recommended First Milestone (pixel-to-USD prim/face attribution, camera-only
vs. material-only causal factoring, volumetric duplicate-bridge catch, PnP
calibration with held-out RMS, and batch-independent camera matching).
"""

import json
import os
import tempfile
import types
import unittest

from houdinilens_cv_worker import (
    CVWorkerBridge,
    evaluate_temporal_policy,
    inventory_reference_images,
    sha256_file,
)
from houdinilens_metrology import (
    MetrologicalInspectionMixin,
    _look_at_world_transform,
    _project_point_camera,
    camera_calibration_fingerprint,
)
from houdinilens_vision import write_png_rgba


def _make_quad_mesh(usd_prim, center, size_x=4.0, size_y=4.0, mat_path="/World/Mats/Facade", albedo=(0.6, 0.5, 0.4), is_lettering=False):
    cx, cy, cz = center
    hx, hy = size_x * 0.5, size_y * 0.5
    pts = [
        [cx - hx, cy - hy, cz],
        [cx + hx, cy - hy, cz],
        [cx + hx, cy + hy, cz],
        [cx - hx, cy + hy, cz],
    ]
    return {
        "usd_prim": usd_prim,
        "points": pts,
        "world_points": pts,
        "face_vertex_counts": [4],
        "face_vertex_indices": [0, 1, 2, 3],
        "world_transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "visibility": "inherited",
        "purpose": "default",
        "material_path": mat_path,
        "albedo": list(albedo),
        "emission": [0.0, 0.0, 0.0],
        "displacement_bound": 0.0,
        "is_lettering": is_lettering,
    }


def _make_floor_mesh(usd_prim="/World/Gateway/Floor", y=0.0, width=20.0, length=20.0):
    hw, hl = width * 0.5, length * 0.5
    pts = [
        [-hw, y, -hl],
        [hw, y, -hl],
        [hw, y, hl],
        [-hw, y, hl],
    ]
    return {
        "usd_prim": usd_prim,
        "points": pts,
        "world_points": pts,
        "face_vertex_counts": [4],
        "face_vertex_indices": [0, 1, 2, 3],
        "world_transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "visibility": "inherited",
        "purpose": "default",
        "material_path": "/World/Mats/Stone",
        "albedo": [0.4, 0.4, 0.4],
    }


def _make_stage(meshes=None, cameras=None, materials=None, frame_applied=False, frame_id=None):
    cam = {
        "usd_path": "/World/Gateway/Cameras/Hero",
        "world_transform": _look_at_world_transform((0.0, 2.0, 10.0), (0.0, 2.0, 0.0)),
        "focal_length": 35.0,
        "horizontal_aperture": 36.0,
        "vertical_aperture": 20.25,
    }
    return {
        "meters_per_unit": 1.0,
        "up_axis": "Y",
        "time_code": 1.0,
        "layer_hashes": {"root": "hash_v1"},
        "meshes": meshes if meshes is not None else [
            _make_quad_mesh("/World/Gateway/Tower", (0.0, 2.0, 0.0), size_x=6.0, size_y=4.0),
            _make_floor_mesh(),
        ],
        "cameras": cameras if cameras is not None else [cam],
        "materials": materials if materials is not None else {
            "/World/Mats/Facade": {"albedo": [0.6, 0.5, 0.4], "emission": [0.0, 0.0, 0.0]},
            "/World/Mats/Stone": {"albedo": [0.4, 0.4, 0.4], "emission": [0.0, 0.0, 0.0]},
        },
        "frame_transform_applied": frame_applied,
        "coordinate_frame_id": frame_id,
    }


class _MetroHost(MetrologicalInspectionMixin):
    def __init__(self, stage_dict):
        self.stage_dict = stage_dict
        self._hou_override = types.SimpleNamespace(
            node=lambda p: types.SimpleNamespace(stage=lambda: self.stage_dict) if p == "/stage/OUT" else None
        )


class MetrologyAcceptanceTests(unittest.TestCase):
    def test_milestone_exr_pick_and_causal_camera_vs_material_separation(self):
        host = _MetroHost(_make_stage())
        with tempfile.TemporaryDirectory() as tmp:
            passes = host.render_inspection_passes("/stage/OUT", "/World/Gateway/Cameras/Hero", width=64, height=36, output_dir=tmp)
            self.assertTrue(os.path.isfile(passes["exr_path"]))
            pick = host.pick_viewport_pixel(32, 18, inspection_exr_path=passes["exr_path"])
            self.assertTrue(pick["hit"])
            self.assertEqual(pick["usd_prim"], "/World/Gateway/Tower")
            self.assertEqual(pick["face_id"], 0)

            live_pick = host.pick_viewport_pixel(32, 18, lop_path="/stage/OUT", camera_path="/World/Gateway/Cameras/Hero", width=64, height=36)
            self.assertEqual(live_pick["usd_prim"], "/World/Gateway/Tower")

            ref = {"sha256": "abc", "capture_date": "2026-12-01", "study_date": "2026-12-21", "construction_state": "built"}
            cam_bad = {"usd_path": "/cam", "fingerprint": "fp1", "state": "calibrated", "held_out_reprojection_rms_px": 12.0}
            f_cam = host.classify_discrepancies(
                scene_revision=passes["scene_revision"], reference=ref, camera=cam_bad,
                target={"usd_prim": "/World/Gateway/Tower", "face_ids": [0]},
                measurements={"albedo_diff_tv": 0.45, "geometry_residual_m": 0.5},
            )
            self.assertEqual(f_cam["primary_cause"], "camera_mismatch")
            self.assertFalse(f_cam["decision"]["automatic_approval"])
            self.assertFalse(f_cam["decision"]["scene_edit_authorized"])

            cam_ok = {"usd_path": "/cam", "fingerprint": "fp1", "state": "calibrated", "held_out_reprojection_rms_px": 0.8}
            f_mat = host.classify_discrepancies(
                scene_revision=passes["scene_revision"], reference=ref, camera=cam_ok,
                target={"usd_prim": "/World/Gateway/Tower", "face_ids": [0]},
                measurements={"albedo_diff_tv": 0.42, "geometry_residual_m": 0.02},
            )
            self.assertEqual(f_mat["primary_cause"], "material_mismatch")

    def test_pnp_solver_recovers_pose_and_held_out_rms(self):
        host = _MetroHost(_make_stage())
        true_wt = _look_at_world_transform((2.0, 3.0, 12.0), (0.0, 1.5, 0.0))
        true_f_px = 640.0 * (35.0 / 36.0)
        corrs = []
        world_pts = [
            (-3, 0, 0), (3, 0, 0), (3, 4, 0), (-3, 4, 0),
            (-2, 1, -2), (2, 1, -2), (2, 3, -2), (-2, 3, -2),
            (0, 2, 1), (-1, 3.5, 0.5), (1.5, 0.5, 1.0), (0, 0, -1),
        ]
        for idx, pw in enumerate(world_pts):
            proj = _project_point_camera(pw, true_wt, true_f_px, 640, 360)
            corrs.append({"p3d": list(pw), "p2d": [proj[0], proj[1]], "held_out": idx >= 9})

        seed_wt = _look_at_world_transform((2.4, 2.7, 11.4), (0.0, 1.5, 0.0))
        solved = host.solve_reference_camera(
            corrs, 640, 360,
            seed_camera={"world_transform": seed_wt, "focal_length": 32.0, "horizontal_aperture": 36.0},
            refine_focal=True,
        )
        self.assertEqual(solved["state"], "calibrated")
        self.assertLess(solved["held_out_reprojection_rms_px"], 1.0)
        self.assertAlmostEqual(solved["focal_length_mm"], 35.0, delta=1.5)

    def test_acceptance_01_remove_camera_abstains_and_batch_independent(self):
        stage = _make_stage()
        host = _MetroHost(stage)
        # Matching against a non-matching edge signature must abstain (never promote bad view).
        single = host.match_reference_cameras("/stage/OUT", [{"id": "q1", "edge_signature": [1.0, 0.0, 0.0, 0.0]}], min_edge_score=0.9)
        batch = host.match_reference_cameras(
            "/stage/OUT",
            [{"id": "q1", "edge_signature": [1.0, 0.0, 0.0, 0.0]}, {"id": "q2", "edge_signature": [0.0, 1.0, 0.0, 0.0]}],
            min_edge_score=0.9,
        )
        self.assertEqual(single["matches"][0]["decision"], "abstained")
        self.assertIsNone(single["matches"][0]["view"])
        self.assertEqual(single["matches"][0], batch["matches"][0])

    def test_acceptance_02_camera_param_change_invalidates_fingerprint(self):
        cam1 = {"world_transform": _look_at_world_transform((0, 2, 10), (0, 2, 0)), "focal_length": 35.0}
        cam2 = {"world_transform": _look_at_world_transform((0, 2, 10), (0, 2, 0)), "focal_length": 50.0}
        fp1 = camera_calibration_fingerprint(cam1)
        fp2 = camera_calibration_fingerprint(cam2)
        self.assertNotEqual(fp1, fp2)
        host = _MetroHost(_make_stage())
        f = host.classify_discrepancies(
            scene_revision="r1",
            reference={"sha256": "s", "capture_date": "2026-12-01", "study_date": "2026-12-21"},
            camera={"usd_path": "/World/Gateway/Cameras/Hero", "fingerprint": fp2, "state": "calibrated"},
            target={"usd_prim": "/World/Gateway/Tower"},
            measurements={},
            expected_camera_fingerprint=fp1,
        )
        self.assertEqual(f["primary_cause"], "stale_calibration")
        self.assertEqual(f["decision"]["status"], "stale_calibration")

    def test_acceptance_03_logo_signage_causal_split(self):
        host = _MetroHost(_make_stage())
        ref = {"sha256": "s", "capture_date": "2026-12-01", "study_date": "2026-12-21"}
        cam = {"usd_path": "/cam", "fingerprint": "fp", "state": "calibrated", "held_out_reprojection_rms_px": 0.5}
        f_ocr = host.classify_discrepancies(
            scene_revision="r", reference=ref, camera=cam, target={"usd_prim": "/sign"},
            measurements={"expected_text": "ASTRA", "observed_text": "", "ocr_confidence": 0.2, "text_pixel_height": 5.0},
        )
        f_mesh = host.classify_discrepancies(
            scene_revision="r", reference=ref, camera=cam, target={"usd_prim": "/sign"},
            measurements={"expected_text": "ASTRA", "observed_text": "", "ocr_confidence": 0.9, "has_3d_lettering_mesh": False, "has_display_mesh": False},
        )
        f_art = host.classify_discrepancies(
            scene_revision="r", reference=ref, camera=cam, target={"usd_prim": "/sign"},
            measurements={"expected_text": "ASTRA", "observed_text": "", "ocr_confidence": 0.9, "has_display_mesh": True},
        )
        self.assertEqual(f_ocr["primary_cause"], "ocr_loss")
        self.assertEqual(f_mesh["primary_cause"], "missing_physical_lettering")
        self.assertEqual(f_art["primary_cause"], "missing_display_artwork")

    def test_acceptance_04_shader_only_edit_preserves_invariants(self):
        stage = _make_stage()
        host = _MetroHost(stage)
        lock = host.protect_scene_prims("/stage/OUT", ["/World/Gateway/Tower"])
        stage["materials"]["/World/Mats/Facade"]["albedo"] = [0.2, 0.8, 0.3]
        stage["meshes"][0]["albedo"] = [0.2, 0.8, 0.3]
        inv = host.verify_scene_invariants("/stage/OUT", manifest=lock["manifest"])
        self.assertTrue(inv["passed"])

    def test_acceptance_05_duplicate_bridge_outside_protected_prim_detected(self):
        stage = _make_stage()
        host = _MetroHost(stage)
        lock = host.protect_scene_prims("/stage/OUT", ["/World/Gateway/Tower"])
        # Inject an unauthorized duplicate bridge slightly in front under a brand-new prim path!
        stage["meshes"].append(_make_quad_mesh("/World/Evil/DuplicateBridge", (0.0, 2.0, 0.04), size_x=6.0, size_y=4.0))
        inv = host.verify_scene_invariants("/stage/OUT", manifest=lock["manifest"])
        self.assertFalse(inv["passed"])
        vtypes = {v["type"] for v in inv["violations"]}
        self.assertIn("volumetric_intrusion_or_duplicate", vtypes)
        self.assertIn("protected_ray_occluded", vtypes)

    def test_acceptance_06_route_obstruction_attributed_across_width(self):
        stage = _make_stage(meshes=[
            _make_floor_mesh(),
            # Partial rail blocking ONLY the right side of the 3m corridor (+1.0m X).
            _make_quad_mesh("/World/Gateway/RightRail", (1.1, 0.8, 0.0), size_x=0.4, size_y=1.6),
        ])
        host = _MetroHost(stage)
        res = host.inspect_pedestrian_routes("/stage/OUT", [(0.0, 0.0, 4.0), (0.0, 0.0, -4.0)], route_width_m=3.0, lateral_samples=7)
        self.assertFalse(res["clear"])
        self.assertIn("/World/Gateway/RightRail", res["obstructing_prims"])

    def test_acceptance_07_08_temporal_quarantine_and_context_only_never_pass(self):
        pol_pub = evaluate_temporal_policy({"published": "2026-12-01", "construction_state": "built"}, study_date="2026-12-21")
        self.assertEqual(pol_pub["temporal_status"], "context_only")
        self.assertFalse(pol_pub["appearance_allowed"])
        self.assertFalse(pol_pub["published_date_used_as_capture"])

        pol_con = evaluate_temporal_policy({"capture": "2026-11-15", "construction_state": "construction"}, study_date="2026-12-21")
        self.assertEqual(pol_con["temporal_status"], "quarantine")

        host = _MetroHost(_make_stage())
        f_ctx = host.classify_discrepancies(
            scene_revision="r1",
            reference={"sha256": "h", "published": "2026-12-01", "study_date": "2026-12-21"},
            camera={"usd_path": "/c", "fingerprint": "fp", "state": "calibrated"},
            target={"usd_prim": "/t"},
            measurements={"comparison_kind": "appearance"},
        )
        self.assertEqual(f_ctx["decision"]["status"], "withheld_context_only")
        rep = host.generate_inspection_report([f_ctx])
        self.assertEqual(rep["epistemic_verdict"], "INCONCLUSIVE_WITHHELD")
        self.assertFalse(rep["automatic_approval"])

    def test_acceptance_09_incomplete_worker_or_stale_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "img.png")
            write_png_rgba(p, 4, 4, bytes([128, 128, 128, 255] * 16))
            digest = sha256_file(p)
            cv = CVWorkerBridge()

            missing_res = cv.segment_reference_images([p], cached_replies={})
            self.assertEqual(missing_res["state"], "incomplete_worker")
            self.assertFalse(missing_res["complete"])

            stale_res = cv.recognize_architectural_text([p], cached_replies={p: {"input_sha256": "wrong_" + digest, "items": []}})
            self.assertEqual(stale_res["state"], "stale_evidence")
            self.assertFalse(stale_res["complete"])

    def test_acceptance_10_empty_coverage_and_double_frame_guard(self):
        host = _MetroHost(_make_stage(frame_applied=True, frame_id="local_v1"))
        miss = host.extract_composed_stage("/stage/OUT", prim_patterns=["/World/NonExistent/*"])
        self.assertEqual(miss["status"], "error")
        self.assertEqual(miss["error"]["code"], "missing_coverage")

        dbl = host.extract_composed_stage(
            "/stage/OUT",
            apply_frame_transform=[[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            coordinate_frame_id="local_v1",
        )
        self.assertEqual(dbl["status"], "error")
        self.assertEqual(dbl["error"]["code"], "coordinate_frame_double_transform")

    def test_acceptance_11_12_unauthorized_edit_blocked_and_authorized_overlay_reverified(self):
        stage = _make_stage()
        host = _MetroHost(stage)
        rev0 = host.extract_composed_stage("/stage/OUT")["scene_revision"]
        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, "lock.json")
            lock = host.protect_scene_prims("/stage/OUT", ["/World/Gateway/Tower"], manifest_path=mpath)

            # Refuse silent baseline refresh.
            refresh = host.protect_scene_prims("/stage/OUT", ["/World/Gateway/Tower"], manifest_path=mpath)
            self.assertEqual(refresh["status"], "error")
            self.assertEqual(refresh["error"]["code"], "baseline_refresh_refused")

            # Block unauthorized protected geometry edit.
            blocked = host.validate_revision(
                "/stage/OUT",
                rev0,
                [{"op": "set_visibility", "prim_path": "/World/Gateway/Tower", "visibility": "invisible"}],
                authorization={"authorized": True, "allow_protected_geometry": False},
                manifest=lock["manifest"],
            )
            self.assertEqual(blocked["status"], "error")
            self.assertEqual(blocked["error"]["code"], "unauthorized_protected_edit")

            # Allow authorized material-only edit and invalidate prior findings.
            ok = host.validate_revision(
                "/stage/OUT",
                rev0,
                [{"op": "set_material_param", "prim_path": "/World/Gateway/Tower", "param": "albedo", "value": [0.3, 0.3, 0.3]}],
                authorization={"authorized": True, "allow_protected_geometry": False},
                manifest=lock["manifest"],
                prior_findings=[{"finding_id": "f_old", "scene_revision": rev0}],
            )
            self.assertEqual(ok["status"], "validated")
            self.assertTrue(ok["invariants"]["passed"])
            self.assertEqual(ok["invalidated_findings"], ["f_old"])

    def test_cloud_registration_section_png_and_inventory_csv(self):
        host = _MetroHost(_make_stage())
        # Pure translation + 2.0 scale recovery via Umeyama/Kabsch.
        src = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        dst = [[2 * p[0] + 5, 2 * p[1] - 3, 2 * p[2] + 1] for p in src]
        reg = host.register_point_cloud(src, dst, allow_scale=True)
        self.assertAlmostEqual(reg["scale_factor"], 2.0, places=4)
        self.assertLess(reg["max_residual_m"], 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            sec_png = os.path.join(tmp, "sec.png")
            sec = host.extract_scene_section("/stage/OUT", (0, 2, 0), (1, 0, 0), output_png_path=sec_png)
            self.assertGreater(sec["segment_count"], 0)
            self.assertTrue(os.path.isfile(sec_png))

            # Verify CSV inventory excludes drawings cleanly (separate photo_root from sec.png).
            photo_root = os.path.join(tmp, "photos")
            p_photo = os.path.join(photo_root, "site", "front.png")
            p_draw = os.path.join(photo_root, "site", "plan.png")
            write_png_rgba(p_photo, 4, 4, bytes([100, 120, 140, 255] * 16))
            write_png_rgba(p_draw, 4, 4, bytes([255, 255, 255, 255] * 16))
            with open(os.path.join(photo_root, "sources.csv"), "w", encoding="utf-8") as fh:
                fh.write("file,site,kind,capture,construction_state\n")
                fh.write("site/front.png,site,Photo,2026-12-10,built\n")
                fh.write("site/plan.png,site,Drawing,,built\n")
            inv = inventory_reference_images(photo_root, study_date="2026-12-21")
            self.assertEqual(inv["record_count"], 1)
            self.assertEqual(inv["excluded_count"], 1)
            self.assertEqual(inv["temporal_counts"]["recent_candidate"], 1)


if __name__ == "__main__":
    unittest.main()
