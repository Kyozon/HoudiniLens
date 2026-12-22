"""Comprehensive test suite for HoudiniLens v3.1.0 (Pass 9I production fixes).

Exercises both pure-stdlib fallbacks and (when installed) real Pixar OpenUSD
(``pxr``) plus Intel Embree (``embreex``) + ``numpy``.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
import zlib

from houdinilens_cv_worker import (
    evaluate_temporal_policy,
    extract_video_frames,
    inventory_reference_images,
    parse_image_header_and_exif,
)
from houdinilens_ipc import FLOAT, HALF, UINT, read_exr_channels, write_exr_channels
from houdinilens_metrology import MetrologicalInspectionMixin, SceneRaycaster
from houdinilens_modern import (
    ModernHoudiniMixin,
    _render_usda_overlay,
    validate_usda_syntax,
)
from houdinilens_vision import write_png_rgba

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # type: ignore
    HAS_PXR = True
except ImportError:
    HAS_PXR = False

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import embreex  # type: ignore  # noqa: F401
    HAS_EMBREE = True
except ImportError:
    HAS_EMBREE = False


class _V31Host(ModernHoudiniMixin, MetrologicalInspectionMixin):
    def __init__(self, nodes, hou_extra=None):
        self._nodes = nodes
        ns = {"node": lambda p: self._nodes.get(p)}
        if hou_extra:
            ns.update(hou_extra)
        self._hou_override = types.SimpleNamespace(**ns)


def _make_png_with_text(path: str, width: int, height: int, rgba: bytes, text_chunks: dict[str, str]) -> None:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(rgba[y * stride:(y + 1) * stride])
    parts = [
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)),
    ]
    for k, v in text_chunks.items():
        parts.append(_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    parts.append(_chunk(b"IDAT", zlib.compress(bytes(raw_rows))))
    parts.append(_chunk(b"IEND", b""))
    Path(path).write_bytes(b"".join(parts))


def _make_quad_mesh_fixture(
    usd_prim: str,
    z: float = 0.0,
    x_offset: float = 0.0,
    mat_path: str = "",
    geom_subsets: list[dict] | None = None,
) -> dict:
    return {
        "usd_prim": usd_prim,
        "world_points": [
            [x_offset - 2.0, -2.0, z],
            [x_offset + 2.0, -2.0, z],
            [x_offset + 2.0, 2.0, z],
            [x_offset - 2.0, 2.0, z],
        ],
        "face_vertex_counts": [3, 3],
        "face_vertex_indices": [0, 1, 2, 0, 2, 3],
        "material_path": mat_path,
        "geom_subsets": geom_subsets or [],
    }


def _default_front_cam(usd_path: str = "/World/Cam", eye=(0.0, 0.0, 5.0)) -> dict:
    return {
        "usd_path": usd_path,
        "world_transform": [
            [1.0, 0.0, 0.0, eye[0]],
            [0.0, 1.0, 0.0, eye[1]],
            [0.0, 0.0, 1.0, eye[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "focal_length": 35.0,
        "horizontal_aperture": 36.0,
        "vertical_aperture": 20.25,
    }


class _FakeHouVec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self._v = [float(x), float(y), float(z)]

    def __getitem__(self, i):
        return self._v[i]

    def set(self, x, y, z):
        self._v = [float(x), float(y), float(z)]


class _FakeHouPoint:
    def __init__(self):
        self.pos = (0.0, 0.0, 0.0)

    def setPosition(self, p):
        self.pos = (float(p[0]), float(p[1]), float(p[2]))


class _FakeHouPoly:
    def __init__(self):
        self.pts = []

    def addVertex(self, pt):
        self.pts.append(pt)


class _FakeHouGeometry:
    def __init__(self):
        self.polys = []

    def createPoint(self):
        return _FakeHouPoint()

    def createPolygon(self):
        p = _FakeHouPoly()
        self.polys.append(p)
        return p

    def intersect(self, orig, direction, position, normal, uvw):
        ox, oy, oz = orig[0], orig[1], orig[2]
        dx, dy, dz = direction[0], direction[1], direction[2]
        best_t = 1e12
        best_i = -1
        best_pos = (0.0, 0.0, 0.0)
        best_nrm = (0.0, 0.0, 1.0)
        best_uv = (0.0, 0.0)
        for i, poly in enumerate(self.polys):
            a, b, c = poly.pts[0].pos, poly.pts[1].pos, poly.pts[2].pos
            e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
            e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
            h = (dy * e2[2] - dz * e2[1], dz * e2[0] - dx * e2[2], dx * e2[1] - dy * e2[0])
            det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2]
            if abs(det) < 1e-9:
                continue
            inv_det = 1.0 / det
            s = (ox - a[0], oy - a[1], oz - a[2])
            u = inv_det * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2])
            if u < 0.0 or u > 1.0:
                continue
            q = (s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0])
            v = inv_det * (dx * q[0] + dy * q[1] + dz * q[2])
            if v < 0.0 or u + v > 1.0:
                continue
            t = inv_det * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2])
            if 1e-5 < t < best_t:
                best_t = t
                best_i = i
                best_pos = (ox + dx * t, oy + dy * t, oz + dz * t)
                best_uv = (u, v)
        if best_i >= 0:
            position.set(*best_pos)
            normal.set(*best_nrm)
            uvw.set(best_uv[0], best_uv[1], 0.0)
        return best_i


class Pass9IFixesTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: OpenUSD-valid hierarchical .usda overlay syntax & rejection
    # ------------------------------------------------------------------
    def test_usda_overlay_hierarchical_syntax_and_validation(self):
        edits = [
            {"op": "define_prim", "prim_path": "/World/Looks/SmokeGlass", "prim_type": "Material"},
            {
                "op": "define_prim",
                "prim_path": "/World/Looks/SmokeGlass/mtlxstandard_surface",
                "prim_type": "Shader",
                "info_id": "ND_standard_surface_surfaceshader",
                "inputs": {"base_color": [0.08, 0.1, 0.12], "specular_roughness": 0.06},
            },
            {
                "op": "define_prim",
                "prim_path": "/World/Looks/SmokeGlass/albedo_tex",
                "prim_type": "Shader",
                "info_id": "ND_image_color3",
            },
            {
                "op": "set_shader_input",
                "prim_path": "/World/Looks/SmokeGlass/albedo_tex",
                "input": "file",
                "value": "/textures/glass_albedo.png",
            },
            {
                "op": "connect_shader_input",
                "prim_path": "/World/Looks/SmokeGlass/mtlxstandard_surface",
                "input": "base_color",
                "source_prim": "/World/Looks/SmokeGlass/albedo_tex",
                "source_output": "out",
            },
            {
                "op": "connect_output",
                "prim_path": "/World/Looks/SmokeGlass",
                "output_name": "mtlx:surface",
                "source_prim": "/World/Looks/SmokeGlass/mtlxstandard_surface",
                "source_output": "out",
            },
            {
                "op": "bind_subset_material",
                "prim_path": "/World/District/Raffles/Tower",
                "subset_name": "glazing_subset",
                "face_indices": [4744],
                "material_path": "/World/Looks/SmokeGlass",
            },
            {
                "op": "set_world_transform",
                "prim_path": "/World/District/Raffles/Sign",
                "world_transform": [
                    [1.0, 0.0, 0.0, 12.5],
                    [0.0, 1.0, 0.0, 4.0],
                    [0.0, 0.0, 1.0, -7.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
        ]
        usda = _render_usda_overlay(edits)
        self.assertNotIn('over "/', usda)
        self.assertIn('over "World"', usda)
        self.assertIn('over "District"', usda)
        self.assertIn('over "Raffles"', usda)
        self.assertIn('def GeomSubset "glazing_subset"', usda)
        self.assertIn('color3f inputs:base_color = (0.08, 0.1, 0.12)', usda)
        self.assertIn('asset inputs:file = @/textures/glass_albedo.png@', usda)
        self.assertIn('color3f inputs:base_color.connect = </World/Looks/SmokeGlass/albedo_tex.outputs:out>', usda)
        # Column-vector translation (12.5, 4.0, -7.0) transposed to USD row-vector row 3!
        self.assertIn("(12.5, 4.0, -7.0, 1.0)", usda)

        # Reject invalid slash-containing prim name in validator.
        bad_val = validate_usda_syntax('#usda 1.0\nover "/World/Hero" {\n}\n')
        self.assertFalse(bad_val["valid"])

        stage = {
            "layer_stack": [{"identifier": "base.usda", "dirty": False}],
            "meshes": [_make_quad_mesh_fixture("/World/District/Raffles/Tower")],
            "cameras": [_default_front_cam()],
        }
        host = _V31Host({"/stage/OUT": types.SimpleNamespace(stage=lambda: stage)})
        host.protect_scene_prims("/stage/OUT", ["/World/District/Raffles/Tower"])
        with tempfile.TemporaryDirectory() as tmp:
            ov = os.path.join(tmp, "Surface9J.usda")
            # Invalid prim segment rejected before writing.
            bad_res = host.author_usd_overlay_layer(
                "/stage/OUT", ov, [{"op": "bind_material", "prim_path": "/World/123-Bad", "material_path": "/M"}]
            )
            self.assertEqual(bad_res["status"], "error")
            self.assertEqual(bad_res["error"]["code"], "invalid_usda_syntax")
            self.assertFalse(os.path.exists(ov))

            # Subset material edit is allowed on protected prim when allow_material_edits=True.
            ok_res = host.author_usd_overlay_layer("/stage/OUT", ov, edits)
            self.assertTrue(ok_res["attached_sublayer"])
            self.assertTrue(os.path.isfile(ov))
            if HAS_PXR:
                self.assertEqual(ok_res["validated_by"], "pxr.Sdf")
                base_stage = Usd.Stage.CreateInMemory()
                UsdGeom.Mesh.Define(base_stage, "/World/District/Raffles/Tower")
                base_stage.GetRootLayer().subLayerPaths.append(ov)
                comp_mat = base_stage.GetPrimAtPath("/World/Looks/SmokeGlass")
                self.assertTrue(comp_mat.IsValid())
                sub_prim = base_stage.GetPrimAtPath("/World/District/Raffles/Tower/glazing_subset")
                self.assertTrue(sub_prim.IsValid())
                bound = UsdShade.MaterialBindingAPI(sub_prim).ComputeBoundMaterial()[0]
                self.assertEqual(str(bound.GetPath()), "/World/Looks/SmokeGlass")

    # ------------------------------------------------------------------
    # Test 2: GeomSubset face 4744 binding & MaterialX + InstanceProxies
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_PXR, "Requires Pixar OpenUSD (pxr)")
    def test_pxr_geom_subset_instance_proxies_and_materialx_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex_path = os.path.join(tmp, "smoke_tint.png")
            write_png_rgba(tex_path, 2, 2, bytes([128, 160, 200, 255] * 4))

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)

            cam = UsdGeom.Camera.Define(stage, "/World/Cam")
            cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 6.0))
            cam.GetFocalLengthAttr().Set(35.0)
            cam.GetHorizontalApertureAttr().Set(36.0)

            # Build MaterialX network: ND_image_color3 -> ND_standard_surface_surfaceshader
            mat = UsdShade.Material.Define(stage, "/Looks/SmokeGlazing")
            sh = UsdShade.Shader.Define(stage, "/Looks/SmokeGlazing/mtlxstandard_surface")
            sh.CreateIdAttr("ND_standard_surface_surfaceshader")
            sh.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.05)
            sh.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.52)
            sh.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(0.6)
            sh.CreateInput("coat", Sdf.ValueTypeNames.Float).Set(0.4)
            tex_sh = UsdShade.Shader.Define(stage, "/Looks/SmokeGlazing/albedo_tex")
            tex_sh.CreateIdAttr("ND_image_color3")
            tex_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
            sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_sh.ConnectableAPI(), "out")
            mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.ConnectableAPI(), "out")

            # Mesh with NO mesh-level material binding; face 1 bound via GeomSubset!
            tower = UsdGeom.Mesh.Define(stage, "/World/District/Tower")
            tower.GetPointsAttr().Set([
                Gf.Vec3f(-2, -2, 0), Gf.Vec3f(2, -2, 0), Gf.Vec3f(2, 2, 0), Gf.Vec3f(-2, 2, 0),
            ])
            tower.GetFaceVertexCountsAttr().Set([3, 3])
            tower.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
            sub = UsdGeom.Subset.CreateGeomSubset(
                tower, "smoke_glazing", UsdGeom.Tokens.face, [1], UsdShade.Tokens.materialBind
            )
            UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat)

            # Native instanceable prop carrying the same subset structure.
            proto = stage.DefinePrim("/Protos/Panel", "Xform")
            pm = UsdGeom.Mesh.Define(stage, "/Protos/Panel/Geo")
            pm.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
            pm.GetFaceVertexCountsAttr().Set([3])
            pm.GetFaceVertexIndicesAttr().Set([0, 1, 2])
            ps = UsdGeom.Subset.CreateGeomSubset(
                pm, "panel_glass", UsdGeom.Tokens.face, [0], UsdShade.Tokens.materialBind
            )
            UsdShade.MaterialBindingAPI.Apply(ps.GetPrim()).Bind(mat)
            inst = stage.DefinePrim("/World/InstPanel", "Xform")
            inst.GetReferences().AddInternalReference("/Protos/Panel")
            inst.SetInstanceable(True)
            UsdGeom.Xformable(inst).AddTranslateOp().Set(Gf.Vec3d(100.0, 0.0, 0.0))

            host = _V31Host({"/stage/OUT": types.SimpleNamespace(stage=lambda: stage)})
            ext = host.extract_composed_stage("/stage/OUT")
            self.assertEqual(ext["mesh_count"], 3)  # tower + proto + instance proxy
            inst_mesh = next(m for m in ext["meshes"] if m["usd_prim"] == "/World/InstPanel/Geo")
            self.assertEqual(inst_mesh["instance_path"], "/World/InstPanel")
            self.assertEqual(inst_mesh["geom_subsets"][0]["material_path"], "/Looks/SmokeGlazing")

            # Direct MaterialX graph inspection via (prim_path, face_id=1).
            mat_info = host.inspect_material_network("/stage/OUT", prim_path="/World/District/Tower", face_id=1)
            self.assertTrue(mat_info["found"])
            self.assertEqual(mat_info["material_path"], "/Looks/SmokeGlazing")
            self.assertEqual(mat_info["resolved_from"]["material_source"], "geom_subset")
            self.assertAlmostEqual(mat_info["pbr_summary"]["roughness"], 0.05, places=3)
            self.assertAlmostEqual(mat_info["pbr_summary"]["ior"], 1.52, places=3)
            self.assertEqual(len(mat_info["textures"]), 1)
            self.assertTrue(mat_info["textures"][0]["exists_on_disk"])
            self.assertEqual(mat_info["textures"][0]["channel"], "base_color")
            self.assertTrue(mat_info["pbr_summary"]["albedo_textured"])

            # Pixel picking (live_raycast) hitting upper-left triangle (face_id=1) resolves GeomSubset material!
            pick_live = host.pick_viewport_pixel(20, 12, lop_path="/stage/OUT", camera_path="/World/Cam", width=64, height=36)
            self.assertTrue(pick_live["hit"])
            self.assertEqual(pick_live["usd_prim"], "/World/District/Tower")
            self.assertEqual(pick_live["face_id"], 1)
            self.assertEqual(pick_live["material_path"], "/Looks/SmokeGlazing")
            self.assertEqual(pick_live["geom_subset"], "/World/District/Tower/smoke_glazing")
            self.assertEqual(pick_live["material_source"], "geom_subset")
            self.assertAlmostEqual(pick_live["material_summary"]["roughness"], 0.05, places=3)

            # Diagnostic inspection EXR round-trip preserves SubsetID & MaterialID!
            passes = host.render_inspection_passes(
                "/stage/OUT", "/World/Cam", width=64, height=36, output_dir=tmp, renderer="diagnostic"
            )
            self.assertIn("SubsetID", passes["channels"])
            self.assertIn("Roughness", passes["channels"])
            self.assertIn("Specular.R", passes["channels"])
            pick_exr = host.pick_viewport_pixel(20, 12, inspection_exr_path=passes["exr_path"])
            self.assertTrue(pick_exr["hit"])
            self.assertEqual(pick_exr["material_path"], "/Looks/SmokeGlazing")
            self.assertEqual(pick_exr["material_source"], "geom_subset")
            self.assertEqual(pick_exr["geom_subset"], "/World/District/Tower/smoke_glazing")

            # BBoxCache spatial pre-culling skips unpacking distant /World/InstPanel/Geo at x=100!
            culled = host.extract_composed_stage(
                "/stage/OUT",
                query_rays=[((0.0, 0.0, 6.0), (0.0, 0.0, -1.0), 100.0)],
            )
            culled_names = {m["usd_prim"] for m in culled["meshes"]}
            self.assertIn("/World/District/Tower", culled_names)
            self.assertNotIn("/World/InstPanel/Geo", culled_names)
            self.assertEqual(culled["culled_mesh_count"], 1)

    # ------------------------------------------------------------------
    # Test 3: PBR GGX specular separation & Karma husk harness/fusion
    # ------------------------------------------------------------------
    def test_pbr_ggx_roughness_separation_and_karma_husk_fusion(self):
        stage = {
            "meshes": [
                _make_quad_mesh_fixture("/World/WetAsphalt", z=0.0, x_offset=-2.1, mat_path="/Mats/Wet"),
                _make_quad_mesh_fixture("/World/DryAsphalt", z=0.0, x_offset=2.1, mat_path="/Mats/Dry"),
            ],
            "materials": {
                "/Mats/Wet": {"albedo": [0.1, 0.1, 0.1], "roughness": 0.08, "specular_weight": 1.0, "ior": 1.5},
                "/Mats/Dry": {"albedo": [0.1, 0.1, 0.1], "roughness": 0.92, "specular_weight": 0.5, "ior": 1.5},
            },
            "cameras": [_default_front_cam(eye=(0.0, 0.0, 8.0))],
        }
        host = _V31Host({"/stage/OUT": types.SimpleNamespace(stage=lambda: stage)})
        with tempfile.TemporaryDirectory() as tmp:
            res = host.render_inspection_passes(
                "/stage/OUT", "/World/Cam", width=64, height=36, output_dir=tmp,
                light_dir=(0.0, 0.1, 1.0), renderer="diagnostic",
            )
            exr = read_exr_channels(res["exr_path"], channel_names=["Specular.R", "Roughness", "PrimID"])
            wet_idx = 18 * 64 + 18
            dry_idx = 18 * 64 + 46
            self.assertLess(exr["channels"]["Roughness"][wet_idx], 0.2)
            self.assertGreater(exr["channels"]["Roughness"][dry_idx], 0.8)
            self.assertGreater(exr["channels"]["Specular.R"][wet_idx], exr["channels"]["Specular.R"][dry_idx] * 3.0)

            # renderer='karma' returns husk_unavailable cleanly when husk is absent.
            with mock.patch("shutil.which", return_value=None):
                err = host.render_inspection_passes(
                    "/stage/OUT", "/World/Cam", width=32, height=18, output_dir=tmp, renderer="karma"
                )
            self.assertEqual(err["status"], "error")
            self.assertEqual(err["error"]["code"], "husk_unavailable")

            # Mocked native husk subprocess fuses Karma beauty EXR with subset-aware IDs!
            harness = host._build_karma_inspection_harness_usda("/tmp/b.usdc", "/World/Cam", 16, 9, 8, "/tmp/o.exr")
            self.assertTrue(validate_usda_syntax(harness)["valid"])

            fake_stage = types.SimpleNamespace(
                to_houdinilens_dict=lambda time_code=None: stage,
                Export=lambda p: Path(p).write_bytes(b"mock_usdc"),
            )
            # Trigger native-stage path by using a non-dict stage without to_houdinilens_dict.
            class _NativeMockStage:
                def Export(self, p):
                    Path(p).write_bytes(b"mock_usdc")

            host_k = _V31Host({"/stage/OUT": types.SimpleNamespace(stage=lambda: _NativeMockStage())})

            def _fake_run(cmd, **_kwargs):
                out_idx = cmd.index("--output") + 1
                out_exr = cmd[out_idx]
                w, h = 16, 9
                n = w * h
                write_exr_channels(
                    out_exr, w, h,
                    {"R": [0.9] * n, "G": [0.2] * n, "B": [0.1] * n, "A": [1.0] * n},
                    channel_types={"R": HALF, "G": HALF, "B": HALF, "A": HALF},
                )
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(host_k, "extract_composed_stage", return_value=host.extract_composed_stage("/stage/OUT")), \
                 mock.patch.object(host_k, "_resolve_husk_bin", return_value="/mock/husk"), \
                 mock.patch("houdinilens_metrology.shutil.which", return_value=None), \
                 mock.patch("houdinilens_metrology.subprocess.run", side_effect=_fake_run):
                k_res = host_k.render_inspection_passes(
                    "/stage/OUT", "/World/Cam", width=16, height=9, output_dir=tmp, renderer="karma", karma_engine="cpu"
                )
            self.assertEqual(k_res["renderer_used"], "karma_cpu")
            fused = read_exr_channels(k_res["exr_path"], channel_names=["R", "G", "B", "PrimID"])
            self.assertAlmostEqual(fused["channels"]["R"][0], 0.9, places=1)
            self.assertGreater(fused["channels"]["PrimID"][4 * 16 + 4], 0)

    # ------------------------------------------------------------------
    # Test 4: 4-tier raycaster parity & BVH-pruned distance/slice
    # ------------------------------------------------------------------
    def test_four_tier_raycaster_parity_and_bvh_pruning(self):
        stage = {
            "meshes": [
                _make_quad_mesh_fixture(
                    "/World/Tower",
                    z=0.0,
                    geom_subsets=[{"subset_name": "glass", "subset_path": "/World/Tower/glass", "material_path": "/Mats/Glass", "face_indices": [1]}],
                ),
                _make_quad_mesh_fixture("/World/Far", z=-50.0, x_offset=500.0, mat_path="/Mats/Stone"),
            ],
            "materials": {
                "/Mats/Glass": {"albedo": [0.2, 0.3, 0.4], "roughness": 0.05},
                "/Mats/Stone": {"albedo": [0.5, 0.5, 0.5], "roughness": 0.8},
            },
        }
        stage["meshes"][1]["world_points"] = [[p[0], p[1] + 50.0, p[2]] for p in stage["meshes"][1]["world_points"]]
        fake_hou = types.SimpleNamespace(Geometry=_FakeHouGeometry, Vector3=_FakeHouVec3)
        backends = [("python_bvh", None), ("hou_cpp", fake_hou)]
        if HAS_NUMPY:
            backends.append(("numpy_bvh", None))
        if HAS_EMBREE:
            backends.append(("embree", None))

        origin = (-0.5, 0.5, 5.0)
        direction = (0.0, 0.0, -1.0)
        hits = {}
        for bname, hmod in backends:
            rc = SceneRaycaster(stage, backend=bname, hou_module=hmod)
            self.assertEqual(rc.backend_name, bname)
            hit = rc.raycast(origin, direction, max_dist=100.0)
            self.assertIsNotNone(hit, f"backend {bname} missed")
            hits[bname] = hit
            self.assertEqual(hit["usd_prim"], "/World/Tower")
            self.assertEqual(hit["face_id"], 1)
            self.assertEqual(hit["material_path"], "/Mats/Glass")
            self.assertEqual(hit["material_source"], "geom_subset")
            self.assertAlmostEqual(hit["distance"], 5.0, places=3)

            dist, tri = rc.closest_surface_distance((0.0, 0.0, 2.5))
            self.assertAlmostEqual(dist, 2.5, places=3)
            self.assertEqual(tri.usd_prim, "/World/Tower")

            segs = rc.slice_plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
            self.assertTrue(any(s["usd_prim"] == "/World/Tower" for s in segs))
            self.assertFalse(any(s["usd_prim"] == "/World/Far" for s in segs))

        # Test raycast_batch returns consistent results across misses & hits.
        rc_auto = SceneRaycaster(stage)
        batch = rc_auto.raycast_batch([origin, (10.0, 10.0, 5.0)], [direction, direction], max_dist=100.0)
        self.assertIsNotNone(batch[0])
        self.assertIsNone(batch[1])

    # ------------------------------------------------------------------
    # Test 5: Walk-frame sidecar provenance & benchmark_render mode
    # ------------------------------------------------------------------
    def test_sidecar_walk_frame_provenance_and_benchmark_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            walk_dir = Path(tmp) / "walk_frames"
            walk_dir.mkdir()
            png_a = walk_dir / "frame_000001.png"
            png_b = walk_dir / "frame_000002.png"
            write_png_rgba(str(png_a), 2, 2, bytes([100, 100, 100, 255] * 4))
            _make_png_with_text(
                str(png_b), 2, 2, bytes([120, 120, 120, 255] * 4),
                {"DateTimeOriginal": "2026:12:05 14:22:00"},
            )
            hdr_b = parse_image_header_and_exif(str(png_b))
            self.assertEqual(hdr_b["capture_date"], "2026-12-05")
            self.assertEqual(hdr_b["capture_date_source"], "png_text_metadata")

            # extract_video_frames writes frames_manifest.json with parent_video_metadata capture_date.
            man = extract_video_frames(
                str(walk_dir),
                str(walk_dir),
                fps=1.0,
                provenance="walk_video",
                capture_date="2026-12-01",
                construction_state="built",
            )
            self.assertTrue(Path(man["manifest_path"]).is_file())
            self.assertEqual(man["capture_date"], "2026-12-01")

            inv = inventory_reference_images(str(tmp), study_date="2026-12-21")
            self.assertEqual(inv["temporal_counts"].get("recent_candidate"), 2)
            for rec in inv["records"]:
                self.assertFalse(rec["published_date_used_as_capture"])
                self.assertEqual(rec["capture_date_source"], "parent_video_metadata")

            # sources.csv glob rule works without inflating missing_files.
            glob_dir = Path(tmp) / "glob_test"
            (glob_dir / "sub").mkdir(parents=True)
            write_png_rgba(str(glob_dir / "sub" / "f1.png"), 2, 2, bytes([80, 80, 80, 255] * 4))
            (glob_dir / "sources.csv").write_text(
                "file,site,kind,capture,published,construction_state\n"
                "sub/*,siteA,Photo,2026-12-10,,built\n",
                encoding="utf-8",
            )
            g_inv = inventory_reference_images(str(glob_dir), study_date="2026-12-21")
            self.assertEqual(g_inv["missing_files"], [])
            self.assertEqual(g_inv["records"][0]["temporal_status"], "recent_candidate")
            self.assertEqual(g_inv["records"][0]["capture_date_source"], "sources_csv")

            # published date STILL never substitutes for capture date!
            pub_only = evaluate_temporal_policy(
                {"published": "2026-12-15", "construction_state": "built"}, study_date="2026-12-21"
            )
            self.assertEqual(pub_only["temporal_status"], "context_only")
            self.assertFalse(pub_only["published_date_used_as_capture"])

        # Explicit benchmark_render mode (e.g., 9G Cycles vs 9I Karma) classifies appearance discrepancy.
        host = _V31Host({})
        finding = host.classify_discrepancies(
            scene_revision="rev_9i",
            reference={"sha256": "abc", "kind": "benchmark_render"},
            camera={"usd_path": "/World/Cam", "state": "calibrated", "held_out_reprojection_rms_px": 0.4},
            target={"usd_prim": "/World/District/Tower", "face_ids": [4744]},
            measurements={"comparison_kind": "appearance", "albedo_diff_tv": 0.35},
        )
        self.assertEqual(finding["reference"]["reference_mode"], "benchmark_render")
        self.assertEqual(finding["reference"]["temporal_status"], "benchmark_render")
        self.assertEqual(finding["epistemic_bucket"], "discrepancy_detected")
        self.assertFalse(finding["decision"]["automatic_approval"])
        self.assertFalse(finding["decision"]["scene_edit_authorized"])


if __name__ == "__main__":
    unittest.main()
