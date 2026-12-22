import os
import tempfile
import types
import unittest

from houdinilens_metrology import MetrologicalInspectionMixin
from houdinilens_modern import ModernHoudiniMixin


class _ModernHost(ModernHoudiniMixin, MetrologicalInspectionMixin):
    def __init__(self, nodes):
        self._nodes = nodes
        self._hou_override = types.SimpleNamespace(node=lambda p: self._nodes.get(p))


class ModernPillarsTests(unittest.TestCase):
    def test_usd_composition_and_overlay_layer_with_protection(self):
        stage = {
            "layer_stack": [{"identifier": "base.usda", "dirty": False}],
            "composition": {
                "/World/Hero": {
                    "arcs": [
                        {"strength_rank": 0, "arc_type": "sublayer", "layer": "lookdev.usda", "prim_path": "/World/Hero"},
                        {"strength_rank": 1, "arc_type": "reference", "layer": "base.usda", "prim_path": "/Hero"},
                    ],
                    "properties": {
                        "material:binding": [
                            {"strength_rank": 0, "layer": "lookdev.usda", "value": "/World/Mats/Chrome"},
                            {"strength_rank": 1, "layer": "base.usda", "value": "/World/Mats/Clay"},
                        ]
                    },
                    "variant_sets": {"lod": {"available": ["high", "low"], "selected": "high"}},
                }
            },
            "meshes": [{
                "usd_prim": "/World/Hero",
                "world_points": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "face_vertex_counts": [3],
                "face_vertex_indices": [0, 1, 2],
            }],
            "cameras": [],
        }
        host = _ModernHost({"/stage/OUT": types.SimpleNamespace(stage=lambda: stage)})
        comp = host.inspect_usd_composition("/stage/OUT", "/World/Hero", attribute_name="material:binding")
        self.assertEqual(comp["winning_opinion"]["layer"], "lookdev.usda")
        self.assertEqual(comp["variant_sets"]["lod"]["selected"], "high")

        host.protect_scene_prims("/stage/OUT", ["/World/Hero"])
        with tempfile.TemporaryDirectory() as tmp:
            ov_path = os.path.join(tmp, "overlay.usda")
            blocked = host.author_usd_overlay_layer(
                "/stage/OUT", ov_path,
                [{"op": "set_visibility", "prim_path": "/World/Hero", "visibility": "invisible"}],
            )
            self.assertEqual(blocked["status"], "error")
            self.assertEqual(blocked["error"]["code"], "unauthorized_protected_edit")

            ok = host.author_usd_overlay_layer(
                "/stage/OUT", ov_path,
                [{"op": "bind_material", "prim_path": "/World/Hero", "material_path": "/World/Mats/Gold"}],
            )
            self.assertTrue(ok["attached_sublayer"])
            self.assertIn('rel material:binding = </World/Mats/Gold>', open(ov_path, "r", encoding="utf-8").read())

    def test_copernicus_inspection_and_pbr_validation(self):
        # Super-white albedo pixel (>0.90) + invalid tangent normal (negative Z) + valid roughness.
        alb_node = types.SimpleNamespace(
            name=lambda: "albedo", path=lambda: "/obj/cop/albedo",
            type=lambda: types.SimpleNamespace(name=lambda: "constant"),
            planes=lambda: ["Albedo"], xRes=lambda: 2, yRes=lambda: 2, isOpenCL=lambda: True,
            get_layer_pixels=lambda _l: (2, 2, 3, [0.95, 0.5, 0.5, 0.4, 0.4, 0.4, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2]),
        )
        nrm_node = types.SimpleNamespace(
            name=lambda: "normal", path=lambda: "/obj/cop/normal",
            type=lambda: types.SimpleNamespace(name=lambda: "heighttonormal"),
            planes=lambda: ["N"], xRes=lambda: 2, yRes=lambda: 2, isOpenCL=lambda: True,
            get_layer_pixels=lambda _l: (2, 2, 3, [0.5, 0.5, 0.1] * 4),
        )
        rgh_node = types.SimpleNamespace(
            name=lambda: "rough", path=lambda: "/obj/cop/rough",
            type=lambda: types.SimpleNamespace(name=lambda: "noise"),
            planes=lambda: ["Roughness"], xRes=lambda: 2, yRes=lambda: 2, isOpenCL=lambda: True,
            get_layer_pixels=lambda _l: (2, 2, 1, [0.2, 0.4, 0.6, 0.8]),
        )
        cop_net = types.SimpleNamespace(children=lambda: [alb_node, nrm_node, rgh_node])
        host = _ModernHost({
            "/obj/cop": cop_net,
            "/obj/cop/albedo": alb_node,
            "/obj/cop/normal": nrm_node,
            "/obj/cop/rough": rgh_node,
        })
        net_info = host.inspect_copernicus_network("/obj/cop")
        self.assertEqual(net_info["node_count"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            png = os.path.join(tmp, "alb.png")
            v_alb = host.validate_copernicus_layer("/obj/cop/albedo", layer_name="Albedo", preview_png_path=png)
            self.assertFalse(v_alb["passed"])
            self.assertTrue(any("albedo_energy_exceeds_max" in i for i in v_alb["issues"]))
            self.assertTrue(os.path.isfile(png))

        v_nrm = host.validate_copernicus_layer("/obj/cop/normal", layer_name="N")
        self.assertFalse(v_nrm["passed"])
        self.assertTrue(any("tangent_normal_negative_z" in i for i in v_nrm["issues"]))

        v_rgh = host.validate_copernicus_layer("/obj/cop/rough", layer_name="Roughness")
        self.assertTrue(v_rgh["passed"])

    def test_apex_graph_patch_type_safety_and_pose_eval(self):
        graph = {
            "name": "rig",
            "nodes": {
                "f_node": {"callback": "Float", "inputs": {}, "outputs": {"value": "Float"}},
                "m_node": {"callback": "Transform", "inputs": {"xform": "Matrix4"}, "outputs": {"xform": "Matrix4"}},
                "f_dst": {"callback": "Add", "inputs": {"a": "Float"}, "outputs": {"r": "Float"}},
            },
            "wires": [],
        }

        def _eval_pose(controls):
            if controls.get("boom"):
                return ([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)], [(0, 1, 2)])
            return ([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [(0, 1, 2)])

        apex_node = types.SimpleNamespace(
            get_apex_graph=lambda _p=None: graph,
            cook=lambda force=False: None,
            evaluate_pose=_eval_pose,
        )
        host = _ModernHost({"/obj/rig/apex": apex_node})

        # Type mismatch rolls back atomically.
        bad = host.patch_apex_graph(
            "/obj/rig/apex",
            [{"op": "connect_ports", "source_node": "f_node", "source_port": "value", "target_node": "m_node", "target_port": "xform"}],
        )
        self.assertEqual(bad["status"], "error")
        self.assertEqual(len(graph["wires"]), 0)

        ok = host.patch_apex_graph(
            "/obj/rig/apex",
            [{"op": "connect_ports", "source_node": "f_node", "source_port": "value", "target_node": "f_dst", "target_port": "a"}],
        )
        self.assertEqual(ok["state"], "applied")
        self.assertEqual(host.inspect_apex_graph("/obj/rig/apex")["wire_count"], 1)

        pose_res = host.evaluate_apex_rig_poses("/obj/rig/apex", [{"pose_name": "rest", "controls": {}}, {"pose_name": "boom", "controls": {"boom": True}}])
        self.assertFalse(pose_res["passed"])
        self.assertFalse(pose_res["poses"][1]["passed"])

    def test_top_network_inspection_and_execution(self):
        wi_ok = types.SimpleNamespace(name="item_0", state=types.SimpleNamespace(name="CookedSuccess"), resultData=[("/tmp/out0.bgeo",)], logMessages="")
        wi_bad = types.SimpleNamespace(name="item_1", state=types.SimpleNamespace(name="CookedFail"), resultData=[], logMessages="BOOM OOM")
        top_node = types.SimpleNamespace(
            name=lambda: "wedge1",
            path=lambda: "/obj/topnet/wedge1",
            type=lambda: types.SimpleNamespace(name=lambda: "wedge"),
            workItems=lambda: [wi_ok, wi_bad],
            parent=lambda: top_net,
            executeGraph=lambda block=True, generate_only=False: None,
        )
        top_net = types.SimpleNamespace(children=lambda: [top_node], path=lambda: "/obj/topnet")
        host = _ModernHost({"/obj/topnet": top_net, "/obj/topnet/wedge1": top_node})
        res = host.execute_top_network("/obj/topnet/wedge1")
        self.assertFalse(res["passed"])
        self.assertEqual(res["summary"]["total_failed_items"], 1)
        self.assertIn("BOOM OOM", res["summary"]["nodes"][0]["failed_items"][0]["log_tail"])


if __name__ == "__main__":
    unittest.main()
