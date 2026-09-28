import sys
import types
import unittest

sys.modules.setdefault("requests", types.ModuleType("requests"))
from test_server_core import FakeGeometry, server_module


class ComponentTemplate:
    def name(self):
        return "t"

    def label(self):
        return "Translate"

    def type(self):
        return types.SimpleNamespace(name=lambda: "Float")


class FakeParm:
    def __init__(self, name, index):
        self._name = name
        self._index = index
        self.eval_calls = 0

    def name(self):
        return self._name

    def parmTemplate(self):
        return ComponentTemplate()

    def tuple(self):
        return types.SimpleNamespace(name=lambda: "t")

    def componentIndex(self):
        return self._index

    def eval(self):
        self.eval_calls += 1
        return self._index + 0.5

    def rawValue(self):
        return str(self._index + 0.5)

    def expression(self):
        raise RuntimeError("No expression")


class InspectionValidationTests(unittest.TestCase):
    def setUp(self):
        self.server = server_module.HoudiniMCPServer(port=9878)

    def test_numeric_truncation_is_inconclusive_with_coverage(self):
        geometry = FakeGeometry()
        result = self.server._numeric_integrity(geometry, max_elements=1)
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertIsNone(result["passed"])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["coverage"]["point"], {
            "scanned_elements": 1,
            "total_elements": 2,
            "complete": False,
        })

    def test_validation_does_not_certify_incomplete_numeric_scan(self):
        node = types.SimpleNamespace(path=lambda: "/obj/test")
        original_node = server_module.hou.node
        server_module.hou.node = lambda path: node
        self.server._cook_diagnostics = lambda *args, **kwargs: {"error_count": 0}
        self.server._geometry_summary = lambda *args, **kwargs: {
            "numeric_integrity": {"verdict": "inconclusive", "passed": None},
            "topology": {"points": 1, "primitives": 1},
            "attributes": {"point": [], "primitive": [], "vertex": [], "detail": []},
            "groups": {"point": [], "primitive": [], "edge": []},
            "bounds": {"is_degenerate": False},
        }
        try:
            result = self.server.validate_node(
                "/obj/test", {"no_invalid_numbers": True}
            )
        finally:
            server_module.hou.node = original_node
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertIsNone(result["passed"])
        self.assertIsNone(result["assertions"][0]["passed"])

    def test_live_parameter_names_and_lazy_page_evaluation(self):
        parms = [FakeParm("tx", 0), FakeParm("ty", 1), FakeParm("tz", 2)]
        node = types.SimpleNamespace(
            parms=lambda: parms,
            path=lambda: "/obj/geo1/transform1",
            type=lambda: types.SimpleNamespace(name=lambda: "xform"),
        )
        original_node = server_module.hou.node
        server_module.hou.node = lambda path: node
        try:
            result = self.server.list_parameters(path=node.path(), offset=1, limit=1)
        finally:
            server_module.hou.node = original_node
        self.assertEqual(result["items"][0]["name"], "ty")
        self.assertEqual(result["items"][0]["tuple_name"], "t")
        self.assertEqual(result["items"][0]["component_index"], 1)
        self.assertEqual([parm.eval_calls for parm in parms], [0, 1, 0])

    def test_scene_info_skips_descendant_count_unless_requested(self):
        root = types.SimpleNamespace(
            node=lambda name: None,
            allSubChildren=lambda: (),
        )
        root.node = lambda name: None
        original_node = server_module.hou.node
        original_file = getattr(server_module.hou, "hipFile", None)
        original_fps = getattr(server_module.hou, "fps", None)
        original_playbar = getattr(server_module.hou, "playbar", None)
        server_module.hou.node = lambda path: root
        server_module.hou.hipFile = types.SimpleNamespace(name=lambda: "")
        server_module.hou.fps = lambda: 24
        server_module.hou.playbar = types.SimpleNamespace(frameRange=lambda: (1, 240))
        try:
            result = self.server.get_scene_info()
            self.assertIsNone(result["node_count"])
            self.assertEqual(result["count_mode"], "unavailable")
            result = self.server.get_scene_info(include_node_count=True)
            self.assertEqual(result["node_count"], 0)
            self.assertEqual(result["count_mode"], "full_tree")
        finally:
            server_module.hou.node = original_node
            for name, original in (("hipFile", original_file), ("fps", original_fps), ("playbar", original_playbar)):
                if original is None:
                    delattr(server_module.hou, name)
                else:
                    setattr(server_module.hou, name, original)

    def test_cook_diagnostics_can_read_cache_without_cooking(self):
        calls = []
        node = types.SimpleNamespace(
            path=lambda: "/obj/test",
            type=lambda: types.SimpleNamespace(name=lambda: "null"),
            cook=lambda **kwargs: calls.append(kwargs),
            errors=lambda: (),
            warnings=lambda: (),
        )
        result = self.server._cook_diagnostics(node, cook=False)
        self.assertEqual(calls, [])
        self.assertFalse(result["cooked"])

    def test_typed_attribute_expectations_check_class_type_and_size(self):
        node = types.SimpleNamespace(path=lambda: "/obj/test")
        original_node = server_module.hou.node
        server_module.hou.node = lambda path: node
        self.server._cook_diagnostics = lambda *args, **kwargs: {"error_count": 0}
        self.server._geometry_summary = lambda *args, **kwargs: {
            "numeric_integrity": {"verdict": "pass", "passed": True},
            "topology": {"points": 1, "primitives": 1},
            "attributes": {
                "point": [{"name": "P", "class": "point", "data_type": "Float", "size": 3}],
                "primitive": [], "vertex": [], "detail": [],
            },
            "groups": {"point": [], "primitive": [], "edge": []},
            "bounds": {"is_degenerate": False},
        }
        try:
            result = self.server.validate_node("/obj/test", {
                "required_point_attributes": [{
                    "name": "P", "class": "point", "type": "Float", "size": 3,
                }],
            })
        finally:
            server_module.hou.node = original_node
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
