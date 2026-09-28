import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_graph_patch import FakeHou, FakeScope
from test_server_core import server_module


def _callable_position(node):
    """Adapt the compact graph-kernel fake to Houdini's callable position API."""
    node._position = (0.0, 0.0)
    node.position = lambda: node._position
    node.setPosition = lambda value: setattr(node, "_position", tuple(value))
    return node


class LegacyMutationTests(unittest.TestCase):
    def setUp(self):
        self.server = server_module.HoudiniMCPServer(port=9879)
        self.scope = FakeScope()
        self.graph_hou = FakeHou(self.scope)
        self.server.hou = self.graph_hou
        self.original_node = server_module.hou.node
        server_module.hou.node = self.graph_hou.node
        self.original_undos = getattr(server_module.hou, "undos", None)
        server_module.hou.undos = self.graph_hou.undos

        create_node = self.scope.createNode

        def create_with_houdini_position(node_type, name=""):
            return _callable_position(create_node(node_type, name))

        self.scope.createNode = create_with_houdini_position
        self.server._cook_diagnostics = lambda node, force=False, cook=True: {
            "path": node.path(), "cooked": cook,
        }

    def tearDown(self):
        server_module.hou.node = self.original_node
        if self.original_undos is None:
            del server_module.hou.undos
        else:
            server_module.hou.undos = self.original_undos

    def _node(self, name):
        return _callable_position(self.scope.createNode("null", name))

    def test_create_uses_patch_and_preserves_success_fields_without_cooking(self):
        result = self.server.create_node(
            "null", parent_path="/obj/geo", name="made", position=(3, 4),
            parameters={"a": 5.0},
        )
        self.assertEqual(set(result), {"name", "path", "type", "position", "flags", "cook"})
        self.assertEqual(result["path"], "/obj/geo/made")
        self.assertEqual(result["position"], [3, 4])
        self.assertEqual(result["cook"]["cooked"], False)

    def test_duplicate_create_name_is_preflighted_without_replacing_node(self):
        original = self._node("kept")
        result = self.server.create_node("null", parent_path="/obj/geo", name="kept")
        self.assertEqual(result["state"], "preflight_failed")
        self.assertIs(self.scope.node("kept"), original)

    def test_set_parameters_supports_tuple_and_rejects_animated_batch_atomically(self):
        node = self._node("target")
        result = self.server.set_parameters(node.path(), {"t": (6.0, 7.0)})
        self.assertEqual(result["changed"][0]["actual"], [6.0, 7.0])
        self.assertFalse(result["cook"]["cooked"])

        node.parm("b").keyframes = lambda: [object()]
        rejected = self.server.set_parameters(node.path(), {"a": 9.0, "b": 8.0})
        self.assertEqual(rejected["state"], "preflight_failed")
        self.assertEqual(node.parm("a").eval(), 6.0)
        self.assertEqual(node.parm("b").eval(), 7.0)

        node.parm("b").keyframes = lambda: []
        node.parm("b").getReferencedParm = lambda: node.parm("a")
        reference_rejected = self.server.modify_node(
            node.path(), name="should_not_rename", position=(10, 20),
            parameters={"b": 12.0},
        )
        self.assertEqual(reference_rejected["state"], "preflight_failed")
        self.assertEqual(node.name(), "target")
        self.assertEqual(node.position(), (0.0, 0.0))
        self.assertEqual(node.parm("b").eval(), 7.0)

    def test_modify_and_connect_route_through_kernel(self):
        source = self._node("source")
        target = self._node("target")
        modified = self.server.modify_node(
            target.path(), name="renamed", position=(2, 3), parameters={"a": 4.0}
        )
        self.assertEqual(modified["path"], "/obj/geo/renamed")
        self.assertTrue(any("Renamed from target" in item for item in modified["changes"]))
        connected = self.server.connect_nodes(source.path(), target.path(), input_index=0)
        self.assertEqual(connected["from"], source.path())
        self.assertEqual(connected["to"], target.path())
        self.assertFalse(connected["destination_cook"]["cooked"])

    def test_flags_use_kernel_and_return_legacy_fields(self):
        node = self._node("flagged")
        result = self.server.set_flags(node.path(), display=True, bypass=True)
        self.assertEqual(result["changed"], ["display", "bypass"])
        self.assertTrue(result["flags"]["display"])
        self.assertTrue(result["flags"]["bypassed"])


if __name__ == "__main__":
    unittest.main()
