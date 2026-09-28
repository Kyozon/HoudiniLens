import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from houdinilens_graph import GraphPatchMixin


class FakeParmTemplate:
    def type(self):
        return types.SimpleNamespace(name=lambda: "Float")


class FakeParm:
    def __init__(self, name, value=0.0, fail_on=None):
        self._name = name
        self.value = value
        self.fail_on = fail_on

    def name(self):
        return self._name

    def rawValue(self):
        return self.value

    def eval(self):
        return self.value

    def set(self, value):
        if value == self.fail_on:
            raise ValueError("simulated parameter failure")
        self.value = value

    def isLocked(self):
        return False

    def keyframes(self):
        return []

    def parmTemplate(self):
        return FakeParmTemplate()


class FakeParmTuple:
    def __init__(self, parms):
        self.parms = parms

    def __iter__(self):
        return iter(self.parms)

    def set(self, values):
        for parm, value in zip(self.parms, values):
            parm.set(value)


class FakeNode:
    def __init__(self, parent, name, type_name="null", input_count=2):
        self._parent = parent
        self._name = name
        self._type_name = type_name
        self._input_count = input_count
        self._parms = {"a": FakeParm("a", 1.0), "b": FakeParm("b", 2.0)}
        self._inputs = [None] * input_count
        self._display = False
        self._render = False
        self._bypass = False
        self._comment = ""
        self.position = None

    def path(self):
        return self._parent.path().rstrip("/") + "/" + self._name

    def name(self):
        return self._name

    def setName(self, name):
        if self._parent.node(name) not in (None, self):
            raise ValueError("name clash")
        self._name = name

    def parent(self):
        return self._parent

    def type(self):
        return types.SimpleNamespace(name=lambda: self._type_name, maxNumInputs=lambda: self._input_count)

    def children(self):
        return []

    def parms(self):
        return list(self._parms.values())

    def parm(self, name):
        return self._parms.get(name)

    def parmTuple(self, name):
        if name == "t":
            return FakeParmTuple([self._parms["a"], self._parms["b"]])
        return None

    def inputs(self):
        return list(self._inputs)

    def inputConnections(self):
        return []

    def setInput(self, index, node, output_index=0):
        self._inputs[index] = node

    def isDisplayFlagSet(self):
        return self._display

    def setDisplayFlag(self, value):
        self._display = value
        if value:
            for sibling in self._parent.children():
                if sibling is not self:
                    sibling._display = False

    def isRenderFlagSet(self):
        return self._render

    def setRenderFlag(self, value):
        self._render = value

    def isBypassed(self):
        return self._bypass

    def bypass(self, value):
        self._bypass = value

    def isSelected(self):
        return False

    def comment(self):
        return self._comment

    def setComment(self, value):
        self._comment = value

    def setPosition(self, value):
        self.position = value

    def destroy(self):
        self._parent._children.remove(self)


class FakeScope(FakeNode):
    def __init__(self, path="/obj/geo"):
        self._path = path
        self._children = []
        self._name = path.rsplit("/", 1)[-1]
        self._parms = {}
        self._inputs = []
        self._comment = ""
        self._display = self._render = self._bypass = False

    def path(self):
        return self._path

    def parent(self):
        return None

    def children(self):
        return list(self._children)

    def node(self, name):
        return next((node for node in self._children if node.name() == name), None)

    def createNode(self, node_type, name=""):
        name = name or node_type
        if self.node(name):
            raise ValueError("name clash")
        node = FakeNode(self, name, node_type)
        self._children.append(node)
        return node


class FakeHou:
    def __init__(self, scope):
        self.scope = scope
        self.update = "Auto"
        self.updateMode = types.SimpleNamespace(Manual="Manual")
        self.undos = types.SimpleNamespace(group=lambda _label: _NullContext())

    def node(self, path):
        if path == self.scope.path():
            return self.scope
        return next((child for child in self.scope.children() if child.path() == path), None)

    def sessionId(self):
        return 7

    def updateModeSetting(self):
        return self.update

    def setUpdateModeSetting(self, setting):
        self.update = setting


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class PatchServer(GraphPatchMixin):
    def __init__(self):
        self.scope = FakeScope()
        self.hou = FakeHou(self.scope)


class GraphPatchTests(unittest.TestCase):
    def setUp(self):
        self.server = PatchServer()
        self.source = self.server.scope.createNode("null", "source")
        self.target = self.server.scope.createNode("null", "target")

    def test_success_with_temporary_alias_and_revision_change(self):
        before = self.server.get_graph_revision("/obj/geo")
        result = self.server.apply_graph_patch("/obj/geo", [
            {"op": "create", "alias": "new", "node_type": "null", "name": "new_node",
             "parameters": {"a": 4.0}, "position": [1.0, 2.0]},
            {"op": "connect", "source": "@new", "target": "/obj/geo/target", "input_index": 0},
        ], expected_revision=before["revision"], idempotency_key="success-1")

        self.assertEqual(result["state"], "applied")
        created = self.server.scope.node("new_node")
        self.assertEqual(created.parm("a").value, 4.0)
        self.assertIs(self.target.inputs()[0], created)
        self.assertNotEqual(result["revision"], before["revision"])
        self.assertEqual(self.server.hou.update, "Auto")

    def test_halfway_failure_rolls_back_earlier_parameter_edit(self):
        self.target.parm("b").fail_on = 99.0
        result = self.server.apply_graph_patch("/obj/geo", [{
            "op": "set_parameters", "target": self.target.path(), "values": {"a": 8.0, "b": 99.0}
        }])

        self.assertEqual(result["state"], "rolled_back")
        self.assertEqual(self.target.parm("a").value, 1.0)
        self.assertEqual(self.target.parm("b").value, 2.0)

    def test_duplicate_replay_does_not_repeat_patch(self):
        operations = [{"op": "create", "alias": "new", "node_type": "null", "name": "once"}]
        first = self.server.apply_graph_patch("/obj/geo", operations, idempotency_key="same-key")
        replay = self.server.apply_graph_patch("/obj/geo", operations, idempotency_key="same-key")
        self.assertEqual(first["state"], "applied")
        self.assertTrue(replay["replayed"])
        self.assertEqual(len([n for n in self.server.scope.children() if n.name() == "once"]), 1)
        changed_payload = self.server.apply_graph_patch(
            "/obj/geo", [{"op": "create", "alias": "new", "node_type": "null", "name": "other"}],
            idempotency_key="same-key")
        self.assertEqual(changed_payload["state"], "conflict")

    def test_revision_conflict_and_out_of_scope_rejection(self):
        stale = self.server.get_graph_revision("/obj/geo")["revision"]
        self.target.parm("a").set(3.0)  # Artist edit after inspection.
        conflict = self.server.apply_graph_patch("/obj/geo", [{
            "op": "set_comment", "target": self.target.path(), "comment": "patch"
        }], expected_revision=stale)
        self.assertEqual(conflict["state"], "conflict")

        other_scope = FakeScope("/obj/other")
        outside = other_scope.createNode("null", "outside")
        self.server.hou.node = lambda path: outside if path == outside.path() else (
            self.server.scope if path == self.server.scope.path() else self.server.scope.node(path.rsplit("/", 1)[-1]))
        rejected = self.server.apply_graph_patch("/obj/geo", [{
            "op": "set_comment", "target": outside.path(), "comment": "bad"
        }])
        self.assertEqual(rejected["state"], "preflight_failed")
        self.assertEqual(outside.comment(), "")


if __name__ == "__main__":
    unittest.main()
