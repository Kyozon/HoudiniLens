import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from houdinilens_graph import GraphPatchMixin
from houdinilens_tool_models import GraphOperation
from pydantic import TypeAdapter


class RichParm:
    def __init__(self, name, value=0.0, is_default=True, ptype="Float"):
        self._name = name
        self.value = value
        self._is_default = is_default
        self._ptype = ptype
        self.expr = None
        self.expr_lang = None
        self.fail_on = None

    def name(self):
        return self._name

    def rawValue(self):
        return self.value

    def eval(self):
        return self.value

    def evalAsRamp(self):
        if isinstance(self.value, dict):
            return types.SimpleNamespace(
                isColor=lambda: False,
                basis=lambda: self.value.get("basis", ()),
                keys=lambda: self.value.get("keys", ()),
                values=lambda: self.value.get("values", ()),
            )
        return types.SimpleNamespace(isColor=lambda: False, basis=lambda: (), keys=lambda: (), values=lambda: ())

    def set(self, value):
        if value == self.fail_on:
            raise ValueError("simulated parm failure")
        self.value = value
        self._is_default = False

    def setExpression(self, expr, language="hscript"):
        self.expr = expr
        self.expr_lang = language

    def expression(self):
        if self.expr is None:
            raise RuntimeError("No expression")
        return self.expr

    def expressionLanguage(self):
        return self.expr_lang

    def deleteAllKeyframes(self):
        self.expr = None
        self.expr_lang = None

    def isLocked(self):
        return False

    def isAtDefault(self):
        return self._is_default

    def keyframes(self):
        return []

    def parmTemplate(self):
        return types.SimpleNamespace(type=lambda: types.SimpleNamespace(name=lambda: self._ptype))


class FakeBox:
    def __init__(self, parent, name="box1"):
        self.parent = parent
        self._name = name
        self.comment_val = ""
        self.color_val = None
        self.members = []
        self.fitted = False

    def name(self):
        return self._name

    def setComment(self, val):
        self.comment_val = val

    def setColor(self, val):
        self.color_val = val

    def addNode(self, node):
        self.members.append(node)

    def fitAroundContents(self):
        self.fitted = True

    def destroy(self):
        self.parent.boxes.remove(self)


class FakeNote:
    def __init__(self, parent, name="note1"):
        self.parent = parent
        self._name = name
        self.text_val = ""
        self.pos_val = None
        self.size_val = None
        self.color_val = None

    def name(self):
        return self._name

    def setText(self, val):
        self.text_val = val

    def setPosition(self, val):
        self.pos_val = val

    def setSize(self, val):
        self.size_val = val

    def setColor(self, val):
        self.color_val = val

    def destroy(self):
        self.parent.notes.remove(self)


class FakeConn:
    def __init__(self, src, input_idx=0, output_idx=0, input_name=None, output_name=None):
        self._src = src
        self._in_idx = input_idx
        self._out_idx = output_idx
        self._in_name = input_name
        self._out_name = output_name

    def inputNode(self):
        return self._src

    def inputIndex(self):
        return self._in_idx

    def outputIndex(self):
        return self._out_idx

    def inputName(self):
        return self._in_name

    def outputName(self):
        return self._out_name


class FakeOutConn:
    def __init__(self, dst, in_idx=0, out_idx=0):
        self._dst = dst
        self._in_idx = in_idx
        self._out_idx = out_idx

    def outputNode(self):
        return self._dst

    def inputIndex(self):
        return self._in_idx

    def outputIndex(self):
        return self._out_idx


class RichNode:
    def __init__(self, parent, name, type_name="null"):
        self._parent = parent
        self._name = name
        self._type_name = type_name
        self._children = []
        self.boxes = []
        self.notes = []
        self._parms = {
            "a": RichParm("a", 1.0, is_default=True),
            "b": RichParm("b", 2.0, is_default=True),
            "ramp": RichParm("ramp", {"basis": ("Linear",), "keys": (0.0,), "values": (0.0,)}, ptype="Ramp"),
            "items": RichParm("items", 0, is_default=True, ptype="Int"),
            "val1": RichParm("val1", 0.0, is_default=True),
            "val2": RichParm("val2", 0.0, is_default=True),
        }
        self._inputs = [None, None]
        self._named_inputs = {}
        self._pos = (0.0, 0.0)
        self._color = (0.5, 0.5, 0.5)
        self._comment = ""
        self._display = self._render = self._bypass = self._template = False

    def path(self):
        if self._parent is None:
            return "/" + self._name
        return self._parent.path().rstrip("/") + "/" + self._name

    def name(self):
        return self._name

    def parent(self):
        return self._parent

    def type(self):
        return types.SimpleNamespace(name=lambda: self._type_name, maxNumInputs=lambda: 2)

    def children(self):
        return list(self._children)

    def node(self, name):
        return next((c for c in self._children if c.name() == name), None)

    def createNode(self, node_type, name=""):
        name = name or node_type
        if self.node(name):
            raise ValueError(f"name clash: {name}")
        child = RichNode(self, name, node_type)
        self._children.append(child)
        return child

    def createNetworkBox(self, name=None):
        box = FakeBox(self, name or f"box{len(self.boxes)+1}")
        self.boxes.append(box)
        return box

    def createStickyNote(self, name=None):
        note = FakeNote(self, name or f"note{len(self.notes)+1}")
        self.notes.append(note)
        return note

    def parms(self):
        return list(self._parms.values())

    def parm(self, name):
        return self._parms.get(name)

    def inputs(self):
        return list(self._inputs)

    def inputConnections(self):
        conns = []
        for idx, src in enumerate(self._inputs):
            if src is not None:
                conns.append(FakeConn(src, input_idx=idx, output_idx=0))
        for in_name, (src, out_spec) in self._named_inputs.items():
            if src is not None:
                conns.append(FakeConn(
                    src,
                    input_name=in_name,
                    output_name=out_spec if isinstance(out_spec, str) else None,
                    output_idx=out_spec if isinstance(out_spec, int) else 0,
                ))
        return conns

    def outputConnections(self):
        out = []
        if self._parent is None:
            return out
        for sibling in self._parent.children():
            for idx, src in enumerate(sibling._inputs):
                if src is self:
                    out.append(FakeOutConn(sibling, in_idx=idx, out_idx=0))
        return out

    def setInput(self, slot, src, out_idx=0):
        self._inputs[slot] = src

    def setNamedInput(self, input_name, src, output):
        self._named_inputs[input_name] = (src, output)

    def position(self):
        return self._pos

    def setPosition(self, pos):
        self._pos = tuple(pos)

    def color(self):
        return self._color

    def setColor(self, col):
        self._color = tuple(col)

    def comment(self):
        return self._comment

    def setComment(self, c):
        self._comment = c

    def isDisplayFlagSet(self):
        return self._display

    def setDisplayFlag(self, v):
        self._display = bool(v)

    def isRenderFlagSet(self):
        return self._render

    def setRenderFlag(self, v):
        self._render = bool(v)

    def isBypassed(self):
        return self._bypass

    def bypass(self, v):
        self._bypass = bool(v)

    def isTemplateFlagSet(self):
        return self._template

    def setTemplateFlag(self, v):
        self._template = bool(v)

    def isSelected(self):
        return False

    def destroy(self):
        self._parent._children.remove(self)


class RichHou:
    def __init__(self, root):
        self.root = root
        self.update = "Auto"
        self.updateMode = types.SimpleNamespace(Manual="Manual")
        self.undos = types.SimpleNamespace(group=lambda _label: _NullCtx())

    def node(self, path):
        if path == self.root.path():
            return self.root
        parts = path.strip("/").split("/")
        root_parts = self.root.path().strip("/").split("/")
        if parts[:len(root_parts)] != root_parts:
            return None
        cur = self.root
        for part in parts[len(root_parts):]:
            cur = cur.node(part)
            if cur is None:
                return None
        return cur

    def sessionId(self):
        return 42

    def updateModeSetting(self):
        return self.update

    def setUpdateModeSetting(self, mode):
        self.update = mode


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class RichPatchServer(GraphPatchMixin):
    def __init__(self):
        self.scope = RichNode(RichNode(None, "obj", "obj"), "asset", "geo")
        self.hou = RichHou(self.scope)


class GraphPatchV2Tests(unittest.TestCase):
    def setUp(self):
        self.server = RichPatchServer()
        self.adapter = TypeAdapter(GraphOperation)

    def test_pydantic_models_validate_all_v2_ops(self):
        samples = [
            {"op": "create", "alias": "sub", "node_type": "subnet", "name": "sub", "color": [0.1, 0.2, 0.3]},
            {"op": "set_expression", "target": "@sub", "parameter": "a", "expression": "ch('../b')", "language": "hscript"},
            {"op": "set_ramp", "target": "@sub", "parameter": "ramp", "keys": [0.0, 1.0], "values": [0.0, 1.0]},
            {"op": "set_multiparm", "target": "@sub", "parameter": "items", "instances": [{"val#": 3.0}]},
            {"op": "connect_named", "source": "@sub", "target": "@sub", "input_name": "base_color", "output_name": "out"},
            {"op": "disconnect_named", "target": "@sub", "input_name": "base_color"},
            {"op": "delete", "target": "/obj/asset/old"},
            {"op": "set_color", "target": "@sub", "color": [0.8, 0.2, 0.2]},
            {"op": "create_network_box", "name": "b1", "comment": "core", "nodes": ["@sub"]},
            {"op": "create_sticky_note", "text": "hello", "position": [0, 1], "size": [3, 2]},
        ]
        for raw in samples:
            parsed = self.adapter.validate_python(raw)
            self.assertEqual(parsed.op, raw["op"])

    def test_nested_subnet_expressions_ramps_multiparms_named_color_box_note(self):
        rev = self.server.get_graph_revision("/obj/asset", depth="recursive")["revision"]
        res = self.server.apply_graph_patch(
            "/obj/asset",
            [
                {"op": "create", "alias": "sub", "node_type": "subnet", "name": "sub1", "color": [0.2, 0.6, 0.9]},
                {"op": "create", "alias": "img", "node_type": "mtlximage", "name": "img", "parent": "@sub"},
                {"op": "create", "alias": "surf", "node_type": "mtlxstandard_surface", "name": "surf", "parent": "@sub"},
                {"op": "connect_named", "source": "@img", "target": "@surf", "input_name": "base_color", "output_name": "out"},
                {"op": "set_expression", "target": "@surf", "parameter": "a", "expression": "ch('../b') * 2"},
                {"op": "set_ramp", "target": "@surf", "parameter": "ramp", "keys": [0.0, 1.0], "values": [0.1, 0.9]},
                {"op": "set_multiparm", "target": "@surf", "parameter": "items", "instances": [{"val#": 11.0}, {"val#": 22.0}]},
                {"op": "create_network_box", "name": "box_core", "comment": "Subnets", "nodes": ["@sub"]},
                {"op": "create_sticky_note", "text": "V2 graph patch"},
            ],
            expected_revision=rev,
            idempotency_key="v2-rich-1",
            allow_nested=True,
        )
        self.assertEqual(res["state"], "applied")
        sub = self.server.scope.node("sub1")
        self.assertEqual(sub.color(), (0.2, 0.6, 0.9))
        surf = sub.node("surf")
        self.assertEqual(surf.parm("a").expression(), "ch('../b') * 2")
        self.assertEqual(surf.parm("items").eval(), 2)
        self.assertEqual(surf.parm("val1").eval(), 11.0)
        self.assertEqual(surf.parm("val2").eval(), 22.0)
        self.assertEqual(surf._named_inputs["base_color"][0], sub.node("img"))
        self.assertEqual(len(self.server.scope.boxes), 1)
        self.assertTrue(self.server.scope.boxes[0].fitted)
        self.assertEqual(len(self.server.scope.notes), 1)

    def test_delete_rollback_restores_node_parms_and_wiring(self):
        a = self.server.scope.createNode("null", "src")
        b = self.server.scope.createNode("null", "mid")
        c = self.server.scope.createNode("null", "dst")
        b.parm("a").set(7.5)
        b.setComment("keep me")
        b.setColor((0.9, 0.1, 0.1))
        b.setInput(0, a)
        c.setInput(0, b)
        c.parm("b").fail_on = 999.0

        before = self.server.get_graph_revision("/obj/asset")["revision"]
        res = self.server.apply_graph_patch(
            "/obj/asset",
            [
                {"op": "delete", "target": b.path()},
                {"op": "set_parameters", "target": c.path(), "values": {"b": 999.0}},
            ],
            expected_revision=before,
        )
        self.assertEqual(res["state"], "rolled_back")
        restored = self.server.scope.node("mid")
        self.assertIsNotNone(restored)
        self.assertEqual(restored.parm("a").eval(), 7.5)
        self.assertEqual(restored.comment(), "keep me")
        self.assertEqual(restored.color(), (0.9, 0.1, 0.1))
        self.assertIs(restored.inputs()[0], a)
        self.assertIs(c.inputs()[0], restored)

    def test_recursive_parent_path_rejected_without_allow_nested(self):
        sub = self.server.scope.createNode("subnet", "sub")
        res = self.server.apply_graph_patch(
            "/obj/asset",
            [{"op": "create", "alias": "x", "node_type": "null", "name": "x", "parent": sub.path()}],
            allow_nested=False,
        )
        self.assertEqual(res["state"], "preflight_failed")

    def test_expression_rollback_restores_scalar_and_expression(self):
        node = self.server.scope.createNode("null", "target")
        node.parm("a").set(3.25)
        node.parm("b").setExpression("ch('../old')", language="hscript")
        node.parm("val1").fail_on = 777.0
        before = self.server.get_graph_revision("/obj/asset")["revision"]
        res = self.server.apply_graph_patch(
            "/obj/asset",
            [
                {"op": "set_expression", "target": node.path(), "parameter": "a", "expression": "ch('../x')", "language": "hscript"},
                {"op": "set_expression", "target": node.path(), "parameter": "b", "expression": "ch('../new')", "language": "python"},
                {"op": "set_parameters", "target": node.path(), "values": {"val1": 777.0}},
            ],
            expected_revision=before,
        )
        self.assertEqual(res["state"], "rolled_back")
        self.assertEqual(node.parm("a").eval(), 3.25)
        with self.assertRaises(RuntimeError):
            node.parm("a").expression()
        self.assertEqual(node.parm("b").expression(), "ch('../old')")
        self.assertEqual(node.parm("b").expressionLanguage(), "hscript")

    def test_ramp_multiparm_named_ports_color_box_note_rollback(self):
        src1 = self.server.scope.createNode("mtlximage", "img1")
        src2 = self.server.scope.createNode("mtlximage", "img2")
        dst = self.server.scope.createNode("mtlxstandard_surface", "surf")
        dst.parm("ramp").set({"basis": ("Linear",), "keys": (0.25,), "values": (0.5,)})
        dst.parm("items").set(1)
        dst.parm("val1").set(4.5)
        dst.setNamedInput("base_color", src1, "out")
        dst.setColor((0.1, 0.2, 0.3))
        dst.parm("val2").fail_on = 888.0

        before = self.server.get_graph_revision("/obj/asset")["revision"]
        res = self.server.apply_graph_patch(
            "/obj/asset",
            [
                {"op": "set_ramp", "target": dst.path(), "parameter": "ramp", "keys": [0.0, 1.0], "values": [0.0, 1.0]},
                {"op": "set_multiparm", "target": dst.path(), "parameter": "items", "instances": [{"val#": 10.0}, {"val#": 20.0}]},
                {"op": "connect_named", "source": src2.path(), "target": dst.path(), "input_name": "base_color", "output_name": "rgb"},
                {"op": "disconnect_named", "target": dst.path(), "input_name": "base_color"},
                {"op": "set_color", "target": dst.path(), "color": [0.9, 0.9, 0.9]},
                {"op": "create_network_box", "name": "tmp_box", "comment": "temp", "nodes": [dst.path()]},
                {"op": "create_sticky_note", "name": "tmp_note", "text": "temp note"},
                {"op": "set_parameters", "target": dst.path(), "values": {"val2": 888.0}},
            ],
            expected_revision=before,
        )
        self.assertEqual(res["state"], "rolled_back")
        self.assertEqual(dst.parm("ramp").eval()["keys"], (0.25,))
        self.assertEqual(dst.parm("items").eval(), 1)
        self.assertEqual(dst.parm("val1").eval(), 4.5)
        self.assertEqual(dst._named_inputs["base_color"], (src1, "out"))
        self.assertEqual(dst.color(), (0.1, 0.2, 0.3))
        self.assertEqual(self.server.scope.boxes, [])
        self.assertEqual(self.server.scope.notes, [])

    def test_recursive_revision_detects_grandchild_edit_while_shallow_does_not(self):
        sub = self.server.scope.createNode("subnet", "sub")
        child = sub.createNode("null", "inner")
        shallow_before = self.server.get_graph_revision("/obj/asset", depth="direct_children")["revision"]
        rec_before = self.server.get_graph_revision("/obj/asset", depth="recursive")["revision"]

        child.parm("a").set(42.0)

        shallow_after = self.server.get_graph_revision("/obj/asset", depth="direct_children")["revision"]
        rec_after = self.server.get_graph_revision("/obj/asset", depth="recursive")["revision"]
        self.assertEqual(shallow_before, shallow_after)
        self.assertNotEqual(rec_before, rec_after)


if __name__ == "__main__":
    unittest.main()
