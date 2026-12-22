import contextlib
import types
import unittest

from houdinilens_coedit import CoEditMixin, compute_graph_diff
from houdinilens_graph import GraphPatchMixin


class _FakeParm:
    def __init__(self, name, value):
        self._name = name
        self._value = value
        self._expr = None
        self._lang = None

    def name(self):
        return self._name

    def eval(self):
        return self._value

    def set(self, val):
        self._value = val

    def expression(self):
        if self._expr is None:
            raise RuntimeError("No expression")
        return self._expr

    def expressionLanguage(self):
        return self._lang

    def setExpression(self, expr, language=None):
        self._expr = expr
        self._lang = language

    def deleteAllKeyframes(self):
        self._expr = None
        self._lang = None

    def isAtDefault(self):
        return False

    def keyframes(self):
        return []

    def rawValue(self):
        return str(self._value)

    def parmTemplate(self):
        return types.SimpleNamespace(type=lambda: types.SimpleNamespace(name=lambda: "Float"))


class _FakeNode:
    def __init__(self, hou_ref, parent, node_type, name):
        self._hou = hou_ref
        self._parent = parent
        self._type = node_type
        self._name = name
        self._children = {}
        self._parms = {"scale": _FakeParm("scale", 1.0)} if node_type != "geo" else {}
        self._inputs = {}
        self._flags = {"display": False, "render": False, "bypass": False, "template": False}
        self._pos = (0.0, 0.0)
        self._color = (0.8, 0.8, 0.8)
        self._comment = ""
        self._cook_count = 0

    def name(self):
        return self._name

    def setName(self, n):
        old = self._name
        self._name = n
        if self._parent is not None and old in self._parent._children:
            del self._parent._children[old]
            self._parent._children[n] = self

    def path(self):
        if self._parent is None:
            return "/" + self._name if self._name else "/"
        base = self._parent.path().rstrip("/")
        return f"{base}/{self._name}"

    def parent(self):
        return self._parent

    def type(self):
        return types.SimpleNamespace(name=lambda: self._type)

    def children(self):
        return list(self._children.values())

    def node(self, rel):
        return self._children.get(rel)

    def createNode(self, ntype, nname=None):
        name = nname or f"{ntype}_{len(self._children) + 1}"
        if name in self._children:
            raise ValueError(f"Duplicate node name: {name}")
        child = _FakeNode(self._hou, self, ntype, name)
        self._children[name] = child
        return child

    def destroy(self):
        if self._parent is not None:
            self._parent._children.pop(self._name, None)

    def parms(self):
        return list(self._parms.values())

    def parm(self, name):
        return self._parms.get(name)

    def parmTuple(self, name):
        return None

    def setInput(self, idx, src, out_idx=0):
        if src is None:
            self._inputs.pop(idx, None)
        else:
            self._inputs[idx] = (src, out_idx)

    def inputConnections(self):
        out = []
        for idx, (src, oidx) in sorted(self._inputs.items()):
            out.append(types.SimpleNamespace(
                inputNode=lambda s=src: s,
                inputIndex=lambda i=idx: i,
                outputIndex=lambda o=oidx: o,
            ))
        return out

    def inputs(self):
        if not self._inputs:
            return []
        mx = max(self._inputs)
        return [self._inputs.get(i, (None, 0))[0] for i in range(mx + 1)]

    def outputs(self):
        return []

    def outputConnections(self):
        return []

    def position(self):
        return self._pos

    def setPosition(self, p):
        self._pos = tuple(p)

    def color(self):
        return types.SimpleNamespace(rgb=lambda: self._color)

    def setColor(self, c):
        self._color = tuple(c.rgb()) if hasattr(c, "rgb") else tuple(c)

    def comment(self):
        return self._comment

    def setComment(self, text):
        self._comment = text

    def isDisplayFlagSet(self):
        return self._flags["display"]

    def setDisplayFlag(self, v):
        if v and self._parent is not None:
            for c in self._parent._children.values():
                c._flags["display"] = False
        self._flags["display"] = bool(v)

    def isRenderFlagSet(self):
        return self._flags["render"]

    def setRenderFlag(self, v):
        self._flags["render"] = bool(v)

    def isBypassed(self):
        return self._flags["bypass"]

    def bypass(self, v):
        self._flags["bypass"] = bool(v)

    def isTemplateFlagSet(self):
        return self._flags["template"]

    def setTemplateFlag(self, v):
        self._flags["template"] = bool(v)

    def cook(self, force=False):
        self._cook_count += 1


class _UndoRecorder:
    def __init__(self):
        self.labels = []
        self.active = []

    @contextlib.contextmanager
    def group(self, label):
        self.labels.append(label)
        self.active.append(label)
        try:
            yield
        finally:
            self.active.pop()


class _FakeHou:
    def __init__(self):
        self.undos = _UndoRecorder()
        self.root = _FakeNode(self, None, "root", "")
        self.obj = self.root.createNode("obj", "obj")
        self.geo = self.obj.createNode("geo", "asset")
        self.selected = []

    def node(self, path):
        if path == "/":
            return self.root
        cur = self.root
        for part in [p for p in str(path).split("/") if p]:
            cur = cur._children.get(part)
            if cur is None:
                return None
        return cur

    def selectedNodes(self):
        return list(self.selected)

    def Color(self, rgb):
        return types.SimpleNamespace(rgb=lambda: tuple(rgb))


class _Host(GraphPatchMixin, CoEditMixin):
    def __init__(self, fake_hou):
        self._hou_override = fake_hou

    def _graph_hou(self):
        return self._hou_override


class CoEditUndoForkTests(unittest.TestCase):
    def test_undo_group_wraps_commit_and_rollback(self):
        fh = _FakeHou()
        host = _Host(fh)
        rev = host.get_graph_revision("/obj/asset")["revision"]
        res = host.apply_graph_patch(
            "/obj/asset",
            [{"op": "create", "node_type": "box", "name": "box1", "alias": "b"}],
            expected_revision=rev,
            undo_label="Build hero box",
        )
        self.assertEqual(res["state"], "applied")
        self.assertEqual(res["undo_group"], "Build hero box")
        self.assertEqual(fh.undos.labels, ["Build hero box"])
        self.assertEqual(fh.undos.active, [])

        # Rollback case still closes undo group cleanly.
        rev2 = res["revision"]
        fail_res = host.apply_graph_patch(
            "/obj/asset",
            [
                {"op": "create", "node_type": "null", "name": "tmp_n", "alias": "tn"},
                {"op": "set_parameters", "target": "@tn", "values": {"nonexistent_parm": 99}},
            ],
            expected_revision=rev2,
            undo_label="Failing patch",
        )
        self.assertIn(fail_res["state"], {"preflight_failed", "rolled_back"})
        self.assertEqual(fh.undos.active, [])

    def test_live_events_and_graph_diff_detect_human_edits(self):
        fh = _FakeHou()
        host = _Host(fh)
        box = fh.geo.createNode("box", "box1")
        sub = host.subscribe_live_events("/obj/asset")
        self.assertTrue(sub["subscribed"])

        # Simulate human artist selecting, tweaking a parm, adding a node, and toggling bypass.
        fh.selected = [box]
        box.parm("scale").set(2.5)
        sub_n = fh.geo.createNode("null", "OUT")
        sub_n.bypass(True)

        polled = host.poll_live_events(since_cursor=sub["cursor"], scope_path="/obj/asset")
        self.assertEqual(polled["current_selection"], ["/obj/asset/box1"])
        diff = polled["graph_diff"]
        self.assertTrue(diff["has_changes"])
        self.assertEqual(diff["added_nodes"], ["/obj/asset/OUT"])
        self.assertEqual(diff["modified_parameters"][0]["parameter"], "scale")
        self.assertEqual(diff["modified_parameters"][0]["after"], 2.5)

        empty_diff = compute_graph_diff({"nodes": {}}, {"nodes": {}})
        self.assertFalse(empty_diff["has_changes"])

    def test_fork_benchmark_and_atomic_merge(self):
        fh = _FakeHou()
        host = _Host(fh)
        box = fh.geo.createNode("box", "base_box")
        box.parm("scale").set(1.0)
        live_rev = host.get_graph_revision("/obj/asset")["revision"]

        fork = host.fork_and_benchmark_subgraph(
            "/obj/asset",
            branches=[
                {"branch_id": "scale_two", "operations": [{"op": "set_parameters", "target": "base_box", "values": {"scale": 2.0}}]},
                {"branch_id": "scale_three", "operations": [{"op": "set_parameters", "target": "base_box", "values": {"scale": 3.0}}]},
            ],
        )
        self.assertTrue(fork["live_scope_untouched"])
        self.assertEqual(fork["live_revision_before"], live_rev)
        self.assertEqual(fork["live_revision_after"], live_rev)
        # Ensure original live node stayed untouched at 1.0.
        self.assertEqual(fh.geo.node("base_box").parm("scale").eval(), 1.0)
        self.assertEqual(len(fork["branches"]), 2)

        winner_delta = next(b["delta"] for b in fork["branches"] if b["branch_id"] == "scale_two")
        # Stale revision rejected.
        conflict = host.merge_subgraph_delta("/obj/asset", winner_delta, expected_revision="stale_rev")
        self.assertEqual(conflict["state"], "conflict")

        # Valid merge updates live scope inside one undo group.
        merged = host.merge_subgraph_delta(
            "/obj/asset",
            winner_delta,
            expected_revision=live_rev,
            undo_label="Merge winning branch",
        )
        self.assertEqual(merged["state"], "applied")
        self.assertEqual(fh.geo.node("base_box").parm("scale").eval(), 2.0)
        self.assertEqual(merged["undo_group"], "Merge winning branch")


if __name__ == "__main__":
    unittest.main()
