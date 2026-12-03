import base64
import contextlib
import pathlib
import sys
import types
import unittest

from tests.test_server_core import load_server_module


class _FakeParm:
    def __init__(self, name, value):
        self._name = name
        self._value = value

    def name(self):
        return self._name

    def eval(self):
        return self._value

    def set(self, value):
        self._value = value


class _FakeType:
    def __init__(self, name, cat_name="Vop"):
        self._name = name
        self._cat = types.SimpleNamespace(name=lambda: cat_name)

    def name(self):
        return self._name

    def category(self):
        return self._cat


class _FakeNode:
    def __init__(self, path, type_name="mtlxstandard_surface", cat="Vop", parent=None, parms=None):
        self._path = path
        self._name = path.rsplit("/", 1)[-1]
        self._type = _FakeType(type_name, cat)
        self._parent = parent
        self._children = {}
        self._parms = {k: _FakeParm(k, v) for k, v in (parms or {}).items()}
        self.named_inputs = []
        self.cook_calls = 0
        self._stage = None

    def path(self):
        return self._path

    def name(self):
        return self._name

    def type(self):
        return self._type

    def parent(self):
        return self._parent

    def children(self):
        return list(self._children.values())

    def node(self, name):
        return self._children.get(name)

    def add_child(self, child):
        self._children[child.name()] = child
        child._parent = self
        return child

    def parm(self, name):
        return self._parms.get(name)

    def parms(self):
        return list(self._parms.values())

    def setNamedInput(self, input_name, src, output):
        self.named_inputs.append((input_name, src.path(), output))

    def cook(self, force=False):
        self.cook_calls += 1

    def stage(self):
        return self._stage

    def errors(self):
        return ()

    def warnings(self):
        return ()


class _FakePrim:
    def __init__(self, path, type_name, source_name=None, mat_binding=None):
        self._path = path
        self._type = type_name
        self._source_name = source_name
        self._mat_binding = mat_binding

    def GetPath(self):
        return self._path

    def GetName(self):
        return self._path.rsplit("/", 1)[-1]

    def GetTypeName(self):
        return self._type

    def GetAttribute(self, name):
        if name == "sourceName" and self._source_name is not None:
            return types.SimpleNamespace(IsValid=lambda: True, Get=lambda: self._source_name)
        return None

    def GetRelationship(self, name):
        if name == "material:binding" and self._mat_binding:
            return types.SimpleNamespace(IsValid=lambda: True, GetTargets=lambda: [self._mat_binding])
        return None


class _FakeStage:
    def __init__(self, prims):
        self._prims = prims

    def Traverse(self):
        return list(self._prims)


class SolarisMaterialXTests(unittest.TestCase):
    def setUp(self):
        self.srv_mod = load_server_module()
        self.srv = self.srv_mod.HoudiniMCPServer()
        self.hou = sys.modules["hou"]
        self.hou.undos = types.SimpleNamespace(group=lambda _label: contextlib.nullcontext())
        self.hou.updateModeSetting = lambda: "Manual"
        self.hou.setUpdateMode = lambda _m: None

    def test_set_material_parameters_atomic_and_recooks_lop(self):
        matlib = _FakeNode("/stage/matlib", "materiallibrary", cat="Lop")
        mat = matlib.add_child(_FakeNode("/stage/matlib/hero_mat", "subnet", cat="Vop", parms={"debug_view": 0}))
        surf = mat.add_child(_FakeNode("/stage/matlib/hero_mat/surf", "mtlxstandard_surface", cat="Vop", parms={"base": 1.0}))
        nodes = {n.path(): n for n in (matlib, mat, surf)}
        self.hou.node = lambda p: nodes.get(p)

        res = self.srv.set_material_parameters(
            "/stage/matlib/hero_mat",
            {".": {"debug_view": 1}, "surf": {"base": 0.5}},
            force_cook=True,
        )
        self.assertEqual(res["nodes_updated"], 2)
        self.assertEqual(res["recooked_lop"], "/stage/matlib")
        self.assertEqual(matlib.cook_calls, 1)
        self.assertEqual(mat.parm("debug_view").eval(), 1)
        self.assertEqual(surf.parm("base").eval(), 0.5)

        # Validation failure makes zero partial edits
        bad = self.srv.set_material_parameters(
            "/stage/matlib/hero_mat",
            {"surf": {"nonexistent_parm": 2.0}},
            force_cook=True,
        )
        self.assertEqual(bad["status"], "error")
        self.assertEqual(bad["error"]["code"], "material_edit_validation_failed")
        self.assertEqual(matlib.cook_calls, 1)

    def test_connect_vop_named(self):
        src = _FakeNode("/stage/matlib/hero_mat/img", "mtlximage")
        dst = _FakeNode("/stage/matlib/hero_mat/surf", "mtlxstandard_surface")
        nodes = {src.path(): src, dst.path(): dst}
        self.hou.node = lambda p: nodes.get(p)

        res = self.srv.connect_vop_named(src.path(), dst.path(), input_name="base_color", output_name="out")
        self.assertEqual(res["input_name"], "base_color")
        self.assertEqual(dst.named_inputs, [("base_color", src.path(), "out")])

    def test_inspect_solaris_stage(self):
        lop = _FakeNode("/stage/karma_props", "karmarenderproperties", cat="Lop")
        lop._stage = _FakeStage([
            _FakePrim("/cam", "Camera"),
            _FakePrim("/lights/sun", "DistantLight"),
            _FakePrim("/mats/rock", "Material"),
            _FakePrim("/geo/cliff", "Mesh", mat_binding="/mats/rock"),
            _FakePrim("/Render/rendersettings", "RenderSettings"),
            _FakePrim("/Render/Products/Vars/AO", "RenderVar", source_name="AO"),
        ])
        self.hou.node = lambda p: lop if p == lop.path() else None

        res = self.srv.inspect_solaris_stage("/stage/karma_props")
        self.assertEqual(res["cameras"], ["/cam"])
        self.assertEqual(res["materials"], ["/mats/rock"])
        self.assertEqual(res["render_settings"], ["/Render/rendersettings"])
        self.assertEqual(res["render_vars"][0]["name"], "AO")

    def test_new_handlers_registered(self):
        self.assertIn("set_material_parameters", self.srv.MUTATING_COMMANDS)
        self.assertIn("connect_vop_named", self.srv.MUTATING_COMMANDS)
        self.assertIn("render_solaris_preview", self.srv.MUTATING_COMMANDS)
        self.assertIn("render_solaris_preview", self.srv._job_operations())


if __name__ == "__main__":
    unittest.main()
