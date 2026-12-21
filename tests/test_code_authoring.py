import types
import unittest

from houdinilens_code import (
    CodeAuthoringMixin,
    extract_vex_channels,
    parse_code_diagnostics,
)


class FakeParm:
    def __init__(self, name, value=""):
        self._name = name
        self.value = value

    def name(self):
        return self._name

    def eval(self):
        return self.value

    def unexpandedString(self):
        return str(self.value)

    def set(self, val):
        self.value = val


class FakePTG:
    def __init__(self):
        self.items = {}

    def find(self, name):
        return self.items.get(name)

    def append(self, tmpl):
        self.items[tmpl["name"]] = tmpl

    def replace(self, name, tmpl):
        self.items[name] = tmpl


class FakeAttr:
    def __init__(self, name, dtype="Float", size=1):
        self._name = name
        self._dtype = dtype
        self._size = size

    def name(self):
        return self._name

    def dataType(self):
        return types.SimpleNamespace(name=lambda: self._dtype)

    def size(self):
        return self._size


class FakeGeo:
    def __init__(self, attrs):
        self._attrs = attrs

    def pointAttribs(self):
        return self._attrs

    def primAttribs(self):
        return []

    def vertexAttribs(self):
        return []

    def globalAttribs(self):
        return []


class FakeCodeNode:
    def __init__(self, parent, name, type_name="attribwrangle"):
        self._parent = parent
        self._name = name
        self._type_name = type_name
        parm_name = "kernelcode" if type_name == "opencl" else ("python" if type_name == "python" else "snippet")
        self._parms = {parm_name: FakeParm(parm_name, ""), "class": FakeParm("class", 2)}
        self._ptg = FakePTG()
        self._inputs = []
        self._errors = []
        self._warnings = []
        self._geo = FakeGeo([FakeAttr("P", "Float", 3)])

    def path(self):
        return f"{self._parent.path()}/{self._name}"

    def name(self):
        return self._name

    def type(self):
        return types.SimpleNamespace(name=lambda: self._type_name)

    def parm(self, name):
        return self._parms.get(name)

    def parmTemplateGroup(self):
        return self._ptg

    def setParmTemplateGroup(self, ptg):
        self._ptg = ptg
        for name in ptg.items:
            if name not in self._parms:
                self._parms[name] = FakeParm(name, 0.0)

    def inputs(self):
        return list(self._inputs)

    def geometry(self):
        return self._geo

    def cook(self, force=False):
        code = self._parms.get("snippet", self._parms.get("kernelcode", self._parms.get("python"))).eval()
        if "BAD_SYNTAX" in code:
            self._errors = ["Error(2, 5): Syntax error near 'BAD_SYNTAX'\nextra detail line"]
            self._warnings = []
        else:
            self._errors = []
            self._geo = FakeGeo([FakeAttr("P", "Float", 3), FakeAttr("mask", "Float", 1)])

    def errors(self):
        return list(self._errors)

    def warnings(self):
        return list(self._warnings)

    def destroy(self):
        self._parent.children_map.pop(self._name, None)


class FakeParent:
    def __init__(self):
        self.children_map = {}

    def path(self):
        return "/obj/geo1"

    def node(self, name):
        return self.children_map.get(name)

    def createNode(self, node_type, name=""):
        node = FakeCodeNode(self, name or node_type, node_type)
        self.children_map[node.name()] = node
        return node


class FakeHou:
    def __init__(self, parent):
        self.parent = parent
        self.undos = types.SimpleNamespace(group=lambda _l: _NullCtx())
        self.rampParmType = types.SimpleNamespace(Float="Float", Color="Color")
        self.parmLook = types.SimpleNamespace(ColorSquare="ColorSquare")
        self.parmNamingScheme = types.SimpleNamespace(RGBA="RGBA")
        self.stringParmType = types.SimpleNamespace(FileReference="FileReference")

    def node(self, path):
        if path == self.parent.path():
            return self.parent
        prefix = self.parent.path() + "/"
        if path.startswith(prefix):
            return self.parent.node(path[len(prefix):])
        return None

    def FloatParmTemplate(self, name, label, size, **kw):
        return {"kind": "float", "name": name, "label": label, "size": size, **kw}

    def IntParmTemplate(self, name, label, size, **kw):
        return {"kind": "int", "name": name, "label": label, "size": size, **kw}

    def StringParmTemplate(self, name, label, size, **kw):
        return {"kind": "string", "name": name, "label": label, "size": size, **kw}

    def RampParmTemplate(self, name, label, rtype, **kw):
        return {"kind": "ramp", "name": name, "label": label, "rtype": rtype, **kw}


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class CodeServer(CodeAuthoringMixin):
    def __init__(self):
        self.parent = FakeParent()
        self.hou = FakeHou(self.parent)


class CodeAuthoringTests(unittest.TestCase):
    def test_extract_vex_channels(self):
        code = 'float a = chf("amp"); int s = chi("seed"); vector v = chv("dir"); float r = chramp("falloff", @u);'
        chans = extract_vex_channels(code)
        by_name = {c["name"]: c["type"] for c in chans}
        self.assertEqual(by_name, {"amp": "float", "seed": "int", "dir": "vector3", "falloff": "ramp_float"})

    def test_parse_code_diagnostics_per_line_only(self):
        code = "float x = 1;\nBAD_SYNTAX;\n"
        diags = parse_code_diagnostics(
            ["Error(2, 5): unexpected token\nunrelated trailing line"],
            code,
        )
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]["line"], 2)
        self.assertEqual(diags[0]["column"], 5)
        self.assertEqual(diags[0]["context_line"], "BAD_SYNTAX;")

        ocl = parse_code_diagnostics(["<program>:1:12: error: undeclared identifier"], "kernel void f() {}")
        self.assertEqual(ocl[0]["line"], 1)
        self.assertEqual(ocl[0]["severity"], "error")

    def test_author_create_auto_ch_parms_diff_and_search_replace(self):
        srv = CodeServer()
        src = srv.parent.createNode("null", "in_node")
        src._geo = FakeGeo([FakeAttr("P", "Float", 3)])

        res = srv.author_node_code(
            parent_path="/obj/geo1",
            node_type="attribwrangle",
            name="mask_wrangle",
            run_over="points",
            code='float amp = chf("amp");\nf@mask = amp;',
            auto_create_ch_parms=True,
            verify=True,
        )
        self.assertTrue(res["created"])
        self.assertTrue(res["passed"])
        self.assertIn("amp", res["spare_parameters_applied"])
        node = srv.parent.node("mask_wrangle")
        node._inputs = [src]
        self.assertEqual(node.parm("class").eval(), 2)

        # Patch with search_replace to trigger diagnostic, verify error parsed & diff tracked on fix.
        bad = srv.author_node_code(
            path=node.path(),
            search_replace=[{"search": "f@mask = amp;", "replace": "BAD_SYNTAX;"}],
            verify=True,
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["diagnostics"][0]["line"], 2)

        fixed = srv.author_node_code(
            path=node.path(),
            search_replace=[{"search": "BAD_SYNTAX;", "replace": "f@mask = amp * 2.0;"}],
            verify=True,
        )
        self.assertTrue(fixed["passed"])
        self.assertEqual(fixed["attribute_diff"]["added"]["point"][0]["name"], "mask")

        # Ambiguous search fails atomically without altering code.
        with self.assertRaises(ValueError):
            srv.author_node_code(
                path=node.path(),
                search_replace=[{"search": "amp", "replace": "gain"}],
            )
        self.assertIn("f@mask = amp * 2.0;", node.parm("snippet").eval())


if __name__ == "__main__":
    unittest.main()
