import os
import sys
import tempfile
import types
import unittest

from houdinilens_hda import HdaInspectionMixin


class FakeSection:
    def __init__(self, content=""):
        self.content = content

    def setContents(self, content):
        self.content = content


class FakeParm:
    def __init__(self, name):
        self._name = name
        self.expr = None

    def name(self):
        return self._name

    def path(self):
        return f"/obj/hda1/{self._name}"

    def setExpression(self, expr):
        self.expr = expr


class FakePTG:
    def __init__(self):
        self.items = {}

    def find(self, name):
        return self.items.get(name)

    def append(self, tmpl):
        self.items[tmpl["name"]] = tmpl

    def replace(self, name, tmpl):
        self.items[name] = tmpl


class FakeDef:
    def __init__(self, type_name, library_path):
        self._type_name = type_name
        self._library_path = library_path
        self._ptg = FakePTG()
        self._sections = {}
        self.saved_to = None
        self.copied_versions = []

    def nodeTypeName(self):
        return self._type_name

    def nodeTypeCategory(self):
        return types.SimpleNamespace(name=lambda: "Sop")

    def description(self):
        return "My Asset"

    def libraryFilePath(self):
        return self._library_path

    def version(self):
        return self._type_name.split("::")[-1]

    def minNumInputs(self):
        return 0

    def maxNumInputs(self):
        return 1

    def comment(self):
        return ""

    def isInstalled(self):
        return True

    def isPreferred(self):
        return True

    def parmTemplateGroup(self):
        return self._ptg

    def setParmTemplateGroup(self, ptg):
        self._ptg = ptg

    def sections(self):
        return self._sections

    def addSection(self, name, content):
        self._sections[name] = FakeSection(content)

    def save(self, path):
        self.saved_to = path

    def copyToHDAFile(self, path, new_name):
        new_def = FakeDef(new_name, path)
        self.copied_versions.append(new_def)
        FakeHdaHou.defs_in_file.append(new_def)


class FakeHdaHou:
    defs_in_file = []


class HdaV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = os.path.join(self.tmp.name, "asset.hda")
        with open(self.lib, "wb") as f:
            f.write(b"hda-bytes")
        self.defn = FakeDef("studio::masonry::1.0", self.lib)
        FakeHdaHou.defs_in_file = [self.defn]

        self.child = types.SimpleNamespace(
            _amp=FakeParm("amp"),
            parm=lambda name: self.child._amp if name == "amp" else None,
            path=lambda: "/obj/hda1/noise1",
        )
        self.node = types.SimpleNamespace(
            path=lambda: "/obj/hda1",
            type=lambda: types.SimpleNamespace(definition=lambda: self.defn, name=lambda: self.defn.nodeTypeName()),
            node=lambda name: self.child if name == "noise1" else None,
            parmTemplateGroup=lambda: types.SimpleNamespace(parmTemplates=lambda: ()),
            fileReferences=lambda **kw: (
                (FakeParm("tex"), "/tmp/leak_texture.png"),
                (FakeParm("cache"), "$HIP/missing_cache.bgeo.sc"),
            ),
            errors=lambda: (),
            warnings=lambda: (),
            isLockedHDA=lambda: False,
        )

        self.old_hou = sys.modules.get("hou")
        sys.modules["hou"] = types.SimpleNamespace(
            node=lambda p: self.node if p == "/obj/hda1" else None,
            nodeTypeCategories=lambda: {"Sop": types.SimpleNamespace(nodeTypes=lambda: {})},
            expandString=lambda s: s.replace("$HIP", self.tmp.name),
            hda=types.SimpleNamespace(
                definitionsInFile=lambda _p: list(FakeHdaHou.defs_in_file),
                reloadFile=lambda _p: None,
            ),
            ParmTemplateGroup=FakePTG,
            FolderParmTemplate=lambda name, label, **kw: {"kind": "folder", "name": name, "label": label, **kw},
            FloatParmTemplate=lambda name, label, size, **kw: {"kind": "float", "name": name, "label": label, "size": size, **kw},
            IntParmTemplate=lambda name, label, size, **kw: {"kind": "int", "name": name, "label": label, "size": size, **kw},
            ToggleParmTemplate=lambda name, label, **kw: {"kind": "toggle", "name": name, "label": label, **kw},
            StringParmTemplate=lambda name, label, size, **kw: {"kind": "string", "name": name, "label": label, "size": size, **kw},
            MenuParmTemplate=lambda name, label, items, **kw: {"kind": "menu", "name": name, "label": label, "items": items, **kw},
            SeparatorParmTemplate=lambda name: {"kind": "separator", "name": name},
            folderType=types.SimpleNamespace(Tabs="Tabs"),
            stringParmType=types.SimpleNamespace(FileReference="FileReference"),
            parmLook=types.SimpleNamespace(ColorSquare="ColorSquare"),
            parmNamingScheme=types.SimpleNamespace(RGBA="RGBA"),
        )
        self.server = HdaInspectionMixin()

    def tearDown(self):
        if self.old_hou is None:
            sys.modules.pop("hou", None)
        else:
            sys.modules["hou"] = self.old_hou
        self.tmp.cleanup()

    def test_configure_hda_interface_promotes_and_binds_children(self):
        res = self.server.configure_hda_interface(
            "/obj/hda1",
            parameters=[
                {
                    "name": "controls",
                    "type": "folder",
                    "label": "Controls",
                    "children": [
                        {"name": "amplitude", "type": "float", "default": 1.0, "bind_to": "noise1/amp"},
                    ],
                },
            ],
            bind_children=True,
        )
        self.assertEqual(res["target"], "hda_definition")
        self.assertEqual(res["leaf_count"], 1)
        self.assertEqual(self.child._amp.expr, 'ch("../amplitude")')
        self.assertIn("controls", self.defn._ptg.items)

    def test_update_hda_definition_bumps_version_and_writes_sections(self):
        res = self.server.update_hda_definition(
            "/obj/hda1",
            new_version="1.1",
            python_module="def hello():\n    return 'ok'\n",
            help_text="# Masonry Tool",
        )
        self.assertEqual(res["type_name"], "studio::masonry::1.1")
        self.assertEqual(sorted(res["updated_sections"]), ["Help", "PythonModule"])
        new_def = self.defn.copied_versions[0]
        self.assertEqual(new_def._sections["PythonModule"].content.splitlines()[0], "def hello():")
        self.assertEqual(new_def.saved_to, self.lib)

    def test_update_hda_definition_refuses_silent_overwrite(self):
        with self.assertRaises(ValueError):
            self.server.update_hda_definition("/obj/hda1", help_text="oops")

    def test_audit_hda_portability_detects_leaks_missing_and_unlocked(self):
        audit = self.server.audit_hda_portability("/obj/hda1")
        self.assertFalse(audit["portable"])
        self.assertIn("hda_instance_unlocked", audit["issues"])
        self.assertIn("external_path_leaks", audit["issues"])
        self.assertIn("missing_referenced_files", audit["issues"])


if __name__ == "__main__":
    unittest.main()
