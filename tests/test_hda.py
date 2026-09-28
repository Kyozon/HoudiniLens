import os
import pathlib
import sys
import tempfile
import types
import unittest

from houdinilens_hda import HdaInspectionMixin


class FakeDefinition:
    def __init__(self, type_name="studio::tool::1.0", category="Sop", library="/assets/tool.hda"):
        self._type_name = type_name
        self._category = category
        self._library = library

    def nodeTypeName(self):
        return self._type_name

    def nodeTypeCategory(self):
        return types.SimpleNamespace(name=lambda: self._category)

    def description(self):
        return "Tool label"

    def libraryFilePath(self):
        return self._library

    def version(self):
        return "1.0"

    def minNumInputs(self):
        return 0

    def maxNumInputs(self):
        return 1

    def comment(self):
        return "test asset"

    def isInstalled(self):
        return True

    def isPreferred(self):
        return True


class FakeParm:
    def path(self):
        return "/obj/asset/file"


class FakeNodeType:
    def __init__(self, definition=None):
        self._definition = definition

    def definition(self):
        return self._definition

    def name(self):
        return self._definition.nodeTypeName() if self._definition else "subnet"

    def category(self):
        return types.SimpleNamespace(name=lambda: "Sop")


class FakeSource:
    def __init__(self, parent):
        self._parent = parent
        self.destroyed = False
        self.selected = True
        self.current = True
        self.name_value = "asset"
        self.type_value = FakeNodeType()

    def path(self):
        return "/obj/asset"

    def type(self):
        return self.type_value

    def parent(self):
        return self._parent

    def children(self):
        return ()

    def canCreateDigitalAsset(self):
        return True

    def isCurrent(self):
        return self.current

    def isSelected(self):
        return self.selected

    def setSelected(self, selected):
        self.selected = selected

    def setCurrent(self, current, clear_all_selected=False):
        self.current = current


class FakeCopy(FakeSource):
    def __init__(self, parent, state):
        super().__init__(parent)
        self.state = state
        self.path_value = "/obj/copy"

    def path(self):
        return self.path_value

    def setName(self, name):
        self.name_value = name
        self.path_value = "/obj/" + name

    def createDigitalAsset(self, **kwargs):
        with open(kwargs["hda_file_name"], "w") as library:
            library.write(kwargs["name"] + "|Sop")
        self.state["staged_path"] = kwargs["hda_file_name"]
        self.state["created_args"] = kwargs
        return self

    def destroy(self):
        self.destroyed = True


class FakeParent:
    pass


class FakeHou:
    def __init__(self, source, state):
        self.source = source
        self.state = state
        self.category = types.SimpleNamespace(nodeTypes=lambda: {})
        self.hda = types.SimpleNamespace(
            uninstallFile=self.uninstall_file,
            installFile=self.install_file,
            definitionsInFile=self.definitions_in_file,
        )

    def node(self, path):
        return self.source if path == self.source.path() else None

    def nodeTypeCategories(self):
        return {"Sop": self.category}

    def copyNodesTo(self, nodes, parent):
        self.state["copied"] = True
        copied = FakeCopy(parent, self.state)
        self.state["copy"] = copied
        return (copied,)

    def selectedNodes(self):
        return (self.source,) if self.source.selected else ()

    def clearAllSelected(self):
        self.source.selected = False

    def uninstall_file(self, path, **kwargs):
        self.state.setdefault("uninstalled", []).append(path)

    def install_file(self, path, **kwargs):
        self.state.setdefault("installed", []).append(path)

    def definitions_in_file(self, path):
        if self.state.get("definitions_error"):
            raise RuntimeError("simulated definition verification failure")
        with open(path) as library:
            type_name, category = library.read().split("|")
        return (FakeDefinition(type_name, category, path),)


class FakeServer(HdaInspectionMixin):
    def _flatten_parm_templates(self, templates):
        return [{"name": template.name(), "label": template.label()} for template in templates]


class HdaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.parent = FakeParent()
        self.source = FakeSource(self.parent)
        self.state = {}
        self.hou = FakeHou(self.source, self.state)
        self.old_hou = sys.modules.get("hou")
        sys.modules["hou"] = self.hou
        self.server = FakeServer()

    def tearDown(self):
        if self.old_hou is None:
            del sys.modules["hou"]
        else:
            sys.modules["hou"] = self.old_hou
        self.tmp.cleanup()

    def test_create_hda_uses_copy_and_publishes_final_path(self):
        destination = os.path.join(self.tmp.name, "tool.hda")
        result = self.server.create_hda_from_subnet(
            self.source.path(), destination, "studio::tool::1.0", label="Tool",
            min_inputs=0, max_inputs=1,
        )
        self.assertEqual(result["path"], destination)
        self.assertEqual(result["type_name"], "studio::tool::1.0")
        self.assertTrue(os.path.isfile(destination))
        self.assertTrue(self.state["copy"].destroyed)
        self.assertFalse(self.source.destroyed)
        self.assertEqual(self.source.name_value, "asset")
        self.assertTrue(self.source.selected)
        self.assertEqual(self.state["created_args"]["change_node_type"], True)
        self.assertTrue(self.state["uninstalled"][0].endswith("staged.hda"))
        self.assertEqual(self.state["installed"], [destination])

    def test_refuses_existing_library_and_unqualified_type(self):
        existing = os.path.join(self.tmp.name, "existing.hda")
        pathlib.Path(existing).write_bytes(b"preserve this library")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            self.server.create_hda_from_subnet(self.source.path(), existing, "studio::tool::1.0")
        with self.assertRaisesRegex(ValueError, "namespaced and versioned"):
            self.server.create_hda_from_subnet(
                self.source.path(), os.path.join(self.tmp.name, "new.hda"), "tool"
            )
        self.assertNotIn("copied", self.state)
        self.assertEqual(pathlib.Path(existing).read_bytes(), b"preserve this library")

    def test_post_publish_failure_removes_owned_files_and_copy(self):
        destination = os.path.join(self.tmp.name, "tool.hda")
        self.state["definitions_error"] = True
        before = set(os.listdir(self.tmp.name))

        with self.assertRaisesRegex(RuntimeError, "simulated definition verification failure"):
            self.server.create_hda_from_subnet(
                self.source.path(), destination, "studio::tool::1.0"
            )

        self.assertFalse(os.path.lexists(destination))
        self.assertEqual(set(os.listdir(self.tmp.name)), before)
        self.assertTrue(self.state["copy"].destroyed)
        self.assertFalse(self.source.destroyed)
        self.assertEqual(self.source.name_value, "asset")
        self.assertTrue(self.source.selected)

    def test_rejects_definition_collision_before_copy(self):
        definition = FakeDefinition()
        collision_type = FakeNodeType(definition)
        self.hou.category.nodeTypes = lambda: {"studio::tool::1.0": collision_type}
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.server.create_hda_from_subnet(
                self.source.path(), os.path.join(self.tmp.name, "new.hda"), "studio::tool::1.0"
            )
        self.assertNotIn("copied", self.state)

    def test_inspect_hda_returns_definition_interface_and_dependencies(self):
        definition = FakeDefinition()
        parm_template = types.SimpleNamespace(name=lambda: "file", label=lambda: "File")
        group = types.SimpleNamespace(parmTemplates=lambda: (parm_template,))
        node_type = FakeNodeType(definition)
        node = types.SimpleNamespace(
            type=lambda: node_type,
            parmTemplateGroup=lambda: group,
            fileReferences=lambda **kwargs: ((FakeParm(), "/show/texture.exr"),),
            path=lambda: "/obj/asset",
        )
        self.hou.node = lambda path: node
        result = self.server.inspect_hda("/obj/asset")
        self.assertEqual(result["type_name"], "studio::tool::1.0")
        self.assertEqual(result["parameters"], [{"name": "file", "label": "File"}])
        self.assertEqual(result["dependencies"][0]["value"], "/show/texture.exr")


if __name__ == "__main__":
    unittest.main()
