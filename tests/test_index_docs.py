import os
import tempfile
import types
import unittest

from houdinilens_docs import list_doc_topics, search_houdini_docs
from houdinilens_index import SceneIndexMixin


class FakeParm:
    def __init__(self, name, raw_val, is_default=True, expr=None):
        self._name = name
        self._raw = raw_val
        self._is_default = is_default
        self._expr = expr

    def name(self):
        return self._name

    def rawValue(self):
        return self._raw

    def eval(self):
        return self._raw

    def isAtDefault(self):
        return self._is_default

    def isLocked(self):
        return False

    def expression(self):
        if self._expr is None:
            raise RuntimeError("no expr")
        return self._expr


class FakeNode:
    def __init__(self, path, type_name="null", category="Sop", parent=None, parms=None, hda=False):
        self._path = path
        self._name = path.rsplit("/", 1)[-1]
        self._type_name = type_name
        self._cat = category
        self._parent = parent
        self._children = []
        self._parms = parms or []
        self._inputs = []
        self._outputs = []
        self._hda = hda
        self._errors = []
        self._warnings = []
        self._display = False
        self._refs = []
        if parent is not None:
            parent._children.append(self)

    def path(self):
        return self._path

    def name(self):
        return self._name

    def parent(self):
        return self._parent

    def children(self):
        return list(self._children)

    def node(self, name):
        return next((c for c in self._children if c.name() == name), None)

    def type(self):
        return types.SimpleNamespace(
            name=lambda: self._type_name,
            category=lambda: types.SimpleNamespace(name=lambda: self._cat),
            definition=(lambda: object()) if self._hda else (lambda: None),
        )

    def parms(self):
        return list(self._parms)

    def inputs(self):
        return list(self._inputs)

    def inputLabels(self):
        return ["Input 1", "Input 2"]

    def outputConnections(self):
        return [
            types.SimpleNamespace(outputNode=lambda n=dst: n, outputIndex=lambda: 0, inputIndex=lambda: 0)
            for dst in self._outputs
        ]

    def isDisplayFlagSet(self):
        return self._display

    def isRenderFlagSet(self):
        return False

    def isBypassed(self):
        return False

    def isTemplateFlagSet(self):
        return False

    def isLockedHDA(self):
        return False if self._hda else None

    def errors(self):
        return list(self._errors)

    def warnings(self):
        return list(self._warnings)

    def comment(self):
        return ""

    def cookCount(self):
        return 1

    def needsToCook(self):
        return False

    def fileReferences(self, recurse=False, include_all_refs=True):
        return list(self._refs)


class IndexServer(SceneIndexMixin):
    def __init__(self, nodes):
        self.nodes = nodes
        self.hou = types.SimpleNamespace(
            node=lambda p: self.nodes.get(p),
            expandString=lambda s: s,
        )


class IndexAndDocsTests(unittest.TestCase):
    def _build_scene(self):
        root = FakeNode("/", "root", "Manager")
        obj = FakeNode("/obj", "obj", "Manager", parent=root)
        ctrl = FakeNode("/obj/ctrl", "null", "Object", parent=obj, parms=[FakeParm("scale", 2.0, False)])
        geo = FakeNode("/obj/geo", "geo", "Object", parent=obj)
        box = FakeNode("/obj/geo/box1", "box", "Sop", parent=geo, parms=[
            FakeParm("scale", 2.0, False, expr='ch("/obj/ctrl/scale")'),
            FakeParm("unused", 0.0, True),
        ])
        merge = FakeNode("/obj/geo/merge1", "object_merge", "Sop", parent=geo, parms=[
            FakeParm("objpath1", "/obj/geo/box1", False),
        ])
        out = FakeNode("/obj/geo/OUT", "null", "Sop", parent=geo, hda=True)
        out._inputs = [merge]
        merge._outputs = [out]
        out._display = True
        stray = FakeNode("/obj/geo/stray", "null", "Sop", parent=geo)
        stray._errors = ["simulated cook error"]
        stray._refs = [(FakeParm("file", "/nonexistent/missing_tex.exr"), "/nonexistent/missing_tex.exr")]
        all_nodes = {n.path(): n for n in (root, obj, ctrl, geo, box, merge, out, stray)}
        return all_nodes

    def test_inspect_network_tiers_and_compact_text(self):
        srv = IndexServer(self._build_scene())
        summary = srv.inspect_network("/obj/geo", detail="summary")
        self.assertEqual(summary["child_count"], 4)
        self.assertNotIn("non_default_parms", summary["nodes"][0])

        std = srv.inspect_network("/obj/geo", detail="standard", output_format="compact_text")
        box_rec = next(n for n in std["nodes"] if n["name"] == "box1")
        self.assertIn("scale", box_rec["non_default_parms"])
        self.assertNotIn("unused", box_rec["non_default_parms"])
        self.assertIn("Network /obj/geo", std["text"])
        self.assertIn("ERR:simulated cook error", std["text"])

        batch = srv.inspect_nodes(["/obj/geo/box1", "/obj/geo/box2"], detail="summary")
        self.assertEqual(batch["missing_count"], 1)
        self.assertIn("/obj/geo/box1", batch["nodes"][1]["suggestions"])

    def test_trace_dependencies_includes_wires_channel_refs_object_merge_and_hda(self):
        srv = IndexServer(self._build_scene())
        trace = srv.trace_dependencies("/obj/geo/OUT", direction="upstream", include_references=True)
        kinds = {e["kind"] for e in trace["edges"]}
        self.assertEqual(kinds, {"wire", "object_merge", "channel_ref"})
        self.assertIn("/obj/geo/OUT", trace["hda_boundaries"])

    def test_audit_scene_reports_missing_files_errors_unlocked_hdas_and_strays(self):
        srv = IndexServer(self._build_scene())
        audit = srv.audit_scene("/obj", check_files=True)
        self.assertEqual(audit["missing_file_count"], 1)
        self.assertEqual(audit["error_node_count"], 1)
        self.assertEqual(audit["unlocked_hda_count"], 1)
        self.assertEqual(audit["unconnected_node_count"], 2)  # box1 (no wires) and stray

    def test_docs_search_curated_and_live_hou_api(self):
        topics = list_doc_topics()
        self.assertGreaterEqual(len(topics), 8)
        fake_hou = types.SimpleNamespace(
            node=lambda path: None,
            hipFile=types.SimpleNamespace(),
        )
        fake_hou.node.__doc__ = "Return the hou.Node object at the given path."
        res = search_houdini_docs("opencl kernel", domain="opencl")
        self.assertGreaterEqual(res["total_matches"], 1)
        self.assertEqual(res["results"][0]["domain"], "opencl")

        hou_res = search_houdini_docs("node path", domain="hom", hou_module=fake_hou)
        self.assertTrue(any(item["source"] == "hou_api" for item in hou_res["results"]))

    def test_docs_search_reads_hfs_help_zip(self):
        import zipfile

        with tempfile.TemporaryDirectory() as tmp_hfs:
            help_dir = os.path.join(tmp_hfs, "houdini", "help")
            os.makedirs(help_dir, exist_ok=True)
            zip_path = os.path.join(help_dir, "vex.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr(
                    "vex/functions/my_custom_curlnoise.txt",
                    "= my_custom_curlnoise =\nEvaluates divergence-free curl noise.\n",
                )
            prev_hfs = os.environ.get("HFS")
            os.environ["HFS"] = tmp_hfs
            try:
                res = search_houdini_docs("my_custom_curlnoise", domain="vex")
                self.assertTrue(any(item["source"] == "hfs_help:vex.zip" for item in res["results"]))
            finally:
                if prev_hfs is None:
                    os.environ.pop("HFS", None)
                else:
                    os.environ["HFS"] = prev_hfs


if __name__ == "__main__":
    unittest.main()
