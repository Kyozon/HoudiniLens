import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest


class Parm:
    def __init__(self, value=0):
        self.value = value

    def eval(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeNode:
    def __init__(self, parent, node_type, name):
        self.parent_node = parent
        self.node_type = node_type
        self._name = name
        self.destroyed = False
        self.rendered = False
        self.parms = {name: Parm(value) for name, value in {
            "resx": 512, "resy": 512, "aspect": 1.0, "projection": 0,
            "aperture": 36.0, "focal": 50.0, "orthowidth": 1.0,
            "t": (0, 0, 0), "r": (0, 0, 0), "picture": "", "camera": "",
            "tres": False, "res1": 0, "res2": 0, "trange": 0,
            "engine": "cpu", "resolution1": 0, "resolution2": 0,
        }.items()}
        self.data = {}

    def name(self):
        return self._name

    def path(self):
        return (self.parent_node.path().rstrip("/") + "/" + self._name) if self.parent_node else "/" + self._name

    def type(self):
        category_name = "Object" if self.parent_node and self.parent_node.path() == "/obj" else "Driver"
        return types.SimpleNamespace(name=lambda: self.node_type, category=lambda: types.SimpleNamespace(name=lambda: category_name))

    def parm(self, name):
        return self.parms.get(name)

    def parmTuple(self, name):
        return self.parms.get(name)

    def createNode(self, node_type, name):
        if node_type not in FakeHou.allowed_types:
            raise RuntimeError("node type unavailable")
        node = FakeNode(self, node_type, name)
        FakeHou.nodes[node.path()] = node
        return node

    def setPosition(self, value):
        pass

    def setUserData(self, key, value):
        self.data[key] = value

    def userData(self, key):
        return self.data.get(key)

    def destroy(self):
        self.destroyed = True
        FakeHou.nodes.pop(self.path(), None)

    def render(self):
        self.rendered = True


class FakeHou(types.ModuleType):
    allowed_types = {"null", "cam", "flipbook", "opengl", "karma", "ifd"}
    nodes = {}

    def __init__(self):
        super().__init__("hou")
        self.obj = FakeNode(None, "obj", "obj")
        self.obj._name = "obj"
        self.out = FakeNode(None, "out", "out")
        self.out._name = "out"
        self.nodes = {"/obj": self.obj, "/out": self.out}
        type(self).nodes = self.nodes

    def node(self, path):
        return self.nodes.get(path)

    Vector2 = staticmethod(lambda *args: args)


def load_render_module():
    fake_hou = FakeHou()
    sys.modules["hou"] = fake_hou
    path = pathlib.Path(__file__).resolve().parents[1] / "HoudiniMCPRender.py"
    spec = importlib.util.spec_from_file_location("HoudiniMCPRender_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake_hou


class RenderHelperTests(unittest.TestCase):
    def setUp(self):
        self.render, self.hou = load_render_module()

    def test_unique_rig_does_not_clobber_reserved_camera(self):
        reserved = self.hou.obj.createNode("cam", "MCP_CAMERA")
        rig_a = self.render.setup_camera_rig((1, 2, 3))
        rig_b = self.render.setup_camera_rig((4, 5, 6))
        cam_a = self.render._camera_from_rig(rig_a)
        cam_b = self.render._camera_from_rig(rig_b)
        self.assertNotEqual(cam_a.path(), cam_b.path())
        self.assertIs(self.hou.node("/obj/MCP_CAMERA"), reserved)
        self.assertFalse(reserved.destroyed)

    def test_opengl_alias_uses_flipbook_and_falls_back_to_opengl(self):
        camera = self.hou.obj.createNode("cam", "source_cam")
        with tempfile.TemporaryDirectory() as directory:
            flipbook, path = self.render.setup_render_node(render_path=directory, camera_path=camera.path())
            self.assertEqual(flipbook.node_type, "flipbook")
            self.assertIn(directory, path)
            FakeHou.allowed_types.remove("flipbook")
            fallback, _ = self.render.setup_render_node(render_path=directory, camera_path=camera.path())
            self.assertEqual(fallback.node_type, "opengl")

    def test_explicit_unknown_engine_is_rejected(self):
        with self.assertRaises(ValueError):
            self.render.setup_render_node(render_engine="not-a-renderer")

    def test_displayed_sop_targets_become_object_render_masks(self):
        resolved = types.SimpleNamespace(path=lambda: "/obj/asset")
        self.render.find_displayed_geometry = lambda paths: [resolved]
        self.render.calculate_bounding_box = lambda nodes: {"center": [0, 0, 0]}
        observed = []
        def render_one(*args):
            observed.append(args[-1])
            return ("preview.jpg", "/obj/temp_cam")
        self.render._render_one = render_one
        self.render.render_single_view(target_paths=["/obj/asset/OUT"])
        self.render.render_quad_view(target_paths=["/obj/asset/OUT"])
        self.assertEqual(observed, [["/obj/asset"]] * 5)

    def test_fit_uses_three_dimensional_diagonal(self):
        camera = self.hou.obj.createNode("cam", "fit_cam")
        bbox = {"min": [0, 0, 0], "max": [10, 20, 30], "center": [5, 10, 15]}
        self.render.adjust_camera_to_fit_bbox(camera, bbox)
        distance = camera.parmTuple("t").eval()[2] - 15
        self.assertGreater(distance, 30)

    def test_quad_perspective_view_is_perspective_and_names_are_explicit(self):
        observed = []
        self.render.find_displayed_geometry = lambda paths=None: [object()]
        self.render.calculate_bounding_box = lambda nodes: {"min": [0, 0, 0], "max": [1, 1, 1], "center": [0.5, 0.5, 0.5]}
        def render_one(bbox, rotation, ortho, render_path, engine, karma, name, targets=None):
            observed.append((name, ortho))
            return (name + ".jpg", "/obj/temp_cam")
        self.render._render_one = render_one
        paths = self.render.render_quad_view(orthographic=True)
        self.assertEqual(paths, ["front.jpg", "left.jpg", "top.jpg", "perspective.jpg"])
        self.assertEqual(observed[-1], ("perspective", False))

    def test_internal_render_cleans_temporary_nodes_even_on_error(self):
        rig = self.hou.obj.createNode("null", "temporary_rig")
        camera = self.hou.obj.createNode("cam", "temporary_cam")
        rig.setUserData("houdinilens_camera_path", camera.path())
        output = self.hou.out.createNode("flipbook", "temporary_rop")
        self.render.setup_camera_rig = lambda center, ortho: rig
        self.render.rotate_camera_center = lambda *args: None
        self.render.adjust_camera_to_fit_bbox = lambda *args: None
        self.render.setup_render_node = lambda **kwargs: (output, "/tmp/preview.jpg")
        output.render = lambda: (_ for _ in ()).throw(RuntimeError("render failed"))
        with self.assertRaises(RuntimeError):
            self.render._render_one({"center": [0, 0, 0]}, (0, 0, 0), False, None, "opengl", "cpu", "view")
        self.assertTrue(output.destroyed)
        self.assertTrue(camera.destroyed)
        self.assertTrue(rig.destroyed)


if __name__ == "__main__":
    unittest.main()
