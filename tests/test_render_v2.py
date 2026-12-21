import tempfile
import unittest

from tests.test_render_helpers import load_render_module


class RenderV2Tests(unittest.TestCase):
    def setUp(self):
        self.render, self.hou = load_render_module()

    def test_turntable_renders_requested_angles(self):
        observed = []
        self.render.find_displayed_geometry = lambda paths=None: [object()]
        self.render.calculate_bounding_box = lambda nodes: {"min": [0, 0, 0], "max": [1, 1, 1], "center": [0.5, 0.5, 0.5]}

        def fake_render_one(bbox, rotation, ortho, render_path, engine, karma, name, targets=None, resolution=(512, 512), image_format="jpg"):
            observed.append((rotation, resolution, image_format, name))
            return (f"{name}.{image_format}", "/obj/temp_cam")

        self.render._render_one = fake_render_one
        items = self.render.render_turntable(views=4, elevation=-15.0, resolution=(320, 240), image_format="png")
        self.assertEqual(len(items), 4)
        self.assertEqual([item["yaw"] for item in items], [0.0, 90.0, 180.0, 270.0])
        self.assertEqual(observed[0][1], (320, 240))
        self.assertEqual(observed[0][2], "png")

    def test_auto_karma_engine_and_png_format(self):
        camera = self.hou.obj.createNode("cam", "c1")
        with tempfile.TemporaryDirectory() as directory:
            node, filepath = self.render.setup_render_node(
                render_engine="karma",
                karma_engine="auto",
                render_path=directory,
                camera_path=camera.path(),
                image_format="png",
            )
            self.assertEqual(node.node_type, "karma")
            self.assertTrue(filepath.endswith(".png"))
            self.assertIn(node.parm("engine").eval(), {"cpu", "xpu"})


if __name__ == "__main__":
    unittest.main()
