import os
import tempfile
import types
import unittest

from houdinilens_profiler import ProfilerMixin
from houdinilens_vision import (
    analyze_image_framing,
    compare_images,
    compose_contact_sheet,
    read_png_rgba,
    write_png_rgba,
)


def _make_rect_png(path, w, h, rect, color=(220, 180, 140, 255), bg=(0, 0, 0, 255)):
    buf = bytearray(bytes(bg) * (w * h))
    x0, y0, x1, y1 = rect
    for y in range(max(0, y0), min(h, y1)):
        for x in range(max(0, x0), min(w, x1)):
            i = (y * w + x) * 4
            buf[i:i + 4] = bytes(color)
    write_png_rgba(path, w, h, bytes(buf))


class VisionAndProfilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_png_roundtrip_and_framing_clipping_detection(self):
        ok_path = os.path.join(self.tmp.name, "ok.png")
        clipped_path = os.path.join(self.tmp.name, "clipped.png")
        blank_path = os.path.join(self.tmp.name, "blank.png")

        _make_rect_png(ok_path, 64, 64, (16, 16, 48, 48))
        _make_rect_png(clipped_path, 64, 64, (0, 10, 40, 50))
        _make_rect_png(blank_path, 64, 64, (0, 0, 0, 0))

        w, h, rgba = read_png_rgba(ok_path)
        self.assertEqual((w, h, len(rgba)), (64, 64, 64 * 64 * 4))

        self.assertFalse(analyze_image_framing(ok_path)["clipped"])
        self.assertTrue(analyze_image_framing(clipped_path)["clipped"])
        self.assertTrue(analyze_image_framing(blank_path)["is_blank"])

    def test_compare_images_metrics_and_heatmap(self):
        img_a = os.path.join(self.tmp.name, "a.png")
        img_b = os.path.join(self.tmp.name, "b.png")
        diff_out = os.path.join(self.tmp.name, "diff.png")

        _make_rect_png(img_a, 64, 64, (16, 16, 48, 48), color=(200, 100, 50, 255))
        ident = compare_images(img_a, img_a, diff_output_path=diff_out)
        self.assertEqual(ident["mae"], 0.0)
        self.assertEqual(ident["psnr_db"], 99.0)
        self.assertEqual(ident["ssim"], 1.0)
        self.assertEqual(ident["silhouette_iou"], 1.0)

        _make_rect_png(img_b, 64, 64, (24, 16, 56, 48), color=(50, 200, 220, 255))
        diff = compare_images(img_a, img_b, diff_output_path=diff_out)
        self.assertGreater(diff["mae"], 0.0)
        self.assertLess(diff["silhouette_iou"], 1.0)
        self.assertTrue(os.path.isfile(diff_out))
        self.assertTrue(diff["image_base64"])

    def test_compose_contact_sheet(self):
        a = os.path.join(self.tmp.name, "a.png")
        b = os.path.join(self.tmp.name, "b.png")
        out = os.path.join(self.tmp.name, "sheet.png")
        _make_rect_png(a, 32, 32, (8, 8, 24, 24), color=(80, 200, 120, 255))
        _make_rect_png(b, 32, 32, (4, 4, 28, 28), color=(220, 80, 80, 255))

        sheet = compose_contact_sheet(
            [
                {"path": a, "label": "v1", "verdict": "pass"},
                {"path": b, "label": "v2", "verdict": "fail"},
                {"path": a, "label": "v3", "verdict": "inconclusive"},
            ],
            columns=2,
            tile_width=64,
            tile_height=64,
            output_path=out,
        )
        self.assertEqual(sheet["tile_count"], 3)
        self.assertEqual(sheet["rows"], 2)
        self.assertEqual(sheet["columns"], 2)
        self.assertTrue(os.path.isfile(out))

    def test_profiler_fallback_and_optimization_hints(self):
        class Node:
            def __init__(self, path, type_name, inputs=None):
                self._path = path
                self._type_name = type_name
                self._inputs = inputs or []
                self._cooks = 0

            def path(self):
                return self._path

            def type(self):
                return types.SimpleNamespace(name=lambda: self._type_name)

            def inputs(self):
                return self._inputs

            def cookCount(self):
                return self._cooks

            def cook(self, force=False):
                self._cooks += 1
                for inp in self._inputs:
                    inp.cook(force=force)

        py_node = Node("/obj/geo/py_loop", "python")
        out_node = Node("/obj/geo/OUT", "null", inputs=[py_node])
        nodes = {n.path(): n for n in (py_node, out_node)}

        class Prof(ProfilerMixin):
            hou = types.SimpleNamespace(node=lambda p: nodes.get(p), frame=lambda: 1.0)

        res = Prof().profile_network("/obj/geo/OUT", frames=[1.0])
        self.assertFalse(res["used_perf_mon"])
        self.assertEqual(res["nodes_inspected"], 2)
        self.assertTrue(any("Python SOP" in h for h in res["optimization_hints"]))


if __name__ == "__main__":
    unittest.main()
