import os
import tempfile
import types
import unittest

from houdinilens_coedit import CoEditMixin
from houdinilens_graph import GraphPatchMixin
from houdinilens_recipes import RecipeCatalogMixin
from houdinilens_temporal import TemporalSimulationMixin
from houdinilens_vision import write_png_rgba


class _SimGeo:
    def __init__(self, frame):
        self.frame = frame

    def boundingBox(self):
        s = 1.0 if self.frame < 17 else 20.0
        min_y = 0.0 if self.frame < 17 else -2.0
        return types.SimpleNamespace(minvec=lambda: (-s, min_y, -s), maxvec=lambda: (s, s, s))

    def findPointAttrib(self, name):
        return name == "v"

    def pointFloatAttribValues(self, name):
        return [0.0, 500.0, 0.0] if self.frame >= 17 else [0.0, 2.0, 0.0]

    def intrinsicValue(self, name):
        if name == "volume":
            return 100.0 if self.frame < 17 else 250.0
        if name == "activevoxelcount":
            return 1000
        return 0


class _TemporalHost(TemporalSimulationMixin, RecipeCatalogMixin, GraphPatchMixin, CoEditMixin):
    def __init__(self, fake_hou):
        self._hou_override = fake_hou

    def _graph_hou(self):
        return self._hou_override


class TemporalAndRecipesTests(unittest.TestCase):
    def test_import_walk_trajectory_camera_gaps_and_double_frame_guard(self):
        created = {}

        class _Parent:
            def createNode(self, ntype, name):
                n = types.SimpleNamespace(path=lambda: f"/stage/{name}", parm=lambda _p: None)
                created[name] = (ntype, n)
                return n

        fh = types.SimpleNamespace(node=lambda p: _Parent() if p == "/stage" else created.get(p.rsplit("/", 1)[-1], (None, None))[1])
        host = _TemporalHost(fh)

        dbl = host.import_walk_trajectory_camera(
            "/stage",
            [{"timestamp_s": 0.0, "world_transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}],
            frame_transform_4x4=[[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            parent_has_frame_transform=True,
        )
        self.assertEqual(dbl["status"], "error")
        self.assertEqual(dbl["error"]["code"], "coordinate_frame_double_transform")

        res = host.import_walk_trajectory_camera(
            "/stage",
            [
                {"timestamp_s": 266.5, "reprojection_rms_px": 0.7, "world_transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
                {"timestamp_s": 267.0, "reprojection_rms_px": 0.8, "world_transform": [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
                {"timestamp_s": 275.5, "reprojection_rms_px": 0.6, "world_transform": [[1, 0, 0, 9], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
            ],
            max_gap_s=1.0,
        )
        self.assertEqual(res["gap_count"], 1)
        self.assertAlmostEqual(res["unregistered_gaps"][0]["gap_duration_s"], 8.5, places=3)
        self.assertAlmostEqual(res["mean_reprojection_rms_px"], 0.7, places=3)

    def test_validate_simulation_early_abort_and_restores_frame(self):
        state = {"frame": 5}
        sim_node = types.SimpleNamespace(
            cook=lambda force=False: None,
            geometry=lambda: _SimGeo(state["frame"]),
        )
        fh = types.SimpleNamespace(
            frame=lambda: state["frame"],
            setFrame=lambda f: state.__setitem__("frame", int(f)),
            updateModeSetting=lambda: "Auto",
            setUpdateMode=lambda _m: None,
            node=lambda p: sim_node if p == "/obj/sim/OUT" else None,
        )
        host = _TemporalHost(fh)
        res = host.validate_simulation("/obj/sim/OUT", start_frame=1, end_frame=48, stride=8, ground_y=0.0, abort_on_blowup=True)
        self.assertFalse(res["passed"])
        self.assertTrue(res["aborted_early"])
        self.assertEqual(res["first_failure_frame"], 17)
        self.assertEqual(state["frame"], 5)  # Original frame restored!

    def test_render_temporal_strip_detects_frozen_sim(self):
        state = {"frame": 1}
        fh = types.SimpleNamespace(frame=lambda: state["frame"], setFrame=lambda f: state.__setitem__("frame", int(f)))
        host = _TemporalHost(fh)

        def _same_renderer(_f, path):
            write_png_rgba(path, 8, 8, bytes([50, 100, 150, 255] * 64))

        with tempfile.TemporaryDirectory() as tmp:
            out_png = os.path.join(tmp, "strip.png")
            strip = host.render_temporal_strip([1, 5, 9], frame_renderer=_same_renderer, tile_width=32, tile_height=32, output_path=out_png, include_base64=False)
            self.assertTrue(strip["frozen_simulation_detected"])
            self.assertTrue(os.path.isfile(out_png))

    def test_recipe_search_save_and_apply(self):
        from tests.test_coedit_undo_fork import _FakeHou

        fh = _FakeHou()
        host = _TemporalHost(fh)
        prev_dir = os.environ.get("HOUDINILENS_RECIPES_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["HOUDINILENS_RECIPES_DIR"] = tmp
            try:
                search_res = host.search_recipes_and_hdas("opencl gpu", context="Sop")
                self.assertEqual(search_res["matches"][0]["recipe_id"], "sop_opencl_deformer")

                box = fh.geo.createNode("box", "b1")
                box.parm("scale").set(4.0)
                saved = host.save_subgraph_recipe("custom_box", "Custom Hero Box", "/obj/asset", tags=["hero"])
                self.assertTrue(os.path.isfile(saved["saved_path"]))

                found = host.search_recipes_and_hdas("custom hero")
                self.assertEqual(found["matches"][0]["recipe_id"], "custom_box")

                target = fh.obj.createNode("geo", "target_geo")
                rev = host.get_graph_revision(target.path())["revision"]
                applied = host.apply_subgraph_recipe("custom_box", target.path(), rev, name_prefix="copy_")
                self.assertEqual(applied["state"], "applied")
                self.assertEqual(target.node("copy_b1").parm("scale").eval(), 4.0)
            finally:
                if prev_dir is None:
                    os.environ.pop("HOUDINILENS_RECIPES_DIR", None)
                else:
                    os.environ["HOUDINILENS_RECIPES_DIR"] = prev_dir


if __name__ == "__main__":
    unittest.main()
