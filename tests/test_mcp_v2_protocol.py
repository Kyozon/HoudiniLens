import array
import asyncio
import json
import math
import os
import socket
import tempfile
import threading
import time
import types
import unittest

import houdini_mcp_server as bridge
import mcp.types as mcp_types
from houdinilens_sessions import SessionRegistry
from houdinilens_workers import HeadlessServerRunner
from tests.test_server_core import load_server_module


class _BulkFloatGeometry:
    """Fake geometry exposing Houdini's C-speed float buffer API with 1M floats."""

    def __init__(self, point_count, bad_index=None, bad_comp=0, bad_val=math.nan):
        self._point_count = point_count
        arr = array.array("f", [1.0]) * (point_count * 3)
        if bad_index is not None:
            arr[bad_index * 3 + bad_comp] = bad_val
        self._raw = arr.tobytes()
        self._attr = types.SimpleNamespace(
            name=lambda: "P",
            dataType=lambda: types.SimpleNamespace(name=lambda: "Float"),
            size=lambda: 3,
            isArrayType=lambda: False,
        )

    def pointAttribs(self):
        return [self._attr]

    def primAttribs(self):
        return []

    def vertexAttribs(self):
        return []

    def globalAttribs(self):
        return []

    def intrinsicValue(self, name):
        return self._point_count if name == "pointcount" else 0

    def pointFloatAttribValuesAsString(self, name):
        if name == "P":
            return self._raw
        raise KeyError(name)


class McpV2ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.prev_reg = bridge._session_registry
        self.prev_sel = bridge._selected_session
        self.prev_env_port = os.environ.get("HOUDINILENS_PORT")
        self.prev_strict_port = os.environ.get("HOUDINILENS_STRICT_PORT")
        os.environ.pop("HOUDINILENS_STRICT_PORT", None)
        bridge._session_registry = SessionRegistry(runtime_dir=self.tmp.name)
        bridge._selected_session = None
        bridge._reset_connections()
        bridge.apply_tool_mode("full", enable_opus=False)

    def tearDown(self):
        bridge.apply_tool_mode("full", enable_opus=False)
        bridge._reset_connections()
        bridge._session_registry = self.prev_reg
        bridge._selected_session = self.prev_sel
        if self.prev_env_port is None:
            os.environ.pop("HOUDINILENS_PORT", None)
        else:
            os.environ["HOUDINILENS_PORT"] = self.prev_env_port
        if self.prev_strict_port is None:
            os.environ.pop("HOUDINILENS_STRICT_PORT", None)
        else:
            os.environ["HOUDINILENS_STRICT_PORT"] = self.prev_strict_port
        self.tmp.cleanup()

    def test_tool_modes_and_opus_gating(self):
        full_tools = set(bridge.apply_tool_mode("full", enable_opus=False))
        self.assertIn("author_node_code", full_tools)
        self.assertIn("sweep_variants", full_tools)
        self.assertNotIn("manage_worker_pool", full_tools)
        self.assertNotIn("run_in_worker", full_tools)
        self.assertNotIn("opus_create_model", full_tools)

        with_opus = set(bridge.apply_tool_mode("full", enable_opus=True))
        self.assertIn("opus_create_model", with_opus)

        compact = set(bridge.apply_tool_mode("compact", enable_opus=False))
        self.assertLessEqual(len(compact), 28)
        self.assertIn("apply_graph_patch", compact)

        meta = set(bridge.apply_tool_mode("tool_search", enable_opus=False))
        self.assertEqual(meta, {"list_toolsets", "describe_tools", "call_toolset_tool", "get_session_capabilities"})

        # Restore full and ensure describe_tools can find hidden tools in tool_search mode.
        desc = bridge.describe_tools(None, ["author_node_code", "nonexistent"])
        self.assertEqual(desc["status"], "success")
        self.assertEqual(desc["result"]["tools"][0]["toolset"], "code")
        self.assertTrue(desc["result"]["missing"] == ["nonexistent"])

    def test_wire_is_error_true_on_structured_error_envelope(self):
        req = mcp_types.CallToolRequest(
            method="tools/call",
            params=mcp_types.CallToolRequestParams(
                name="select_session",
                arguments={"session_id": "missing-gui-session"},
            ),
        )
        resp = asyncio.run(bridge.mcp._mcp_server.request_handlers[mcp_types.CallToolRequest](req))
        self.assertTrue(resp.root.isError)
        parsed = json.loads(resp.root.content[0].text)
        self.assertEqual(parsed["status"], "error")
        self.assertEqual(parsed["error"]["code"], "session_select_failed")

    def test_mcp_resources_and_prompts_registered(self):
        resources = asyncio.run(bridge.mcp.list_resources())
        uris = {str(r.uri) for r in resources}
        self.assertIn("houdini://hardware/profile", uris)
        self.assertIn("houdini://sessions/list", uris)
        self.assertIn("houdini://docs/topics", uris)

        prompts = asyncio.run(bridge.mcp.list_prompts())
        prompt_names = {p.name for p in prompts}
        self.assertEqual(prompt_names, {
            "procedural_build", "vex_opencl_kernel", "solaris_lookdev", "hda_release",
            "reality_metrology_audit", "simulation_guardrail", "copernicus_pbr_lookdev",
        })

        skill_md = bridge.resource_skill("houdini-procedural-architect")
        self.assertIn("Houdini Procedural Architect", skill_md)

    def test_live_loopback_end_to_end_and_call_toolset_tool(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=0)
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        srv.port = probe.getsockname()[1]
        probe.close()
        srv._session_registry = bridge._session_registry
        runner = HeadlessServerRunner(srv, poll_interval=0.01)
        runner.start_in_thread()
        try:
            old_env_port = os.environ.get("HOUDINILENS_PORT")
            os.environ["HOUDINILENS_PORT"] = str(srv.port)
            bridge._reset_connections()
            caps = bridge.get_session_capabilities(None)
            self.assertEqual(caps["status"], "success")
            self.assertEqual(caps["result"]["extension_version"], [3, 2, 1])
            self.assertEqual(caps["result"]["protocol_version"], 6)
            self.assertEqual(caps["result"]["session_kind"], "gui")
            self.assertEqual(caps["result"]["execution_mode"], "live_gui_only")
            self.assertFalse(caps["result"]["headless_supported"])
            self.assertIn("author_node_code", caps["result"]["operations"])
            self.assertIn("configure_hda_interface", caps["result"]["operations"])
            self.assertIn("set_material_parameters", caps["result"]["operations"])

            # Verify tool_search dynamic invocation reaches real server.
            bridge.apply_tool_mode("tool_search", enable_opus=False)
            dyn = asyncio.run(bridge.call_toolset_tool(None, "search_houdini_docs", {"query": "opencl", "domain": "opencl"}))
            self.assertEqual(dyn["status"], "success")
            self.assertGreaterEqual(dyn["result"]["total_matches"], 1)
        finally:
            if old_env_port is None:
                os.environ.pop("HOUDINILENS_PORT", None)
            else:
                os.environ["HOUDINILENS_PORT"] = old_env_port
            runner.stop()

    def test_vectorized_bulk_float_scan_1m_values_fast_and_accurate(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        point_count = 350_000  # 1,050,000 floats
        geo = _BulkFloatGeometry(point_count, bad_index=250_123, bad_comp=1, bad_val=math.inf)
        t0 = time.perf_counter()
        res = srv._numeric_integrity(geo, max_elements=point_count)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(res["verdict"], "fail")
        self.assertEqual(res["invalid_value_count"], 1)
        self.assertEqual(res["invalid_values"][0]["path"], "point[250123].P[1]")
        self.assertIn(res["scan_backend"], {"numpy_bulk", "array_bulk"})
        self.assertEqual(res["scanned_values"], point_count * 3)
        self.assertLess(elapsed_ms, 500.0, f"Bulk scan unexpectedly slow: {elapsed_ms:.1f}ms")

        # Truncation still marks inconclusive.
        trunc = srv._numeric_integrity(_BulkFloatGeometry(100), max_elements=10)
        self.assertEqual(trunc["verdict"], "inconclusive")
        self.assertTrue(trunc["truncated"])
        self.assertIsNone(trunc["passed"])

    def test_validate_node_new_modeling_assertions(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        orig_node = mod.hou.node

        class Vert:
            def __init__(self, uv):
                self._uv = uv

            def attribValue(self, _name):
                return self._uv

        class Pt:
            def __init__(self, n):
                self._n = n

            def attribValue(self, _name):
                return self._n

        class Prim:
            def __init__(self, area):
                self._area = area

            def vertices(self):
                return [Vert((0, 0)), Vert((1, 0)), Vert((0, 1))]

            def area(self):
                return self._area

        geo = types.SimpleNamespace(
            iterPoints=lambda: iter([Pt((0, 1, 0)), Pt((1, 0, 0))]),
            iterPrims=lambda: iter([Prim(0.5)]),
            pointAttribs=lambda: [],
            primAttribs=lambda: [],
            vertexAttribs=lambda: [],
            globalAttribs=lambda: [],
        )
        fake_node = types.SimpleNamespace(path=lambda: "/obj/mesh", geometry=lambda: geo)
        mod.hou.node = lambda p: fake_node
        srv._cook_diagnostics = lambda *a, **kw: {"error_count": 0}
        srv._geometry_summary = lambda *a, **kw: {
            "numeric_integrity": {"verdict": "pass", "passed": True},
            "topology": {"points": 2, "primitives": 1},
            "bounds": {"is_degenerate": False, "size": [1.0, 1.0, 0.0]},
            "attributes": {
                "point": [{"name": "N", "class": "point", "data_type": "Float", "size": 3}],
                "vertex": [{"name": "uv", "class": "vertex", "data_type": "Float", "size": 3}],
                "primitive": [],
                "detail": [],
            },
            "groups": {"point": [], "primitive": [], "edge": []},
        }
        try:
            # iterVertices helper fallback calls prim.vertices(); attach directly.
            geo.iterPrims = lambda: iter([Prim(0.5)])
            res = srv.validate_node("/obj/mesh", {
                "min_nonzero_axes": 2,
                "require_normals": True,
                "unit_normals": True,
                "require_uvs": True,
                "uv_nonzero_bounds": True,
                "no_degenerate_primitives": True,
            })
            self.assertEqual(res["verdict"], "pass")
            self.assertTrue(res["passed"])
        finally:
            mod.hou.node = orig_node

    def test_async_solaris_background_job_cancel(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        orig_prepare = srv._prepare_solaris_preview
        orig_exec = srv._execute_prepared_solaris_preview

        started = threading.Event()
        srv._prepare_solaris_preview = lambda **kw: {"tmp_dir": self.tmp.name}

        def slow_exec(prepared, job_id=None, cancel_event=None):
            started.set()
            cancel_event.wait(timeout=5.0)
            return {"status": "error", "error": {"code": "job_cancelled"}}

        srv._execute_prepared_solaris_preview = slow_exec
        try:
            queued = srv.start_job("render_solaris_preview", {"lop_path": "/stage/karma"})
            self.assertEqual(queued["execution"], "background_subprocess")
            self.assertEqual(queued["cancellation"], "cooperative_subprocess")
            srv._process_next_job()
            self.assertTrue(started.wait(timeout=2.0))
            # Active main-thread slot should already be released!
            self.assertIsNone(srv.active_job_id)
            cancelled = srv.cancel_job(queued["job_id"])
            self.assertEqual(cancelled["state"], "cancelled")
        finally:
            srv._prepare_solaris_preview = orig_prepare
            srv._execute_prepared_solaris_preview = orig_exec
            srv.stop()

    def test_qsocketnotifier_attach_and_detach_lifecycle(self):
        mod = load_server_module()
        created = []

        class _FakeSignal:
            def __init__(self):
                self.callbacks = []

            def connect(self, cb):
                self.callbacks.append(cb)

        class _FakeNotifier:
            Read = 0

            def __init__(self, fd, ntype):
                self.fd = fd
                self.ntype = ntype
                self.activated = _FakeSignal()
                self.enabled = False
                self.deleted = False
                created.append(self)

            def setEnabled(self, flag):
                self.enabled = bool(flag)

            def deleteLater(self):
                self.deleted = True

        class _FakeTimer:
            def __init__(self):
                self.timeout = _FakeSignal()
                self.interval = None
                self.stopped = False

            def start(self, ms):
                self.interval = ms

            def stop(self):
                self.stopped = True

        orig_notifier = getattr(mod.QtCore, "QSocketNotifier", None)
        orig_timer = getattr(mod.QtCore, "QTimer", None)
        mod.QtCore.QSocketNotifier = _FakeNotifier
        mod.QtCore.QTimer = _FakeTimer
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=port)
        srv._session_registry = bridge._session_registry
        try:
            srv.start()
            self.assertEqual(len(created), 1)
            self.assertTrue(created[0].enabled)
            self.assertEqual(srv.timer.interval, 25)

            client = socket.create_connection(("127.0.0.1", srv.port), timeout=1.0)
            from houdinilens_transport import encode_frame
            client.sendall(encode_frame({"type": "get_session_capabilities", "params": {}}))
            srv._process_server()
            self.assertGreaterEqual(len(created), 2)
            self.assertTrue(created[1].enabled)
            client.close()
            srv._process_server()
            self.assertFalse(created[1].enabled)
            self.assertTrue(created[1].deleted)
        finally:
            srv.stop()
            self.assertFalse(created[0].enabled)
            self.assertTrue(created[0].deleted)
            if orig_notifier is None:
                delattr(mod.QtCore, "QSocketNotifier")
            else:
                mod.QtCore.QSocketNotifier = orig_notifier
            if orig_timer is None:
                delattr(mod.QtCore, "QTimer")
            else:
                mod.QtCore.QTimer = orig_timer

    def test_manage_scene_incremental_save_load_and_output_dir(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        srv._session_registry = bridge._session_registry
        state = {"path": os.path.join(self.tmp.name, "shot.hip"), "dirty": False}

        def _save(file_name):
            with open(file_name, "wb") as handle:
                handle.write(b"hip")
            state["path"] = file_name
            state["dirty"] = False

        def _load(file_name, suppress_save_prompt=True, ignore_load_warnings=True):
            state["path"] = file_name
            state["dirty"] = False

        orig_hip = getattr(mod.hou, "hipFile", None)
        orig_frame = getattr(mod.hou, "frame", None)
        orig_fps = getattr(mod.hou, "fps", None)
        mod.hou.hipFile = types.SimpleNamespace(
            name=lambda: state["path"],
            hasUnsavedChanges=lambda: state["dirty"],
            save=_save,
            load=_load,
        )
        mod.hou.frame = lambda: 12.0
        mod.hou.fps = lambda: 24.0
        try:
            saved = srv.manage_scene("save")
            self.assertTrue(saved["saved"])
            v1 = srv.manage_scene("save_incremental")
            self.assertTrue(v1["filepath"].endswith("shot_v001.hip"))
            v2 = srv.manage_scene("save_incremental")
            self.assertTrue(v2["filepath"].endswith("shot_v002.hip"))

            state["dirty"] = True
            with self.assertRaises(RuntimeError):
                srv.manage_scene("load", filepath=v1["filepath"], ignore_unsaved=False)
            loaded = srv.manage_scene("load", filepath=v1["filepath"], ignore_unsaved=True)
            self.assertTrue(loaded["loaded"])
            self.assertEqual(state["path"], v1["filepath"])

            out = srv.manage_scene("allocate_output_dir", output_subdir="cache_sim")
            self.assertTrue(os.path.isdir(out["output_dir"]))
            info = srv.manage_scene("info")
            self.assertEqual(info["frame"], 12.0)
        finally:
            if orig_hip is None:
                delattr(mod.hou, "hipFile")
            else:
                mod.hou.hipFile = orig_hip
            if orig_frame is None:
                delattr(mod.hou, "frame")
            else:
                mod.hou.frame = orig_frame
            if orig_fps is None:
                delattr(mod.hou, "fps")
            else:
                mod.hou.fps = orig_fps

    def test_navigate_ui_headless_and_mocked_ui(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        orig_ui_ok = getattr(mod.hou, "isUIAvailable", None)
        orig_ui = getattr(mod.hou, "ui", None)
        orig_pane_type = getattr(mod.hou, "paneTabType", None)
        orig_shading = getattr(mod.hou, "glShadingType", None)
        orig_clear = getattr(mod.hou, "clearAllSelected", None)
        orig_node = mod.hou.node
        try:
            mod.hou.isUIAvailable = lambda: False
            headless = srv.navigate_ui(network_path="/obj")
            self.assertFalse(headless["ui_available"])

            calls = []
            net_editor = types.SimpleNamespace(
                type=lambda: "NetworkEditor",
                setPwd=lambda n: calls.append(("pwd", n.path())),
            )
            vp_settings = types.SimpleNamespace(setShadedMode=lambda m: calls.append(("shade", m)))
            vp = types.SimpleNamespace(
                frameSelected=lambda: calls.append(("frame_sel", True)),
                frameAll=lambda: calls.append(("frame_all", True)),
                settings=lambda: vp_settings,
            )
            viewer = types.SimpleNamespace(curViewport=lambda: vp)
            fake_node = types.SimpleNamespace(
                path=lambda: "/obj/hero",
                setSelected=lambda v: calls.append(("select", v)),
            )
            mod.hou.isUIAvailable = lambda: True
            mod.hou.paneTabType = types.SimpleNamespace(NetworkEditor="NetworkEditor", SceneViewer="SceneViewer")
            mod.hou.glShadingType = types.SimpleNamespace(Wire="wire_mode")
            mod.hou.clearAllSelected = lambda: calls.append(("clear", True))
            mod.hou.node = lambda p: fake_node if p == "/obj/hero" else None
            mod.hou.ui = types.SimpleNamespace(
                paneTabs=lambda: [net_editor],
                paneTabOfType=lambda _t: viewer,
            )
            res = srv.navigate_ui(
                network_path="/obj/hero",
                select_paths=["/obj/hero"],
                frame_target=True,
                shading_mode="Wire",
            )
            self.assertTrue(res["ui_available"])
            self.assertIn(("pwd", "/obj/hero"), calls)
            self.assertIn(("frame_sel", True), calls)
            self.assertIn(("shade", "wire_mode"), calls)
        finally:
            mod.hou.node = orig_node
            for attr, orig in (
                ("isUIAvailable", orig_ui_ok),
                ("ui", orig_ui),
                ("paneTabType", orig_pane_type),
                ("glShadingType", orig_shading),
                ("clearAllSelected", orig_clear),
            ):
                if orig is None:
                    if hasattr(mod.hou, attr):
                        delattr(mod.hou, attr)
                else:
                    setattr(mod.hou, attr, orig)

    def test_multi_session_routing_list_select_and_reset(self):
        mod = load_server_module()
        with self.assertRaises(ValueError):
            mod.HoudiniMCPServer(session_kind="headless_primary")

        runners = []
        ports = []
        for _ in range(2):
            p = socket.socket()
            p.bind(("127.0.0.1", 0))
            ports.append(p.getsockname()[1])
            p.close()
        srv_a = mod.HoudiniMCPServer(host="127.0.0.1", port=ports[0], session_kind="gui", session_id="sess-gui-a")
        srv_b = mod.HoudiniMCPServer(host="127.0.0.1", port=ports[1], session_kind="gui", session_id="sess-gui-b")
        srv_a._session_registry = bridge._session_registry
        srv_b._session_registry = bridge._session_registry
        os.environ.pop("HOUDINILENS_PORT", None)
        os.environ.pop("HOUDINILENS_STRICT_PORT", None)
        try:
            for s in (srv_a, srv_b):
                r = HeadlessServerRunner(s, poll_interval=0.01)
                r.start_in_thread()
                runners.append(r)
            bridge._session_registry.update_session("sess-gui-a", hip_file="/shots/city_a.hip")
            bridge._session_registry.update_session("sess-gui-b", hip_file="/shots/city_b.hip")

            listed = bridge.list_sessions(None)
            ids = {s["session_id"] for s in listed["result"]["sessions"]}
            self.assertEqual(ids, {"sess-gui-a", "sess-gui-b"})

            # Pin by hip_file basename.
            pin_base = bridge.select_session(None, hip_file="city_b.hip")
            self.assertEqual(pin_base["status"], "success")
            self.assertEqual(pin_base["result"]["session"]["session_id"], "sess-gui-b")
            caps_b = bridge.get_session_capabilities(None)
            self.assertEqual(caps_b["result"]["session_id"], "sess-gui-b")

            # Pin by full hip_file path.
            pin_full = bridge.select_session(None, hip_file="/shots/city_a.hip")
            self.assertEqual(pin_full["status"], "success")
            self.assertEqual(pin_full["result"]["session"]["session_id"], "sess-gui-a")
            caps_a = bridge.get_session_capabilities(None)
            self.assertEqual(caps_a["result"]["session_id"], "sess-gui-a")

            # Reset to auto-latch mode.
            reset = bridge.select_session(None)
            self.assertEqual(reset["status"], "success")
            self.assertEqual(reset["result"]["mode"], "auto_latch_gui")

            # Registry-first auto-latching overrides stale HOUDINILENS_PORT when not strict.
            os.environ["HOUDINILENS_PORT"] = "19999"
            _, latched_port, _ = bridge._active_target()
            self.assertIn(latched_port, {ports[0], ports[1]})
            self.assertNotEqual(latched_port, 19999)
        finally:
            for r in runners:
                r.stop()


if __name__ == "__main__":
    unittest.main()
