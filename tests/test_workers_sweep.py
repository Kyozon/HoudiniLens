import base64
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

import houdini_mcp_server as bridge
from houdinilens_sessions import SessionRegistry
from houdinilens_vision import write_png_rgba
from houdinilens_workers import (
    BackgroundSubprocessRunner,
    SocketLoopServerRunner,
    send_framed_rpc,
)
from tests.test_server_core import load_server_module


def _free_port_pair():
    for _ in range(64):
        s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s1.bind(("127.0.0.1", 0))
            port = s1.getsockname()[1]
            s2.bind(("127.0.0.1", port + 1))
            return port
        except OSError:
            continue
        finally:
            s1.close()
            s2.close()
    raise RuntimeError("Could not reserve a free loopback port pair")


class MockLiveGuiServer:
    """Minimal loopback HoudiniLens-like server supporting live-GUI sweep and contact-sheet tests."""

    MAX_CLIENTS = 16

    def __init__(self, host, port, initial_parms=None, preview_b64=None):
        self.host = host
        self.port = port
        self.running = False
        self.socket = None
        self.status_socket = None
        self.clients = {}
        self.job_queue = []
        self.state = {"parms": dict(initial_parms or {"seed": 42})}
        self.preview_b64 = preview_b64 or {}
        self.calls = []
        self._lock = threading.Lock()
        from houdinilens_transport import JsonStreamDecoder, encode_frame
        self._Decoder = JsonStreamDecoder
        self._encode = encode_frame

    def _start_status_server(self):
        pass

    def _process_server(self):
        if self.socket:
            try:
                client, _ = self.socket.accept()
                client.setblocking(False)
                self.clients[client] = {"decoder": self._Decoder(), "out": bytearray()}
            except BlockingIOError:
                pass
        for client, st in list(self.clients.items()):
            try:
                data = client.recv(65536)
                if not data:
                    client.close()
                    self.clients.pop(client, None)
                    continue
                for cmd in st["decoder"].feed(data):
                    resp = self._handle(cmd)
                    client.sendall(self._encode(resp))
            except BlockingIOError:
                continue
            except OSError:
                client.close()
                self.clients.pop(client, None)

    def _handle(self, cmd):
        ctype = cmd.get("type")
        params = cmd.get("params") or {}
        with self._lock:
            self.calls.append((ctype, params))
        if ctype == "ping":
            return {"status": "success", "result": {"port": self.port, "pong": True}, "request_id": cmd.get("request_id")}
        if ctype == "inspect_nodes":
            nodes = []
            for p in params.get("paths") or []:
                nodes.append({
                    "path": p,
                    "found": True,
                    "parameters": {
                        k: {"value": v, "is_default": False, "expression": None, "locked": False}
                        for k, v in self.state["parms"].items()
                    },
                })
            return {"status": "success", "result": {"count": len(nodes), "missing_count": 0, "nodes": nodes}, "request_id": cmd.get("request_id")}
        if ctype == "set_parameters":
            edits = params.get("parameters") or {}
            changed = []
            for k, v in edits.items():
                old = self.state["parms"].get(k)
                self.state["parms"][k] = v
                changed.append({"name": k, "old": old, "requested": v, "actual": v})
            return {"status": "success", "result": {"path": params.get("path"), "changed": changed}, "request_id": cmd.get("request_id")}
        if ctype == "validate_node":
            seed = int(self.state["parms"].get("seed", 0))
            verdict = "fail" if seed < 0 else "pass"
            return {
                "status": "success",
                "result": {
                    "verdict": verdict,
                    "passed": verdict == "pass",
                    "geometry": {"topology": {"points": 10 + max(0, seed)}, "bounds": {"size": [1, 1, 1]}},
                },
                "request_id": cmd.get("request_id"),
            }
        if ctype == "capture_viewport_screenshot":
            key = params.get("variant_tag") or str(self.state["parms"].get("seed", ""))
            b64 = self.preview_b64.get(key) or next(iter(self.preview_b64.values()), "")
            return {
                "status": "success",
                "result": {"image_base64": b64, "format": "png"},
                "request_id": cmd.get("request_id"),
            }
        return {"status": "success", "result": {"echo": ctype}, "request_id": cmd.get("request_id")}

    def stop(self):
        self.running = False
        if self.socket:
            try:
                self.socket.close()
            except OSError:
                pass
            self.socket = None
        for c in list(self.clients):
            try:
                c.close()
            except OSError:
                pass
        self.clients.clear()


class WorkersAndSweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = SessionRegistry(runtime_dir=self.tmp.name)
        self.prev_reg = bridge._session_registry
        self.prev_sel = bridge._selected_session
        self.prev_env_port = os.environ.get("HOUDINILENS_PORT")
        self.prev_strict_port = os.environ.get("HOUDINILENS_STRICT_PORT")
        os.environ.pop("HOUDINILENS_STRICT_PORT", None)
        bridge._session_registry = self.registry
        bridge._selected_session = None
        bridge._reset_connections()
        self.runners = []

    def tearDown(self):
        for runner in self.runners:
            runner.stop()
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

    def test_background_subprocess_cancel_terminates_process(self):
        runner = BackgroundSubprocessRunner(max_workers=2)
        cancel_ev = threading.Event()
        result_holder = {}

        def job_fn():
            result_holder["res"] = runner.run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                job_id="sleep-job",
                cancel_event=cancel_ev,
                timeout=30.0,
            )

        thread = threading.Thread(target=job_fn)
        thread.start()
        time.sleep(0.2)
        cancel_ev.set()
        self.assertTrue(runner.cancel("sleep-job"))
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result_holder["res"][3])
        runner.shutdown(wait=True)

    def test_send_framed_rpc_to_real_server_instance(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=_free_port_pair())
        srv._session_registry = self.registry
        runner = SocketLoopServerRunner(srv, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        resp = send_framed_rpc("127.0.0.1", srv.port, "get_session_capabilities", {})
        self.assertEqual(resp["status"], "success")
        self.assertEqual(resp["result"]["extension_version"], [3, 2, 1])
        self.assertEqual(resp["result"]["protocol_version"], 6)
        self.assertEqual(resp["result"]["pid"], os.getpid())
        self.assertEqual(resp["result"]["execution_mode"], "live_gui_only")
        self.assertFalse(resp["result"]["headless_supported"])

    def test_cli_headless_daemon_invocation_refused(self):
        script = os.path.join(os.path.dirname(os.path.dirname(__file__)), "houdinilens_workers.py")
        proc = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("interactive", proc.stderr.lower())
        self.assertIn("gui", proc.stderr.lower())

    def test_headless_hou_start_is_refused(self):
        mod = load_server_module()
        orig_ui_ok = getattr(mod.hou, "isUIAvailable", None)
        orig_allow = os.environ.pop("HOUDINILENS_ALLOW_NON_UI_TEST", None)
        mod.hou.isUIAvailable = lambda: False
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=_free_port_pair())
        srv._session_registry = self.registry
        try:
            with self.assertRaises(RuntimeError):
                srv.start()
        finally:
            if orig_allow is not None:
                os.environ["HOUDINILENS_ALLOW_NON_UI_TEST"] = orig_allow
            if orig_ui_ok is None:
                delattr(mod.hou, "isUIAvailable")
            else:
                mod.hou.isUIAvailable = orig_ui_ok
            srv.stop()

    def test_auto_port_stepping_when_default_port_occupied(self):
        mod = load_server_module()
        base_port = _free_port_pair()
        occupier = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupier.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupier.bind(("127.0.0.1", base_port))
        occupier.listen(1)
        srv = mod.HoudiniMCPServer(
            host="127.0.0.1",
            port=base_port,
            session_id="stepped-gui",
        )
        srv._session_registry = self.registry
        try:
            srv.start()
            self.assertTrue(srv.running)
            self.assertEqual(srv.port, base_port + 2)
            self.assertEqual(os.environ.get("HOUDINILENS_PORT"), str(base_port + 2))
            sessions = self.registry.list_sessions()
            matched = [s for s in sessions if s["session_id"] == "stepped-gui"]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["port"], base_port + 2)
            srv.stop()
            self.assertEqual(self.registry.list_sessions(), [])
        finally:
            srv.stop()
            occupier.close()

    def test_live_gui_in_process_sweep_restores_parms_and_blocks_hip_reload(self):
        port = _free_port_pair()
        mock = MockLiveGuiServer("127.0.0.1", port, initial_parms={"seed": 42})
        runner = SocketLoopServerRunner(mock, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        self.registry.register_session(
            session_id="live-gui-sweep",
            host="127.0.0.1",
            port=port,
            status_port=port + 1,
            kind="gui",
            pid=os.getpid(),
            hip_file="/shots/live_scene.hip",
        )

        blocked = bridge.sweep_variants(
            None,
            {"hip_file": "/tmp/a.hip", "target_node": "/obj/g/OUT"},
            [{"parameters": {"seed": 1}}],
        )
        self.assertEqual(blocked["status"], "error")
        self.assertEqual(blocked["error"]["code"], "hip_reload_disallowed_in_live_gui")

        res = bridge.sweep_variants(
            None,
            {"target_node": "/obj/g/OUT"},
            [
                {"label": "seed_1", "parameters": {"seed": 1}},
                {"label": "seed_5", "parameters": {"seed": 5}},
                {"label": "bad_seed", "parameters": {"seed": -1}},
            ],
            max_concurrency=4,
        )
        self.assertEqual(res["status"], "success")
        data = res["result"]
        self.assertEqual(data["execution_mode"], "live_gui_in_process")
        self.assertEqual(data["concurrency_used"], 1)
        self.assertEqual(data["variant_count"], 3)
        self.assertGreaterEqual(data["restored_parameters"], 1)
        self.assertEqual(data["summary"]["pass"], 2)
        self.assertEqual(data["summary"]["fail"], 1)
        self.assertEqual(data["variants"][1]["geometry_summary"]["topology"]["points"], 15)
        self.assertEqual(mock.state["parms"]["seed"], 42)

    def test_manage_scene_load_already_open_hip_latches_without_clobbering(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        srv._session_registry = self.registry
        load_calls = []
        orig_hip = getattr(mod.hou, "hipFile", None)
        open_path = os.path.join(self.tmp.name, "open_shot.hip")
        mod.hou.hipFile = types.SimpleNamespace(
            name=lambda: open_path,
            hasUnsavedChanges=lambda: True,
            save=lambda **kw: None,
            load=lambda **kw: load_calls.append(kw),
        )
        try:
            res = srv.manage_scene("load", filepath=open_path)
            self.assertFalse(res["loaded"])
            self.assertTrue(res["already_open_in_gui"])
            self.assertTrue(res["has_unsaved_changes"])
            self.assertEqual(load_calls, [])
        finally:
            if orig_hip is None:
                delattr(mod.hou, "hipFile")
            else:
                mod.hou.hipFile = orig_hip

    def test_bridge_sweep_variants_contact_sheet_returns_native_mcp_image(self):
        from mcp.server.fastmcp.utilities.types import Image
        from mcp.types import TextContent

        png_a = os.path.join(self.tmp.name, "v0.png")
        png_b = os.path.join(self.tmp.name, "v1.png")
        write_png_rgba(png_a, 16, 16, bytes((40, 200, 100, 255)) * (16 * 16))
        write_png_rgba(png_b, 16, 16, bytes((220, 80, 80, 255)) * (16 * 16))
        with open(png_a, "rb") as handle:
            b64_a = base64.b64encode(handle.read()).decode("ascii")
        with open(png_b, "rb") as handle:
            b64_b = base64.b64encode(handle.read()).decode("ascii")

        port = _free_port_pair()
        mock = MockLiveGuiServer(
            "127.0.0.1",
            port,
            initial_parms={"seed": 7},
            preview_b64={"ok": b64_a, "bad": b64_b},
        )
        runner = SocketLoopServerRunner(mock, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        self.registry.register_session(
            session_id="live-gui-sheet",
            host="127.0.0.1",
            port=port,
            status_port=port + 1,
            kind="gui",
            pid=os.getpid(),
            hip_file="/shots/sheet.hip",
        )

        res = bridge.sweep_variants(
            None,
            {"target_node": "/obj/a/OUT", "capture_command": "capture_viewport_screenshot"},
            [
                {"label": "ok", "parameters": {"seed": 1}, "capture_params": {"variant_tag": "ok"}},
                {"label": "bad", "parameters": {"seed": -1}, "capture_params": {"variant_tag": "bad"}},
            ],
            build_contact_sheet=True,
            columns=2,
            tile_width=32,
            tile_height=32,
        )
        self.assertIsInstance(res, list)
        self.assertIsInstance(res[0], TextContent)
        self.assertIsInstance(res[1], Image)
        self.assertTrue(res[1].data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(mock.state["parms"]["seed"], 7)

    def test_poll_and_latch_discovers_unregistered_port_and_drops_exited_socket(self):
        mod = load_server_module()
        port = _free_port_pair()
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=port, session_id="unreg-gui")
        srv._session_registry = SessionRegistry(runtime_dir=os.path.join(self.tmp.name, "other"))
        runner = SocketLoopServerRunner(srv, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        try:
            # Verify empty registry discovers the running GUI server on its port.
            self.assertEqual(self.registry.list_sessions(), [])
            discovered = bridge._probe_unregistered_gui_ports(ports=(port,))
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0]["session_id"], "unreg-gui")
            self.assertEqual(discovered[0]["pid"], os.getpid())
            self.assertEqual(discovered[0]["port"], port)

            sig, status = bridge.poll_and_latch_live_sessions()
            self.assertEqual(status["live_gui_session_count"], 1)
            self.assertEqual(status["latched_session"]["session_id"], "unreg-gui")
            self.assertEqual(sig[0], "unreg-gui")

            # Seed a cached connection to that port, stop the server, and verify poll clears it.
            conn = bridge.get_houdini_connection()
            self.assertIsNotNone(conn)
            runner.stop()
            prev_disable = os.environ.get("HOUDINILENS_DISABLE_PORT_SCAN")
            os.environ["HOUDINILENS_DISABLE_PORT_SCAN"] = "1"
            try:
                sig_after, status_after = bridge.poll_and_latch_live_sessions(sig)
                self.assertEqual(status_after["live_gui_session_count"], 0)
                self.assertIsNone(status_after["latched_session"])
                self.assertEqual(sig_after, ("none",))
                self.assertIsNone(bridge._houdini_connection)
            finally:
                if prev_disable is None:
                    os.environ.pop("HOUDINILENS_DISABLE_PORT_SCAN", None)
                else:
                    os.environ["HOUDINILENS_DISABLE_PORT_SCAN"] = prev_disable
        finally:
            runner.stop()

    def test_non_mutating_read_relatches_transparently_after_stale_socket(self):
        orig_get_conn = bridge.get_houdini_connection
        calls = []

        class _FlakyConn:
            def __init__(self, fail_first):
                self.fail_first = fail_first

            def send_command(self, cmd_type, params, timeout=None):
                calls.append(cmd_type)
                if self.fail_first:
                    return {"status": "error", "error": {"code": "transport_failed", "message": "stale socket"}}
                return {"status": "success", "result": {"recovered": True}}

        seq = [_FlakyConn(True), _FlakyConn(False)]
        bridge.get_houdini_connection = lambda: seq.pop(0)
        try:
            read_resp = bridge._send_houdini("get_session_capabilities", {})
            self.assertEqual(read_resp["status"], "success")
            self.assertTrue(read_resp["result"]["recovered"])
            self.assertEqual(calls, ["get_session_capabilities", "get_session_capabilities"])

            calls.clear()
            seq[:] = [_FlakyConn(True), _FlakyConn(False)]
            mut_resp = bridge._send_houdini("create_node", {"node_type": "null", "parent_path": "/obj"})
            self.assertEqual(mut_resp["status"], "error")
            self.assertEqual(mut_resp["error"]["code"], "transport_failed")
            self.assertEqual(calls, ["create_node"])
        finally:
            bridge.get_houdini_connection = orig_get_conn

    def test_uiready_bootstrap_idempotent_and_hip_event_restores_hou_session(self):
        import importlib.util

        repo_root = os.path.dirname(os.path.dirname(__file__))
        bootstrap_path = os.path.join(repo_root, "houdini_package", "houdinilens_bootstrap.py")
        spec = importlib.util.spec_from_file_location("test_hl_bootstrap", bootstrap_path)
        bootstrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bootstrap)

        started_calls = []
        fake_pkg = types.SimpleNamespace(
            start_server=lambda quiet_if_running=False: started_calls.append(quiet_if_running)
        )
        ui_state = {"available": False}
        fake_hou = types.SimpleNamespace(isUIAvailable=lambda: ui_state["available"])
        prev_hou = sys.modules.get("hou")
        prev_pkg = sys.modules.get("HoudiniLens")
        prev_auto = os.environ.get("HOUDINILENS_AUTOSTART")
        sys.modules["hou"] = fake_hou
        sys.modules["HoudiniLens"] = fake_pkg
        os.environ["HOUDINILENS_AUTOSTART"] = "1"
        try:
            # Non-UI (hython) must skip autostart.
            self.assertFalse(bootstrap.autostart_if_enabled())
            self.assertEqual(started_calls, [])

            # Interactive GUI runs start_server(quiet_if_running=True).
            ui_state["available"] = True
            self.assertTrue(bootstrap.autostart_if_enabled())
            self.assertTrue(bootstrap.autostart_if_enabled())
            self.assertEqual(started_calls, [True, True])
        finally:
            if prev_hou is None:
                sys.modules.pop("hou", None)
            else:
                sys.modules["hou"] = prev_hou
            if prev_pkg is None:
                sys.modules.pop("HoudiniLens", None)
            else:
                sys.modules["HoudiniLens"] = prev_pkg
            if prev_auto is None:
                os.environ.pop("HOUDINILENS_AUTOSTART", None)
            else:
                os.environ["HOUDINILENS_AUTOSTART"] = prev_auto

        # Confirm _on_hip_file_event restores hou.session.houdinimcp_server after File->Open reset.
        mod = load_server_module()
        srv = mod.HoudiniMCPServer()
        srv._session_registry = self.registry
        orig_session = getattr(mod.hou, "session", None)
        mod.hou.session = types.SimpleNamespace(houdinimcp_server=None)
        try:
            srv._on_hip_file_event("AfterLoad")
            self.assertIs(mod.hou.session.houdinimcp_server, srv)
        finally:
            if orig_session is None:
                delattr(mod.hou, "session")
            else:
                mod.hou.session = orig_session


if __name__ == "__main__":
    unittest.main()
