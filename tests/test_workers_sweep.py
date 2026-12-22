import os
import sys
import tempfile
import threading
import time
import unittest

from houdinilens_sessions import SessionRegistry
from houdinilens_workers import (
    BackgroundSubprocessRunner,
    HeadlessServerRunner,
    HythonWorkerPool,
    _WorkerHandle,
    send_framed_rpc,
)
from tests.test_server_core import load_server_module


class MockWorkerServer:
    """Minimal headless HoudiniLens-like command server for testing HeadlessServerRunner & pool."""

    MAX_CLIENTS = 16

    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.running = False
        self.socket = None
        self.status_socket = None
        self.clients = {}
        self.job_queue = []
        self.state = {"parms": {}}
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
        if ctype == "set_parameters":
            self.state["parms"].update(params.get("parameters") or {})
            return {"status": "success", "result": {"path": params.get("path")}, "request_id": cmd.get("request_id")}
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
        if ctype == "crash_me":
            return {"status": "error", "error": {"code": "worker_disconnected", "message": "boom"}}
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
        self.runners = []

    def tearDown(self):
        for runner in self.runners:
            runner.stop()
        self.tmp.cleanup()

    def _spawn_mock(self, worker_id, port, threads):
        srv = MockWorkerServer("127.0.0.1", port)
        runner = HeadlessServerRunner(srv, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        return _WorkerHandle(
            worker_id=worker_id,
            host="127.0.0.1",
            port=port,
            status_port=port + 1,
            pid=os.getpid(),
            threads=threads,
            stopper=runner.stop,
        )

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

    def test_worker_pool_scale_execute_and_parallel_sweep(self):
        pool = HythonWorkerPool(
            hardware_profile={
                "cpu": {"logical_cores": 8, "physical_cores": 4},
                "memory": {"total_ram_mb": 32768, "available_ram_mb": 24000},
                "gpus": [],
            },
            registry=self.registry,
            worker_spawner=self._spawn_mock,
        )
        try:
            st = pool.scale(2)
            self.assertEqual(st["worker_count"], 2)
            self.assertEqual(st["idle_count"], 2)

            resp = pool.execute_task("ping", {})
            self.assertEqual(resp["status"], "success")
            self.assertTrue(resp["result"]["pong"])

            sweep = pool.sweep_variants(
                {"target_node": "/obj/asset/OUT"},
                [
                    {"label": "seed_1", "parameters": {"seed": 1}},
                    {"label": "seed_5", "parameters": {"seed": 5}},
                    {"label": "bad_seed", "parameters": {"seed": -1}},
                ],
                max_concurrency=2,
            )
            self.assertEqual(sweep["variant_count"], 3)
            self.assertEqual(sweep["summary"]["pass"], 2)
            self.assertEqual(sweep["summary"]["fail"], 1)
            self.assertEqual(sweep["variants"][1]["geometry_summary"]["topology"]["points"], 15)

            # Respawn on crash-like transport error.
            before_ids = {w["worker_id"] for w in pool.status()["workers"]}
            err_resp = pool.execute_task("crash_me", {})
            self.assertEqual(err_resp["status"], "error")
            after_ids = {w["worker_id"] for w in pool.status()["workers"]}
            self.assertEqual(len(after_ids), 2)
            self.assertNotEqual(before_ids, after_ids)

            pool.scale(0)
            self.assertEqual(pool.status()["worker_count"], 0)
        finally:
            pool.shutdown()

    def test_send_framed_rpc_to_real_server_instance(self):
        mod = load_server_module()
        srv = mod.HoudiniMCPServer(host="127.0.0.1", port=0)
        import socket
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        srv.port = probe.getsockname()[1]
        probe.close()
        srv._session_registry = self.registry
        runner = HeadlessServerRunner(srv, poll_interval=0.01)
        runner.start_in_thread()
        self.runners.append(runner)
        resp = send_framed_rpc("127.0.0.1", srv.port, "get_session_capabilities", {})
        self.assertEqual(resp["status"], "success")
        self.assertEqual(resp["result"]["extension_version"], [3, 1, 0])
        self.assertEqual(resp["result"]["protocol_version"], 5)

    def test_bridge_sweep_variants_contact_sheet_returns_native_mcp_image(self):
        import base64
        import houdini_mcp_server as bridge
        from houdinilens_vision import write_png_rgba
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

        class _FakeSweepPool:
            def sweep_variants(self, base_setup, variants, max_concurrency=None, timeout=180.0):
                return {
                    "variant_count": 2,
                    "concurrency_used": 2,
                    "summary": {"pass": 1, "fail": 1, "inconclusive": 0, "error": 0},
                    "variants": [
                        {"label": "ok", "verdict": "pass", "preview": {"image_base64": b64_a}},
                        {"label": "bad", "verdict": "fail", "preview": {"image_base64": b64_b}},
                    ],
                }

        prev_pool = bridge._worker_pool
        bridge._worker_pool = _FakeSweepPool()
        try:
            res = bridge.sweep_variants(
                None,
                {"target_node": "/obj/a/OUT"},
                [{"label": "ok"}, {"label": "bad"}],
                build_contact_sheet=True,
                columns=2,
                tile_width=32,
                tile_height=32,
            )
            self.assertIsInstance(res, list)
            self.assertIsInstance(res[0], TextContent)
            self.assertIsInstance(res[1], Image)
            self.assertTrue(res[1].data.startswith(b"\x89PNG\r\n\x1a\n"))
        finally:
            bridge._worker_pool = prev_pool


if __name__ == "__main__":
    unittest.main()
