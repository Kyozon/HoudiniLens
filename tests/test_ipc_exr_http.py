import array
import asyncio
import json
import os
import tempfile
import unittest

import httpx

import houdini_mcp_server as bridge
from houdinilens_ipc import (
    FLOAT,
    HALF,
    UINT,
    SharedBufferStore,
    inspect_exr_header,
    read_exr_channels,
    write_exr_channels,
)


class IpcExrHttpTests(unittest.TestCase):
    def test_shared_buffer_roundtrip_tamper_detection_and_cleanup(self):
        store = SharedBufferStore(prefix="hlshm_test_")
        try:
            payload = array.array("f", [1.5, -2.25, 3.75, 42.0]).tobytes()
            handle = store.put_shared_array(
                payload,
                shape=[2, 2],
                dtype="float32",
                channels=["R", "G"],
                metadata={"frame": 12},
            )
            self.assertEqual(store.active_count(), 1)
            data, meta = store.get_shared_array(handle)
            self.assertEqual(data, payload)
            self.assertEqual(meta["shape"], [2, 2])
            self.assertEqual(meta["metadata"]["frame"], 12)

            bad_handle = dict(handle)
            bad_handle["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "shared_buffer_digest_mismatch"):
                store.get_shared_array(bad_handle)

            self.assertTrue(store.release_shared_array(handle))
            self.assertEqual(store.active_count(), 0)
        finally:
            store.cleanup_all_shared_arrays()

    def test_exr_multichannel_roundtrip_none_zips_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            w, h = 8, 20  # >16 scanlines to test multi-chunk ZIP compression too
            n = w * h
            r_vals = [float(i) / n for i in range(n)]
            g_vals = [1.0 - float(i) / n for i in range(n)]
            depth_vals = [2.5 + float(i) * 0.1 for i in range(n)]
            prim_ids = [(i % 5) + 1 for i in range(n)]
            face_ids = [i * 3 for i in range(n)]
            meta = {"scene_revision": "rev_abc", "prim_id_to_path": {"1": "/World/Wall"}}

            for comp in ("none", "zips", "zip"):
                path = os.path.join(tmp, f"test_{comp}.exr")
                info = write_exr_channels(
                    path,
                    w,
                    h,
                    {
                        "R": r_vals,
                        "G": g_vals,
                        "depth.Z": depth_vals,
                        "PrimID": prim_ids,
                        "FaceID": face_ids,
                    },
                    channel_types={
                        "R": HALF,
                        "G": HALF,
                        "depth.Z": FLOAT,
                        "PrimID": UINT,
                        "FaceID": UINT,
                    },
                    compression=comp,
                    metadata=meta,
                )
                self.assertEqual(info["compression"], comp)
                hdr = inspect_exr_header(path)
                self.assertEqual(hdr["width"], w)
                self.assertEqual(hdr["height"], h)
                self.assertEqual(hdr["metadata"]["scene_revision"], "rev_abc")

                decoded = read_exr_channels(path)
                self.assertEqual(decoded["channels"]["PrimID"], prim_ids)
                self.assertEqual(decoded["channels"]["FaceID"], face_ids)
                for a, b in zip(decoded["channels"]["depth.Z"], depth_vals):
                    self.assertAlmostEqual(a, b, places=5)
                for a, b in zip(decoded["channels"]["R"], r_vals):
                    self.assertAlmostEqual(a, b, places=2)

                subset = read_exr_channels(path, channel_names=["PrimID"])
                self.assertEqual(list(subset["channels"].keys()), ["PrimID"])

    def test_streamable_http_asgi_router_end_to_end(self):
        app = bridge.build_http_asgi_app()

        async def _run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                hr = await client.get("/health")
                self.assertEqual(hr.status_code, 200)
                hjson = hr.json()
                self.assertEqual(hjson["version"], "3.2.1")
                self.assertEqual(hjson["protocol_version"], 6)
                self.assertIn("live_gui_session_count", hjson)
                self.assertIn("latched_session", hjson)
                self.assertIn("active_target", hjson)

                init_r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init_r.json()["result"]["serverInfo"]["version"], "3.2.1")

                tools_r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                tool_names = {t["name"] for t in tools_r.json()["result"]["tools"]}
                self.assertIn("apply_graph_patch", tool_names)
                self.assertIn("render_inspection_passes", tool_names)
                self.assertNotIn("manage_worker_pool", tool_names)
                self.assertNotIn("run_in_worker", tool_names)

                ok_call = await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_recipes_and_hdas", "arguments": {"query": "vdb"}}},
                )
                self.assertFalse(ok_call.json()["result"]["isError"])
                body = json.loads(ok_call.json()["result"]["content"][0]["text"])
                self.assertEqual(body["status"], "success")
                self.assertGreaterEqual(body["result"]["total_matches"], 1)

                err_call = await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "select_session", "arguments": {"session_id": "missing-gui-session"}}},
                )
                self.assertTrue(err_call.json()["result"]["isError"])
                err_body = json.loads(err_call.json()["result"]["content"][0]["text"])
                self.assertEqual(err_body["error"]["code"], "session_select_failed")

                res_r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
                uris = {r["uri"] for r in res_r.json()["result"]["resources"]}
                self.assertIn("houdini://recipes/catalog", uris)

                pr_r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 6, "method": "prompts/list"})
                pnames = {p["name"] for p in pr_r.json()["result"]["prompts"]}
                self.assertIn("reality_metrology_audit", pnames)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
