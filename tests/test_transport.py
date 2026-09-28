import importlib.util
import json
import pathlib
import socket
import struct
import time
import sys
import types
import unittest

from houdinilens_transport import JsonStreamDecoder, encode_frame


def load_server_module():
    root = pathlib.Path(__file__).resolve().parents[1]
    package = types.ModuleType("HoudiniLens")
    package.__path__ = [str(root)]
    sys.modules.setdefault("HoudiniLens", package)
    hou = sys.modules.setdefault("hou", types.ModuleType("hou"))
    if not hasattr(hou, "node"):
        hou.node = lambda path: None
    pyside = types.ModuleType("PySide2")
    pyside.QtWidgets = types.ModuleType("QtWidgets")
    pyside.QtCore = types.ModuleType("QtCore")
    sys.modules.setdefault("PySide2", pyside)
    sys.modules.setdefault("requests", types.ModuleType("requests"))
    sys.modules.setdefault("HoudiniLens.HoudiniMCPRender", types.ModuleType("HoudiniLens.HoudiniMCPRender"))
    spec = importlib.util.spec_from_file_location("HoudiniLens.server", root / "server.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TransportTests(unittest.TestCase):
    def test_fragmented_utf8_frame(self):
        decoder = JsonStreamDecoder()
        wire = encode_frame({"message": "ruína 🪨", "count": 7})
        messages = []
        for byte in wire:
            messages.extend(decoder.feed(bytes([byte])))
        self.assertEqual(messages, [{"message": "ruína 🪨", "count": 7}])

    def test_coalesced_frames_and_large_reply(self):
        decoder = JsonStreamDecoder()
        first = {"type": "get_scene_info"}
        second = {"image_base64": "x" * (2 * 1024 * 1024)}
        self.assertEqual(decoder.feed(encode_frame(first) + encode_frame(second)), [first, second])
        self.assertEqual(decoder.buffer, bytearray())

    def test_legacy_incremental_and_coalesced_json(self):
        decoder = JsonStreamDecoder()
        wire = json.dumps({"type": "one", "label": "café"}).encode() + json.dumps({"type": "two"}).encode()
        results = []
        for piece in (wire[:12], wire[12:18], wire[18:]):
            results.extend(decoder.feed(piece))
        self.assertEqual([item["type"] for item in results], ["one", "two"])
        self.assertEqual(results[0]["label"], "café")

    def test_replayed_request_id_returns_result_and_rejects_changed_payload(self):
        server_module = load_server_module()
        server = server_module.HoudiniMCPServer()
        calls = []
        server._execute_command_internal = lambda command: calls.append(command) or {"status": "success", "result": {"made": 1}}
        command = {"type": "create_node", "params": {"node_type": "geo"}, "request_id": "req-1"}
        first = server.execute_command(command)
        second = server.execute_command(command)
        changed = server.execute_command({**command, "params": {"node_type": "camera"}})
        self.assertEqual(len(calls), 1)
        self.assertEqual(first, second)
        self.assertEqual(second["request_id"], "req-1")
        self.assertEqual(changed["error"]["code"], "request_id_conflict")

    def test_unknown_operation_status_is_non_retryable(self):
        server_module = load_server_module()
        status = server_module.HoudiniMCPServer().get_operation_status("missing-id")
        self.assertTrue(status["outcome_unknown"])
        self.assertFalse(status["retryable"])
        self.assertEqual(status["request_id"], "missing-id")

    def test_status_channel_cannot_dispatch_hom_mutations(self):
        server_module = load_server_module()
        server = server_module.HoudiniMCPServer()
        server._execute_command_internal = lambda command: self.fail("status worker dispatched a Houdini command")
        result = server._execute_status_command({"type": "create_node", "params": {"node_type": "geo"}})
        self.assertEqual(result["error"]["code"], "unsupported_status_command")

    def test_replay_after_result_eviction_is_rejected_without_reexecution(self):
        server_module = load_server_module()
        server = server_module.HoudiniMCPServer()
        server.MAX_RETAINED_OPERATIONS = 1
        calls = []
        server._execute_command_internal = lambda command: calls.append(command) or {"status": "success", "result": {"ok": True}}
        one = {"type": "create_node", "params": {"name": "one"}, "request_id": "evict-one"}
        two = {"type": "set_parameters", "params": {"name": "two"}, "request_id": "evict-two"}
        server.execute_command(one)
        server.execute_command(two)
        replay = server.execute_command(one)
        self.assertEqual(len(calls), 2)
        self.assertEqual(replay["error"]["code"], "operation_result_expired")
        self.assertEqual(server.get_operation_status("evict-one")["state"], "expired")

    def test_partial_nonblocking_write_is_retained_until_drained(self):
        server_module = load_server_module()
        server = server_module.HoudiniMCPServer()
        server.running = True
        server._execute_command_internal = lambda command: {"status": "success", "result": {"text": "x" * 1000}}

        class PartialSocket:
            def __init__(self, incoming):
                self.incoming = incoming
                self.sent = bytearray()

            def send(self, data):
                amount = min(7, len(data))
                self.sent.extend(data[:amount])
                return amount

            def recv(self, amount):
                if self.incoming is None:
                    raise BlockingIOError()
                data, self.incoming = self.incoming, None
                return data

            def close(self):
                pass

        client = PartialSocket(encode_frame({"type": "get_scene_info", "params": {}}))
        state = {"decoder": JsonStreamDecoder(), "out": bytearray(), "framed": None}
        server.clients[client] = state
        server._process_server()
        self.assertGreater(len(state["out"]), 0)
        for _ in range(300):
            server._process_server()
            if not state["out"]:
                break
        self.assertEqual(state["out"], bytearray())
        response = JsonStreamDecoder().feed(client.sent)
        self.assertEqual(len(response[0]["result"]["text"]), 1000)

    def test_main_server_serves_multiple_clients_and_idle_status_peer(self):
        server_module = load_server_module()
        server = server_module.HoudiniMCPServer()
        server._execute_command_internal = lambda command: {"status": "success", "result": {"type": command["type"]}}
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(server.MAX_CLIENTS)
        listener.setblocking(False)
        server.socket = listener
        server.running = True
        status_probe = socket.socket()
        status_probe.bind(("127.0.0.1", 0))
        server.port = status_probe.getsockname()[1]
        status_probe.close()
        server._start_status_server()
        idle = socket.create_connection(("127.0.0.1", server.port + 1))
        idle.settimeout(2)
        clients = [socket.create_connection(listener.getsockname()) for _ in range(2)]
        for client in clients:
            client.setblocking(False)
        try:
            clients[0].sendall(encode_frame({"type": "first", "params": {}}))
            clients[1].sendall(encode_frame({"type": "second", "params": {}}))
            decoder = [JsonStreamDecoder(), JsonStreamDecoder()]
            got = [[], []]
            status_client = socket.create_connection(("127.0.0.1", server.port + 1))
            status_client.setblocking(False)
            status_client.sendall(encode_frame({"type": "get_operation_status", "params": {"request_id": "absent"}}))
            status_decoder = JsonStreamDecoder()
            status_response = []
            deadline = time.monotonic() + 2
            while (not all(got) or not status_response) and time.monotonic() < deadline:
                server._process_server()
                for i, client in enumerate(clients):
                    try:
                        data = client.recv(8192)
                    except BlockingIOError:
                        continue
                    if data:
                        got[i].extend(decoder[i].feed(data))
                try:
                    status_data = status_client.recv(8192)
                except BlockingIOError:
                    status_data = b""
                if status_data:
                    status_response.extend(status_decoder.feed(status_data))
                time.sleep(0.002)
            self.assertEqual(got[0][0]["result"]["type"], "first")
            self.assertEqual(got[1][0]["result"]["type"], "second")
            self.assertEqual(status_response[0]["result"]["state"], "unknown")
            self.assertEqual(len(server.clients), 2)
        finally:
            for client in clients:
                client.close()
            idle.close()
            if "status_client" in locals():
                status_client.close()
            server.stop()

    def test_frame_size_is_bounded(self):
        decoder = JsonStreamDecoder(max_frame=32, max_buffer=36)
        with self.assertRaises(ValueError):
            decoder.feed(struct.pack("!I", 33))


if __name__ == "__main__":
    unittest.main()
