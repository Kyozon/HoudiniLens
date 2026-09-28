import socketserver
import threading
import unittest

import houdini_mcp_server as bridge
from houdinilens_transport import JsonStreamDecoder, encode_frame


class DropAfterReceive(socketserver.BaseRequestHandler):
    seen = []

    def handle(self):
        self.request.settimeout(2)
        decoder = JsonStreamDecoder()
        while True:
            data = self.request.recv(8192)
            if not data:
                return
            messages = decoder.feed(data)
            if messages:
                self.seen.append(messages[0])
                return


class BridgeTransportTests(unittest.TestCase):
    def _connection_that_drops_reply(self):
        DropAfterReceive.seen = []
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), DropAfterReceive)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = bridge.HoudiniConnection("127.0.0.1", server.server_address[1])
        return connection, server, thread

    def test_mutation_disconnect_returns_non_retryable_unknown_with_id(self):
        connection, server, thread = self._connection_that_drops_reply()
        try:
            result = connection.send_command("create_node", {"node_type": "geo"}, request_id="req-mutation")
            self.assertEqual(result["error"]["code"], "outcome_unknown")
            self.assertFalse(result["error"]["retryable"])
            self.assertEqual(result["error"]["details"]["request_id"], "req-mutation")
            self.assertTrue(result["error"]["details"]["outcome_unknown"])
            self.assertEqual(DropAfterReceive.seen[0]["request_id"], "req-mutation")
        finally:
            connection.disconnect()
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)

    def test_read_disconnect_remains_retryable(self):
        connection, server, thread = self._connection_that_drops_reply()
        try:
            result = connection.send_command("get_scene_info", {}, request_id="req-read")
            self.assertEqual(result["error"]["code"], "transport_failed")
            self.assertTrue(result["error"]["retryable"])
            self.assertFalse(result["error"]["details"]["outcome_unknown"])
            self.assertEqual(DropAfterReceive.seen[0]["request_id"], "req-read")
        finally:
            connection.disconnect()
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)

    def test_failed_connect_is_safe_to_retry(self):
        probe = socketserver.ThreadingTCPServer(("127.0.0.1", 0), DropAfterReceive)
        port = probe.server_address[1]
        probe.server_close()
        connection = bridge.HoudiniConnection("127.0.0.1", port)
        result = connection.send_command("delete_node", {"path": "/obj/x"}, request_id="not-sent")
        self.assertEqual(result["error"]["code"], "connection_failed")
        self.assertTrue(result["error"]["retryable"])


if __name__ == "__main__":
    unittest.main()
