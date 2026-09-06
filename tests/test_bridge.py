import base64
import json
import unittest

import houdini_mcp_server as bridge
from mcp.server.fastmcp.utilities.types import Image
from mcp.types import TextContent


class BridgeTests(unittest.TestCase):
    def test_log_safe_redacts_image_payloads(self):
        result = bridge._log_safe({
            "result": {
                "image_base64": "abcd",
                "nested": [{"image_base64": "123456"}],
            },
        })
        self.assertEqual(result["result"]["image_base64"], "<4 base64 characters>")
        self.assertEqual(
            result["result"]["nested"][0]["image_base64"],
            "<6 base64 characters>",
        )

    def test_image_result_uses_native_mcp_content(self):
        envelope = {
            "status": "success",
            "result": {
                "format": "png",
                "width": 1,
                "image_base64": base64.b64encode(b"png-bytes").decode("ascii"),
            },
        }

        result = bridge._image_tool_result(envelope)

        self.assertIsInstance(result[0], TextContent)
        self.assertIsInstance(result[1], Image)
        metadata = json.loads(result[0].text)
        self.assertNotIn("image_base64", metadata["result"])
        self.assertEqual(result[1].data, b"png-bytes")

    def test_invalid_image_data_is_structured_error(self):
        result = bridge._image_tool_result({
            "status": "success",
            "result": {"image_base64": "not-base64"},
        })
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "invalid_image_data")

    def test_p0_p2_tools_are_registered(self):
        names = {
            tool.name
            for tool in bridge.mcp._tool_manager.list_tools()
        }
        expected = {
            "get_job_status",
            "get_job_result",
            "list_node_types",
            "get_node_type_schema",
            "list_parameters",
            "list_hdas",
            "get_cook_diagnostics",
            "get_geometry_summary",
            "validate_node",
            "capture_viewport_screenshot",
        }
        self.assertFalse(expected - names)


if __name__ == "__main__":
    unittest.main()
