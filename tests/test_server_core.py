import importlib.util
import json
import math
import pathlib
import socket
import sys
import threading
import time
import types
import unittest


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
    sys.modules.setdefault("HoudiniLens.HoudiniMCPRender", types.ModuleType(
        "HoudiniLens.HoudiniMCPRender"
    ))

    spec = importlib.util.spec_from_file_location(
        "HoudiniLens.server",
        root / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


server_module = load_server_module()


class FakeAttribute:
    def __init__(self, name):
        self._name = name

    def name(self):
        return self._name

    def dataType(self):
        return types.SimpleNamespace(name=lambda: "Float")


class FakeElement:
    def __init__(self, values):
        self.values = values

    def attribValue(self, attribute):
        return self.values[attribute.name()]


class FakeGeometry:
    def __init__(self):
        self.attribute = FakeAttribute("P")

    def pointAttribs(self):
        return [self.attribute]

    def primAttribs(self):
        return []

    def vertexAttribs(self):
        return []

    def globalAttribs(self):
        return []

    def points(self):
        return [
            FakeElement({"P": (0.0, 1.0, 2.0)}),
            FakeElement({"P": (math.nan, 0.0, 0.0)}),
        ]

    def prims(self):
        return []

class FakeParmTemplate:
    def __init__(self, name, template_type="Float", children=None):
        self._name = name
        self._type = template_type
        self._children = children

    def name(self):
        return self._name

    def label(self):
        return self._name.title()

    def type(self):
        return types.SimpleNamespace(name=lambda: self._type)

    def parmTemplates(self):
        if self._children is None:
            raise AttributeError("Not a folder")
        return self._children


class FakeNodeWithStaleOutput:
    def name(self):
        return "stale"

    def path(self):
        return "/obj/stale"

    def type(self):
        category = types.SimpleNamespace(name=lambda: "Sop")
        return types.SimpleNamespace(name=lambda: "null", category=lambda: category)

    def position(self):
        return (0.0, 0.0)

    def color(self):
        return None

    def comment(self):
        return ""

    def inputs(self):
        return []

    def outputConnections(self):
        return [types.SimpleNamespace(outputNode=lambda: None)]


class ServerCoreTests(unittest.TestCase):
    def setUp(self):
        self.server = server_module.HoudiniMCPServer(port=9877)

    def test_job_lifecycle(self):
        self.server.handle_render_single_view = lambda **params: {
            "rendered": params["render_path"]
        }
        queued = self.server.start_job(
            "render_single_view",
            {"render_path": "C:/temp"},
        )
        self.assertEqual(queued["state"], "queued")

        self.server._process_next_job()
        completed = self.server.get_job_result(queued["job_id"])
        self.assertEqual(completed["state"], "completed")
        self.assertEqual(completed["result"]["rendered"], "C:/temp")

    def test_queued_job_can_be_cancelled(self):
        queued = self.server.start_job("capture_viewport_screenshot", {})
        cancelled = self.server.cancel_job(queued["job_id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.server._process_next_job()
        self.assertEqual(
            self.server.get_job_status(queued["job_id"])["state"],
            "cancelled",
        )
        result = self.server.get_job_result(queued["job_id"])
        self.assertEqual(result["error"]["code"], "job_cancelled")
        self.assertFalse(result["error"]["retryable"])

    def test_terminal_jobs_are_bounded(self):
        self.server.MAX_RETAINED_JOBS = 3
        for _ in range(5):
            queued = self.server.start_job("capture_viewport_screenshot", {})
            self.server.cancel_job(queued["job_id"])
        self.assertLessEqual(len(self.server.jobs), 3)

    def test_status_side_channel_responds_while_job_runs(self):
        probe = socket.socket()
        probe.bind(("localhost", 0))
        self.server.port = probe.getsockname()[1]
        probe.close()
        self.server._start_status_server()
        release_job = threading.Event()
        try:
            self.server.handle_render_single_view = lambda **params: release_job.wait(timeout=2.0)
            queued = self.server.start_job("render_single_view", {})
            worker = threading.Thread(target=self.server._process_next_job)
            worker.start()
            time.sleep(0.05)

            client = socket.create_connection(("127.0.0.1", self.server.port + 1))
            client.sendall(json.dumps({
                "type": "get_job_status",
                "params": {"job_id": queued["job_id"]},
            }).encode("utf-8"))
            response = json.loads(client.recv(8192).decode("utf-8"))
            client.close()

            self.assertEqual(response["status"], "success")
            self.assertEqual(response["result"]["state"], "running")
            release_job.set()
            worker.join()
        finally:
            release_job.set()
            self.server.stop()

    def test_numeric_integrity_finds_nan(self):
        result = self.server._numeric_integrity(FakeGeometry())
        self.assertFalse(result["passed"])
        self.assertEqual(result["invalid_value_count"], 1)
        self.assertEqual(result["invalid_values"][0]["path"], "point[1].P[0]")

    def test_folder_parameters_are_reflected_not_stringified(self):
        child = FakeParmTemplate("density")
        folder = FakeParmTemplate("sampling", "Folder", [child])
        result = self.server._flatten_parm_templates([folder])
        self.assertEqual(result[0]["name"], "density")
        self.assertEqual(result[0]["folder_path"], ["Sampling"])

    def test_node_snapshot_skips_stale_output_connections(self):
        result = self.server._node_snapshot(FakeNodeWithStaleOutput())
        self.assertEqual(result["outputs"], [])

    def test_validation_rejects_unknown_expectations(self):
        fake_node = types.SimpleNamespace(path=lambda: "/obj/test")
        original_node = server_module.hou.node
        server_module.hou.node = lambda path: fake_node
        try:
            with self.assertRaisesRegex(ValueError, "Unsupported expectations"):
                self.server.validate_node(
                    "/obj/test",
                    {"invented_check": True},
                )
        finally:
            server_module.hou.node = original_node


if __name__ == "__main__":
    unittest.main()
