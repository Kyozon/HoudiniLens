"""Exercise the shelf launcher reload in an isolated, headless Houdini process.

Run with the repository's hython executable. The script never connects to or
modifies an artist Houdini session and never saves a HIP file.
"""

import json
import os
from pathlib import Path
import runpy
import socket
import sys
import time

import hou


REPOSITORY = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY / "start_houdinilens_in_houdini.py"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def free_loopback_port_pair():
    for _ in range(100):
        first = socket.socket()
        second = socket.socket()
        try:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            second.bind(("127.0.0.1", port + 1))
            return port
        except OSError:
            pass
        finally:
            first.close()
            second.close()
    raise RuntimeError("Could not reserve a free loopback port pair")


def ensure_qcore_application():
    try:
        from PySide2 import QtCore
    except ImportError:
        from PySide6 import QtCore
    app = QtCore.QCoreApplication.instance()
    if app is None:
        app = QtCore.QCoreApplication(["houdinilens-reload-smoke"])
    return app


def run_launcher(app):
    runpy.run_path(str(LAUNCHER), run_name="__main__")
    app.processEvents()


def check_listener(port, app):
    deadline = time.monotonic() + 3.0
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                app.processEvents()
                return
        except OSError as exc:
            last_error = exc
            app.processEvents()
            time.sleep(0.02)
    raise AssertionError("HoudiniLens listener is unavailable: {}".format(last_error))


def main():
    check(not hou.isUIAvailable(), "Run this smoke test in a separate headless hython process")
    app = ensure_qcore_application()
    previous_port = os.environ.get("HOUDINILENS_PORT")
    previous_allow_non_ui = os.environ.get("HOUDINILENS_ALLOW_NON_UI_TEST")
    os.environ.setdefault("HOUDINILENS_ALLOW_NON_UI_TEST", "1")
    prior_session_server = getattr(hou.session, "houdinimcp_server", None)
    port = free_loopback_port_pair()
    os.environ["HOUDINILENS_PORT"] = str(port)
    obj = hou.node("/obj")
    geo = None
    server = None
    outcome = {"houdini_version": list(hou.applicationVersion()), "port": port}
    try:
        geo = obj.createNode("geo", node_name="houdinilens_reload_smoke")
        box = geo.createNode("box", node_name="preserved_box")
        box.setDisplayFlag(True)
        box.setSelected(True, clear_all_selected=True)
        hou.setFrame(37)
        expected_nodes = sorted(node.path() for node in (geo, box))
        expected_selection = sorted(node.path() for node in hou.selectedNodes())
        expected_frame = hou.frame()

        # First launch creates the bridge; the second must replace that exact
        # server and reclaim its listener on the same port.
        run_launcher(app)
        first = hou.session.houdinimcp_server
        check(first.running, "Initial bridge did not start")
        check_listener(port, app)

        # Seed supported recoverable state so the replacement proves continuity,
        # not only that it can bind the listener.
        request = {
            "type": "create_node",
            "params": {
                "node_type": "null", "parent_path": geo.path(),
                "name": "transport_once",
            },
            "request_id": "reload-smoke-request-id",
        }
        request_result = first.execute_command(request)
        check(request_result.get("request_id") == request["request_id"],
              "Mutation request ledger did not retain its request ID")
        patch_operations = [{
            "op": "create", "alias": "only_once", "node_type": "null",
            "name": "patch_once",
        }]
        patch_result = first.apply_graph_patch(
            geo.path(), patch_operations, idempotency_key="reload-smoke-patch-key"
        )
        check(patch_result["state"] == "applied", "Could not seed graph patch ledger")
        completed_job = first.start_job("validate_node", {
            "path": box.path(), "expectations": {"no_errors": True},
        })
        first._process_next_job()
        check(first.get_job_result(completed_job["job_id"])["state"] == "completed",
              "Could not seed a completed job record")

        run_launcher(app)
        server = hou.session.houdinimcp_server
        check(server is not first, "Reload did not install a replacement server")
        check(server.running, "Replacement bridge is not running")
        check(not first.running, "Previous bridge still reports running after replacement")
        check(first.socket is None or first.socket.fileno() == -1,
              "Previous bridge listener socket is still open")
        check_listener(port, app)

        replayed_request = server.execute_command(request)
        check(replayed_request == request_result,
              "Request ID replay did not return the retained response")
        check(geo.node("transport_once") is not None,
              "Request ledger replay lost its created node")
        replayed_patch = server.apply_graph_patch(
            geo.path(), patch_operations, idempotency_key="reload-smoke-patch-key"
        )
        check(replayed_patch.get("replayed") is True,
              "Graph patch idempotency record did not survive reload")
        check(geo.node("patch_once") is not None,
              "Graph patch replay lost its created node")
        retained_job = server.get_job_result(completed_job["job_id"])
        check(retained_job["state"] == "completed",
              "Completed job record did not survive reload")

        current_nodes = sorted(node.path() for node in (geo, box))
        current_selection = sorted(node.path() for node in hou.selectedNodes())
        check(current_nodes == expected_nodes, "Scene nodes changed during bridge reload")
        check(current_selection == expected_selection, "Selection changed during bridge reload")
        check(hou.frame() == expected_frame, "Current frame changed during bridge reload")

        queued = server.start_job("validate_node", {"path": box.path()})
        check(queued["state"] == "queued", "Could not stage the queued-job refusal case")
        try:
            run_launcher(app)
        except RuntimeError as exc:
            check("queued HoudiniLens jobs" in str(exc),
                  "Reload refusal did not identify queued work: {}".format(exc))
        else:
            raise AssertionError("Reload unexpectedly proceeded while a job was queued")
        check(hou.session.houdinimcp_server is server,
              "Refused reload replaced the working server")
        check(server.running, "Refused reload stopped the working server")
        check_listener(port, app)

        outcome.update({
            "passed": True,
            "checks": [
                "initial_launch", "same_port_replacement", "old_listener_closed",
                "scene_selection_frame_preserved", "queued_job_reload_refused",
                "working_listener_retained_after_refusal", "request_id_replay_retained",
                "graph_patch_idempotency_retained", "completed_job_retained",
            ],
        })
        print("HOUDINELENS_RELOAD_SMOKE " + json.dumps(outcome, sort_keys=True))
    finally:
        active = getattr(hou.session, "houdinimcp_server", None)
        if active:
            try:
                active.jobs.clear()
                active.job_queue.clear()
                active.stop()
            except Exception:
                pass
        if geo is not None:
            try:
                geo.destroy()
            except Exception:
                pass
        if prior_session_server is None:
            try:
                del hou.session.houdinimcp_server
            except AttributeError:
                pass
        else:
            hou.session.houdinimcp_server = prior_session_server
        if previous_port is None:
            os.environ.pop("HOUDINILENS_PORT", None)
        else:
            os.environ["HOUDINILENS_PORT"] = previous_port
        if previous_allow_non_ui is None:
            os.environ.pop("HOUDINILENS_ALLOW_NON_UI_TEST", None)
        else:
            os.environ["HOUDINILENS_ALLOW_NON_UI_TEST"] = previous_allow_non_ui


if __name__ == "__main__":
    main()
