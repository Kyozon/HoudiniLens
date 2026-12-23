import hou
import json
import array
import math
import threading
import socket
import time
import requests
import tempfile
import traceback
import os
import re
import shutil
import subprocess
import sys
import difflib
import hashlib
from collections import deque, OrderedDict
from datetime import datetime, timezone
try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None
try:
    from PySide2 import QtWidgets, QtCore
except ImportError:
    from PySide6 import QtWidgets, QtCore
import io
from contextlib import redirect_stdout, redirect_stderr
import base64

# Imports for OPUS import
import zipfile
from urllib.parse import urlparse
import uuid

try:
    from .houdinilens_transport import JsonStreamDecoder, encode_frame
    from .houdinilens_contracts import failure, find_non_finite_numbers, paginate, success
    from .houdinilens_graph import GraphPatchMixin
    from .houdinilens_hda import HdaInspectionMixin
    from .houdinilens_code import CodeAuthoringMixin
    from .houdinilens_index import SceneIndexMixin
    from .houdinilens_profiler import ProfilerMixin
    from .houdinilens_coedit import CoEditMixin
    from .houdinilens_metrology import MetrologicalInspectionMixin
    from .houdinilens_modern import ModernHoudiniMixin
    from .houdinilens_temporal import TemporalSimulationMixin
    from .houdinilens_recipes import RecipeCatalogMixin
    from .houdinilens_hardware import detect_hardware_profile
    from .houdinilens_sessions import SessionRegistry
    from .houdinilens_workers import BackgroundSubprocessRunner
    from .houdinilens_docs import search_houdini_docs as _search_houdini_docs
    from .houdinilens_vision import (
        analyze_image_framing as _analyze_image_framing,
        compare_images as _compare_images,
        compose_contact_sheet as _compose_contact_sheet,
    )
except ImportError:
    from houdinilens_transport import JsonStreamDecoder, encode_frame
    from houdinilens_contracts import failure, find_non_finite_numbers, paginate, success
    from houdinilens_graph import GraphPatchMixin
    from houdinilens_hda import HdaInspectionMixin
    from houdinilens_code import CodeAuthoringMixin
    from houdinilens_index import SceneIndexMixin
    from houdinilens_profiler import ProfilerMixin
    from houdinilens_coedit import CoEditMixin
    from houdinilens_metrology import MetrologicalInspectionMixin
    from houdinilens_modern import ModernHoudiniMixin
    from houdinilens_temporal import TemporalSimulationMixin
    from houdinilens_recipes import RecipeCatalogMixin
    from houdinilens_hardware import detect_hardware_profile
    from houdinilens_sessions import SessionRegistry
    from houdinilens_workers import BackgroundSubprocessRunner
    from houdinilens_docs import search_houdini_docs as _search_houdini_docs
    from houdinilens_vision import (
        analyze_image_framing as _analyze_image_framing,
        compare_images as _compare_images,
        compose_contact_sheet as _compose_contact_sheet,
    )

# Render helpers (unit tests may inject an empty stub module).
try:
    from .HoudiniMCPRender import *
except ImportError:
    try:
        from HoudiniMCPRender import *
    except ImportError:
        pass
print("HoudiniMCPRender module loaded successfully.")

EXTENSION_NAME = "HoudiniLens"
EXTENSION_VERSION = (3, 2, 1)
EXTENSION_DESCRIPTION = "Live-GUI-only HoudiniLens MCP server for co-editing, validating, calibrating, Karma-inspecting, and reviewing interactive SideFX Houdini sessions (v3.2)"
PROTOCOL_VERSION = 6


def _ensure_interactive_gui_session(hou_mod):
    """Refuse to start inside headless ``hython`` unless explicitly opted into unit/smoke testing."""
    if os.getenv("HOUDINILENS_ALLOW_NON_UI_TEST") == "1":
        return
    if hou_mod is not None and callable(getattr(hou_mod, "isUIAvailable", None)):
        if not bool(hou_mod.isUIAvailable()):
            raise RuntimeError(
                "HoudiniLens v3.2+ runs exclusively inside an interactive Houdini GUI session "
                "(hou.isUIAvailable() is False). Open your scene in Houdini GUI instead of running headless hython."
            )


class HoudiniMCPServer(
    GraphPatchMixin,
    HdaInspectionMixin,
    CodeAuthoringMixin,
    SceneIndexMixin,
    ProfilerMixin,
    CoEditMixin,
    MetrologicalInspectionMixin,
    ModernHoudiniMixin,
    TemporalSimulationMixin,
    RecipeCatalogMixin,
):
    MAX_RETAINED_JOBS = 50
    MAX_CLIENTS = 16
    MAX_RETAINED_OPERATIONS = 256
    MAX_OPERATION_BYTES = 16 * 1024 * 1024
    MAX_OPERATION_IDS = 10000
    MUTATING_COMMANDS = frozenset({
        "create_node", "modify_node", "delete_node", "set_parameters",
        "set_material_parameters", "connect_nodes", "connect_vop_named",
        "layout_children", "layout_graph", "set_flags",
        "execute_code", "set_material", "import_opus_url",
        "render_single_view", "render_quad_view", "render_specific_camera",
        "render_solaris_preview", "render_turntable", "capture_viewport_screenshot",
        "start_job", "cancel_job",
        "apply_graph_patch", "create_hda_from_subnet", "export_hda_definition",
        "author_node_code", "configure_hda_interface", "update_hda_definition",
        "navigate_ui", "manage_scene",
        # v3.0 mutating commands
        "merge_subgraph_delta", "protect_scene_prims", "validate_revision",
        "author_usd_overlay_layer", "patch_apex_graph", "execute_top_network",
        "import_walk_trajectory_camera", "render_temporal_strip",
        "render_inspection_passes", "save_subgraph_recipe",
        "apply_subgraph_recipe", "solve_reference_camera",
    })

    def __init__(self, host='localhost', port=None, session_kind=None, session_id=None, auto_port_fallback=True):
        self.host = host
        self.port = int(port if port is not None else os.getenv("HOUDINILENS_PORT", "9877"))
        self._auto_port_fallback = bool(auto_port_fallback)
        self.running = False
        self.socket = None
        self.client = None
        self.clients = {}
        self.client_notifiers = {}
        self.server_notifier = None
        self.operation_lock = threading.RLock()
        self.operation_ledger = OrderedDict()
        self.operation_history = {}
        self.operation_bytes = 0
        self.status_socket = None
        self.status_thread = None
        self.status_running = False
        self.buffer = b''  # Kept for compatibility with older callers/tests.
        self.timer = None
        self.jobs = {}
        self.job_queue = deque()
        self.active_job_id = None
        self.job_lock = threading.RLock()
        self.bg_runner = BackgroundSubprocessRunner(max_workers=4)
        self._session_registry = SessionRegistry()
        self._session_id = str(session_id or os.getenv("HOUDINILENS_SESSION_ID") or uuid.uuid4())
        self._hip_callback_registered = False
        requested_kind = session_kind if session_kind is not None else os.getenv("HOUDINILENS_SESSION_KIND")
        if requested_kind and requested_kind != "gui":
            raise ValueError(
                f"HoudiniLens v3.2+ supports only 'gui' sessions; got {requested_kind!r}. "
                "Headless hython sessions have been removed to prevent split-brain .hip file conflicts."
            )
        self._session_kind = "gui"

    def _on_hip_file_event(self, event_type=None):
        try:
            if hasattr(hou, "session"):
                hou.session.houdinimcp_server = self
        except Exception:
            pass
        self._register_in_registry()

    @staticmethod
    def _qt_read_notifier_type():
        notifier_cls = getattr(QtCore, "QSocketNotifier", None)
        if notifier_cls is None:
            return None
        if hasattr(notifier_cls, "Read"):
            return notifier_cls.Read
        type_enum = getattr(notifier_cls, "Type", None)
        return getattr(type_enum, "Read", None) if type_enum is not None else None

    def _attach_server_notifier(self):
        notifier_cls = getattr(QtCore, "QSocketNotifier", None)
        read_type = self._qt_read_notifier_type()
        if notifier_cls is None or read_type is None or self.socket is None:
            return
        try:
            notifier = notifier_cls(self.socket.fileno(), read_type)
            notifier.activated.connect(self._process_server)
            notifier.setEnabled(True)
            self.server_notifier = notifier
        except Exception:
            self.server_notifier = None

    def _attach_client_notifier(self, client):
        notifier_cls = getattr(QtCore, "QSocketNotifier", None)
        read_type = self._qt_read_notifier_type()
        if notifier_cls is None or read_type is None:
            return
        try:
            notifier = notifier_cls(client.fileno(), read_type)
            notifier.activated.connect(self._process_server)
            notifier.setEnabled(True)
            self.client_notifiers[client] = notifier
        except Exception:
            pass

    def _detach_client_notifier(self, client):
        notifier = self.client_notifiers.pop(client, None)
        if notifier is not None:
            try:
                notifier.setEnabled(False)
                if hasattr(notifier, "deleteLater"):
                    notifier.deleteLater()
            except Exception:
                pass

    def _register_in_registry(self):
        try:
            hip_file = ""
            if hasattr(hou, "hipFile") and callable(getattr(hou.hipFile, "name", None)):
                hip_file = str(hou.hipFile.name() or "")
            ver = None
            if callable(getattr(hou, "applicationVersionString", None)):
                ver = str(hou.applicationVersionString())
            self._session_registry.register_session(
                host=self.host,
                port=self.port,
                status_port=self.port + 1,
                kind="gui",
                session_id=self._session_id,
                pid=os.getpid(),
                hip_file=hip_file,
                houdini_version=ver,
                protocol_version=PROTOCOL_VERSION,
                metadata={"extension_version": list(EXTENSION_VERSION)},
            )
        except Exception:
            pass

    def _unregister_from_registry(self):
        try:
            self._session_registry.unregister_session(self._session_id)
        except Exception:
            pass

    def start(self):
        """Begin listening inside the live Houdini GUI; auto-steps port pair if occupied."""
        _ensure_interactive_gui_session(hou)
        self.running = True
        base_port = int(self.port)
        max_attempts = 16 if (self._auto_port_fallback and base_port > 0) else 1
        last_exc = None
        bound = False

        for attempt in range(max_attempts):
            candidate_port = base_port + (2 * attempt) if base_port > 0 else 0
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((self.host, candidate_port))
                sock.listen(self.MAX_CLIENTS)
                sock.setblocking(False)
                self.socket = sock
                self.port = int(sock.getsockname()[1]) if candidate_port == 0 else candidate_port
                self._start_status_server()
                bound = True
                break
            except OSError as exc:
                last_exc = exc
                try:
                    sock.close()
                except OSError:
                    pass
                self.socket = None
                if self.status_socket is not None:
                    try:
                        self.status_socket.close()
                    except OSError:
                        pass
                    self.status_socket = None
                self.status_running = False
                if attempt + 1 < max_attempts:
                    continue
            except Exception as exc:
                last_exc = exc
                try:
                    sock.close()
                except OSError:
                    pass
                self.socket = None
                break

        if not bound:
            print(f"Failed to start server: {last_exc}")
            self.stop()
            return

        try:
            os.environ["HOUDINILENS_PORT"] = str(self.port)
            self._attach_server_notifier()
            if hasattr(QtCore, "QTimer"):
                self.timer = QtCore.QTimer()
                self.timer.timeout.connect(self._process_server)
                # Fast housekeeping fallback (25ms) alongside socket-read wakeups.
                self.timer.start(25)

            self._register_in_registry()
            if (
                not self._hip_callback_registered
                and hasattr(hou, "hipFile")
                and callable(getattr(hou.hipFile, "addEventCallback", None))
            ):
                try:
                    hou.hipFile.addEventCallback(self._on_hip_file_event)
                    self._hip_callback_registered = True
                except Exception:
                    pass
            print(f"HoudiniLens v3.2.1 server started on {self.host}:{self.port} (gui)")
        except Exception as e:
            print(f"Failed to start server: {str(e)}")
            self.stop()

    def stop(self):
        """Stop listening; close sockets, notifiers, timers, callbacks, and registry entry."""
        self.running = False
        self.status_running = False
        if (
            self._hip_callback_registered
            and hasattr(hou, "hipFile")
            and callable(getattr(hou.hipFile, "removeEventCallback", None))
        ):
            try:
                hou.hipFile.removeEventCallback(self._on_hip_file_event)
            except Exception:
                pass
            self._hip_callback_registered = False
        if self.server_notifier is not None:
            try:
                self.server_notifier.setEnabled(False)
                if hasattr(self.server_notifier, "deleteLater"):
                    self.server_notifier.deleteLater()
            except Exception:
                pass
            self.server_notifier = None
        for client in list(self.client_notifiers):
            self._detach_client_notifier(client)
        if self.timer:
            self.timer.stop()
            self.timer = None
        if self.socket:
            self.socket.close()
        if self.client:
            self.client.close()
        for client in list(self.clients):
            try:
                client.close()
            except OSError:
                pass
        self.clients.clear()
        if self.status_socket:
            self.status_socket.close()
        if (
            self.status_thread
            and self.status_thread.is_alive()
            and self.status_thread is not threading.current_thread()
        ):
            self.status_thread.join(timeout=1.0)
        if getattr(self, "bg_runner", None) is not None:
            self.bg_runner.shutdown(wait=False)
            self.bg_runner = BackgroundSubprocessRunner(max_workers=4)
        self._unregister_from_registry()
        self.socket = None
        self.client = None
        self.status_socket = None
        self.status_thread = None
        print("HoudiniLens server stopped")

    def _start_status_server(self):
        """Serve job status on a separate thread while Houdini's UI thread is busy."""
        self.status_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.status_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.status_socket.bind((self.host, self.port + 1))
        self.status_socket.listen(self.MAX_CLIENTS)
        self.status_socket.settimeout(0.25)
        self.status_running = True
        self.status_thread = threading.Thread(
            target=self._status_server_loop,
            name="HoudiniLensJobStatus",
            daemon=True,
        )
        self.status_thread.start()
        print(f"HoudiniLens job status server started on {self.host}:{self.port + 1}")

    def _status_server_loop(self):
        while self.status_running:
            try:
                client, _ = self.status_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            threading.Thread(
                target=self._serve_status_client,
                args=(client,),
                name="HoudiniLensStatusClient",
                daemon=True,
            ).start()

    def _serve_status_client(self, client):
        client.settimeout(0.25)
        decoder = JsonStreamDecoder()
        framed = None
        try:
            while self.status_running:
                try:
                    data = client.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    break
                if framed is None:
                    framed = not (data[:1] in (b"{", b"["))
                for command in decoder.feed(data):
                    response = self._execute_status_command(command)
                    payload = encode_frame(response) if framed else json.dumps(response, default=str).encode("utf-8")
                    client.sendall(payload)
        except (ConnectionError, OSError, ValueError, UnicodeError):
            pass
        finally:
            client.close()

    def _execute_status_command(self, command):
        handlers = {
            "get_job_status": self.get_job_status,
            "get_job_result": self.get_job_result,
            "cancel_job": self.cancel_job,
            "list_jobs": self.list_jobs,
            "get_operation_status": self.get_operation_status,
        }
        cmd_type = command.get("type")
        handler = handlers.get(cmd_type)
        if not handler:
            return failure(
                "unsupported_status_command",
                f"The job status channel does not support: {cmd_type}",
                origin="houdini.job_status",
                details={"available_commands": sorted(handlers)},
            )
        try:
            result = handler(**command.get("params", {}))
            if isinstance(result, dict) and result.get("status") == "error":
                return result
            return success(result)
        except Exception as exc:
            return failure(
                "status_command_failed",
                str(exc),
                origin="houdini.job_status",
                details={"exception_type": type(exc).__name__},
            )

    def _process_server(self):
        """
        Timer callback to accept connections and process any incoming data.
        This runs in the main Houdini thread to avoid concurrency issues.
        """
        if not self.running:
            return

        try:
            # Accept several clients, but execute every command in this Qt
            # callback so all HOM access remains serialized on Houdini's thread.
            while self.socket and len(self.clients) < self.MAX_CLIENTS:
                try:
                    client, address = self.socket.accept()
                    client.setblocking(False)
                    self.clients[client] = {"decoder": JsonStreamDecoder(), "out": bytearray(), "framed": None}
                    self._attach_client_notifier(client)
                    print(f"Connected to client: {address}")
                except BlockingIOError:
                    break
                except Exception as e:
                    print(f"Error accepting connection: {str(e)}")
                    break

            for client, state in list(self.clients.items()):
                try:
                    # Drain pending output first; retain any partial write.
                    if state["out"]:
                        try:
                            written = client.send(state["out"])
                            del state["out"][:written]
                        except BlockingIOError:
                            pass
                    data = client.recv(65536)
                    if not data:
                        raise ConnectionError("client disconnected")
                    if state["framed"] is None:
                        state["framed"] = not (data[:1] in (b"{", b"["))
                    for command in state["decoder"].feed(data):
                        response = self.execute_command(command)
                        payload = encode_frame(response) if state["framed"] else json.dumps(response, default=str).encode("utf-8")
                        if len(state["out"]) + len(payload) > 64 * 1024 * 1024:
                            raise ValueError("pending response exceeds maximum buffer")
                        state["out"].extend(payload)
                    if state["out"]:
                        try:
                            written = client.send(state["out"])
                            del state["out"][:written]
                        except BlockingIOError:
                            pass
                except BlockingIOError:
                    continue
                except (ConnectionError, OSError, ValueError, UnicodeError) as e:
                    print(f"Closing HoudiniLens client: {e}")
                    self._detach_client_notifier(client)
                    try:
                        client.close()
                    except OSError:
                        pass
                    self.clients.pop(client, None)
            self.client = next(iter(self.clients), None)

            self._process_next_job()
        except Exception as e:
            print(f"Server error: {str(e)}")

    # -------------------------------------------------------------------------
    # Command Handling
    # -------------------------------------------------------------------------

    def execute_command(self, command):
        """Entry point for executing a JSON command from the client."""
        if not isinstance(command, dict) or not isinstance(command.get("params", {}), dict):
            return failure("invalid_command", "Expected an object with object parameters.", origin="houdini.transport")
        request_id = command.get("request_id") if isinstance(command, dict) else None
        command_type = command.get("type") if isinstance(command, dict) else None
        if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 128):
            return failure("invalid_request_id", "request_id must be a string of 1–128 characters.", origin="houdini.transport")
        if request_id and command_type in self.MUTATING_COMMANDS:
            payload_hash = hashlib.sha256(json.dumps(
                {"type": command_type, "params": command.get("params", {})},
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")).hexdigest()
            with self.operation_lock:
                previous = self.operation_ledger.get(request_id)
                if previous:
                    self.operation_ledger.move_to_end(request_id)
                    if previous["payload"] != payload_hash:
                        return failure(
                            "request_id_conflict",
                            "This request ID was already used with a different command payload.",
                            origin="houdini.transport",
                            retryable=False,
                            details={"request_id": request_id},
                        )
                    if previous["state"] == "completed":
                        return previous["response"]
                    return failure(
                        "outcome_unknown",
                        "The operation is still recorded as in progress; reconcile its status before taking further action.",
                        origin="houdini.transport",
                        retryable=False,
                        details={"request_id": request_id, "state": "in_progress"},
                    )
                if request_id in self.operation_history:
                    return failure(
                        "operation_result_expired",
                        "This request was already executed, but its result expired. It will not be executed again.",
                        origin="houdini.transport",
                        details={"request_id": request_id, "outcome_unknown": True},
                    )
                if len(self.operation_history) >= self.MAX_OPERATION_IDS:
                    return failure(
                        "operation_ledger_full", "Reload the bridge before submitting more mutations.",
                        origin="houdini.transport", details={"request_id": request_id, "applied": False},
                    )
                self.operation_history[request_id] = payload_hash
                self.operation_ledger[request_id] = {
                    "payload": payload_hash,
                    "state": "in_progress",
                    "response": None,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            response = self._run_command_safely(command)
            if isinstance(response, dict):
                response.setdefault("request_id", request_id)
            with self.operation_lock:
                entry = self.operation_ledger.get(request_id)
                if entry:
                    entry["state"] = "completed"
                    entry["response"] = response
                    entry["response_bytes"] = len(json.dumps(response, default=str).encode("utf-8"))
                    self.operation_bytes += entry["response_bytes"]
                    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
                    self.operation_ledger.move_to_end(request_id)
                    while (len(self.operation_ledger) > self.MAX_RETAINED_OPERATIONS
                           or self.operation_bytes > self.MAX_OPERATION_BYTES):
                        _, expired = self.operation_ledger.popitem(last=False)
                        self.operation_bytes -= expired.get("response_bytes", 0)
            return response
        return self._run_command_safely(command)

    def _run_command_safely(self, command):
        try:
            return self._execute_command_internal(command)
        except Exception as e:
            print(f"Error executing command: {str(e)}")
            traceback.print_exc()
            return failure(
                "command_failed",
                str(e),
                origin="houdini",
                details={"exception_type": type(e).__name__},
                suggestion="Inspect the target with discovery tools, correct the arguments, and retry.",
            )

    def get_operation_status(self, request_id):
        """Return an immutable snapshot suitable for the status worker thread."""
        with self.operation_lock:
            entry = self.operation_ledger.get(request_id)
            if entry is None:
                return {
                    "request_id": request_id,
                    "state": "expired" if request_id in self.operation_history else "unknown",
                    "outcome_unknown": True,
                    "retryable": False,
                    "message": "No retained outcome is available; do not repeat the mutation without reconciling the scene.",
                }
            snapshot = {
                "request_id": request_id,
                "state": entry["state"],
                "updated_at": entry["updated_at"],
            }
            if entry["state"] == "completed":
                snapshot["response"] = entry["response"]
                snapshot["outcome_unknown"] = False
            else:
                snapshot["outcome_unknown"] = True
                snapshot["retryable"] = False
            return snapshot

    def _command_handlers(self):
        handlers = {
            "inspect_hda": self.inspect_hda,
            "create_hda_from_subnet": self.create_hda_from_subnet,
            "configure_hda_interface": self.configure_hda_interface,
            "update_hda_definition": self.update_hda_definition,
            "audit_hda_portability": self.audit_hda_portability,
            "get_session_capabilities": self.get_session_capabilities,
            "get_hardware_profile": self.get_hardware_profile,
            "get_graph_revision": self.get_graph_revision,
            "apply_graph_patch": self.apply_graph_patch,
            "get_patch_status": self.get_patch_status,
            "get_operation_status": self.get_operation_status,
            "get_scene_info": self.get_scene_info,
            "get_current_context": self.get_current_context,
            "get_selection": self.get_selection,
            "get_network": self.get_network,
            "inspect_network": self.inspect_network,
            "inspect_nodes": self.inspect_nodes,
            "trace_dependencies": self.trace_dependencies,
            "audit_scene": self.audit_scene,
            "search_houdini_docs": self.search_houdini_docs,
            "author_node_code": self.author_node_code,
            "profile_network": self.profile_network,
            "compare_renders": self.compare_renders,
            "compose_contact_sheet": self.compose_contact_sheet,
            "navigate_ui": self.navigate_ui,
            "manage_scene": self.manage_scene,
            "create_node": self.create_node,
            "modify_node": self.modify_node,
            "delete_node": self.delete_node,
            "get_node_info": self.get_node_info,
            "set_parameters": self.set_parameters,
            "set_material_parameters": self.set_material_parameters,
            "connect_nodes": self.connect_nodes,
            "connect_vop_named": self.connect_vop_named,
            "layout_children": self.layout_children,
            "layout_graph": self.layout_graph,
            "set_flags": self.set_flags,
            "execute_code": self.execute_code,
            "set_material": self.set_material,
            "get_asset_lib_status": self.get_asset_lib_status,
            "import_opus_url": self.handle_import_opus_url,
            "render_single_view": self.handle_render_single_view,
            "render_quad_view": self.handle_render_quad_view,
            "render_specific_camera": self.handle_render_specific_camera,
            "render_turntable": self.handle_render_turntable,
            "inspect_solaris_stage": self.inspect_solaris_stage,
            "render_solaris_preview": self.handle_render_solaris_preview,
            "capture_viewport_screenshot": self.capture_viewport_screenshot,
            "start_job": self.start_job,
            "get_job_status": self.get_job_status,
            "get_job_result": self.get_job_result,
            "cancel_job": self.cancel_job,
            "list_jobs": self.list_jobs,
            "list_node_types": self.list_node_types,
            "get_node_type_schema": self.get_node_type_schema,
            "list_parameters": self.list_parameters,
            "list_hdas": self.list_hdas,
            "get_cook_diagnostics": self.get_cook_diagnostics,
            "get_geometry_summary": self.get_geometry_summary,
            "validate_node": self.validate_node,
            # v3.0 Pillar 2: co-editing, live events, fork/diff/merge
            "subscribe_live_events": self.subscribe_live_events,
            "poll_live_events": self.poll_live_events,
            "get_recent_live_events": self.get_recent_live_events,
            "export_subgraph_delta": self.export_subgraph_delta,
            "fork_and_benchmark_subgraph": self.fork_and_benchmark_subgraph,
            "merge_subgraph_delta": self.merge_subgraph_delta,
            # v3.0 Pillar 3: reality-to-USD metrology & protection locks
            "extract_composed_stage": self.extract_composed_stage,
            "index_scene_cameras": self.index_scene_cameras,
            "match_reference_cameras": self.match_reference_cameras,
            "generate_camera_candidates": self.generate_camera_candidates,
            "solve_reference_camera": self.solve_reference_camera,
            "render_inspection_passes": self.render_inspection_passes,
            "pick_viewport_pixel": self.pick_viewport_pixel,
            "reconstruct_reference_cloud": self.reconstruct_reference_cloud,
            "register_point_cloud": self.register_point_cloud,
            "compare_scene_geometry": self.compare_scene_geometry,
            "protect_scene_prims": self.protect_scene_prims,
            "verify_scene_invariants": self.verify_scene_invariants,
            "inspect_pedestrian_routes": self.inspect_pedestrian_routes,
            "extract_scene_section": self.extract_scene_section,
            "compare_scene_appearance": self.compare_scene_appearance,
            "classify_discrepancies": self.classify_discrepancies,
            "generate_inspection_report": self.generate_inspection_report,
            "validate_revision": self.validate_revision,
            # v3.0 Pillar 4: Solaris composition, Copernicus, APEX, TOPs
            "inspect_usd_composition": self.inspect_usd_composition,
            "author_usd_overlay_layer": self.author_usd_overlay_layer,
            "inspect_material_network": self.inspect_material_network,
            "inspect_copernicus_network": self.inspect_copernicus_network,
            "validate_copernicus_layer": self.validate_copernicus_layer,
            "inspect_apex_graph": self.inspect_apex_graph,
            "patch_apex_graph": self.patch_apex_graph,
            "evaluate_apex_rig_poses": self.evaluate_apex_rig_poses,
            "inspect_top_network": self.inspect_top_network,
            "execute_top_network": self.execute_top_network,
            # v3.0 Pillar 5 & 6: temporal guardrails & recipe catalog
            "import_walk_trajectory_camera": self.import_walk_trajectory_camera,
            "validate_simulation": self.validate_simulation,
            "render_temporal_strip": self.render_temporal_strip,
            "index_hda_catalog": self.index_hda_catalog,
            "search_recipes_and_hdas": self.search_recipes_and_hdas,
            "save_subgraph_recipe": self.save_subgraph_recipe,
            "apply_subgraph_recipe": self.apply_subgraph_recipe,
        }
        _hou_session = getattr(hou, "session", None)
        if _hou_session is not None and getattr(_hou_session, "houdinimcp_use_assetlib", False):
            handlers.update({
                "get_asset_categories": self.get_asset_categories,
                "search_assets": self.search_assets,
                "import_asset": self.import_asset,
            })
        return handlers

    def _execute_command_internal(self, command):
        """
        Internal dispatcher that looks up 'cmd_type' from the JSON,
        calls the relevant function, and returns a JSON-friendly dict.
        """
        cmd_type = command.get("type")
        params = command.get("params", {})
        handlers = self._command_handlers()

        handler = handlers.get(cmd_type)
        if not handler:
            return failure(
                "unknown_command",
                f"Unknown command type: {cmd_type}",
                origin="houdini.dispatch",
                details={"available_commands": sorted(handlers)},
                suggestion="Use one of the commands listed in error.details.available_commands.",
            )

        print(f"Executing handler for {cmd_type}")
        result = handler(**params)
        print(f"Handler execution complete for {cmd_type}")
        if isinstance(result, dict) and result.get("status") == "error":
            return result
        if isinstance(result, dict) and result.get("operation_id") and result.get("state") in {
            "preflight_failed", "conflict", "rolled_back", "partial",
        }:
            return failure(
                "graph_patch_" + result["state"],
                result.get("error", "The graph change did not complete."),
                origin="houdini.graph", details=result,
                suggestion="Inspect the reported state and current revision before preparing a new patch.",
            )
        return success(result)

    # -------------------------------------------------------------------------
    # Long-running Jobs
    # -------------------------------------------------------------------------

    def _utc_now(self):
        return datetime.now(timezone.utc).isoformat()

    def _job_snapshot(self, job, include_result=False):
        with self.job_lock:
            snapshot = {
                key: value
                for key, value in job.items()
                if key not in {"result", "error"}
            }
            snapshot["result_available"] = job.get("state") == "completed"
            if job.get("error") is not None:
                snapshot["error"] = job["error"]
            if include_result and job.get("state") == "completed":
                snapshot["result"] = job.get("result")
            return snapshot

    def _prune_jobs(self):
        """Bound retained terminal job data, including potentially large image payloads."""
        with self.job_lock:
            excess = len(self.jobs) - self.MAX_RETAINED_JOBS
            if excess <= 0:
                return
            terminal_jobs = sorted(
                (
                    job
                    for job in self.jobs.values()
                    if job["state"] in {"completed", "failed", "cancelled"}
                ),
                key=lambda item: item["updated_at"],
            )
            for job in terminal_jobs[:excess]:
                self.jobs.pop(job["job_id"], None)

    def _job_operations(self):
        """One allowlist shared by submission and execution."""
        return {
            "render_single_view": self.handle_render_single_view,
            "render_quad_view": self.handle_render_quad_view,
            "render_specific_camera": self.handle_render_specific_camera,
            "render_turntable": self.handle_render_turntable,
            "render_solaris_preview": self.handle_render_solaris_preview,
            "capture_viewport_screenshot": self.capture_viewport_screenshot,
            "import_opus_url": self.handle_import_opus_url,
            "get_cook_diagnostics": self.get_cook_diagnostics,
            "get_geometry_summary": self.get_geometry_summary,
            "validate_node": self.validate_node,
            "profile_network": self.profile_network,
            "render_inspection_passes": self.render_inspection_passes,
            "execute_top_network": self.execute_top_network,
            "validate_simulation": self.validate_simulation,
            "fork_and_benchmark_subgraph": self.fork_and_benchmark_subgraph,
            "render_temporal_strip": self.render_temporal_strip,
        }

    def _async_subprocess_operations(self):
        return frozenset({"render_solaris_preview"})

    def start_job(self, operation, parameters=None):
        """Queue a main-thread or background-subprocess operation."""
        operations = self._job_operations()
        if operation not in operations:
            raise ValueError(
                f"Operation '{operation}' is not job-capable. "
                f"Supported operations: {', '.join(sorted(operations))}"
            )
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("parameters must be a dictionary")

        is_bg = operation in self._async_subprocess_operations()
        with self.job_lock:
            self._prune_jobs()
            now = self._utc_now()
            job_id = uuid.uuid4().hex
            self.jobs[job_id] = {
                "job_id": job_id,
                "operation": operation,
                "parameters": parameters or {},
                "state": "queued",
                "progress": 0,
                "phase": "queued",
                "execution": "background_subprocess" if is_bg else "houdini_main_thread",
                "cancellation": "cooperative_subprocess" if is_bg else "queued_only",
                "message": (
                    "Queued for non-blocking background execution."
                    if is_bg
                    else "Queued for execution on Houdini's main thread."
                ),
                "created_at": now,
                "updated_at": now,
                "can_cancel": True,
                "result": None,
                "error": None,
            }
            self.job_queue.append(job_id)
            return self._job_snapshot(self.jobs[job_id])

    def _finalize_job(self, job, ok, payload):
        with self.job_lock:
            if job.get("state") == "cancelled":
                job["updated_at"] = self._utc_now()
                self._prune_jobs()
                return
            if not ok:
                exc = payload
                job.update({
                    "state": "failed",
                    "phase": "failed",
                    "progress": 100,
                    "can_cancel": False,
                    "message": "Houdini operation failed.",
                    "error": {
                        "code": "job_failed",
                        "message": str(exc),
                        "origin": f"houdini.job.{job['operation']}",
                        "retryable": False,
                        "details": {"exception_type": type(exc).__name__},
                    },
                })
            elif isinstance(payload, dict) and payload.get("status") == "error":
                job.update({
                    "state": "failed",
                    "phase": "failed",
                    "progress": 100,
                    "can_cancel": False,
                    "message": "Houdini operation failed.",
                    "error": payload.get("error") or payload,
                })
            else:
                job.update({
                    "state": "completed",
                    "phase": "completed",
                    "progress": 100,
                    "can_cancel": False,
                    "message": "Completed successfully.",
                    "result": payload,
                })
            job["updated_at"] = self._utc_now()
            self._prune_jobs()

    def _process_next_job(self):
        with self.job_lock:
            if self.active_job_id is not None:
                return

            job = None
            while self.job_queue:
                job_id = self.job_queue.popleft()
                job = self.jobs.get(job_id)
                if job and job["state"] == "queued":
                    break
                job = None
            if job is None:
                return

            operations = self._job_operations()
            is_bg = job.get("execution") == "background_subprocess"
            self.active_job_id = job_id
            job.update({
                "state": "running",
                "progress": None,
                "phase": "preparing_stage" if is_bg else job["operation"],
                "message": "Preparing background job." if is_bg else "Executing in Houdini.",
                "updated_at": self._utc_now(),
                "can_cancel": is_bg,
            })
            operation = operations[job["operation"]]
            parameters = dict(job["parameters"])

        if is_bg and job["operation"] == "render_solaris_preview":
            try:
                prepared = self._prepare_solaris_preview(**parameters)
            except Exception as exc:
                self._finalize_job(job, False, exc)
                with self.job_lock:
                    self.active_job_id = None
                return

            with self.job_lock:
                job.update({
                    "phase": "rendering_subprocess",
                    "message": "Rendering via background husk subprocess.",
                    "updated_at": self._utc_now(),
                    "can_cancel": True,
                })
                # Release main-thread slot so GUI and subsequent jobs remain responsive.
                self.active_job_id = None

            def _bg_task(cancel_event, register_proc):
                return self._execute_prepared_solaris_preview(
                    prepared,
                    job_id=job_id,
                    cancel_event=cancel_event,
                )

            self.bg_runner.submit(
                job_id,
                _bg_task,
                on_complete=lambda ok, payload: self._finalize_job(job, ok, payload),
            )
            return

        try:
            result = operation(**parameters)
            self._finalize_job(job, True, result)
        except Exception as exc:
            self._finalize_job(job, False, exc)
            traceback.print_exc()
        finally:
            with self.job_lock:
                self.active_job_id = None

    def get_job_status(self, job_id):
        with self.job_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ValueError(f"Job not found: {job_id}")
            return self._job_snapshot(job)

    def get_job_result(self, job_id):
        with self.job_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ValueError(f"Job not found: {job_id}")
            if job["state"] == "failed":
                return {"status": "error", "error": job["error"]}
            if job["state"] == "cancelled":
                return failure(
                    "job_cancelled",
                    f"Job {job_id} was cancelled and has no result.",
                    origin="houdini.jobs",
                    retryable=False,
                    suggestion="Start a new job if the operation is still needed.",
                )
            if job["state"] != "completed":
                return failure(
                    "job_not_complete",
                    f"Job {job_id} is currently {job['state']}.",
                    origin="houdini.jobs",
                    retryable=True,
                    suggestion="Poll get_job_status and request the result after completion.",
                )
            return self._job_snapshot(job, include_result=True)

    def cancel_job(self, job_id):
        with self.job_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ValueError(f"Job not found: {job_id}")
            if job["state"] == "queued":
                job.update({
                    "state": "cancelled",
                    "phase": "cancelled",
                    "progress": 100,
                    "message": "Cancelled before execution.",
                    "updated_at": self._utc_now(),
                    "can_cancel": False,
                })
                snapshot = self._job_snapshot(job)
                self._prune_jobs()
                return snapshot
            if job["state"] == "running":
                if job.get("execution") == "background_subprocess":
                    cancelled = self.bg_runner.cancel(job_id)
                    job.update({
                        "state": "cancelled",
                        "phase": "cancelled",
                        "progress": 100,
                        "message": (
                            "Cancelled running background subprocess."
                            if cancelled
                            else "Cancellation requested for background job."
                        ),
                        "updated_at": self._utc_now(),
                        "can_cancel": False,
                    })
                    snapshot = self._job_snapshot(job)
                    self._prune_jobs()
                    return snapshot
                raise RuntimeError(
                    "This Houdini operation is already running on the main thread and cannot be interrupted safely."
                )
            return self._job_snapshot(job)

    def list_jobs(self, state=None, offset=0, limit=50):
        with self.job_lock:
            jobs = [self._job_snapshot(job) for job in self.jobs.values()]
            if state:
                jobs = [job for job in jobs if job["state"] == state]
            jobs.sort(key=lambda job: job["created_at"], reverse=True)
            return paginate(jobs, offset=offset, limit=limit, maximum_limit=200)

    # -------------------------------------------------------------------------
    # Basic Info & Node Operations
    # -------------------------------------------------------------------------

    def get_asset_lib_status(self):
        """Checks if the user toggled asset library usage in hou.session."""
        _hou_session = getattr(hou, "session", None)
        use_assetlib = (
            bool(getattr(_hou_session, "houdinimcp_use_assetlib", False))
            if _hou_session is not None
            else False
        )
        msg = ("Asset library usage is enabled."
               if use_assetlib
               else "Asset library usage is disabled.")
        return {"enabled": use_assetlib, "message": msg}

    # -------------------------------------------------------------------------
    # Houdini Reflection and Discovery
    # -------------------------------------------------------------------------

    def _enum_name(self, value):
        if value is None:
            return None
        name = getattr(value, "name", None)
        return name() if callable(name) else str(value)

    def _json_value(self, value):
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            if isinstance(value, tuple):
                return [self._json_value(item) for item in value]
            return str(value)

    def _safe_call(self, target, method_name, default=None):
        method = getattr(target, method_name, None)
        if not callable(method):
            return default
        try:
            return method()
        except Exception:
            return default

    def _safe_metadata(self, target, method_name, default=None):
        return self._json_value(self._safe_call(target, method_name, default))

    def _parm_template_snapshot(self, template, folder_path=None):
        snapshot = {
            "name": template.name(),
            "label": template.label(),
            "type": self._enum_name(template.type()),
            "num_components": self._safe_metadata(template, "numComponents", 1),
            "default": self._safe_metadata(template, "defaultValue"),
            "help": self._safe_metadata(template, "help", ""),
            "hidden": self._safe_metadata(template, "isHidden", False),
            "label_hidden": self._safe_metadata(template, "isLabelHidden", False),
            "join_with_next": self._safe_metadata(template, "joinWithNext", False),
            "tags": self._safe_metadata(template, "tags", {}),
            "folder_path": list(folder_path or []),
        }

        naming_scheme = self._safe_metadata(template, "namingScheme")
        if naming_scheme is not None:
            snapshot["naming_scheme"] = self._enum_name(naming_scheme)

        for key, method_name in (
            ("min", "minValue"),
            ("max", "maxValue"),
            ("min_is_strict", "minIsStrict"),
            ("max_is_strict", "maxIsStrict"),
            ("string_type", "stringType"),
            ("file_type", "fileType"),
            ("menu_type", "menuType"),
        ):
            value = self._safe_metadata(template, method_name)
            if value is not None:
                snapshot[key] = self._enum_name(value) if key.endswith("_type") else value

        menu_items = self._safe_metadata(template, "menuItems")
        if menu_items:
            menu_labels = self._safe_metadata(template, "menuLabels", menu_items)
            snapshot["menu"] = [
                {"value": item, "label": menu_labels[index] if index < len(menu_labels) else item}
                for index, item in enumerate(menu_items)
            ]

        conditionals = self._safe_call(template, "conditionals")
        if conditionals:
            snapshot["conditionals"] = {
                self._enum_name(key): value
                for key, value in conditionals.items()
            }
        return snapshot

    def _flatten_parm_templates(self, templates, folder_path=None):
        flattened = []
        for template in templates:
            child_templates = self._safe_call(template, "parmTemplates")
            template_type = self._enum_name(template.type())
            if child_templates and template_type in {"Folder", "FolderSet"}:
                flattened.extend(
                    self._flatten_parm_templates(
                        child_templates,
                        list(folder_path or []) + [template.label()],
                    )
                )
            else:
                flattened.append(self._parm_template_snapshot(template, folder_path))
        return flattened

    def _node_type_categories(self):
        categories = hou.nodeTypeCategories()
        return sorted(categories.items(), key=lambda item: item[0].lower())

    def _resolve_node_type(self, node_type, category=None):
        if not node_type:
            raise ValueError("node_type cannot be empty")

        matches = []
        for category_key, category_object in self._node_type_categories():
            category_name = category_object.name()
            if category and category.lower() not in {
                category_key.lower(),
                category_name.lower(),
            }:
                continue
            for type_name, type_object in category_object.nodeTypes().items():
                qualified_names = {
                    type_name,
                    type_object.name(),
                    f"{category_key}/{type_name}",
                    f"{category_name}/{type_name}",
                }
                if node_type in qualified_names:
                    matches.append(type_object)

        if not matches:
            raise ValueError(
                f"Node type not found: {node_type}"
                + (f" in category {category}" if category else "")
            )
        if len(matches) > 1 and not category:
            categories = sorted({match.category().name() for match in matches})
            raise ValueError(
                f"Node type '{node_type}' exists in multiple categories: {', '.join(categories)}. "
                "Specify category."
            )
        return matches[0]

    def _node_type_snapshot(self, node_type, include_parameters=False):
        definition = self._safe_call(node_type, "definition")
        snapshot = {
            "name": node_type.name(),
            "category": node_type.category().name(),
            "qualified_name": f"{node_type.category().name()}/{node_type.name()}",
            "description": self._safe_metadata(node_type, "description", ""),
            "icon": self._safe_metadata(node_type, "icon", ""),
            "min_inputs": self._safe_metadata(node_type, "minNumInputs"),
            "max_inputs": self._safe_metadata(node_type, "maxNumInputs"),
            "max_outputs": self._safe_metadata(node_type, "maxNumOutputs"),
            "is_hda": definition is not None,
        }
        if definition is not None:
            snapshot["hda"] = {
                "library_file": self._safe_metadata(definition, "libraryFilePath"),
                "version": self._safe_metadata(definition, "version"),
            }
        if include_parameters:
            group = node_type.parmTemplateGroup()
            snapshot["parameters"] = self._flatten_parm_templates(group.parmTemplates())
        return snapshot

    def list_node_types(self, category=None, search=None, offset=0, limit=100):
        """List installed node types with stable pagination and optional filtering."""
        node_types = []
        search_lower = search.lower() if search else None
        for category_key, category_object in self._node_type_categories():
            category_name = category_object.name()
            if category and category.lower() not in {
                category_key.lower(),
                category_name.lower(),
            }:
                continue
            for node_type in category_object.nodeTypes().values():
                snapshot = self._node_type_snapshot(node_type)
                searchable = " ".join([
                    snapshot["name"],
                    snapshot["category"],
                    snapshot["description"] or "",
                ]).lower()
                if search_lower and search_lower not in searchable:
                    continue
                node_types.append(snapshot)
        node_types.sort(key=lambda item: (item["category"].lower(), item["name"].lower()))
        result = paginate(node_types, offset=offset, limit=limit)
        result["categories"] = [
            {"key": key, "name": category_object.name()}
            for key, category_object in self._node_type_categories()
        ]
        return result

    def get_node_type_schema(self, node_type, category=None):
        """Return complete reflected metadata for one installed Houdini node type."""
        return self._node_type_snapshot(
            self._resolve_node_type(node_type, category),
            include_parameters=True,
        )

    def list_parameters(
        self,
        path=None,
        node_type=None,
        category=None,
        search=None,
        offset=0,
        limit=100,
    ):
        """List parameters for a live node or an installed node type."""
        if bool(path) == bool(node_type):
            raise ValueError("Specify exactly one of path or node_type")

        if path:
            node = hou.node(path)
            if not node:
                raise ValueError(f"Node not found: {path}")
            parameters = []
            # Build/filter/page lightweight metadata before evaluating live values.
            # Evaluation can invoke expressions and is needlessly expensive on large HDAs.
            live_parms = []
            search_lower = search.lower() if search else None
            for parm in node.parms():
                template = parm.parmTemplate()
                snapshot = self._parm_template_snapshot(template)
                snapshot["name"] = parm.name()
                tuple_object = self._safe_call(parm, "tuple")
                snapshot["tuple_name"] = self._safe_metadata(tuple_object, "name") if tuple_object else template.name()
                snapshot["component_index"] = self._safe_metadata(parm, "componentIndex")
                if search_lower and search_lower not in " ".join([
                    snapshot.get("name", ""), snapshot.get("label", ""),
                    snapshot.get("help", ""),
                ]).lower():
                    continue
                live_parms.append((snapshot, parm))
            live_parms.sort(key=lambda item: item[0]["name"].lower())
            page = paginate([item[0] for item in live_parms], offset=offset, limit=limit)
            page_names = {item["name"] for item in page["items"]}
            for snapshot, parm in live_parms:
                if snapshot["name"] not in page_names:
                    continue
                snapshot.update({
                    "value": self._safe_metadata(parm, "eval"),
                    "raw_value": self._safe_metadata(parm, "rawValue"),
                    "disabled": self._safe_metadata(parm, "isDisabled", False),
                    "locked": self._safe_metadata(parm, "isLocked", False),
                    "expression": self._safe_metadata(parm, "expression"),
                    "expression_language": self._enum_name(self._safe_metadata(parm, "expressionLanguage")),
                })
                parameters.append(snapshot)
            parameter_page = page
            parameter_page["items"] = parameters
            source = {"path": node.path(), "node_type": node.type().name()}
        else:
            resolved = self._resolve_node_type(node_type, category)
            parameters = self._flatten_parm_templates(
                resolved.parmTemplateGroup().parmTemplates()
            )
            source = {
                "node_type": resolved.name(),
                "category": resolved.category().name(),
            }

        if not path and search:
            search_lower = search.lower()
            parameters = [
                parameter
                for parameter in parameters
                if search_lower in " ".join([
                    parameter.get("name", ""),
                    parameter.get("label", ""),
                    parameter.get("help", ""),
                ]).lower()
            ]
        if path:
            result = parameter_page
        else:
            parameters.sort(key=lambda item: item["name"].lower())
            result = paginate(parameters, offset=offset, limit=limit)
        result["source"] = source
        return result

    def list_hdas(self, search=None, offset=0, limit=100):
        """List installed Houdini digital asset definitions discoverable as node types."""
        definitions = {}
        search_lower = search.lower() if search else None
        for _, category_object in self._node_type_categories():
            for node_type in category_object.nodeTypes().values():
                definition = self._safe_call(node_type, "definition")
                if definition is None:
                    continue
                snapshot = self._node_type_snapshot(node_type)
                key = (
                    snapshot["hda"].get("library_file"),
                    snapshot["qualified_name"],
                )
                searchable = " ".join([
                    snapshot["name"],
                    snapshot["category"],
                    snapshot.get("description", ""),
                    snapshot["hda"].get("library_file") or "",
                ]).lower()
                if search_lower and search_lower not in searchable:
                    continue
                definitions[key] = snapshot
        items = sorted(
            definitions.values(),
            key=lambda item: (item["category"].lower(), item["name"].lower()),
        )
        return paginate(items, offset=offset, limit=limit)

    def _node_flags(self, node):
        return {
            "bypassed": node.isBypassed() if hasattr(node, "isBypassed") else None,
            "display": node.isDisplayFlagSet() if hasattr(node, "isDisplayFlagSet") else None,
            "render": node.isRenderFlagSet() if hasattr(node, "isRenderFlagSet") else None,
            "template": node.isTemplateFlagSet() if hasattr(node, "isTemplateFlagSet") else None,
        }

    def _color_snapshot(self, color):
        if color is None:
            return None
        return str(color)

    def _parm_snapshot(self, parm):
        template = parm.parmTemplate()
        try:
            value = parm.eval()
            json.dumps(value)
        except Exception:
            value = self._safe_metadata(parm, "rawValue", "<unavailable>")

        return {
            "name": parm.name(),
            "label": parm.parmTemplate().label(),
            "value": value,
            "raw_value": parm.rawValue(),
            "type": template.type().name(),
            "disabled": parm.isDisabled(),
        }

    def _node_snapshot(self, node, include_parms=False, parm_offset=0, parm_limit=40):
        info = {
            "name": node.name(),
            "path": node.path(),
            "type": node.type().name(),
            "category": node.type().category().name(),
            "position": [node.position()[0], node.position()[1]],
            "color": None,
            "flags": self._node_flags(node),
            "comment": node.comment() if hasattr(node, "comment") else "",
            "inputs": [],
            "outputs": [],
        }

        for input_index, in_node in enumerate(node.inputs()):
            if in_node:
                info["inputs"].append({
                    "input_index": input_index,
                    "path": in_node.path(),
                    "name": in_node.name(),
                    "type": in_node.type().name(),
                })

        for conn in node.outputConnections():
            out_node = conn.outputNode()
            if out_node is None:
                continue
            info["outputs"].append({
                "output_index": conn.outputIndex(),
                "input_index": conn.inputIndex(),
                "path": out_node.path(),
                "name": out_node.name(),
                "type": out_node.type().name(),
            })

        if include_parms:
            parm_page = paginate(
                node.parms(),
                offset=parm_offset,
                limit=parm_limit,
            )
            info["parameters"] = [
                self._parm_snapshot(parm)
                for parm in parm_page.pop("items")
            ]
            info["parameter_page"] = parm_page

        return info

    def _current_network_path(self):
        try:
            network_type = hou.paneTabType.NetworkEditor
            for pane in hou.ui.paneTabs():
                if pane.type() == network_type:
                    try:
                        pwd = pane.pwd()
                        if pwd:
                            return pwd.path()
                    except Exception:
                        continue
        except Exception:
            pass

        selected = hou.selectedNodes()
        if selected:
            parent = selected[0].parent()
            if parent:
                return parent.path()

        return "/obj"

    def get_current_context(self):
        """Returns the current live Houdini editor context without scanning the whole hip."""
        network_path = self._current_network_path()
        network = hou.node(network_path)
        selected = [self._node_snapshot(node, include_parms=False) for node in hou.selectedNodes()]
        return {
            "hip_file": hou.hipFile.name(),
            "frame": hou.frame(),
            "fps": hou.fps(),
            "network_path": network_path,
            "network_type": network.type().name() if network else None,
            "selection": selected,
        }

    def get_selection(self, include_parms=False, parm_offset=0, parm_limit=40):
        """Returns currently selected nodes in the open Houdini session."""
        return {
            "network_path": self._current_network_path(),
            "nodes": [
                self._node_snapshot(
                    node,
                    include_parms=include_parms,
                    parm_offset=parm_offset,
                    parm_limit=parm_limit,
                )
                for node in hou.selectedNodes()
            ],
        }

    def get_network(
        self,
        path=None,
        include_parms=False,
        child_offset=0,
        child_limit=100,
        parm_offset=0,
        parm_limit=20,
    ):
        """Returns a compact snapshot of one network's direct children and connections."""
        network_path = path or self._current_network_path()
        network = hou.node(network_path)
        if not network:
            raise ValueError(f"Network path not found: {network_path}")

        all_children = list(network.children())
        child_page = paginate(
            all_children,
            offset=child_offset,
            limit=child_limit,
        )
        children = child_page.pop("items")
        child_paths = set(child.path() for child in children)
        connections = []
        for child in children:
            for conn in child.outputConnections():
                out_node = conn.outputNode()
                # Houdini may retain a connection object whose downstream node
                # is unavailable while a network is being edited.  A compact
                # inspection query must remain read-only and resilient here.
                if out_node is not None and out_node.path() in child_paths:
                    connections.append({
                        "from": child.path(),
                        "to": out_node.path(),
                        "output_index": conn.outputIndex(),
                        "input_index": conn.inputIndex(),
                    })

        return {
            "path": network.path(),
            "type": network.type().name(),
            "child_count": len(all_children),
            "child_page": child_page,
            "children": [
                self._node_snapshot(
                    child,
                    include_parms=include_parms,
                    parm_offset=parm_offset,
                    parm_limit=parm_limit,
                )
                for child in children
            ],
            "connections": connections,
        }

    # -------------------------------------------------------------------------
    # Cook and Geometry Validation
    # -------------------------------------------------------------------------

    def _cook_diagnostics(self, node, force=False, cook=True):
        cook_exception = None
        if cook:
            try:
                node.cook(force=bool(force))
            except Exception as exc:
                cook_exception = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }

        errors = list(self._safe_metadata(node, "errors", ()) or ())
        warnings = list(self._safe_metadata(node, "warnings", ()) or ())
        if cook_exception:
            errors.append(cook_exception["message"])
        return {
            "path": node.path(),
            "type": node.type().name(),
            "forced": bool(force),
            "cooked": bool(cook),
            "errors": errors,
            "warnings": warnings,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "cook_count": self._safe_metadata(node, "cookCount"),
            "needs_to_cook": self._safe_metadata(node, "needsToCook"),
            "time_dependent": self._safe_metadata(node, "isTimeDependent"),
            "cook_exception": cook_exception,
            "passed": not errors,
        }

    def get_cook_diagnostics(self, path, force=False, cook=True):
        """Cook a node and return errors, warnings, and cook-state metadata."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")
        return self._cook_diagnostics(node, force=force, cook=cook)

    def _geometry_node(self, node):
        geometry_method = getattr(node, "geometry", None)
        if callable(geometry_method):
            return node
        display_node_method = getattr(node, "displayNode", None)
        if callable(display_node_method):
            display_node = display_node_method()
            if display_node and callable(getattr(display_node, "geometry", None)):
                return display_node
        raise ValueError(
            f"Node has no directly inspectable geometry: {node.path()}. "
            "Target a SOP node or an object with a display SOP."
        )

    def _attribute_snapshot(self, attribute, attribute_class=None):
        return {
            "name": attribute.name(),
            "class": attribute_class,
            "data_type": self._enum_name(attribute.dataType()),
            "size": self._safe_metadata(attribute, "size"),
            "type_info": self._enum_name(self._safe_metadata(attribute, "typeInfo")),
            "is_array": self._safe_metadata(attribute, "isArrayType", False),
        }

    def _group_snapshot(self, group, element_method):
        elements = self._safe_metadata(group, element_method, ()) or ()
        return {
            "name": group.name(),
            "element_count": len(elements),
        }

    def _geometry_iter(self, geometry, scope):
        method = getattr(geometry, {"point": "iterPoints", "primitive": "iterPrims"}.get(scope, ""), None)
        if callable(method):
            return method()
        if scope == "point":
            return iter(geometry.points())
        if scope == "primitive":
            return iter(geometry.prims())
        def iter_vertices():
            for primitive in self._geometry_iter(geometry, "primitive"):
                method = getattr(primitive, "iterVertices", None)
                yield from method() if callable(method) else primitive.vertices()
        return iter_vertices()

    def _geometry_count(self, geometry, scope):
        intrinsic = {"point": "pointcount", "primitive": "primitivecount", "vertex": "vertexcount"}[scope]
        method = getattr(geometry, "intrinsicValue", None)
        if callable(method):
            try:
                value = method(intrinsic)
                if value is not None:
                    return int(value)
            except Exception:
                pass
        if scope == "point":
            return len(geometry.points())
        if scope == "primitive":
            return len(geometry.prims())
        return sum(len(primitive.vertices()) for primitive in geometry.prims())

    def _scan_bulk_float_attrib(self, geometry, scope, attribute, expected_elements, max_elements):
        """Scan Float attribute values via C-speed bulk buffer API when available."""
        method_name = {
            "point": "pointFloatAttribValuesAsString",
            "primitive": "primFloatAttribValuesAsString",
            "vertex": "vertexFloatAttribValuesAsString",
        }.get(scope)
        bulk_fn = getattr(geometry, method_name, None) if method_name else None
        if not callable(bulk_fn):
            return None
        try:
            is_array = bool(self._safe_metadata(attribute, "isArrayType", False))
            if is_array:
                return None
            attr_size = int(self._safe_metadata(attribute, "size", 1) or 1)
            raw_bytes = bulk_fn(attribute.name())
            if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
                return None
        except Exception:
            return None

        total_floats = len(raw_bytes) // 4
        max_floats = min(total_floats, max_elements * max(1, attr_size))
        invalid = []
        invalid_count = 0
        attr_name = attribute.name()

        if _np is not None:
            buf = _np.frombuffer(raw_bytes, dtype=_np.float32, count=max_floats)
            bad_mask = ~_np.isfinite(buf)
            invalid_count = int(_np.count_nonzero(bad_mask))
            if invalid_count:
                bad_indices = _np.flatnonzero(bad_mask)[:100]
                for flat_idx in bad_indices.tolist():
                    elem_idx = flat_idx // attr_size
                    comp_idx = flat_idx % attr_size
                    val = float(buf[flat_idx])
                    suffix = f"[{comp_idx}]" if attr_size > 1 else ""
                    invalid.append({"path": f"{scope}[{elem_idx}].{attr_name}{suffix}", "value": str(val)})
        else:
            floats = array.array("f")
            floats.frombytes(raw_bytes[:max_floats * 4])
            isfinite = math.isfinite
            for flat_idx, val in enumerate(floats):
                if not isfinite(val):
                    invalid_count += 1
                    if len(invalid) < 100:
                        elem_idx = flat_idx // attr_size
                        comp_idx = flat_idx % attr_size
                        suffix = f"[{comp_idx}]" if attr_size > 1 else ""
                        invalid.append({"path": f"{scope}[{elem_idx}].{attr_name}{suffix}", "value": str(val)})

        scanned_elems = min(expected_elements, max_elements)
        return {
            "scanned_elements": scanned_elems,
            "scanned_values": max_floats,
            "invalid": invalid,
            "invalid_count": invalid_count,
        }

    def _numeric_integrity(self, geometry, max_elements=10000):
        if max_elements < 1:
            raise ValueError("max_elements must be at least 1")
        scope_specs = (
            ("point", geometry.pointAttribs()),
            ("primitive", geometry.primAttribs()),
            ("vertex", geometry.vertexAttribs()),
        )
        invalid = []
        invalid_count = 0
        scanned_values = 0
        truncated = False
        coverage = {}
        unreadable_values = 0
        used_bulk_buffer = False

        for scope, attributes in scope_specs:
            expected_elements = self._geometry_count(geometry, scope)
            scanned_elements = 0
            numeric_attributes = [
                attribute
                for attribute in attributes
                if self._enum_name(attribute.dataType()) in {"Float", "Int"}
            ]
            if not numeric_attributes:
                coverage[scope] = {
                    "scanned_elements": expected_elements,
                    "total_elements": expected_elements,
                    "complete": True,
                }
                continue

            # Try C-speed bulk float buffers first; keep element fallback for Int or mocks.
            remaining_attribs = []
            bulk_scanned_elems = None
            for attribute in numeric_attributes:
                if self._enum_name(attribute.dataType()) == "Float":
                    bulk_res = self._scan_bulk_float_attrib(
                        geometry, scope, attribute, expected_elements, max_elements
                    )
                    if bulk_res is not None:
                        used_bulk_buffer = True
                        scanned_values += bulk_res["scanned_values"]
                        invalid_count += bulk_res["invalid_count"]
                        invalid.extend(bulk_res["invalid"][:max(0, 100 - len(invalid))])
                        bulk_scanned_elems = (
                            bulk_res["scanned_elements"]
                            if bulk_scanned_elems is None
                            else min(bulk_scanned_elems, bulk_res["scanned_elements"])
                        )
                        continue
                remaining_attribs.append(attribute)

            if remaining_attribs:
                for element_index, element in enumerate(self._geometry_iter(geometry, scope)):
                    if element_index >= max_elements:
                        truncated = True
                        break
                    scanned_elements += 1
                    for attribute in remaining_attribs:
                        try:
                            value = element.attribValue(attribute)
                        except Exception:
                            unreadable_values += 1
                            continue
                        scanned_values += 1
                        found = find_non_finite_numbers(
                            value,
                            f"{scope}[{element_index}].{attribute.name()}",
                        )
                        invalid_count += len(found)
                        invalid.extend(found[:max(0, 100 - len(invalid))])
                if bulk_scanned_elems is not None:
                    scanned_elements = min(scanned_elements, bulk_scanned_elems)
            elif bulk_scanned_elems is not None:
                scanned_elements = bulk_scanned_elems

            scope_truncated = expected_elements > scanned_elements
            truncated = truncated or scope_truncated
            coverage[scope] = {
                "scanned_elements": scanned_elements,
                "total_elements": expected_elements,
                "complete": not scope_truncated,
            }

        detail_unreadable = 0
        for attribute in geometry.globalAttribs():
            if self._enum_name(attribute.dataType()) not in {"Float", "Int"}:
                continue
            try:
                value = geometry.attribValue(attribute)
            except Exception:
                unreadable_values += 1
                detail_unreadable += 1
                continue
            scanned_values += 1
            found = find_non_finite_numbers(
                value,
                f"detail.{attribute.name()}",
            )
            invalid_count += len(found)
            invalid.extend(found[:max(0, 100 - len(invalid))])

        coverage["detail"] = {
            "scanned_elements": 1,
            "total_elements": 1,
            "complete": detail_unreadable == 0,
        }

        verdict = "fail" if invalid_count else ("inconclusive" if truncated or unreadable_values else "pass")
        return {
            "verdict": verdict,
            "passed": True if verdict == "pass" else False if verdict == "fail" else None,
            "invalid_values": invalid[:100],
            "invalid_value_count": invalid_count,
            "scanned_values": scanned_values,
            "max_elements_per_scope": max_elements,
            "truncated": truncated,
            "coverage": coverage,
            "unreadable_value_count": unreadable_values,
            "complete": not truncated and unreadable_values == 0,
            "scan_backend": (
                "numpy_bulk" if (used_bulk_buffer and _np is not None)
                else ("array_bulk" if used_bulk_buffer else "element_iter")
            ),
        }

    def _geometry_summary(self, node, include_numeric_check=True, max_elements=10000):
        geometry_node = self._geometry_node(node)
        geometry = geometry_node.geometry()
        if geometry is None:
            raise ValueError(f"Node returned no geometry: {geometry_node.path()}")

        bbox = geometry.boundingBox()
        minimum = list(bbox.minvec())
        maximum = list(bbox.maxvec())
        size = list(bbox.sizevec())
        center = list(bbox.center())
        attributes = {
            "point": [self._attribute_snapshot(item, "point") for item in geometry.pointAttribs()],
            "primitive": [self._attribute_snapshot(item, "primitive") for item in geometry.primAttribs()],
            "vertex": [self._attribute_snapshot(item, "vertex") for item in geometry.vertexAttribs()],
            "detail": [self._attribute_snapshot(item, "detail") for item in geometry.globalAttribs()],
        }
        groups = {
            "point": [
                self._group_snapshot(group, "points")
                for group in geometry.pointGroups()
            ],
            "primitive": [
                self._group_snapshot(group, "prims")
                for group in geometry.primGroups()
            ],
            "edge": [
                self._group_snapshot(group, "edges")
                for group in geometry.edgeGroups()
            ],
        }
        summary = {
            "requested_path": node.path(),
            "geometry_path": geometry_node.path(),
            "topology": {
                "points": self._geometry_count(geometry, "point"),
                "primitives": self._geometry_count(geometry, "primitive"),
                "vertices": self._geometry_count(geometry, "vertex"),
            },
            "bounds": {
                "min": minimum,
                "max": maximum,
                "size": size,
                "center": center,
                "is_degenerate": not all(component > 0 for component in size),
            },
            "attributes": attributes,
            "groups": groups,
        }
        if include_numeric_check:
            summary["numeric_integrity"] = self._numeric_integrity(
                geometry,
                max_elements=max_elements,
            )
        return summary

    def get_geometry_summary(
        self,
        path,
        force_cook=False,
        include_numeric_check=True,
        max_elements=10000,
    ):
        """Return topology, bounds, attributes, groups, and numeric-integrity checks."""
        if max_elements < 1:
            raise ValueError("max_elements must be at least 1")
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")
        diagnostics = self._cook_diagnostics(node, force=force_cook)
        summary = self._geometry_summary(
            node,
            include_numeric_check=include_numeric_check,
            max_elements=min(max_elements, 10_000_000),
        )
        summary["cook"] = diagnostics
        return summary

    def _assertion(self, name, expected, actual, passed):
        return {
            "name": name,
            "expected": expected,
            "actual": actual,
            "passed": passed if passed is None else bool(passed),
        }

    def validate_node(self, path, expectations=None, force_cook=False, max_elements=10000):
        """Validate a node against explicit, machine-checkable postconditions."""
        supported = {
            "no_errors",
            "no_warnings",
            "require_geometry",
            "no_invalid_numbers",
            "bounds_nonzero",
            "min_nonzero_axes",
            "require_normals",
            "unit_normals",
            "require_uvs",
            "uv_nonzero_bounds",
            "no_degenerate_primitives",
            "min_points",
            "max_points",
            "min_primitives",
            "max_primitives",
            "required_point_attributes",
            "required_primitive_attributes",
            "required_detail_attributes",
            "required_point_groups",
            "required_primitive_groups",
        }
        if max_elements < 1:
            raise ValueError("max_elements must be at least 1")
        expectations = expectations or {
            "no_errors": True,
            "no_invalid_numbers": True,
        }
        if not isinstance(expectations, dict):
            raise ValueError("expectations must be a dictionary")
        unknown = sorted(set(expectations) - supported)
        if unknown:
            raise ValueError(
                f"Unsupported expectations: {', '.join(unknown)}. "
                f"Supported expectations: {', '.join(sorted(supported))}"
            )

        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")
        cook = self._cook_diagnostics(node, force=force_cook)
        geometry = None
        geometry_error = None
        try:
            geometry = self._geometry_summary(
                node,
                include_numeric_check=True,
                max_elements=min(max_elements, 10_000_000),
            )
        except Exception as exc:
            geometry_error = str(exc)

        assertions = []
        if "no_errors" in expectations:
            expected = bool(expectations["no_errors"])
            actual = cook["error_count"] == 0
            assertions.append(self._assertion("no_errors", expected, actual, actual == expected))
        if "no_warnings" in expectations:
            expected = bool(expectations["no_warnings"])
            actual = cook["warning_count"] == 0
            assertions.append(self._assertion("no_warnings", expected, actual, actual == expected))
        if "require_geometry" in expectations:
            expected = bool(expectations["require_geometry"])
            actual = geometry is not None
            assertions.append(self._assertion("require_geometry", expected, actual, actual == expected))

        geometry_expectations = set(expectations) - {
            "no_errors",
            "no_warnings",
            "require_geometry",
        }
        if geometry_expectations and geometry is None:
            for name in sorted(geometry_expectations):
                assertions.append(self._assertion(
                    name,
                    expectations[name],
                    {"geometry_error": geometry_error},
                    False,
                ))
        elif geometry is not None:
            topology = geometry["topology"]
            attributes = {
                scope: {item["name"] for item in items}
                for scope, items in geometry["attributes"].items()
            }
            groups = {
                scope: {item["name"] for item in items}
                for scope, items in geometry["groups"].items()
            }
            comparisons = {
                "min_points": (topology["points"], lambda actual, expected: actual >= expected),
                "max_points": (topology["points"], lambda actual, expected: actual <= expected),
                "min_primitives": (topology["primitives"], lambda actual, expected: actual >= expected),
                "max_primitives": (topology["primitives"], lambda actual, expected: actual <= expected),
            }
            for name, (actual, predicate) in comparisons.items():
                if name in expectations:
                    expected = expectations[name]
                    assertions.append(self._assertion(name, expected, actual, predicate(actual, expected)))

            if "no_invalid_numbers" in expectations:
                expected = bool(expectations["no_invalid_numbers"])
                numeric = geometry["numeric_integrity"]
                actual = numeric["verdict"]
                assertion_passed = (
                    None if actual == "inconclusive"
                    else (actual == "pass") == expected
                )
                assertions.append(self._assertion(
                    "no_invalid_numbers",
                    expected,
                    actual,
                    assertion_passed,
                ))
            if "bounds_nonzero" in expectations:
                expected = bool(expectations["bounds_nonzero"])
                actual = not geometry["bounds"]["is_degenerate"]
                assertions.append(self._assertion("bounds_nonzero", expected, actual, actual == expected))

            if "min_nonzero_axes" in expectations:
                expected = int(expectations["min_nonzero_axes"])
                size = geometry["bounds"].get("size") or []
                actual = sum(1 for c in size if float(c) > 0.0)
                assertions.append(self._assertion("min_nonzero_axes", expected, actual, actual >= expected))

            if "require_normals" in expectations:
                expected = bool(expectations["require_normals"])
                has_n = any("N" in attributes[s] for s in ("point", "vertex", "primitive"))
                assertions.append(self._assertion("require_normals", expected, has_n, has_n == expected))

            if "require_uvs" in expectations:
                expected = bool(expectations["require_uvs"])
                has_uv = any("uv" in attributes[s] for s in ("point", "vertex", "primitive"))
                assertions.append(self._assertion("require_uvs", expected, has_uv, has_uv == expected))

            geo_obj = None
            if any(k in expectations for k in ("unit_normals", "uv_nonzero_bounds", "no_degenerate_primitives")):
                try:
                    geo_obj = self._geometry_node(node).geometry()
                except Exception:
                    geo_obj = None

            if "unit_normals" in expectations:
                expected = bool(expectations["unit_normals"])
                if geo_obj is None:
                    assertions.append(self._assertion("unit_normals", expected, "unavailable", None))
                else:
                    n_scope = "point" if "N" in attributes["point"] else ("vertex" if "N" in attributes["vertex"] else None)
                    if n_scope is None:
                        assertions.append(self._assertion("unit_normals", expected, "missing_N", False if expected else True))
                    else:
                        bad_n = 0
                        checked_n = 0
                        for idx, elem in enumerate(self._geometry_iter(geo_obj, n_scope)):
                            if idx >= max_elements:
                                break
                            vec = elem.attribValue("N")
                            mag = math.sqrt(sum(float(v) * float(v) for v in vec))
                            checked_n += 1
                            if abs(mag - 1.0) > 0.02:
                                bad_n += 1
                        ok = (bad_n == 0 and checked_n > 0)
                        assertions.append(self._assertion(
                            "unit_normals", expected, {"checked": checked_n, "non_unit": bad_n}, ok == expected
                        ))

            if "uv_nonzero_bounds" in expectations:
                expected = bool(expectations["uv_nonzero_bounds"])
                if geo_obj is None:
                    assertions.append(self._assertion("uv_nonzero_bounds", expected, "unavailable", None))
                else:
                    uv_scope = "vertex" if "uv" in attributes["vertex"] else ("point" if "uv" in attributes["point"] else None)
                    if uv_scope is None:
                        assertions.append(self._assertion("uv_nonzero_bounds", expected, "missing_uv", False if expected else True))
                    else:
                        umin, umax = float("inf"), float("-inf")
                        vmin, vmax = float("inf"), float("-inf")
                        for idx, elem in enumerate(self._geometry_iter(geo_obj, uv_scope)):
                            if idx >= max_elements:
                                break
                            uv = elem.attribValue("uv")
                            if len(uv) >= 2:
                                u, v = float(uv[0]), float(uv[1])
                                umin, umax = min(umin, u), max(umax, u)
                                vmin, vmax = min(vmin, v), max(vmax, v)
                        nonzero = (umax > umin) and (vmax > vmin)
                        assertions.append(self._assertion(
                            "uv_nonzero_bounds", expected, {"u_span": umax - umin if umax >= umin else 0.0, "v_span": vmax - vmin if vmax >= vmin else 0.0},
                            nonzero == expected,
                        ))

            if "no_degenerate_primitives" in expectations:
                expected = bool(expectations["no_degenerate_primitives"])
                if geo_obj is None:
                    assertions.append(self._assertion("no_degenerate_primitives", expected, "unavailable", None))
                else:
                    degen = 0
                    checked_p = 0
                    for idx, prim in enumerate(self._geometry_iter(geo_obj, "primitive")):
                        if idx >= max_elements:
                            break
                        checked_p += 1
                        verts = list(prim.vertices()) if hasattr(prim, "vertices") else []
                        if len(verts) < 3:
                            degen += 1
                            continue
                        if callable(getattr(prim, "area", None)):
                            try:
                                if float(prim.area()) <= 1e-10:
                                    degen += 1
                            except Exception:
                                pass
                    ok = (degen == 0)
                    assertions.append(self._assertion(
                        "no_degenerate_primitives", expected, {"checked": checked_p, "degenerate": degen},
                        ok == expected,
                    ))

            collection_checks = {
                "required_point_attributes": ("point", attributes["point"]),
                "required_primitive_attributes": ("primitive", attributes["primitive"]),
                "required_detail_attributes": ("detail", attributes["detail"]),
                "required_point_groups": groups["point"],
                "required_primitive_groups": groups["primitive"],
            }
            for name, available in collection_checks.items():
                if name not in expectations:
                    continue
                expected = list(expectations[name])
                if name.endswith("_attributes"):
                    scope, descriptors = available
                    actual_items = {
                        item["name"]: item for item in geometry["attributes"][scope]
                    }
                    normalized = [
                        {"name": item} if isinstance(item, str) else dict(item)
                        for item in expected
                    ]
                    missing = []
                    mismatches = []
                    for descriptor in normalized:
                        attr_name = descriptor.get("name")
                        actual_item = actual_items.get(attr_name)
                        if actual_item is None:
                            missing.append(attr_name)
                            continue
                        mismatch = {}
                        expected_fields = (
                            ("class", "class"),
                            ("data_type", "data_type"),
                            ("type", "data_type"),
                            ("size", "size"),
                            ("type_info", "type_info"),
                            ("is_array", "is_array"),
                        )
                        for key, actual_key in expected_fields:
                            if key in descriptor and descriptor[key] != actual_item.get(actual_key):
                                mismatch[key] = {"expected": descriptor[key], "actual": actual_item.get(actual_key)}
                        if mismatch:
                            mismatches.append({"name": attr_name, "mismatches": mismatch})
                    assertions.append(self._assertion(
                        name, expected,
                        {"available": sorted(actual_items), "missing": sorted(missing), "mismatches": mismatches},
                        not missing and not mismatches,
                    ))
                    continue
                available_names = available
                missing = sorted(set(expected) - available_names)
                assertions.append(self._assertion(
                    name,
                    expected,
                    {"available": sorted(available_names), "missing": missing},
                    not missing,
                ))

        return {
            "path": node.path(),
            "verdict": (
                "fail" if any(assertion["passed"] is False for assertion in assertions)
                else "inconclusive" if any(assertion["passed"] is None for assertion in assertions)
                else "pass"
            ),
            "passed": (
                False if any(assertion["passed"] is False for assertion in assertions)
                else None if any(assertion["passed"] is None for assertion in assertions)
                else True
            ),
            "assertions": assertions,
            "cook": cook,
            "geometry": geometry,
            "geometry_error": geometry_error,
        }

    def get_scene_info(self, include_node_count=False):
        """Returns basic info about the current .hip file and a few top-level nodes."""
        hip_file = hou.hipFile.name()
        scene_info = {
            "name": os.path.basename(hip_file) if hip_file else "Untitled",
            "filepath": hip_file or "",
            "node_count": None,
            "count_mode": "unavailable",
            "nodes": [],
            "fps": hou.fps(),
            "start_frame": hou.playbar.frameRange()[0],
            "end_frame": hou.playbar.frameRange()[1],
        }
        if include_node_count:
            scene_info["node_count"] = len(hou.node("/").allSubChildren())
            scene_info["count_mode"] = "full_tree"
        try:
            scene_info["houdini_version"] = list(hou.applicationVersion())
        except Exception:
            scene_info["houdini_version"] = self._safe_metadata(hou, "applicationVersionString")

        root = hou.node("/")
        contexts = ["obj", "shop", "out", "ch", "vex", "stage"]
        top_nodes = []
        for ctx_name in contexts:
            ctx_node = root.node(ctx_name)
            if ctx_node:
                for node in ctx_node.children():
                    if len(top_nodes) >= 10:
                        break
                    top_nodes.append({
                        "name": node.name(),
                        "path": node.path(),
                        "type": node.type().name(),
                        "category": ctx_name,
                    })
                if len(top_nodes) >= 10:
                    break

        scene_info["nodes"] = top_nodes
        return scene_info

    def get_hardware_profile(self, refresh=False):
        """Return detected CPU, RAM, GPU, Houdini binary paths, and worker budgets."""
        return detect_hardware_profile(hou_module=hou, refresh=bool(refresh))

    def search_houdini_docs(self, query, domain="all", limit=8):
        """Search curated H21/H22 idioms, live hou docstrings, and local help ZIPs."""
        return _search_houdini_docs(query, domain=domain, limit=limit, hou_module=hou)

    def get_session_capabilities(self):
        """Return runtime facts and dynamically registered bridge operations."""
        try:
            houdini_version = list(hou.applicationVersion())
        except Exception:
            houdini_version = self._safe_metadata(hou, "applicationVersionString")
        try:
            qt_version = QtCore.qVersion()
        except Exception:
            qt_version = None
        render_types = []
        for name in ("opengl", "flipbook", "karma", "ifd"):
            try:
                self._resolve_node_type(name, "Driver")
                render_types.append(name)
            except Exception:
                continue
        hw = {}
        try:
            profile = detect_hardware_profile(hou_module=hou)
            hw = {
                "logical_cores": (profile.get("cpu") or {}).get("logical_cores"),
                "total_ram_mb": (profile.get("memory") or {}).get("total_ram_mb"),
                "gpu_count": len(profile.get("gpus") or ()),
                "recommended_karma_engine": (profile.get("budget_gui_active") or {}).get("recommended_karma_engine"),
                "recommended_bg_render_threads": (profile.get("budget_gui_active") or {}).get("recommended_bg_render_threads"),
            }
        except Exception:
            hw = {}
        hip_file = ""
        if hasattr(hou, "hipFile") and callable(getattr(hou.hipFile, "name", None)):
            hip_file = str(hou.hipFile.name() or "")
        return {
            "houdini_version": houdini_version,
            "python_version": sys.version.split()[0],
            "qt_version": qt_version,
            "extension_version": list(EXTENSION_VERSION),
            "protocol_version": PROTOCOL_VERSION,
            "session_id": self._session_id,
            "pid": os.getpid(),
            "graph_session_token": self._graph_session(),
            "session_kind": "gui",
            "execution_mode": "live_gui_only",
            "headless_supported": False,
            "hip_file": hip_file,
            "patch_scope": "direct_children_or_nested",
            "patch_recovery": "journaled_with_delete_and_rich_parms",
            "operations": sorted(self._command_handlers()),
            "render_operator_presence": render_types,
            "render_support_verified": False,
            "hda_operations": [
                "inspect_hda",
                "create_hda_from_subnet",
                "configure_hda_interface",
                "update_hda_definition",
                "audit_hda_portability",
            ],
            "async_subprocess_jobs": sorted(self._async_subprocess_operations()),
            "hardware_summary": hw,
        }

    def create_node(self, node_type, parent_path="/obj", name=None, position=None, parameters=None):
        """Creates a new node in the specified parent."""
        operations = [{
            "op": "create", "alias": "created", "node_type": node_type,
            "name": name, "parameters": parameters or {},
        }]
        if position is not None:
            if not isinstance(position, (tuple, list)) or len(position) < 2:
                raise ValueError("position must contain at least two coordinates")
            operations[0]["position"] = position[:2]
        result = self.apply_graph_patch(parent_path, operations)
        if result.get("state") != "applied":
            return result
        path = result["changed_paths"][0]
        node = hou.node(path)
        return {
            "name": node.name(),
            "path": node.path(),
            "type": node.type().name(),
            "position": list(node.position()),
            "flags": self._node_flags(node),
            "cook": self._cook_diagnostics(node, force=False, cook=False),
        }

    def modify_node(self, path, parameters=None, position=None, name=None):
        """Modifies an existing node."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")

        old_name = node.name()
        operations = []
        changes = []
        if name and name != old_name:
            operations.append({"op": "rename", "target": path, "name": name})
            changes.append(f"Renamed from {old_name} to {name}")
        if position is not None:
            if not isinstance(position, (tuple, list)) or len(position) < 2:
                raise ValueError("position must contain at least two coordinates")
            operations.append({"op": "set_position", "target": path, "position": position[:2]})
            changes.append(f"Position set to {position}")
        if parameters:
            for p_name, p_val in parameters.items():
                parm_tuple = node.parmTuple(p_name) if isinstance(p_val, (tuple, list)) else None
                parm = node.parm(p_name)
                old_val = (
                    [component.eval() for component in parm_tuple]
                    if parm_tuple is not None else parm.eval() if parm else None
                )
                changes.append(f"Parameter {p_name} changed from {old_val} to {p_val}")
            operations.append({"op": "set_parameters", "target": path, "values": parameters})
        if operations:
            result = self.apply_graph_patch(node.parent().path(), operations)
            if result.get("state") != "applied":
                return result
        return {
            "path": node.path(),
            "changes": changes,
            "cook": self._cook_diagnostics(node, force=False, cook=False),
        }

    def delete_node(self, path):
        """Deletes a node from the scene."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")
        node_path = node.path()
        node_name = node.name()
        with hou.undos.group("HoudiniLens Delete Node"):
            node.destroy()
        return {"deleted": node_path, "name": node_name}

    def set_parameters(self, path, parameters):
        """Set parameters after validating every name so missing names cannot cause partial edits."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be a dictionary")
        if not parameters:
            return {
                "path": node.path(),
                "changed": [],
                "cook": self._cook_diagnostics(node, force=False, cook=False),
            }
        changed = []
        for name, value in parameters.items():
            parm_tuple = node.parmTuple(name) if isinstance(value, (tuple, list)) else None
            parm = node.parm(name)
            old_value = (
                [component.eval() for component in parm_tuple]
                if parm_tuple is not None else parm.eval() if parm else None
            )
            changed.append({
                "name": name,
                "old": self._json_value(old_value),
                "requested": self._json_value(value),
            })
        result = self.apply_graph_patch(node.parent().path(), [{
            "op": "set_parameters", "target": path, "values": parameters,
        }])
        if result.get("state") != "applied":
            return result
        for item in changed:
            parm_tuple = node.parmTuple(item["name"]) if isinstance(parameters[item["name"]], (tuple, list)) else None
            parm = node.parm(item["name"])
            actual = (
                [component.eval() for component in parm_tuple]
                if parm_tuple is not None else parm.eval()
            )
            item["actual"] = self._json_value(actual)

        return {
            "path": node.path(),
            "changed": changed,
            "cook": self._cook_diagnostics(node, force=False, cook=False),
        }

    def connect_nodes(self, src_path, dst_path, input_index=0, output_index=0):
        """Connects one node output to another node input."""
        src = hou.node(src_path)
        dst = hou.node(dst_path)
        if not src:
            raise ValueError(f"Source node not found: {src_path}")
        if not dst:
            raise ValueError(f"Destination node not found: {dst_path}")

        result = self.apply_graph_patch(dst.parent().path(), [{
            "op": "connect", "source": src_path, "target": dst_path,
            "input_index": input_index, "output_index": output_index,
        }])
        if result.get("state") != "applied":
            return result

        return {
            "from": src.path(),
            "to": dst.path(),
            "input_index": input_index,
            "output_index": output_index,
            "destination_cook": self._cook_diagnostics(dst, force=False, cook=False),
        }

    def _find_parm_or_tuple(self, node, name):
        parm = node.parm(name)
        if parm is not None:
            return ("parm", parm)
        if hasattr(node, "parmTuple"):
            ptuple = node.parmTuple(name)
            if ptuple is not None:
                return ("tuple", ptuple)
        return (None, None)

    def _available_parm_names(self, node):
        names = [parm.name() for parm in node.parms()]
        if hasattr(node, "parmTuples"):
            for pt in node.parmTuples():
                if pt.name() not in names:
                    names.append(pt.name())
        return names

    def _set_parm_or_tuple(self, node, name, value):
        kind, target = self._find_parm_or_tuple(node, name)
        if target is None:
            raise KeyError(name)
        old_value = target.eval()
        if kind == "tuple":
            if not isinstance(value, (list, tuple)):
                raise ValueError(
                    f"Parameter tuple '{name}' expects a list/tuple of {len(target)} values."
                )
            target.set(tuple(value))
            actual = self._json_value(target.eval())
        else:
            target.set(value)
            actual = self._safe_metadata(target, "eval")
        return {
            "name": name,
            "old": self._json_value(old_value),
            "requested": self._json_value(value),
            "actual": actual,
        }

    def _find_enclosing_lop(self, node):
        """Walk ancestors to find the nearest enclosing Solaris LOP (e.g., materiallibrary)."""
        cur = node
        while cur is not None:
            cat = self._safe_call(self._safe_call(cur, "type"), "category")
            if cat is not None and self._safe_call(cat, "name") == "Lop":
                return cur
            cur = self._safe_call(cur, "parent")
        return None

    def set_material_parameters(self, material_path, edits, recook_lop=None, force_cook=True):
        """Atomically batch-edit multiple child VOP/MaterialX parameters in one undo group
        and optionally force-cook only the owning Solaris LOP (safe in Manual update mode).
        """
        mat = hou.node(material_path)
        if not mat:
            raise ValueError(f"Material node not found: {material_path}")
        if not isinstance(edits, dict) or not edits:
            raise ValueError("edits must be a non-empty dict mapping child node name (or '.') to parameter dicts")

        resolved_targets = []
        missing_nodes = []
        missing_parms = {}

        for rel_name, parm_map in edits.items():
            if not isinstance(parm_map, dict):
                raise ValueError(f"Edits for '{rel_name}' must be a dictionary of parameter values")
            target = mat if rel_name in ("", ".") else (hou.node(rel_name) if rel_name.startswith("/") else mat.node(rel_name))
            if target is None:
                missing_nodes.append(rel_name)
                continue
            bad = [p for p in parm_map if self._find_parm_or_tuple(target, p)[1] is None]
            if bad:
                avail = self._available_parm_names(target)
                missing_parms[target.path()] = {
                    "missing": bad,
                    "suggestions": {p: difflib.get_close_matches(p, avail, n=3) for p in bad},
                }
            resolved_targets.append((target, parm_map))

        if missing_nodes or missing_parms:
            children = [c.name() for c in mat.children()] if hasattr(mat, "children") else []
            return failure(
                "material_edit_validation_failed",
                "No material parameters were changed because some target nodes or parameters were not found.",
                origin="houdini.set_material_parameters",
                details={
                    "material_path": mat.path(),
                    "missing_nodes": missing_nodes,
                    "available_children": children[:60],
                    "missing_parameters": missing_parms,
                },
                suggestion="Inspect the material subnet with get_network and list_parameters, then retry.",
            )

        changes = []
        with hou.undos.group("HoudiniLens Set Material Parameters"):
            for target, parm_map in resolved_targets:
                node_changes = [self._set_parm_or_tuple(target, p, v) for p, v in parm_map.items()]
                changes.append({"path": target.path(), "changed": node_changes})

        recooked_path = None
        if force_cook:
            lop_node = hou.node(recook_lop) if recook_lop else self._find_enclosing_lop(mat)
            if recook_lop and lop_node is None:
                raise ValueError(f"recook_lop not found: {recook_lop}")
            if lop_node is not None:
                mode = self._safe_call(hou, "updateModeSetting")
                try:
                    lop_node.cook(force=True)
                    recooked_path = lop_node.path()
                finally:
                    if mode is not None and self._safe_call(hou, "updateModeSetting") != mode:
                        hou.setUpdateMode(mode)

        return {
            "material_path": mat.path(),
            "nodes_updated": len(changes),
            "changes": changes,
            "recooked_lop": recooked_path,
        }

    def connect_vop_named(self, src_path, dst_path, input_name, output_name=None, output_index=0):
        """Connect VOP/MaterialX nodes using explicit named input/output ports."""
        src = hou.node(src_path)
        dst = hou.node(dst_path)
        if not src:
            raise ValueError(f"Source node not found: {src_path}")
        if not dst:
            raise ValueError(f"Destination node not found: {dst_path}")
        if not input_name:
            raise ValueError("input_name must be a non-empty port name")

        if not hasattr(dst, "setNamedInput"):
            raise ValueError(f"Destination node does not support named inputs: {dst.path()}")

        with hou.undos.group("HoudiniLens Connect VOP Named"):
            if output_name is not None:
                dst.setNamedInput(input_name, src, output_name)
            else:
                dst.setNamedInput(input_name, src, int(output_index))

        return {
            "from": src.path(),
            "to": dst.path(),
            "input_name": input_name,
            "output_name": output_name,
            "output_index": int(output_index),
            "destination_cook": self._cook_diagnostics(dst, force=False, cook=False),
        }

    def layout_children(self, path=None):
        """Auto-layouts a network's direct children."""
        network_path = path or self._current_network_path()
        network = hou.node(network_path)
        if not network:
            raise ValueError(f"Network path not found: {network_path}")

        with hou.undos.group("HoudiniLens Layout Children"):
            network.layoutChildren()

        return {"path": network.path(), "child_count": len(network.children())}

    def layout_graph(self, path=None, node_paths=None, x_spacing=4.0, y_spacing=2.5,
                     anchor=None):
        """Lay out a node graph in readable, left-to-right dependency layers.

        Unlike ``layout_children`` this preserves graph flow: source nodes are
        placed on the left, consumers on successive columns to the right, and
        unrelated nodes are left untouched when ``node_paths`` is supplied.
        """
        network_path = path or self._current_network_path()
        network = hou.node(network_path)
        if not network:
            raise ValueError(f"Network path not found: {network_path}")

        if node_paths is None:
            nodes = list(network.children())
        else:
            nodes = []
            for node_path in node_paths:
                node = hou.node(node_path)
                if not node:
                    raise ValueError(f"Node not found: {node_path}")
                if node.parent() != network:
                    raise ValueError(f"Node {node_path} is not a child of {network.path()}")
                nodes.append(node)

        if not nodes:
            return {"path": network.path(), "node_count": 0, "layers": 0}

        x_spacing = float(x_spacing)
        y_spacing = float(y_spacing)
        if x_spacing <= 0 or y_spacing <= 0:
            raise ValueError("x_spacing and y_spacing must be positive")

        node_set = set(nodes)
        predecessors = {node: set() for node in nodes}
        successors = {node: set() for node in nodes}
        for node in nodes:
            for upstream in node.inputs():
                if upstream in node_set and upstream != node:
                    predecessors[node].add(upstream)
                    successors[upstream].add(node)

        # Longest-path layering gives a stable, easy-to-follow left-to-right
        # graph. Cyclic nodes are placed after their acyclic predecessors.
        pending = {node: set(inputs) for node, inputs in predecessors.items()}
        ready = sorted((node for node, inputs in pending.items() if not inputs),
                       key=lambda item: (item.position()[1], item.name()))
        layer = {}
        while ready:
            node = ready.pop(0)
            layer[node] = max((layer[parent] + 1 for parent in predecessors[node]), default=0)
            for downstream in sorted(successors[node], key=lambda item: item.name()):
                pending[downstream].discard(node)
                if not pending[downstream] and downstream not in layer and downstream not in ready:
                    ready.append(downstream)
            ready.sort(key=lambda item: (item.position()[1], item.name()))

        if len(layer) != len(nodes):
            fallback_layer = max(layer.values(), default=-1) + 1
            for node in sorted((item for item in nodes if item not in layer),
                               key=lambda item: (item.position()[1], item.name())):
                layer[node] = fallback_layer

        columns = {}
        for node, column in layer.items():
            columns.setdefault(column, []).append(node)
        for column_nodes in columns.values():
            column_nodes.sort(key=lambda item: (item.position()[1], item.name()))

        if anchor is not None:
            if not isinstance(anchor, (list, tuple)) or len(anchor) < 2:
                raise ValueError("anchor must be a two-item [x, y] position")
            origin_x, origin_y = float(anchor[0]), float(anchor[1])
        else:
            origin_x = min(node.position()[0] for node in nodes)
            origin_y = max(node.position()[1] for node in nodes)

        with hou.undos.group("HoudiniLens Layout Graph"):
            for column, column_nodes in columns.items():
                for row, node in enumerate(column_nodes):
                    node.setPosition(hou.Vector2(origin_x + column * x_spacing,
                                                 origin_y - row * y_spacing))

        return {
            "path": network.path(),
            "node_count": len(nodes),
            "layers": len(columns),
            "layout": "dependency_layers",
        }

    def set_flags(self, path, display=None, render=None, bypass=None, template=None):
        """Sets common Houdini node flags when supported by the node."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")

        changed = []
        flags = {}
        for flag, value, method in (
            ("display", display, "setDisplayFlag"), ("render", render, "setRenderFlag"),
            ("bypass", bypass, "bypass"), ("template", template, "setTemplateFlag"),
        ):
            if value is not None and hasattr(node, method):
                flags[flag] = bool(value)
                changed.append(flag)
        if flags:
            result = self.apply_graph_patch(node.parent().path(), [{
                "op": "set_flags", "target": path, "flags": flags,
            }])
            if result.get("state") != "applied":
                return result

        return {"path": node.path(), "changed": changed, "flags": self._node_flags(node)}

    def get_node_info(self, path):
        """Returns detailed information about a single node."""
        node = hou.node(path)
        if not node:
            raise ValueError(f"Node not found: {path}")

        node_info = {
            "name": node.name(),
            "path": node.path(),
            "type": node.type().name(),
            "category": node.type().category().name(),
            "position": [node.position()[0], node.position()[1]],
            "color": self._color_snapshot(node.color()),
            # Flag APIs vary by node category.  Object-level nodes, for
            # example, do not expose ``isBypassed`` in Houdini 22.  Reuse the
            # category-safe snapshot helper so inspection never fails merely
            # because a flag is unsupported by the target node.
            "is_bypassed": self._node_flags(node)["bypassed"],
            "is_displayed": self._node_flags(node)["display"],
            "is_rendered": self._node_flags(node)["render"],
            "parameters": [],
            "inputs": [],
            "outputs": []
        }

        # Limit to 20 parameters for brevity
        for i, parm in enumerate(node.parms()):
            if i >= 20:
                break
            node_info["parameters"].append({
                "name": parm.name(),
                # hou.Parm does not expose label(); the label belongs to its
                # parameter template. Keep node inspection available across
                # Houdini versions rather than failing the entire response.
                "label": parm.parmTemplate().label(),
                "value": str(parm.eval()),
                "raw_value": parm.rawValue(),
                "type": parm.parmTemplate().type().name()
            })

        # Inputs
        for i, in_node in enumerate(node.inputs()):
            if in_node:
                node_info["inputs"].append({
                    "index": i,
                    "name": in_node.name(),
                    "path": in_node.path(),
                    "type": in_node.type().name()
                })

        # Outputs
        for i, out_conn in enumerate(node.outputConnections()):
            out_node = out_conn.outputNode()
            if out_node is None:
                continue
            node_info["outputs"].append({
                "index": i,
                "name": out_node.name(),
                "path": out_node.path(),
                "type": out_node.type().name(),
                "input_index": out_conn.inputIndex()
            })

        return node_info

    def execute_code(self, code):
        """Executes arbitrary Python code within Houdini."""
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        try:
            namespace = {"hou": hou}
            # Capture stdout/stderr during exec
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(code, namespace)

            # Success case: return execution status and captured output
            return {
                "executed": True,
                "stdout": stdout_capture.getvalue(),
                "stderr": stderr_capture.getvalue()
            }
        except Exception as e:
            # Failure case: print traceback to actual stderr for debugging in Houdini
            print("--- HoudiniLens: execute_code Error ---", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            print("--- End Error ---", file=sys.stderr)
            # Re-raise the exception so it's caught by execute_command
            # and reported back as a standard error message.
            raise Exception(f"Code execution error: {str(e)}")

    # -------------------------------------------------------------------------
    # set_material (now completed)
    # -------------------------------------------------------------------------
    def set_material(self, node_path, material_type="principledshader", name=None, parameters=None):
        """Create or reuse a material and assign it to an object-level node."""
        target_node = hou.node(node_path)
        if not target_node:
            raise ValueError(f"Node not found: {node_path}")
        if target_node.type().category().name() != "Object":
            raise ValueError(
                f"Node {node_path} is not an OBJ-level node and cannot accept direct materials."
            )

        mat_context = hou.node("/mat") or hou.node("/shop")
        if not mat_context:
            raise RuntimeError("No /mat or /shop context found to create materials.")

        mat_name = name or f"{material_type}_auto"
        with hou.undos.group("HoudiniLens Set Material"):
            mat_node = mat_context.node(mat_name)
            created_material = mat_node is None
            if created_material:
                mat_node = mat_context.createNode(material_type, mat_name)

            missing = [
                parameter_name
                for parameter_name in (parameters or {})
                if mat_node.parm(parameter_name) is None
            ]
            if missing:
                available = [parm.name() for parm in mat_node.parms()]
                if created_material:
                    mat_node.destroy()
                return failure(
                    "parameters_not_found",
                    f"Material assignment was cancelled because parameters were not found: {', '.join(missing)}",
                    origin="houdini.set_material",
                    details={
                        "material_type": material_type,
                        "missing": missing,
                        "suggestions": {
                            item: difflib.get_close_matches(item, available, n=3)
                            for item in missing
                        },
                    },
                    suggestion="Inspect the material node type schema and retry with valid parameter names.",
                )

            for parameter_name, value in (parameters or {}).items():
                mat_node.parm(parameter_name).set(value)

            material_path_parm = target_node.parm("shop_materialpath")
            if not material_path_parm:
                raise RuntimeError(
                    f"Node {node_path} has no shop_materialpath parameter. "
                    "Use a Material SOP for this network instead."
                )
            material_path_parm.set(mat_node.path())

        return {
            "material_node": mat_node.path(),
            "applied_to": target_node.path(),
            "created_material": created_material,
            "cook": self._cook_diagnostics(target_node, force=False),
        }

    # -------------------------------------------------------------------------
    # NEW OPUS Import Handler and Helpers
    # -------------------------------------------------------------------------

    def _download_file(self, url, dest_folder):
        """
        Download from 'url' to local 'dest_folder', returning local filepath.
        Helper for import_opus_url.
        """
        if not url:
            raise ValueError("Download URL cannot be empty.")
        if not os.path.exists(dest_folder):
            os.makedirs(dest_folder, exist_ok=True)

        # Generate filename, ensure it ends with .zip if possible
        try:
            path_part = urlparse(url).path
            filename = os.path.basename(path_part) if path_part else f"{uuid.uuid4()}.zip"
            if not filename.lower().endswith('.zip'):
                filename += ".zip"
        except Exception:
             filename = f"{uuid.uuid4()}.zip" # Fallback

        local_path = os.path.join(dest_folder, filename)
        # Ensure forward slashes
        local_path = local_path.replace('\\', '/')
        print(f"  Downloading {url} => {local_path}")

        try:
            # Use requests (already imported) for downloading
            resp = requests.get(url, stream=True, timeout=60) # Add timeout
            resp.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print(f"  Download complete: {local_path}")
            return local_path
        except requests.exceptions.RequestException as e:
             print(f"  Download failed: {str(e)}")
             # Clean up potentially incomplete file
             if os.path.exists(local_path):
                  try: os.remove(local_path)
                  except: pass
             raise ConnectionError(f"Failed to download file: {str(e)}") from e

    def _unzip_file(self, zip_path, dest_folder):
        """
        Unzip 'zip_path' into 'dest_folder'. Return list of extracted file paths.
        Helper for import_opus_url.
        """
        extracted_files = []
        print(f"  Unzipping {zip_path} => {dest_folder}")
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(dest_folder)
                # Ensure forward slashes in extracted paths
                extracted_files = [os.path.join(dest_folder, p).replace('\\', '/') for p in z.namelist()]
            print(f"  Unzip complete. Extracted {len(extracted_files)} files.")
            return extracted_files
        except zipfile.BadZipFile as e:
             print(f"  Unzip failed: Bad zip file - {str(e)}")
             raise ValueError(f"Downloaded file is not a valid zip file: {str(e)}") from e
        except Exception as e:
             print(f"  Unzip failed: {str(e)}")
             raise IOError(f"Failed to unzip file: {str(e)}") from e

    def handle_import_opus_url(self, url, node_name="opus_import"):
        """
        Downloads a ZIP file from URL, unzips it, finds a USD file,
        and imports it into a new subnet in Houdini.
        """
        temp_dir = None
        try:
            # Create a unique temporary directory for download and extraction
            temp_dir = tempfile.mkdtemp(prefix="houdini_opus_import_")
            print(f"Created temporary directory: {temp_dir}")

            # Download the zip file
            zip_filepath = self._download_file(url, temp_dir)
            if not zip_filepath or not os.path.exists(zip_filepath):
                 raise FileNotFoundError("Download failed or file not found.")

            # Unzip the file
            extract_dir = os.path.join(temp_dir, "extracted")
            extracted_files = self._unzip_file(zip_filepath, extract_dir)
            if not extracted_files:
                 raise FileNotFoundError("Unzip failed or zip file was empty.")

            # Find the primary USD file (e.g., .usd, .usda, .usdc)
            # Also check for GLTF/GLB as the zip name was gltf.zip
            import_file = None
            possible_usd_extensions = (".usd", ".usda", ".usdc")
            possible_gltf_extensions = (".gltf", ".glb")

            # Prioritize USD files
            for f in extracted_files:
                if f.lower().endswith(possible_usd_extensions):
                    import_file = f
                    print(f"Found USD file: {import_file}")
                    break

            # If no USD found, check for GLTF/GLB
            if not import_file:
                for f in extracted_files:
                     if f.lower().endswith(possible_gltf_extensions):
                        import_file = f
                        print(f"Found GLTF/GLB file: {import_file}")
                        break # Take the first match

            if not import_file:
                 raise FileNotFoundError(f"No USD ({possible_usd_extensions}) or GLTF/GLB ({possible_gltf_extensions}) file found in the extracted contents.")

            # --- Import into Houdini using gltf_hierarchy node directly in /obj ---
            obj_context = hou.node("/obj")
            if not obj_context:
                 raise RuntimeError("Cannot find /obj context in Houdini.")

            # Create a gltf_hierarchy node directly in /obj
            node_actual_name = node_name or "opus_import"
            gltf_node = obj_context.createNode("gltf_hierarchy", node_actual_name)
            if not gltf_node:
                 raise RuntimeError(f"Failed to create gltf_hierarchy node '{node_actual_name}' in /obj.")
            print(f"Created gltf_hierarchy node: {gltf_node.path()}")

            # Set the filename parameter
            print(f"Setting filename on {gltf_node.path()} to {import_file}")
            try:
                 # Parameter name might vary slightly, check common names
                 param_name = "filename"
                 if not gltf_node.parm(param_name):
                      param_name = "file"
                      if not gltf_node.parm(param_name):
                           raise RuntimeError(f"Could not find filename parameter ('filename' or 'file') on {gltf_node.path()}")

                 gltf_node.parm(param_name).set(import_file)
                 print(f"Set parameter '{param_name}' successfully.")
            except hou.Error as parm_e:
                 print(f"Error setting filename parameter on gltf_hierarchy node: {parm_e}")
                 raise RuntimeError(f"Failed to set filename on gltf_hierarchy node: {parm_e}") from parm_e

            # Press the Build Scene button
            build_scene_parm = gltf_node.parm("buildscene")
            if build_scene_parm:
                 print(f"Pressing 'Build Scene' button on {gltf_node.path()}")
                 build_scene_parm.pressButton()
            else:
                 print(f"Warning: Could not find 'buildscene' parameter on {gltf_node.path()}. Scene might not be built automatically.")

            # Layout nodes in /obj (optional, might be useful)
            obj_context.layoutChildren()

            # Return the path to the gltf_hierarchy node
            return {"status": "success", "imported_node_path": gltf_node.path(), "imported_file": import_file}

        except Exception as e:
            error_message = f"OPUS Import Failed: {str(e)}"
            print(error_message)
            traceback.print_exc() # Print full traceback to Houdini console
            # Re-raise to be caught by execute_command and sent back as standard error
            raise Exception(error_message) from e

        finally:
            # --- Cleanup ---
            # Only delete the downloaded zip file, keep the extracted contents
            # as the gltf_hierarchy SOP needs to reference them.
            if zip_filepath and os.path.exists(zip_filepath):
                try:
                    os.remove(zip_filepath)
                    print(f"Cleaned up temporary zip file: {zip_filepath}")
                except Exception as cleanup_zip_e:
                    print(f"Warning: Failed to clean up temporary zip file {zip_filepath}: {cleanup_zip_e}")

            # Keep the temp_dir itself and the extracted folder for now
            # If keeping the temp dir is problematic, we could copy the needed files elsewhere
            # before deleting the temp_dir.
            # if temp_dir and os.path.exists(temp_dir):
            #     try:
            #         shutil.rmtree(temp_dir)
            #         print(f"Cleaned up temporary directory: {temp_dir}")
            #     except Exception as cleanup_e:
            #         print(f"Warning: Failed to clean up temporary directory {temp_dir}: {cleanup_e}")

    # -------------------------------------------------------------------------
    # NEW Render Command Handlers (using HoudiniMCPRender.py)
    # -------------------------------------------------------------------------
    # def _check_render_lib(self):
    #     """Helper to check if the render library was imported."""
    #     if HMCPLib is None:
    #         raise RuntimeError("HoudiniMCPRender library not available. Cannot execute render commands.")

    def _process_rendered_image(
        self,
        filepath,
        camera_path=None,
        view_name=None,
        cleanup=False,
    ):
        """
        Helper to read, encode, get metadata, and clean up a rendered image file.
        Returns a dictionary compatible with the expected tool output.
        """
        if not filepath or not os.path.exists(filepath):
            return {"status": "error", "message": f"Rendered file not found: {filepath}", "origin": "_process_rendered_image"}


        # Determine format from extension
        _, ext = os.path.splitext(filepath)
        format = ext[1:].lower() if ext else 'unknown'

        # Get resolution from the camera if possible
        resolution = [0, 0]
        if camera_path:
                cam_node = hou.node(camera_path)
                if cam_node and cam_node.parm("resx") and cam_node.parm("resy"):
                    resolution = [cam_node.parm("resx").eval(), cam_node.parm("resy").eval()]
                else: # Fallback for camera not found or no res parms
                    print(f"Warning: Could not get resolution from camera {camera_path}")
                    # Could try to get from image header, but complex. Returning 0,0
                    pass

        # Read file and encode
        with open(filepath, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        if cleanup:
            os.remove(filepath)

        result_data = {
            "status": "success",
            "format": format,
            "resolution": resolution,
            "image_base64": encoded_string,
            "filepath_on_server": None if cleanup else filepath,
            "source_removed": bool(cleanup),
        }
        if view_name:
                result_data["view_name"] = view_name

        return result_data

        # except Exception as e:
        #     error_message = f"Failed to process rendered image {filepath}: {str(e)}"
        #     print(error_message)
        #     traceback.print_exc()
        #     return {"status": "error", "message": error_message, "origin": "_process_rendered_image"}
        # finally:
        #     # Clean up the temporary file
        #     if os.path.exists(filepath):
        #         try:
        #             os.remove(filepath)
        #             print(f"Cleaned up temporary render file: {filepath}")
        #         except Exception as cleanup_e:
        #             print(f"Warning: Failed to clean up temporary render file {filepath}: {cleanup_e}")

    def handle_render_single_view(self, orthographic=False, rotation=(0, 90, 0), render_path=None, render_engine="opengl", karma_engine="cpu", target_paths=None):
        """Handles the 'render_single_view' command."""
        # self._check_render_lib()

        # Use a temporary directory for the render output
        if not render_path:
            render_path = tempfile.gettempdir()

        try:
            # Ensure rotation is a tuple
            if isinstance(rotation, list): rotation = tuple(rotation)

            print(f"Calling HoudiniMCPRender.render_single_view with rotation={rotation}, ortho={orthographic}, engine={render_engine}...")
            rendered = render_single_view(
                orthographic=orthographic,
                rotation=rotation,
                render_path=render_path,
                render_engine=render_engine,
                karma_engine=karma_engine,
                target_paths=target_paths,
                return_camera_path=True,
            )
            if not rendered:
                raise ValueError("No renderable geometry was found for the requested targets.")
            filepath, camera_path = rendered
            result = self._process_rendered_image(filepath, camera_path)
            result.update({"camera_temporary": True, "target_paths": target_paths, "frame": hou.frame()})
            return result

        except Exception as e:
            error_message = f"Render Single View Failed: {str(e)}"
            print(error_message)
            traceback.print_exc()
            return {"status": "error", "message": error_message, "origin": "handle_render_single_view"}

    def handle_render_quad_view(self, orthographic=True, render_path=None, render_engine="opengl", karma_engine="cpu", target_paths=None):
        """Handles the 'render_quad_view' command."""
        # self._check_render_lib()

        if not render_path:
            render_path = tempfile.gettempdir()

        try:
            print(f"Calling HoudiniMCPRender.render_quad_view with ortho={orthographic}, engine={render_engine}...")
            filepaths = render_quad_view(
                orthographic=orthographic,
                render_path=render_path,
                render_engine=render_engine,
                karma_engine=karma_engine,
                target_paths=target_paths,
                return_camera_path=True,
            )
            print(f"render_quad_view returned filepaths: {filepaths}")

            # Process each resulting file
            results = []
            if len(filepaths) != 4:
                raise ValueError("Quad preview did not produce all four requested views.")
            for view_name, (fp, camera_path) in zip(("front", "left", "top", "perspective"), filepaths):
                result = self._process_rendered_image(fp, camera_path, view_name)
                result.update({"camera_temporary": True, "target_paths": target_paths, "frame": hou.frame()})
                results.append(result)

            failures = [
                result
                for result in results
                if isinstance(result, dict) and result.get("status") == "error"
            ]
            if failures:
                return failure(
                    "quad_render_incomplete",
                    f"{len(failures)} of {len(results)} quad views failed.",
                    origin="houdini.render_quad_view",
                    details={
                        "failed_views": failures,
                        "successful_view_count": len(results) - len(failures),
                    },
                    suggestion="Inspect the failed view errors, correct the render setup, and retry.",
                )

            return {"status": "success", "results": results}

        except Exception as e:
            error_message = f"Render Quad View Failed: {str(e)}"
            print(error_message)
            traceback.print_exc()
            return {"status": "error", "message": error_message, "origin": "handle_render_quad_view"}

    def handle_render_specific_camera(self, camera_path, render_path=None, render_engine="opengl", karma_engine="cpu"):
        """Handles the 'render_specific_camera' command."""
        # self._check_render_lib()

        if not render_path:
            render_path = tempfile.gettempdir()

        if not camera_path or not hou.node(camera_path):
             return {"status": "error", "message": f"Camera path '{camera_path}' is invalid or node not found.", "origin": "handle_render_specific_camera"}

        try:
            print(f"Calling HoudiniMCPRender.render_specific_camera for camera={camera_path}, engine={render_engine}...")
            filepath = render_specific_camera(
                camera_path=camera_path,
                render_path=render_path,
                render_engine=render_engine,
                karma_engine=karma_engine
            )
            print(f"render_specific_camera returned filepath: {filepath}")

            # Process the result, using the provided camera_path
            return self._process_rendered_image(filepath, camera_path)

        except Exception as e:
            error_message = f"Render Specific Camera Failed: {str(e)}"
            print(error_message)
            traceback.print_exc()
            return {"status": "error", "message": error_message, "origin": "handle_render_specific_camera"}

    def _resolve_solaris_stage_node(self, lop_path):
        node = hou.node(lop_path)
        if not node:
            raise ValueError(f"Solaris LOP node not found: {lop_path}")
        node_type = self._safe_call(self._safe_call(node, "type"), "name")
        if node_type in {"usdrender_rop", "usd_rop"}:
            inputs = list(node.inputs())
            if inputs and inputs[0] is not None:
                return inputs[0], node
        if callable(getattr(node, "stage", None)):
            return node, None
        display = self._safe_call(node, "displayNode")
        if display is not None and callable(getattr(display, "stage", None)):
            return display, None
        raise ValueError(f"Node does not expose a Solaris USD stage: {lop_path}")

    def _collect_solaris_summary(self, stage, prim_prefix="/", prim_types=None):
        prefix = prim_prefix or "/"
        type_filter = set(prim_types) if prim_types else None
        prims = []
        cameras = []
        lights = []
        materials = []
        render_settings = []
        render_vars = []

        for prim in stage.Traverse():
            p_path = str(prim.GetPath())
            p_type = prim.GetTypeName()
            if p_type == "Camera":
                cameras.append(p_path)
            elif "Light" in p_type:
                lights.append({"path": p_path, "type": p_type})
            elif p_type == "Material":
                materials.append(p_path)
            elif p_type == "RenderSettings":
                render_settings.append(p_path)
            elif p_type == "RenderVar":
                src_attr = prim.GetAttribute("sourceName")
                src_name = str(src_attr.Get()) if src_attr and src_attr.IsValid() else None
                render_vars.append({
                    "path": p_path,
                    "name": prim.GetName(),
                    "source_name": src_name,
                })

            if prefix != "/" and not (p_path == prefix or p_path.startswith(prefix.rstrip("/") + "/")):
                continue
            if type_filter is not None and p_type not in type_filter:
                continue
            entry = {"path": p_path, "type": p_type}
            rel = prim.GetRelationship("material:binding")
            if rel and rel.IsValid():
                targets = [str(t) for t in rel.GetTargets()]
                if targets:
                    entry["material_binding"] = targets[0]
            prims.append(entry)

        return {
            "prims": prims,
            "cameras": cameras,
            "lights": lights,
            "materials": materials,
            "render_settings": render_settings,
            "render_vars": render_vars,
        }

    def inspect_solaris_stage(
        self,
        lop_path,
        prim_prefix="/",
        prim_types=None,
        force_cook=False,
        offset=0,
        limit=100,
    ):
        """Read-only inspection of a Solaris LOP USD stage (prims, cameras, lights, materials, RenderVars)."""
        stage_node, _ = self._resolve_solaris_stage_node(lop_path)
        if force_cook:
            mode = self._safe_call(hou, "updateModeSetting")
            try:
                stage_node.cook(force=True)
            finally:
                if mode is not None and self._safe_call(hou, "updateModeSetting") != mode:
                    hou.setUpdateMode(mode)
        stage = stage_node.stage()
        if stage is None:
            raise RuntimeError(f"Solaris stage is empty or failed to cook on {stage_node.path()}")

        summary = self._collect_solaris_summary(stage, prim_prefix=prim_prefix, prim_types=prim_types)
        page = paginate(summary["prims"], offset=offset, limit=limit)
        return {
            "lop_path": stage_node.path(),
            "prim_prefix": prim_prefix,
            "cameras": summary["cameras"],
            "lights": summary["lights"],
            "materials": summary["materials"],
            "render_settings": summary["render_settings"],
            "render_vars": summary["render_vars"],
            "prim_page": page,
        }

    def _find_houdini_bin(self, exe_name):
        candidates = []
        hfs = os.environ.get("HFS") or self._safe_call(hou, "expandString", "$HFS")
        if hfs:
            candidates.append(os.path.join(hfs, "bin", exe_name))
            candidates.append(os.path.join(hfs, "bin", exe_name + ".exe"))
        found = shutil.which(exe_name)
        if found:
            candidates.append(found)
        for cand in candidates:
            if cand and os.path.isfile(cand):
                return cand
        raise FileNotFoundError(f"Could not locate Houdini tool '{exe_name}' under $HFS/bin or PATH.")

    def _extract_exr_aov_to_png(self, exr_path, render_var, png_path):
        """Extract a named RenderVar / AOV channel from a Karma EXR into an 8-bit sRGB PNG via hoiiotool."""
        oiiotool = self._find_houdini_bin("hoiiotool")
        probe = subprocess.run(
            [oiiotool, "-a", "--info", "-v", exr_path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        info_txt = (probe.stdout or "") + "\n" + (probe.stderr or "")
        channels = []
        subimages = []
        for line in info_txt.splitlines():
            if "channel list:" in line.lower():
                raw = line.split(":", 1)[1]
                chs = [ch.strip() for ch in raw.split(",") if ch.strip()]
                subimages.append((len(subimages), chs))
                channels.extend(chs)

        rv_lower = render_var.lower()
        target_sub = None
        ch_expr = None
        for sub_idx, chs in subimages:
            exact_rgb = [c for c in chs if c.lower() in {f"{rv_lower}.r", f"{rv_lower}.g", f"{rv_lower}.b"}]
            if len(exact_rgb) == 3:
                order = {f"{rv_lower}.r": 0, f"{rv_lower}.g": 1, f"{rv_lower}.b": 2}
                exact_rgb.sort(key=lambda c: order[c.lower()])
                target_sub = sub_idx
                ch_expr = ",".join(exact_rgb)
                break
            prefix_matches = [c for c in chs if c.lower() == rv_lower or c.lower().startswith(rv_lower + ".")]
            if prefix_matches:
                target_sub = sub_idx
                ch_expr = (
                    f"{prefix_matches[0]},{prefix_matches[0]},{prefix_matches[0]}"
                    if len(prefix_matches) == 1
                    else ",".join(prefix_matches[:3])
                )
                break

        if ch_expr is None:
            raise ValueError(
                f"RenderVar '{render_var}' not found in rendered EXR channels: {channels}"
            )

        cmd = [oiiotool, exr_path]
        if target_sub is not None and len(subimages) > 1:
            cmd += ["--subimage", str(target_sub)]
        cmd += ["--ch", ch_expr]
        if rv_lower not in {"n", "p", "pz", "depth", "normal"}:
            cmd += ["--powc", "0.4545,0.4545,0.4545"]
        cmd += ["-d", "uint8", "-o", png_path]
        run_kw = {"capture_output": True, "text": True, "timeout": 60}
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            run_kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        res = subprocess.run(cmd, **run_kw)
        if res.returncode != 0 or not os.path.isfile(png_path):
            raise RuntimeError(
                f"hoiiotool AOV extraction failed (rc={res.returncode}, exists={os.path.isfile(png_path)}) "
                f"for '{render_var}': {(res.stderr or res.stdout)[-400:]}"
            )
        return channels

    def _prepare_solaris_preview(
        self,
        lop_path,
        camera_path=None,
        width=768,
        height=None,
        samples=20,
        engine="cpu",
        render_var=None,
        recook_lops=None,
        output_path=None,
        keep_file=False,
        timeout_s=180.0,
    ):
        """Main-thread step: cook stage, resolve camera/settings, and export preview.usdc."""
        t0 = time.perf_counter()
        if int(width) < 16:
            raise ValueError("width must be at least 16 pixels")
        res_w = int(width)
        res_h = int(height) if height is not None else max(16, int(round(res_w * 9.0 / 16.0)))
        eng = (engine or "auto").strip().lower()
        if eng == "auto":
            profile = detect_hardware_profile(hou_module=hou)
            eng = (profile.get("budget_gui_active") or {}).get("recommended_karma_engine", "cpu")
        renderer_delegate = "BRAY_HdKarmaXPU" if eng in {"xpu", "gpu"} else "BRAY_HdKarma"

        stage_node, _ = self._resolve_solaris_stage_node(lop_path)
        mode = self._safe_call(hou, "updateModeSetting")
        try:
            for extra_path in (recook_lops or []):
                extra = hou.node(extra_path)
                if not extra:
                    raise ValueError(f"recook_lops entry not found: {extra_path}")
                extra.cook(force=True)
            stage_node.cook(force=True)
            stage = stage_node.stage()
            if stage is None:
                raise RuntimeError(f"Solaris stage unavailable on {stage_node.path()}")

            summary = self._collect_solaris_summary(stage)
            cam_prim = camera_path
            if not cam_prim:
                if summary["cameras"]:
                    cam_prim = summary["cameras"][0]
                else:
                    raise ValueError(
                        f"No camera prim found in Solaris stage {stage_node.path()}. Pass camera_path explicitly."
                    )

            tmp_dir = tempfile.mkdtemp(prefix="houdinilens_solaris_")
            tmp_usd = os.path.join(tmp_dir, "preview.usdc")
            stage.Export(tmp_usd)
        finally:
            if mode is not None and self._safe_call(hou, "updateModeSetting") != mode:
                hou.setUpdateMode(mode)

        frame_val = int(round(hou.frame())) if callable(getattr(hou, "frame", None)) else 1
        return {
            "t0": t0,
            "lop_path": stage_node.path(),
            "camera": cam_prim,
            "eng": eng,
            "renderer_delegate": renderer_delegate,
            "res_w": res_w,
            "res_h": res_h,
            "samples": int(samples),
            "render_var": render_var,
            "summary": summary,
            "tmp_dir": tmp_dir,
            "tmp_usd": tmp_usd,
            "output_path": output_path,
            "keep_file": bool(keep_file),
            "timeout_s": float(timeout_s),
            "frame": frame_val,
        }

    def _execute_prepared_solaris_preview(self, prepared, job_id=None, cancel_event=None):
        """Off-thread step: invoke husk and hoiiotool cleanly with process cancellation."""
        tmp_dir = prepared["tmp_dir"]
        tmp_usd = prepared["tmp_usd"]
        render_var = prepared["render_var"]
        want_aov = bool(render_var and render_var.strip().lower() not in {"beauty", "c", "rgba"})
        output_path = prepared["output_path"]
        final_png = output_path or os.path.join(tmp_dir, "preview.png")
        os.makedirs(os.path.dirname(os.path.abspath(final_png)), exist_ok=True)
        husk_out = os.path.join(tmp_dir, "preview.exr") if want_aov else final_png
        summary = prepared["summary"]
        renderer_delegate = prepared["renderer_delegate"]

        try:
            husk = self._find_houdini_bin("husk")
            cmd = [
                husk,
                "--renderer", renderer_delegate,
                "--pixel-samples", str(prepared["samples"]),
                "--disable-motionblur",
                "--res", str(prepared["res_w"]), str(prepared["res_h"]),
                "--frame", str(prepared["frame"]),
                "--frame-count", "1",
                "--camera", prepared["camera"],
                "--output", husk_out.replace("\\", "/"),
            ]
            if summary.get("render_settings"):
                cmd += ["--settings", summary["render_settings"][0]]
            cmd.append(tmp_usd.replace("\\", "/"))

            rc, stdout, stderr, cancelled = self.bg_runner.run_subprocess(
                cmd,
                job_id=job_id,
                cancel_event=cancel_event,
                timeout=prepared["timeout_s"],
            )
            if cancelled:
                return failure(
                    "job_cancelled",
                    "Solaris Karma preview render was cancelled.",
                    origin="houdini.render_solaris_preview",
                    retryable=False,
                )
            if rc != 0 or not os.path.isfile(husk_out):
                return failure(
                    "solaris_render_failed",
                    f"Karma husk exited with code {rc}.",
                    origin="houdini.render_solaris_preview",
                    details={
                        "lop_path": prepared["lop_path"],
                        "camera": prepared["camera"],
                        "renderer": renderer_delegate,
                        "stderr_tail": (stderr or "")[-800:],
                        "stdout_tail": (stdout or "")[-400:],
                    },
                    suggestion="Check camera_path, material bindings, and Solaris stage warnings with inspect_solaris_stage.",
                )

            exr_channels = None
            if want_aov:
                exr_channels = self._extract_exr_aov_to_png(husk_out, render_var.strip(), final_png)

            cleanup_png = (output_path is None) and (not prepared["keep_file"])
            result = self._process_rendered_image(final_png, camera_path=None, cleanup=cleanup_png)
            if result.get("status") == "error":
                return result
            result.update({
                "lop_path": prepared["lop_path"],
                "camera": prepared["camera"],
                "engine": prepared["eng"],
                "renderer": renderer_delegate,
                "samples": prepared["samples"],
                "resolution": [prepared["res_w"], prepared["res_h"]],
                "render_var": render_var or "Beauty",
                "available_render_vars": [rv["name"] for rv in summary.get("render_vars", [])],
                "elapsed_s": round(time.perf_counter() - prepared["t0"], 2),
            })
            if exr_channels is not None:
                result["exr_channels"] = exr_channels
            return result
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def handle_render_solaris_preview(
        self,
        lop_path,
        camera_path=None,
        width=768,
        height=None,
        samples=20,
        engine="cpu",
        render_var=None,
        recook_lops=None,
        output_path=None,
        keep_file=False,
        timeout_s=180.0,
    ):
        """Synchronously render a Solaris/Karma preview (preserving Manual update mode)."""
        prepared = self._prepare_solaris_preview(
            lop_path=lop_path,
            camera_path=camera_path,
            width=width,
            height=height,
            samples=samples,
            engine=engine,
            render_var=render_var,
            recook_lops=recook_lops,
            output_path=output_path,
            keep_file=keep_file,
            timeout_s=timeout_s,
        )
        return self._execute_prepared_solaris_preview(prepared)

    def handle_render_turntable(
        self,
        views=6,
        elevation=-20.0,
        render_path=None,
        render_engine="opengl",
        karma_engine="auto",
        target_paths=None,
        resolution=None,
        image_format="png",
    ):
        """Render a multi-angle turntable and optionally compose a contact sheet."""
        if not render_path:
            render_path = tempfile.gettempdir()
        res = tuple(int(v) for v in resolution) if resolution else (512, 512)
        items = render_turntable(
            views=views,
            elevation=elevation,
            render_path=render_path,
            render_engine=render_engine,
            karma_engine=karma_engine,
            target_paths=target_paths,
            resolution=res,
            image_format=image_format,
        )
        if not items:
            return failure(
                "turntable_empty",
                "No renderable geometry was found for turntable capture.",
                origin="houdini.render_turntable",
            )
        results = []
        for item in items:
            processed = self._process_rendered_image(item["filepath"], item["camera_path"], view_name=f"yaw_{int(round(item['yaw']))}")
            processed["yaw"] = item["yaw"]
            results.append(processed)
        return {"status": "success", "views": results, "view_count": len(results)}

    def compare_renders(
        self,
        image_a_path,
        image_b_path,
        diff_output_path=None,
        threshold=0.05,
        include_base64=True,
    ):
        """Compare two rendered images and return metrics + diff heatmap PNG."""
        return _compare_images(
            image_a_path,
            image_b_path,
            diff_output_path=diff_output_path,
            threshold=float(threshold),
            include_base64=bool(include_base64),
        )

    def compose_contact_sheet(
        self,
        image_entries,
        columns=2,
        tile_width=384,
        tile_height=384,
        output_path=None,
        include_base64=True,
    ):
        """Composite multiple images or variant thumbnails into one labeled PNG."""
        return _compose_contact_sheet(
            image_entries,
            columns=int(columns),
            tile_width=int(tile_width),
            tile_height=int(tile_height),
            output_path=output_path,
            include_base64=bool(include_base64),
        )

    def navigate_ui(
        self,
        network_path=None,
        select_paths=None,
        frame_target=None,
        shading_mode=None,
    ):
        """Focus the Houdini UI (Network Editor, selection, Scene Viewer framing)."""
        actions = []
        if not getattr(hou, "isUIAvailable", lambda: False)():
            return {
                "ui_available": False,
                "actions": [],
                "message": "Interactive Houdini UI is unavailable in this headless session.",
            }
        if network_path:
            net_node = hou.node(network_path)
            if net_node is None:
                raise ValueError(f"Network path not found: {network_path}")
            net_type = getattr(getattr(hou, "paneTabType", None), "NetworkEditor", None)
            if net_type is not None:
                for pane in hou.ui.paneTabs():
                    if pane.type() == net_type:
                        pane.setPwd(net_node)
                        actions.append(f"network_editor:{net_node.path()}")
                        break
        if select_paths is not None:
            hou.clearAllSelected()
            selected = []
            for p in select_paths:
                node = hou.node(p)
                if node is None:
                    raise ValueError(f"Selection target not found: {p}")
                node.setSelected(True)
                selected.append(node.path())
            actions.append(f"selected:{len(selected)}")
        if frame_target is not None:
            viewer = hou.ui.paneTabOfType(hou.paneTabType.SceneViewer)
            if viewer is not None:
                vp = viewer.curViewport()
                if vp is not None:
                    vp.frameSelected() if select_paths else vp.frameAll()
                    actions.append("framed_viewport")
        if shading_mode:
            viewer = hou.ui.paneTabOfType(hou.paneTabType.SceneViewer)
            if viewer is not None:
                vp = viewer.curViewport()
                if vp is not None and hasattr(hou, "glShadingType"):
                    mode_obj = getattr(hou.glShadingType, shading_mode, None)
                    if mode_obj is not None:
                        vp.settings().setShadedMode(mode_obj)
                        actions.append(f"shading:{shading_mode}")
        return {"ui_available": True, "actions": actions}

    def manage_scene(
        self,
        action="info",
        filepath=None,
        ignore_unsaved=False,
        output_subdir=None,
        force_reload=False,
    ):
        """Manage HIP file info, safe save, incremental ``_v###`` versioning, load, and output folders."""
        act = str(action or "info").strip().lower()
        hip_file = hou.hipFile
        current_path = str(hip_file.name() or "")
        if act == "info":
            return {
                "action": "info",
                "filepath": current_path,
                "name": os.path.basename(current_path) if current_path else "Untitled",
                "has_unsaved_changes": bool(self._safe_call(hip_file, "hasUnsavedChanges", False)),
                "frame": self._safe_call(hou, "frame"),
                "fps": self._safe_call(hou, "fps"),
            }
        if act == "save":
            target = filepath or current_path
            if not target:
                raise ValueError("Specify filepath for saving an untitled HIP scene")
            hip_file.save(file_name=target)
            self._register_in_registry()
            return {"action": "save", "filepath": target, "saved": True, "saved_in_live_gui": True}
        if act == "save_incremental":
            if not current_path or current_path.lower() == "untitled.hip":
                raise ValueError("Cannot incrementally version an untitled HIP; use action='save' with filepath first")
            directory, filename = os.path.split(current_path)
            stem, ext = os.path.splitext(filename)
            ext = ext or ".hip"
            match = re.match(r"^(.*?)_v(\d+)$", stem)
            base_stem = match.group(1) if match else stem
            next_ver = (int(match.group(2)) + 1) if match else 1
            while True:
                candidate = os.path.join(directory, f"{base_stem}_v{next_ver:03d}{ext}")
                if not os.path.exists(candidate):
                    break
                next_ver += 1
            hip_file.save(file_name=candidate)
            self._register_in_registry()
            return {
                "action": "save_incremental",
                "previous_filepath": current_path,
                "filepath": candidate,
                "version": next_ver,
                "saved": True,
                "saved_in_live_gui": True,
            }
        if act == "load":
            if not filepath:
                raise ValueError("filepath is required for action='load'")
            if current_path and os.path.abspath(str(filepath)) == os.path.abspath(current_path) and not bool(force_reload):
                return {
                    "action": "load",
                    "filepath": current_path,
                    "loaded": False,
                    "already_open_in_gui": True,
                    "has_unsaved_changes": bool(self._safe_call(hip_file, "hasUnsavedChanges", False)),
                    "note": "Scene is already open in the latched Houdini GUI session; skipped disk reload to preserve live GUI state.",
                }
            if not os.path.isfile(filepath):
                raise FileNotFoundError(f"HIP file not found: {filepath}")
            has_unsaved = bool(self._safe_call(hip_file, "hasUnsavedChanges", False))
            if has_unsaved and not ignore_unsaved:
                raise RuntimeError(
                    "Current HIP has unsaved changes. Save first or pass ignore_unsaved=True."
                )
            hip_file.load(file_name=filepath, suppress_save_prompt=True, ignore_load_warnings=True)
            self._register_in_registry()
            return {"action": "load", "filepath": filepath, "loaded": True}
        if act == "allocate_output_dir":
            base_dir = os.path.dirname(current_path) if (current_path and os.path.isabs(current_path)) else tempfile.gettempdir()
            raw_sub = str(output_subdir or "houdinilens_out")
            sub = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_sub).strip("_") or "houdinilens_out"
            run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            out_dir = os.path.join(base_dir, "houdinilens_outputs", sub, run_id)
            os.makedirs(out_dir, exist_ok=True)
            return {"action": "allocate_output_dir", "output_dir": out_dir, "run_id": run_id}
        raise ValueError(
            f"Unsupported manage_scene action '{action}'. "
            "Expected one of: info, save, save_incremental, load, allocate_output_dir."
        )

    def capture_viewport_screenshot(
        self,
        output_dir=None,
        width=960,
        height=540,
        beauty_pass=False,
    ):
        """Capture the active Houdini Scene View without changing the scene.

        This uses a one-frame flipbook of the active viewport, so it records the
        artist's actual framing and, by default, selection/highlight overlays.
        It is intended as a compact visual checkpoint after scene edits.
        """
        if not hou.isUIAvailable():
            raise RuntimeError("Viewport capture requires an interactive Houdini UI session.")
        if width < 2 or height < 2:
            raise ValueError("width and height must both be at least 2 pixels")

        scene_viewer = hou.ui.paneTabOfType(hou.paneTabType.SceneViewer)
        if scene_viewer is None:
            raise RuntimeError("No Scene View pane is available for viewport capture.")

        viewport = scene_viewer.curViewport()
        if viewport is None:
            raise RuntimeError("No active geometry viewport is available for capture.")

        capture_dir = output_dir or tempfile.gettempdir()
        os.makedirs(capture_dir, exist_ok=True)
        frame = int(round(hou.frame()))
        output_pattern = os.path.join(
            capture_dir,
            f"houdinilens_viewport_{uuid.uuid4().hex}_$F4.png",
        )

        settings = scene_viewer.flipbookSettings().stash()
        settings.outputToMPlay(False)
        settings.output(output_pattern)
        settings.frameRange((frame, frame))
        settings.useResolution(True)
        settings.resolution((int(width), int(height)))
        settings.beautyPassOnly(bool(beauty_pass))

        scene_viewer.flipbook(viewport, settings)
        output_path = hou.expandStringAtFrame(output_pattern, frame)
        if not os.path.exists(output_path):
            raise RuntimeError(f"Viewport capture did not produce an image: {output_path}")

        result = self._process_rendered_image(
            output_path,
            camera_path=None,
            cleanup=True,
        )
        result.update({
            "resolution": [int(width), int(height)],
            "viewport": viewport.name(),
            "frame": frame,
            "beauty_pass": bool(beauty_pass),
        })
        return result

    # -------------------------------------------------------------------------
    # Existing Placeholder asset library methods
    # -------------------------------------------------------------------------
    def get_asset_categories(self):
        """Placeholder for an asset library feature (e.g., Poly Haven)."""
        return {"error": "get_asset_categories not implemented"}

    def search_assets(self):
        """Placeholder for asset search logic."""
        return {"error": "search_assets not implemented"}

    def import_asset(self):
        """Placeholder for asset import logic."""
        return {"error": "import_asset not implemented"}
