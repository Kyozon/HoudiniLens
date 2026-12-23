"""Background subprocess runner, framed loopback RPC helper, and test-only
socket loop driver for HoudiniLens v3.2.0 (live-GUI-only architecture).

HoudiniLens v3.2+ runs exclusively inside the artist's open interactive
Houdini GUI session. Headless ``hython`` servers and warm worker pools were
removed to prevent split-brain ``.hip`` file conflicts.

This module intentionally retains:
- ``BackgroundSubprocessRunner``: off-thread OS subprocess runner with real
  cancellation for ``husk`` / ``hoiiotool`` renders (never opens ``.hip`` files).
- ``send_framed_rpc``: framed loopback TCP RPC helper.
- ``SocketLoopServerRunner`` (aliased as ``HeadlessServerRunner`` strictly for
  Qt-less automated unit tests).
"""

from __future__ import annotations

import concurrent.futures
import os
import selectors
import socket
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .houdinilens_contracts import failure, normalize_response
    from .houdinilens_transport import JsonStreamDecoder, encode_frame
except ImportError:
    from houdinilens_contracts import failure, normalize_response
    from houdinilens_transport import JsonStreamDecoder, encode_frame


def _reserve_port_pair(host: str = "127.0.0.1", attempts: int = 100) -> Tuple[int, int]:
    """Reserve a free consecutive loopback TCP port pair ``(port, port + 1)``."""
    bind_host = "127.0.0.1" if host in {"localhost", ""} else host
    for _ in range(attempts):
        first = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            first.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            first.bind((bind_host, 0))
            port = int(first.getsockname()[1])
            second.bind((bind_host, port + 1))
            return port, port + 1
        except OSError:
            continue
        finally:
            first.close()
            second.close()
    raise RuntimeError("Could not reserve a free loopback port pair")


def send_framed_rpc(
    host: str,
    port: int,
    cmd_type: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    timeout: float = 120.0,
    request_id: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Send one framed TCP command to a live HoudiniLens server and return the envelope."""
    rid = request_id or str(uuid.uuid4())
    target_host = "127.0.0.1" if host in {"localhost", ""} else host
    deadline = time.monotonic() + float(timeout)
    sock: Optional[socket.socket] = None
    try:
        connect_timeout = max(0.2, min(5.0, deadline - time.monotonic()))
        sock = socket.create_connection((target_host, int(port)), timeout=connect_timeout)
        sock.sendall(encode_frame({"type": cmd_type, "params": params or {}, "request_id": rid}))
        decoder = JsonStreamDecoder()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return failure(
                    "task_cancelled",
                    f"RPC {cmd_type} was cancelled.",
                    origin="houdini.rpc",
                    details={"request_id": rid},
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return failure(
                    "rpc_timeout",
                    f"RPC {cmd_type} timed out after {timeout:.1f}s.",
                    origin="houdini.rpc",
                    details={"request_id": rid, "outcome_unknown": True},
                )
            sock.settimeout(min(0.25, remaining))
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                return failure(
                    "server_disconnected",
                    f"HoudiniLens closed connection before replying to {cmd_type}.",
                    origin="houdini.rpc",
                    details={"request_id": rid},
                )
            messages = decoder.feed(chunk)
            if messages:
                return normalize_response(messages[0], origin=f"houdini.{cmd_type}")
    except (OSError, ValueError, UnicodeError) as exc:
        return failure(
            "transport_error",
            f"RPC {cmd_type} failed: {exc}",
            origin="houdini.rpc",
            details={"request_id": rid},
        )
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class BackgroundSubprocessRunner:
    """Off-thread executor for external subprocesses (``husk``, ``hoiiotool``) and I/O tasks.

    Tracks live ``Popen`` handles by ``job_id`` so ``cancel(job_id)`` performs
    real OS process termination instead of waiting for completion.
    """

    def __init__(self, max_workers: int = 4):
        self._max_workers = max(1, int(max_workers))
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="HoudiniLensBG",
        )
        self._lock = threading.RLock()
        self._processes: Dict[str, subprocess.Popen] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, concurrent.futures.Future] = {}

    def submit(
        self,
        job_id: str,
        fn: Callable[..., Any],
        *,
        on_complete: Optional[Callable[[bool, Any], None]] = None,
    ) -> concurrent.futures.Future:
        cancel_event = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_event

        def _wrapped() -> Any:
            try:
                result = fn(cancel_event, lambda proc: self.register_process(job_id, proc))
                if on_complete is not None:
                    on_complete(True, result)
                return result
            except Exception as exc:
                if on_complete is not None:
                    on_complete(False, exc)
                raise
            finally:
                with self._lock:
                    self._processes.pop(job_id, None)
                    self._cancel_events.pop(job_id, None)
                    self._futures.pop(job_id, None)

        future = self._executor.submit(_wrapped)
        with self._lock:
            self._futures[job_id] = future
        return future

    def register_process(self, job_id: str, proc: subprocess.Popen) -> None:
        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None and cancel_event.is_set():
                self._terminate_proc(proc)
                return
            self._processes[job_id] = proc

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            return bool(ev is not None and ev.is_set())

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.5)
            except (OSError, subprocess.SubprocessError):
                pass
        except OSError:
            pass

    def run_subprocess(
        self,
        cmd: List[str],
        *,
        job_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 180.0,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
    ) -> Tuple[int, str, str, bool]:
        """Run a subprocess with cancellation polling.

        Returns ``(returncode, stdout, stderr, was_cancelled)``.
        """
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "env": env,
            "cwd": cwd,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        standalone_cancel_reg = False
        standalone_proc_reg = False
        if job_id is not None and cancel_event is not None:
            with self._lock:
                if job_id not in self._cancel_events:
                    self._cancel_events[job_id] = cancel_event
                    standalone_cancel_reg = True
        proc = subprocess.Popen(cmd, **kwargs)
        if job_id is not None:
            with self._lock:
                standalone_proc_reg = job_id not in self._futures
            self.register_process(job_id, proc)
        deadline = time.monotonic() + float(timeout)
        try:
            while True:
                if (cancel_event is not None and cancel_event.is_set()) or (
                    job_id is not None and self.is_cancelled(job_id)
                ):
                    self._terminate_proc(proc)
                    out, err = proc.communicate()
                    return -1, out or "", err or "", True
                if time.monotonic() >= deadline:
                    self._terminate_proc(proc)
                    out, err = proc.communicate()
                    raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
                try:
                    out, err = proc.communicate(timeout=0.1)
                    was_cancelled = bool(
                        (cancel_event is not None and cancel_event.is_set())
                        or (job_id is not None and self.is_cancelled(job_id))
                    )
                    if was_cancelled:
                        return -1, out or "", err or "", True
                    return int(proc.returncode or 0), out or "", err or "", False
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if job_id is not None and (standalone_cancel_reg or standalone_proc_reg):
                with self._lock:
                    if standalone_proc_reg and job_id not in self._futures:
                        self._processes.pop(job_id, None)
                    if standalone_cancel_reg and job_id not in self._futures:
                        self._cancel_events.pop(job_id, None)

    def cancel(self, job_id: str) -> bool:
        """Signal cancellation and terminate any tracked subprocess for ``job_id``."""
        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            proc = self._processes.get(job_id)
            future = self._futures.get(job_id)
            if cancel_event is None and proc is None and future is None:
                return False
            if cancel_event is not None:
                cancel_event.set()
        if proc is not None:
            self._terminate_proc(proc)
        if future is not None and not future.done():
            future.cancel()
        return True

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
            procs = list(self._processes.values())
        for proc in procs:
            self._terminate_proc(proc)
        self._executor.shutdown(wait=wait, cancel_futures=True)


class SocketLoopServerRunner:
    """Lightweight Qt-free ``selectors`` socket driver for automated unit tests only."""

    def __init__(self, server: Any, poll_interval: float = 0.05):
        self.server = server
        self.poll_interval = max(0.005, float(poll_interval))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _start_sockets(self) -> None:
        srv = self.server
        srv.running = True
        srv.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.socket.bind((srv.host, srv.port))
        srv.socket.listen(srv.MAX_CLIENTS)
        srv.socket.setblocking(False)
        srv._start_status_server()
        if hasattr(srv, "_register_in_registry"):
            srv._register_in_registry()

    def serve_forever(self) -> None:
        srv = self.server
        if not srv.running or srv.socket is None:
            self._start_sockets()
        selector = selectors.DefaultSelector()
        try:
            selector.register(srv.socket, selectors.EVENT_READ, data="accept")
            tracked_clients: set[socket.socket] = set()
            while srv.running and not self._stop_event.is_set():
                current_clients = set(srv.clients.keys())
                for stale in tracked_clients - current_clients:
                    try:
                        selector.unregister(stale)
                    except (KeyError, ValueError, OSError):
                        pass
                for fresh in current_clients - tracked_clients:
                    try:
                        selector.register(fresh, selectors.EVENT_READ, data="client")
                    except (KeyError, ValueError, OSError):
                        pass
                tracked_clients = current_clients

                try:
                    events = selector.select(timeout=self.poll_interval)
                except OSError:
                    break
                if events or getattr(srv, "job_queue", None):
                    srv._process_server()
        finally:
            selector.close()
            if srv.running:
                srv.stop()

    def start_in_thread(self) -> threading.Thread:
        self._stop_event.clear()
        self._start_sockets()
        self._thread = threading.Thread(
            target=self.serve_forever,
            name="HoudiniLensTestSocketLoop",
            daemon=True,
        )
        self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop_event.set()
        self.server.running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.server.stop()


# Backward-compatible test-runner alias. Production headless servers are removed in v3.2.0.
HeadlessServerRunner = SocketLoopServerRunner


def _refuse_headless_cli() -> int:
    print(
        "ERROR: HoudiniLens v3.2+ runs exclusively inside your live interactive Houdini GUI session. "
        "Headless hython servers and worker pools have been removed to prevent split-brain .hip file conflicts. "
        "Open your scene in Houdini GUI with the HoudiniLens package installed (or run start_houdinilens_in_houdini.py).",
        file=sys.stderr,
    )
    return 2


__all__ = [
    "BackgroundSubprocessRunner",
    "SocketLoopServerRunner",
    "HeadlessServerRunner",
    "send_framed_rpc",
    "_reserve_port_pair",
]


if __name__ == "__main__":
    raise SystemExit(_refuse_headless_cli())
