"""Hybrid Dual-Engine execution: background subprocess runner, headless selector
event loop, and warm ``hython`` worker pool for HoudiniLens v2.0.

Allows HoudiniLens to:
- Execute heavy ``husk``, ``hoiiotool``, download, and worker RPC tasks off
  Houdini's main Qt UI thread with real process-level cancellation.
- Run headless ``hython`` worker servers without Qt via ``selectors`` (<1ms
  command dispatch latency).
- Maintain a bounded pool of warm ``hython`` workers (sized by
  ``houdinilens_hardware.compute_worker_budget``) for parallel variant sweeps
  and clean-room HDA verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import selectors
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .houdinilens_contracts import failure, normalize_response, success
    from .houdinilens_hardware import compute_worker_budget, detect_hardware_profile
    from .houdinilens_sessions import SessionRegistry
    from .houdinilens_transport import JsonStreamDecoder, encode_frame
except ImportError:
    from houdinilens_contracts import failure, normalize_response, success
    from houdinilens_hardware import compute_worker_budget, detect_hardware_profile
    from houdinilens_sessions import SessionRegistry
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
    raise RuntimeError("Could not reserve a free loopback port pair for worker")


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
    """Send one framed TCP command to a HoudiniLens server and return the envelope."""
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
                    "worker_task_cancelled",
                    f"Worker RPC {cmd_type} was cancelled.",
                    origin="houdini.worker.rpc",
                    details={"request_id": rid},
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return failure(
                    "worker_timeout",
                    f"Worker RPC {cmd_type} timed out after {timeout:.1f}s.",
                    origin="houdini.worker.rpc",
                    details={"request_id": rid, "outcome_unknown": True},
                )
            sock.settimeout(min(0.25, remaining))
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                return failure(
                    "worker_disconnected",
                    f"Worker closed connection before replying to {cmd_type}.",
                    origin="houdini.worker.rpc",
                    details={"request_id": rid},
                )
            messages = decoder.feed(chunk)
            if messages:
                return normalize_response(messages[0], origin=f"worker.{cmd_type}")
    except (OSError, ValueError, UnicodeError) as exc:
        return failure(
            "worker_transport_error",
            f"Worker RPC {cmd_type} failed: {exc}",
            origin="houdini.worker.rpc",
            details={"request_id": rid},
        )
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class BackgroundSubprocessRunner:
    """Off-thread executor for subprocesses (``husk``, ``hoiiotool``) and I/O tasks.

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


class HeadlessServerRunner:
    """Qt-free ``selectors`` event loop hosting a ``HoudiniMCPServer`` instance.

    Replaces Qt's 100ms polling timer inside headless ``hython`` workers with
    kernel-level socket readiness wakeup (<1ms latency).
    """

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
                # Keep selector synchronized with accepted/closed clients.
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
            name="HoudiniLensHeadlessLoop",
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


@dataclass
class _WorkerHandle:
    worker_id: str
    host: str
    port: int
    status_port: int
    pid: Optional[int]
    threads: int
    process: Optional[subprocess.Popen] = None
    stopper: Optional[Callable[[], None]] = None
    busy: bool = False
    started_at: float = field(default_factory=time.time)
    completed_tasks: int = 0
    failed_tasks: int = 0

    def is_alive(self) -> bool:
        if self.process is not None:
            return self.process.poll() is None
        return self.stopper is not None


class HythonWorkerPool:
    """Pool of warm background ``hython`` worker processes for parallel execution.

    Each worker listens on its own loopback port pair ``(port, port + 1)`` so
    tasks skip the 3–12s cold-start penalty of one-shot ``hython`` scripts.
    Pass ``worker_spawner`` in tests to run deterministic in-process or mock
    workers without needing a real Houdini installation.
    """

    def __init__(
        self,
        *,
        hardware_profile: Optional[Dict[str, Any]] = None,
        gui_active: bool = True,
        registry: Optional[SessionRegistry] = None,
        worker_spawner: Optional[Callable[[str, int, int], _WorkerHandle]] = None,
        hython_path: Optional[str] = None,
        startup_timeout: float = 45.0,
    ):
        self._profile = hardware_profile or detect_hardware_profile()
        self._gui_active = bool(gui_active)
        self._budget = compute_worker_budget(self._profile, gui_active=self._gui_active)
        self._registry = registry or SessionRegistry()
        self._worker_spawner = worker_spawner
        self._hython_path = hython_path or (self._profile.get("houdini_binaries") or {}).get("hython")
        self._startup_timeout = float(startup_timeout)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._workers: List[_WorkerHandle] = []
        self._repo_root = os.path.dirname(os.path.abspath(__file__))

    def _default_spawn(self, worker_id: str, port: int, threads: int) -> _WorkerHandle:
        if not self._hython_path:
            raise RuntimeError(
                "No hython executable found. Set HFS or ensure hython is on PATH, "
                "or provide a custom worker_spawner."
            )
        env = dict(os.environ)
        env["HOUDINI_MAXTHREADS"] = str(max(1, int(threads)))
        env["HOUDINILENS_SESSION_KIND"] = "headless_worker"
        env["HOUDINILENS_SESSION_ID"] = worker_id
        parent_dir = os.path.dirname(self._repo_root)
        py_path_entries = [self._repo_root, parent_dir]
        if env.get("PYTHONPATH"):
            py_path_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_path_entries)
        worker_script = os.path.abspath(__file__)
        cmd = [
            self._hython_path,
            worker_script,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--kind", "headless_worker",
            "--session-id", worker_id,
        ]
        kwargs: Dict[str, Any] = {
            "env": env,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(cmd, **kwargs)
        self._wait_for_port("127.0.0.1", port, proc, self._startup_timeout)
        return _WorkerHandle(
            worker_id=worker_id,
            host="127.0.0.1",
            port=port,
            status_port=port + 1,
            pid=proc.pid,
            threads=threads,
            process=proc,
        )

    @staticmethod
    def _wait_for_port(
        host: str,
        port: int,
        proc: subprocess.Popen,
        timeout: float,
    ) -> None:
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr = ""
                try:
                    stderr = proc.stderr.read() if proc.stderr else ""
                except Exception:
                    pass
                raise RuntimeError(f"Worker exited during startup (rc={proc.returncode}): {stderr[-400:]}")
            try:
                with socket.create_connection((host, port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.05)
        BackgroundSubprocessRunner._terminate_proc(proc)
        raise RuntimeError(f"Worker did not start listening on {host}:{port} within {timeout:.1f}s")

    def _spawn_one(self) -> _WorkerHandle:
        worker_id = f"worker-{uuid.uuid4().hex[:8]}"
        port, _ = _reserve_port_pair("127.0.0.1")
        threads = int(self._budget.get("recommended_threads_per_worker") or 2)
        if self._worker_spawner is not None:
            handle = self._worker_spawner(worker_id, port, threads)
        else:
            handle = self._default_spawn(worker_id, port, threads)
        return handle

    @staticmethod
    def _stop_handle(handle: _WorkerHandle) -> None:
        if handle.stopper is not None:
            try:
                handle.stopper()
            except Exception:
                pass
            handle.stopper = None
        if handle.process is not None:
            BackgroundSubprocessRunner._terminate_proc(handle.process)

    def _prune_dead_locked(self) -> None:
        alive = []
        for worker in self._workers:
            if worker.is_alive():
                alive.append(worker)
            else:
                self._registry.unregister_session(worker.worker_id)
        self._workers = alive

    def status(self) -> Dict[str, Any]:
        with self._lock:
            self._prune_dead_locked()
            items = [
                {
                    "worker_id": w.worker_id,
                    "host": w.host,
                    "port": w.port,
                    "status_port": w.status_port,
                    "pid": w.pid,
                    "threads": w.threads,
                    "busy": w.busy,
                    "alive": w.is_alive(),
                    "completed_tasks": w.completed_tasks,
                    "failed_tasks": w.failed_tasks,
                }
                for w in self._workers
            ]
            return {
                "worker_count": len(items),
                "idle_count": sum(1 for w in items if not w["busy"]),
                "busy_count": sum(1 for w in items if w["busy"]),
                "hython_available": bool(self._hython_path or self._worker_spawner is not None),
                "hython_path": self._hython_path,
                "budget": dict(self._budget),
                "workers": items,
            }

    def scale(self, target_count: int) -> Dict[str, Any]:
        target = int(target_count)
        if target < 0:
            raise ValueError("target_count must be zero or greater")
        max_allowed = max(1, int(self._budget.get("recommended_hython_workers") or 1) * 2)
        if self._worker_spawner is None and target > max_allowed:
            raise ValueError(
                f"Requested {target} workers exceeds safe hardware cap ({max_allowed})."
            )
        to_stop: List[_WorkerHandle] = []
        with self._lock:
            self._prune_dead_locked()
            if len(self._workers) > target:
                excess = len(self._workers) - target
                for worker in list(reversed(self._workers)):
                    if excess <= 0:
                        break
                    if not worker.busy:
                        self._workers.remove(worker)
                        to_stop.append(worker)
                        excess -= 1
            needed = max(0, target - len(self._workers))

        for handle in to_stop:
            self._stop_handle(handle)
            self._registry.unregister_session(handle.worker_id)

        spawned: List[_WorkerHandle] = []
        try:
            for _ in range(needed):
                spawned.append(self._spawn_one())
        except Exception:
            for handle in spawned:
                self._stop_handle(handle)
            raise

        with self._cond:
            self._workers.extend(spawned)
            self._cond.notify_all()
        return self.status()

    def shutdown(self) -> None:
        with self._cond:
            workers = list(self._workers)
            self._workers.clear()
            self._cond.notify_all()
        for worker in workers:
            self._stop_handle(worker)
            self._registry.unregister_session(worker.worker_id)

    def _borrow_worker(self, timeout: float, cancel_event: Optional[threading.Event]) -> _WorkerHandle:
        deadline = time.monotonic() + float(timeout)
        with self._cond:
            self._prune_dead_locked()
            if not self._workers:
                # Lazily spawn one warm worker on demand when pool is empty.
                self._cond.release()
                try:
                    fresh = self._spawn_one()
                finally:
                    self._cond.acquire()
                self._workers.append(fresh)
                self._cond.notify_all()

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Cancelled while waiting for an idle worker")
                self._prune_dead_locked()
                for worker in self._workers:
                    if not worker.busy and worker.is_alive():
                        worker.busy = True
                        return worker
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for an idle hython worker")
                self._cond.wait(timeout=min(0.25, remaining))

    def _execute_on_borrowed_worker(
        self,
        worker: _WorkerHandle,
        cmd_type: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 120.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        """Run one RPC against an already-borrowed worker handle and report crash state."""
        needs_respawn = False
        try:
            response = send_framed_rpc(
                worker.host,
                worker.port,
                cmd_type,
                params or {},
                timeout=timeout,
                cancel_event=cancel_event,
            )
            if response.get("status") == "error":
                code = (response.get("error") or {}).get("code")
                if code in {"worker_disconnected", "worker_timeout", "worker_task_cancelled"}:
                    needs_respawn = True
                    worker.failed_tasks += 1
                else:
                    worker.completed_tasks += 1
            else:
                worker.completed_tasks += 1
            if isinstance(response, dict):
                response.setdefault("worker_id", worker.worker_id)
            return response, needs_respawn
        except Exception:
            worker.failed_tasks += 1
            raise

    def _release_borrowed_worker(
        self,
        worker: _WorkerHandle,
        *,
        needs_respawn: bool = False,
        respawn_on_crash: bool = True,
    ) -> None:
        """Return a borrowed worker to the idle pool or respawn it after a crash/timeout."""
        if needs_respawn:
            self._stop_handle(worker)
            self._registry.unregister_session(worker.worker_id)
            replacement: Optional[_WorkerHandle] = None
            if respawn_on_crash:
                try:
                    replacement = self._spawn_one()
                except Exception:
                    replacement = None
            with self._cond:
                if worker in self._workers:
                    self._workers.remove(worker)
                if replacement is not None:
                    self._workers.append(replacement)
                self._cond.notify_all()
        else:
            with self._cond:
                worker.busy = False
                self._cond.notify_all()

    def execute_task(
        self,
        cmd_type: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 120.0,
        cancel_event: Optional[threading.Event] = None,
        respawn_on_crash: bool = True,
    ) -> Dict[str, Any]:
        """Execute a single command on an idle warm worker, respawning if crashed."""
        worker = self._borrow_worker(timeout=timeout, cancel_event=cancel_event)
        needs_respawn = False
        try:
            response, needs_respawn = self._execute_on_borrowed_worker(
                worker,
                cmd_type,
                params,
                timeout=timeout,
                cancel_event=cancel_event,
            )
            return response
        except Exception:
            needs_respawn = True
            raise
        finally:
            self._release_borrowed_worker(
                worker,
                needs_respawn=needs_respawn,
                respawn_on_crash=respawn_on_crash,
            )

    def sweep_variants(
        self,
        base_setup: Dict[str, Any],
        variants: List[Dict[str, Any]],
        *,
        max_concurrency: Optional[int] = None,
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        """Evaluate multiple parameter/seed variants in parallel across warm workers.

        Each variant pins one warm worker handle for its entire load -> patch ->
        set_parameters -> validate -> capture lifecycle so concurrent variants
        never mix state across workers.
        """
        if not isinstance(variants, list) or not variants:
            raise ValueError("variants must be a non-empty list")

        recommended = max(1, int(self._budget.get("recommended_hython_workers") or 1))
        desired = min(
            len(variants),
            max(1, int(max_concurrency if max_concurrency is not None else recommended)),
        )
        current_count = self.status()["worker_count"]
        if current_count < desired:
            self.scale(desired)

        t0 = time.perf_counter()

        def _run_one(index: int, variant: Dict[str, Any]) -> Dict[str, Any]:
            label = str(variant.get("label") or f"variant_{index:02d}")
            vt0 = time.perf_counter()
            hip_file = variant.get("hip_file") or base_setup.get("hip_file")
            target_node = variant.get("target_node") or base_setup.get("target_node")
            expectations = variant.get("expectations", base_setup.get("expectations"))
            include_geo = bool(base_setup.get("include_geometry_summary", True))

            result_entry: Dict[str, Any] = {
                "index": index,
                "label": label,
                "parameters": variant.get("parameters") or {},
                "verdict": "pass",
                "validation": None,
                "geometry_summary": None,
                "preview": None,
                "error": None,
            }

            worker = self._borrow_worker(timeout=timeout, cancel_event=None)
            needs_respawn = False
            result_entry["worker_id"] = worker.worker_id
            try:
                if hip_file:
                    load_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        "manage_scene",
                        {"action": "load", "filepath": hip_file, "ignore_unsaved": True},
                        timeout=timeout,
                    )
                    if load_resp.get("status") == "error":
                        result_entry["verdict"] = "error"
                        result_entry["error"] = load_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        return result_entry

                ops = variant.get("operations") or base_setup.get("operations_template")
                scope_path = variant.get("scope_path") or base_setup.get("scope_path")
                if ops and scope_path:
                    rev_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        "get_graph_revision",
                        {"path": scope_path},
                        timeout=timeout,
                    )
                    if needs_respawn:
                        result_entry["verdict"] = "error"
                        result_entry["error"] = rev_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        return result_entry
                    rev = (rev_resp.get("result") or {}).get("revision") if rev_resp.get("status") == "success" else None
                    patch_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        "apply_graph_patch",
                        {
                            "scope_path": scope_path,
                            "operations": ops,
                            "expected_revision": rev,
                            "idempotency_key": f"sweep-{uuid.uuid4().hex[:12]}-{index}",
                        },
                        timeout=timeout,
                    )
                    if patch_resp.get("status") == "error":
                        result_entry["verdict"] = "error" if needs_respawn else "fail"
                        result_entry["error"] = patch_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        return result_entry

                parm_edits = variant.get("parameters")
                if parm_edits and target_node:
                    edit_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        "set_parameters",
                        {"path": target_node, "parameters": parm_edits},
                        timeout=timeout,
                    )
                    if edit_resp.get("status") == "error":
                        result_entry["verdict"] = "error" if needs_respawn else "fail"
                        result_entry["error"] = edit_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        return result_entry

                if target_node:
                    val_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        "validate_node",
                        {
                            "path": target_node,
                            "expectations": expectations or {"no_errors": True, "require_geometry": True},
                            "force_cook": True,
                        },
                        timeout=timeout,
                    )
                    if val_resp.get("status") == "error":
                        result_entry["verdict"] = "error" if needs_respawn else "fail"
                        result_entry["error"] = val_resp.get("error")
                        if needs_respawn:
                            result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                            return result_entry
                    else:
                        val_data = val_resp.get("result") or {}
                        result_entry["validation"] = val_data
                        result_entry["verdict"] = val_data.get("verdict") or (
                            "pass" if val_data.get("passed") is True else (
                                "fail" if val_data.get("passed") is False else "inconclusive"
                            )
                        )
                        if include_geo and val_data.get("geometry"):
                            geo = val_data["geometry"]
                            result_entry["geometry_summary"] = {
                                "topology": geo.get("topology"),
                                "bounds": geo.get("bounds"),
                            }

                capture_cmd = variant.get("capture_command") or base_setup.get("capture_command")
                if capture_cmd and not needs_respawn:
                    cap_params = dict(base_setup.get("capture_params") or {})
                    cap_params.update(variant.get("capture_params") or {})
                    cap_resp, needs_respawn = self._execute_on_borrowed_worker(
                        worker,
                        capture_cmd,
                        cap_params,
                        timeout=timeout,
                    )
                    if cap_resp.get("status") == "success":
                        result_entry["preview"] = cap_resp.get("result")
                    else:
                        result_entry["preview_error"] = cap_resp.get("error")
            except Exception:
                needs_respawn = True
                raise
            finally:
                self._release_borrowed_worker(
                    worker,
                    needs_respawn=needs_respawn,
                    respawn_on_crash=True,
                )

            result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
            return result_entry

        results: List[Dict[str, Any]] = [{}] * len(variants)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=desired,
            thread_name_prefix="HoudiniLensSweep",
        ) as pool:
            future_map = {
                pool.submit(_run_one, idx, variant): idx
                for idx, variant in enumerate(variants)
            }
            for future in concurrent.futures.as_completed(future_map):
                idx = future_map[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    results[idx] = {
                        "index": idx,
                        "label": str(variants[idx].get("label") or f"variant_{idx:02d}"),
                        "verdict": "error",
                        "error": {"code": "sweep_exception", "message": str(exc)},
                    }

        counts = {
            "pass": sum(1 for r in results if r.get("verdict") == "pass"),
            "fail": sum(1 for r in results if r.get("verdict") == "fail"),
            "inconclusive": sum(1 for r in results if r.get("verdict") == "inconclusive"),
            "error": sum(1 for r in results if r.get("verdict") == "error"),
        }
        return {
            "variant_count": len(results),
            "concurrency_used": desired,
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "summary": counts,
            "variants": results,
        }


def _cli_worker_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a headless HoudiniLens worker server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--kind", default="headless_worker", choices=["headless_primary", "headless_worker"])
    parser.add_argument("--session-id", default=None)
    args = parser.parse_args(argv)

    os.environ["HOUDINILENS_SESSION_KIND"] = args.kind
    if args.session_id:
        os.environ["HOUDINILENS_SESSION_ID"] = args.session_id
    os.environ["HOUDINILENS_PORT"] = str(args.port)

    try:
        from .server import HoudiniMCPServer
    except ImportError:
        repo_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_parent not in sys.path:
            sys.path.insert(0, repo_parent)
        from HoudiniLens.server import HoudiniMCPServer

    server = HoudiniMCPServer(host=args.host, port=args.port)
    runner = HeadlessServerRunner(server)
    runner.serve_forever()
    return 0


__all__ = [
    "BackgroundSubprocessRunner",
    "HeadlessServerRunner",
    "HythonWorkerPool",
    "send_framed_rpc",
    "_reserve_port_pair",
]


if __name__ == "__main__":
    raise SystemExit(_cli_worker_main())
