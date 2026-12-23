"""Live Houdini GUI session discovery and registry for HoudiniLens v3.2.0.

Stores one atomic JSON record per active interactive Houdini GUI session under
``$HOUDINILENS_RUNTIME_DIR`` (defaulting to ``~/.houdinilens/sessions``).
Headless ``hython`` sessions are rejected and legacy non-GUI entries are
automatically pruned so MCP clients always latch onto the artist's open GUI.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_KIND_PRIORITY = {
    "gui": 0,
}


def get_runtime_dir() -> Path:
    """Return the session registry directory, creating it if needed."""
    env_dir = os.getenv("HOUDINILENS_RUNTIME_DIR")
    path = Path(env_dir) if env_dir else (Path.home() / ".houdinilens" / "sessions")
    path.mkdir(parents=True, exist_ok=True)
    return path


def pid_is_alive(pid: int) -> bool:
    """Cross-platform best-effort check for whether a PID is still running."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError as exc:
        if exc.errno == errno.EPERM:
            # Process exists but belongs to another user.
            return True
        return False


def _probe_tcp(host: str, port: int, timeout: float = 0.25) -> bool:
    target_host = "127.0.0.1" if host in {"localhost", "0.0.0.0", ""} else host
    try:
        with socket.create_connection((target_host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_epoch(value: Any) -> float:
    if not value:
        return 0.0
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return float(dt.timestamp())
    except Exception:
        return 0.0


def _safe_filename(session_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(session_id))
    return f"{cleaned or 'session'}.json"


class SessionRegistry:
    """File-backed atomic registry of active interactive Houdini GUI sessions."""

    def __init__(self, runtime_dir: Optional[os.PathLike[str] | str] = None):
        self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else None

    @property
    def runtime_dir(self) -> Path:
        if self._runtime_dir is not None:
            self._runtime_dir.mkdir(parents=True, exist_ok=True)
            return self._runtime_dir
        return get_runtime_dir()

    def _record_path(self, session_id: str) -> Path:
        return self.runtime_dir / _safe_filename(session_id)

    def _write_atomic(self, target: Path, payload: Dict[str, Any]) -> None:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".hl-session-",
            suffix=".tmp",
            dir=str(self.runtime_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def register_session(
        self,
        *,
        host: str = "localhost",
        port: int = 9877,
        status_port: Optional[int] = None,
        kind: str = "gui",
        session_id: Optional[str] = None,
        pid: Optional[int] = None,
        hip_file: str = "",
        houdini_version: Optional[str] = None,
        protocol_version: int = 6,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically register or overwrite a live Houdini GUI session entry."""
        if kind != "gui":
            raise ValueError(
                f"Unsupported session kind: {kind!r}. HoudiniLens v3.2+ supports only 'gui' sessions "
                "(headless hython support has been removed)."
            )
        sid = str(session_id or uuid.uuid4())
        now = _utc_now()
        record: Dict[str, Any] = {
            "session_id": sid,
            "host": str(host),
            "port": int(port),
            "status_port": int(status_port if status_port is not None else int(port) + 1),
            "kind": "gui",
            "pid": int(pid if pid is not None else os.getpid()),
            "hip_file": str(hip_file or ""),
            "houdini_version": houdini_version,
            "protocol_version": int(protocol_version),
            "started_at": now,
            "updated_at": now,
            "metadata": dict(metadata or {}),
        }
        self._write_atomic(self._record_path(sid), record)
        return dict(record)

    def update_session(self, session_id: str, **updates: Any) -> Optional[Dict[str, Any]]:
        """Merge updates into an existing GUI session record atomically."""
        if "kind" in updates and updates["kind"] != "gui":
            raise ValueError(
                f"Unsupported session kind: {updates['kind']!r}. HoudiniLens v3.2+ supports only 'gui' sessions."
            )
        path = self._record_path(session_id)
        if not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        for key, value in updates.items():
            if key == "metadata" and isinstance(value, dict):
                merged = dict(record.get("metadata") or {})
                merged.update(value)
                record["metadata"] = merged
            else:
                record[key] = value
        record["updated_at"] = _utc_now()
        self._write_atomic(path, record)
        return dict(record)

    def unregister_session(self, session_id: str) -> bool:
        """Remove a session record if present."""
        path = self._record_path(session_id)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False

    def list_sessions(
        self,
        *,
        prune_dead: bool = True,
        probe_live: bool = False,
        kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return active GUI sessions ordered by liveness, reachability, and most recent activity.

        Legacy non-``gui`` records (e.g., leftover v3.0/v3.1 headless ``hython``
        entries) are automatically pruned when ``prune_dead=True`` or skipped.
        """
        if kind is not None and kind != "gui":
            return []
        records: List[Dict[str, Any]] = []
        directory = self.runtime_dir
        for entry in list(directory.glob("*.json")):
            try:
                with open(entry, "r", encoding="utf-8") as handle:
                    record = json.load(handle)
            except (OSError, ValueError):
                if prune_dead:
                    try:
                        entry.unlink()
                    except OSError:
                        pass
                continue
            if not isinstance(record, dict) or not record.get("session_id"):
                continue

            if record.get("kind") != "gui":
                if prune_dead:
                    try:
                        entry.unlink()
                    except OSError:
                        pass
                continue

            pid = int(record.get("pid") or 0)
            alive = pid_is_alive(pid) if pid > 0 else False
            if not alive:
                if prune_dead:
                    try:
                        entry.unlink()
                    except OSError:
                        pass
                    continue
                record["alive"] = False
            else:
                record["alive"] = True

            if probe_live and alive:
                record["reachable"] = _probe_tcp(
                    str(record.get("host") or "localhost"),
                    int(record.get("port") or 9877),
                )
            records.append(record)

        records.sort(
            key=lambda item: (
                not bool(item.get("alive", True)),
                not bool(item.get("reachable", True)),
                -_parse_iso_epoch(item.get("updated_at") or item.get("started_at")),
                int(item.get("port") or 0),
            )
        )
        return records

    def resolve_session(
        self,
        session_id: Optional[str] = None,
        *,
        hip_file: Optional[str] = None,
        probe_live: bool = False,
        default_host: str = "localhost",
        default_port: int = 9877,
    ) -> Dict[str, Any]:
        """Resolve a live GUI session by ``session_id``, ``hip_file``, or most recently active window."""
        sessions = self.list_sessions(prune_dead=True, probe_live=probe_live)
        if session_id:
            for item in sessions:
                if item.get("session_id") == session_id:
                    return item
            raise ValueError(f"Live GUI session not found or no longer alive: {session_id}")
        if hip_file:
            target_abs = os.path.normcase(os.path.abspath(str(hip_file)))
            target_base = os.path.basename(str(hip_file)).lower()
            candidates = [s for s in sessions if s.get("reachable") is not False] if probe_live else sessions
            for item in candidates:
                item_hip = str(item.get("hip_file") or "")
                if item_hip and os.path.normcase(os.path.abspath(item_hip)) == target_abs:
                    return item
            for item in candidates:
                item_hip = str(item.get("hip_file") or "")
                if item_hip and os.path.basename(item_hip).lower() == target_base:
                    return item
            raise ValueError(f"No live Houdini GUI session has '{hip_file}' open.")
        if probe_live:
            reachable = [s for s in sessions if s.get("reachable") is not False]
            if reachable:
                return reachable[0]
        elif sessions:
            return sessions[0]
        return {
            "session_id": None,
            "host": default_host,
            "port": int(default_port),
            "status_port": int(default_port) + 1,
            "kind": "unregistered_default",
            "alive": None,
            "fallback": True,
            "resolved_at": time.time(),
        }


__all__ = [
    "SessionRegistry",
    "get_runtime_dir",
    "pid_is_alive",
]
