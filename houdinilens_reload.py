"""Transfer bounded, session-local records across a safe bridge reload."""

from collections import OrderedDict


def transfer_reload_state(old_server, replacement):
    """Preserve retry/status records while leaving runtime resources fresh.

    The caller must stop ``old_server`` first and must reject reload while it
    has queued or running jobs. Only completed job snapshots are copied.
    Locks, sockets, timers, active job IDs, and queue state stay on the new
    server instance.
    """
    if old_server is None:
        return

    ledger = getattr(old_server, "operation_ledger", None)
    if ledger is not None:
        replacement.operation_ledger = OrderedDict(ledger)
    history = getattr(old_server, "operation_history", None)
    if history is not None:
        replacement.operation_history = dict(history)
    if hasattr(old_server, "operation_bytes"):
        replacement.operation_bytes = old_server.operation_bytes

    records = getattr(old_server, "_graph_patch_records", None)
    if records is not None:
        replacement._graph_patch_records = OrderedDict(records)
    keys = getattr(old_server, "_graph_patch_keys", None)
    if keys is not None:
        replacement._graph_patch_keys = OrderedDict(keys)
    expired_bits = getattr(old_server, "_graph_expired_idempotency_bits", None)
    if expired_bits is not None:
        replacement._graph_expired_idempotency_bits = bytearray(expired_bits)
    if hasattr(old_server, "_graph_session_token"):
        replacement._graph_session_token = old_server._graph_session_token
    if hasattr(old_server, "_session_id"):
        replacement._session_id = old_server._session_id
    if hasattr(old_server, "_session_kind"):
        replacement._session_kind = old_server._session_kind
    if hasattr(old_server, "_protected_manifests"):
        replacement._protected_manifests = dict(old_server._protected_manifests)
    if hasattr(old_server, "_live_events"):
        from collections import deque
        maxlen = getattr(old_server._live_events, "maxlen", 500)
        replacement._live_events = deque(old_server._live_events, maxlen=maxlen)
    if hasattr(old_server, "_live_event_cursor"):
        replacement._live_event_cursor = int(old_server._live_event_cursor)

    old_jobs = getattr(old_server, "jobs", None)
    if old_jobs is not None:
        replacement.jobs = {
            job_id: dict(job)
            for job_id, job in old_jobs.items()
            if isinstance(job, dict)
            and job.get("state") in {"completed", "failed", "cancelled"}
        }
