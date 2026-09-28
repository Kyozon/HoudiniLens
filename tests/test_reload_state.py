import pathlib
import sys
import unittest
from collections import OrderedDict, deque
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from houdinilens_reload import transfer_reload_state


class ReloadStateTests(unittest.TestCase):
    def test_preserves_dedup_graph_and_terminal_job_records_only(self):
        old = SimpleNamespace(
            operation_ledger=OrderedDict([("request", {"state": "completed", "response": {"ok": True}})]),
            operation_history={"request": "hash"},
            operation_bytes=42,
            _graph_patch_records=OrderedDict([("operation", {"state": "applied"})]),
            _graph_patch_keys=OrderedDict([("key", {"operation_id": "operation"})]),
            _graph_expired_idempotency_bits=bytearray(b"\x05"),
            _graph_session_token="session-token",
            jobs={
                "done": {"state": "completed", "result": {"image": "encoded"}},
                "failed": {"state": "failed", "error": {"message": "bad"}},
                "cancelled": {"state": "cancelled"},
                "queued": {"state": "queued"},
                "running": {"state": "running"},
            },
        )
        replacement = SimpleNamespace(
            operation_lock=object(), job_lock=object(), job_queue=deque(),
            active_job_id=None, socket=None, timer=None,
        )
        original_lock = replacement.operation_lock
        original_job_lock = replacement.job_lock

        transfer_reload_state(old, replacement)

        self.assertEqual(list(replacement.operation_ledger), ["request"])
        self.assertEqual(replacement.operation_history, old.operation_history)
        self.assertEqual(replacement.operation_bytes, 42)
        self.assertEqual(list(replacement._graph_patch_records), ["operation"])
        self.assertEqual(list(replacement._graph_patch_keys), ["key"])
        self.assertEqual(replacement._graph_expired_idempotency_bits, bytearray(b"\x05"))
        self.assertEqual(replacement._graph_session_token, "session-token")
        self.assertEqual(set(replacement.jobs), {"done", "failed", "cancelled"})
        self.assertIs(replacement.operation_lock, original_lock)
        self.assertIs(replacement.job_lock, original_job_lock)
        self.assertEqual(list(replacement.job_queue), [])
        self.assertIsNone(replacement.active_job_id)

    def test_old_server_without_new_state_is_compatible(self):
        replacement = SimpleNamespace(operation_ledger=OrderedDict(), operation_history={}, jobs={})
        transfer_reload_state(SimpleNamespace(), replacement)
        self.assertEqual(list(replacement.operation_ledger), [])
        self.assertEqual(replacement.jobs, {})


if __name__ == "__main__":
    unittest.main()
