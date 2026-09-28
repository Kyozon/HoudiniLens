"""Regression checks for high-impact live-session reliability issues."""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_graph_patch import PatchServer


class ReviewRegressionTests(unittest.TestCase):
    def test_idempotency_key_cannot_change_revision_precondition(self):
        server = PatchServer()
        target = server.scope.createNode("null", "target")
        revision = server.get_graph_revision("/obj/geo")["revision"]
        operations = [{"op": "set_comment", "target": target.path(), "comment": "once"}]
        first = server.apply_graph_patch(
            "/obj/geo", operations, expected_revision=revision, idempotency_key="one-request")
        changed = server.apply_graph_patch(
            "/obj/geo", operations, expected_revision=first["revision"], idempotency_key="one-request")
        replay = server.apply_graph_patch(
            "/obj/geo", operations, expected_revision=revision, idempotency_key="one-request")
        self.assertEqual(first["state"], "applied")
        self.assertEqual(changed["state"], "conflict")
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["operation_id"], first["operation_id"])

    def test_post_commit_revision_failure_does_not_claim_rollback(self):
        server = PatchServer()
        target = server.scope.createNode("null", "target")
        original_revision = server.get_graph_revision
        calls = 0

        def fail_once_after_preflight(path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated revision read failure after patch")
            return original_revision(path)

        server.get_graph_revision = fail_once_after_preflight
        result = server.apply_graph_patch("/obj/geo", [{
            "op": "set_comment", "target": target.path(), "comment": "committed"
        }])

        # A post-apply bookkeeping failure must be inside the recovery boundary:
        # either the edit is restored, or the response must report partial state.
        if target.comment() == "committed":
            self.assertNotEqual(result["state"], "rolled_back")
            self.assertNotEqual(result.get("recovery"), "complete")
        else:
            self.assertEqual(target.comment(), "")
            self.assertEqual(result["state"], "rolled_back")
            self.assertEqual(result.get("recovery"), "complete")

    def test_created_node_flag_rollback_restores_prior_sibling_display(self):
        server = PatchServer()
        original = server.scope.createNode("null", "original")
        target = server.scope.createNode("null", "target")
        original.setDisplayFlag(True)

        def fail_comment(value):
            if value == "fail":
                raise RuntimeError("simulated later operation failure")
            target._comment = value

        target.setComment = fail_comment
        result = server.apply_graph_patch("/obj/geo", [
            {"op": "create", "alias": "temporary", "node_type": "null", "name": "temporary"},
            {"op": "set_flags", "target": "@temporary", "flags": {"display": True}},
            {"op": "set_comment", "target": target.path(), "comment": "fail"},
        ])

        self.assertEqual(result["state"], "rolled_back")
        self.assertTrue(original.isDisplayFlagSet())
        self.assertIsNone(server.scope.node("temporary"))


if __name__ == "__main__":
    unittest.main()
