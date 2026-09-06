import math
import unittest

from houdinilens_contracts import (
    failure,
    find_non_finite_numbers,
    normalize_response,
    paginate,
    success,
)


class ContractTests(unittest.TestCase):
    def test_success_and_failure_envelopes(self):
        self.assertEqual(
            success({"value": 3}),
            {"status": "success", "result": {"value": 3}},
        )
        response = failure(
            "bad_value",
            "Value is invalid.",
            origin="test",
            suggestion="Use a positive value.",
        )
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["code"], "bad_value")
        self.assertEqual(response["error"]["suggestion"], "Use a positive value.")

    def test_normalizes_legacy_errors(self):
        response = normalize_response(
            {"status": "error", "message": "No node", "origin": "legacy"},
            origin="fallback",
        )
        self.assertEqual(response["error"]["code"], "houdini_error")
        self.assertEqual(response["error"]["origin"], "legacy")
        self.assertEqual(response["error"]["message"], "No node")

    def test_paginate_reports_continuation(self):
        first = paginate(range(5), offset=1, limit=2)
        self.assertEqual(first["items"], [1, 2])
        self.assertTrue(first["has_more"])
        self.assertEqual(first["next_offset"], 3)

        last = paginate(range(5), offset=4, limit=2)
        self.assertEqual(last["items"], [4])
        self.assertFalse(last["has_more"])
        self.assertIsNone(last["next_offset"])

    def test_detects_nested_non_finite_numbers(self):
        invalid = find_non_finite_numbers({
            "position": [0.0, math.nan, math.inf],
            "enabled": True,
        })
        self.assertEqual(
            [item["path"] for item in invalid],
            ["value.position[1]", "value.position[2]"],
        )


if __name__ == "__main__":
    unittest.main()
