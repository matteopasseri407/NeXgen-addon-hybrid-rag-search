"""Search audit rows carry a caller field the service can prove, and no search content."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_audit import write_search_audit


class SearchAuditTests(unittest.TestCase):
    def test_search_audit_has_only_time_computer_tool_and_count(self):
        rows = []
        write_search_audit(2, log=rows.append)

        row = json.loads(rows[0])
        self.assertEqual(set(row), {"time", "computer", "tool", "results"})
        self.assertEqual((row["tool"], row["results"]), ("semantic_search", 2))
        self.assertTrue(row["time"].endswith("+00:00"))
        self.assertNotIn("question text", rows[0])
        self.assertNotIn("private note", rows[0])

    def test_the_computer_says_unverified(self):
        rows = []
        write_search_audit(0, log=rows.append)

        # One secret per space cannot prove which machine asked, so the row says that instead of
        # repeating a name the sidecar has no way to check.
        self.assertEqual(json.loads(rows[0])["computer"], "unverified")

    def test_no_caller_identity_is_accepted_at_all(self):
        rows = []
        with self.assertRaises(TypeError):
            write_search_audit("Office 1", 0, log=rows.append)
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
