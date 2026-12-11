"""Search audit rows retain caller and count metadata without query or note text."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_audit import write_search_audit


class SearchAuditTests(unittest.TestCase):
    def test_search_audit_has_only_time_computer_tool_and_count(self):
        rows = []
        write_search_audit("Office 1", 2, log=rows.append)

        row = json.loads(rows[0])
        self.assertEqual(set(row), {"time", "computer", "tool", "results"})
        self.assertEqual(row["computer"], "Office1")
        self.assertEqual((row["tool"], row["results"]), ("semantic_search", 2))
        self.assertTrue(row["time"].endswith("+00:00"))
        self.assertNotIn("question text", rows[0])
        self.assertNotIn("private note", rows[0])
