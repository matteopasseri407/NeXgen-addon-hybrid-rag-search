"""One secret per space guards the search: an unauthenticated index of notes must not answer."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rag_auth


class SearchTokenTests(unittest.TestCase):
    def test_only_the_bearer_form_of_the_configured_secret_is_accepted(self):
        self.assertTrue(rag_auth.authorized("Bearer s3cret", "s3cret"))
        self.assertFalse(rag_auth.authorized(None, "s3cret"))
        self.assertFalse(rag_auth.authorized("", "s3cret"))
        self.assertFalse(rag_auth.authorized("Bearer wrong", "s3cret"))
        self.assertTrue(rag_auth.authorized("Bearer  s3cret ", "s3cret"))  # OWS around the value is allowed
        self.assertFalse(rag_auth.authorized("s3cret", "s3cret"))
        self.assertFalse(rag_auth.authorized("Basic s3cret", "s3cret"))

    def test_a_deployment_without_a_secret_authorizes_nobody(self):
        self.assertFalse(rag_auth.authorized("Bearer anything", ""))
        self.assertFalse(rag_auth.authorized("Bearer ", ""))

    def test_the_service_refuses_to_start_without_a_secret(self):
        with mock.patch.dict(os.environ, {rag_auth.VARIABLE: ""}):
            with self.assertRaises(SystemExit):
                rag_auth.require_token()

    def test_the_secret_comes_from_the_named_environment_variable(self):
        with mock.patch.dict(os.environ, {rag_auth.VARIABLE: "space-secret"}):
            self.assertEqual(rag_auth.token_from_env(), "space-secret")
            self.assertEqual(rag_auth.require_token(), "space-secret")

    def test_the_search_route_asks_for_the_token_before_it_searches(self):
        """A future edit that moves the guard after the search would return notes to nobody's call."""
        source = (Path(__file__).resolve().parents[1] / "src" / "rag_server.py").read_text(encoding="utf-8")
        self.assertLess(source.index("rag_auth.authorized"), source.index("results = search(q, k)"))


if __name__ == "__main__":
    unittest.main()
