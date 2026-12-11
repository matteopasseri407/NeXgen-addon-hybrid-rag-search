"""The search token: one secret per space, compared in constant time.

This service is the only place that holds note text, so it asks for the space's secret before it searches.
The compose file in this repository names the variable; the space's own private environment file holds the
value, so no secret is ever written next to the code.
"""
from __future__ import annotations

import hmac
import os

VARIABLE = "SEMANTIC_TOKEN"


def token_from_env() -> str:
    """The secret this index asks for; '' when the deployment has none, which authorizes nobody."""
    return os.environ.get(VARIABLE, "").strip()


def authorized(header: str | None, token: str) -> bool:
    """True only for `Bearer <token>` carrying the configured secret."""
    if not token:
        return False
    scheme, _, given = (header or "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(given.strip(), token)


def require_token() -> str:
    """The secret, or a refusal to start: an index of notes never serves without one."""
    token = token_from_env()
    if not token:
        raise SystemExit(
            f"[boot] {VARIABLE} non impostato: il servizio di ricerca non parte senza il token dello spazio."
        )
    return token
