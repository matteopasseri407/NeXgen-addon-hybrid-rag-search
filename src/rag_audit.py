"""Write one privacy-minimal audit row for a semantic search call."""

import json
from datetime import datetime, timezone


def write_search_audit(result_count, log=print):
    """Record UTC time, the tool, the count and a computer that this service can prove.

    One secret per space cannot prove which machine asked, so the field says `unverified` instead of
    repeating whatever identity the caller claims: the row stays true.
    """
    log(json.dumps({
        "time": datetime.now(timezone.utc).isoformat(),
        "computer": "unverified",
        "tool": "semantic_search",
        "results": result_count,
    }, separators=(",", ":")))
