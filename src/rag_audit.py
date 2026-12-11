"""Write one privacy-minimal audit row for a semantic search call."""

import json
import re
from datetime import datetime, timezone


def write_search_audit(computer, result_count, log=print):
    """Record UTC time, verified computer ID, tool and count without search content."""
    identity = re.sub(r"[^A-Za-z0-9._-]", "", computer or "")[:64] or "unknown"
    log(json.dumps({
        "time": datetime.now(timezone.utc).isoformat(),
        "computer": identity,
        "tool": "semantic_search",
        "results": result_count,
    }, separators=(",", ":")))
