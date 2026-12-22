"""Read provider liveness from a committed API response of the active account."""
from pathlib import Path
import json
import os
import time


def completed_at(call, since, now):
    if not isinstance(call, dict):
        return 0
    target = call.get("request_target")
    if not isinstance(target, dict):
        return 0
    started = call.get("request_started_at_unix_s")
    elapsed = call.get("request_wall_s")
    if not all(type(x) in (float, int) and x >= 0 for x in (started, elapsed)):
        return 0
    finished = started + elapsed
    if (call.get("provider") == "service" and target.get("account_id") == "active_profile"
            and call.get("model") == "active-model" and target.get("model",call["model"]) == call["model"]
            and call.get("status") == "complete" and call.get("substantive_answer_received") is True
            and call.get("provider_invocation_committed") is True and call.get("usage")
            and since <= finished <= now + 5):
        return finished
    return 0


def recent_success(rows, since, now=None):
    """Return evidence of one recent success. This never grants permission to retry a request."""
    now = time.time() if now is None else now
    # Production's compact live rows intentionally omit detail.n. Do not open
    # a potentially large SESSION.json or rely on its mtime as an API success.
    for row in rows:
        if not row.get("session") or row.get("excluded") or row.get("stage") not in ("dynamics","prelude","kinematic"):
            continue
        folder = Path(row["session"])
        try:
            if not row.get("live") and folder.stat().st_mtime < since - 86400:
                continue
            with os.scandir(folder) as entries:
                indices = [int(x.name[6:]) for x in entries if x.name.startswith("round_") and x.name[6:].isdecimal()]
        except (OSError, ValueError):
            continue
        for i in sorted(indices, reverse=True)[:3]:
            file = folder/f"round_{i:03d}"/"model"/"call.json"
            try:
                if file.stat().st_mtime < since - 5:
                    continue
                call = json.loads(file.read_bytes())
                when = completed_at(call, since, now)
                if when:
                    return dict(uid=row["uid"], status="recent_complete", at=when, round=i, batch=row.get("branch"))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return {}
