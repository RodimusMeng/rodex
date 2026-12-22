"""Surface interrupted independent review without rerunning completed physics."""
from pathlib import Path

from agent_retarget.astra_client import AstraError
from agent_retarget.common import digest, dump


def record_review_interruption(error, trial, preflight_id, visual_checks, execution):
    cause = error
    while cause is not None and not isinstance(cause, AstraError):
        cause = cause.__cause__
    if cause is None:
        return None
    root = Path(trial)
    completed = root / 'execution/EXECUTION.json'
    if not completed.is_file() or not (execution.get('full_source_coverage') and execution.get('independently_replayed')):
        return None
    review = root / 'source_review'
    session = review / 'session/SESSION.json'
    failures = list((review/'session').glob('round_*/model/error.json'))
    latest = max(failures, key=lambda p: p.stat().st_mtime_ns, default=None)
    ref = lambda path: dict(path=str(path), sha256=digest(path))
    receipt = root/'SOURCE_REVIEW_INTERRUPTION.json'
    record = dict(preflight_id=preflight_id, execution=ref(completed),
                  review_session=ref(session) if session.is_file() else None,
                  failed_request=ref(latest) if latest else None,
                  retry_arguments=dict(preflight_id=preflight_id, visual_checks=visual_checks),
                  additional_physics_required=False, receipt=str(receipt))
    dump(receipt, record)
    return record
