"""Validate actual bound object/hand before spending a physical execution."""
from pathlib import Path
import json

def validate(spec, prepared, expected_object=None, expected_hand=None):
    rows=json.loads((Path(prepared)/'BINDINGS.json').read_text())
    ids=[r['object_id'] for r in rows]
    if spec.get('object_id') not in ids:
        raise ValueError('Unknown object_id '+repr(spec.get('object_id'))+'; exact compiled objects: '+repr(ids))
    if expected_object is not None and spec['object_id']!=expected_object:
        raise ValueError('Mutation object differs from current task binding '+expected_object)
    if expected_hand is not None and spec.get('hand')!=expected_hand:
        raise ValueError('Mutation hand differs from current task binding '+expected_hand)
    return dict(object_id=spec['object_id'],hand=spec.get('hand'),body_id=next(r['body_id'] for r in rows if r['object_id']==spec['object_id']))

def failure_record(out, exc):
    out=Path(out);prepared=out/'prepared/reference.npz';execution=out/'execution/EXECUTION.json'
    evidence=json.loads(execution.read_text()) if execution.exists() else {}
    executed=evidence.get('status')=='executed_candidate'
    return dict(type=type(exc).__name__,error=str(exc),accepted=False,
      phase='post_execution_review_or_publication' if executed else 'execution_or_preparation' if prepared.exists() else 'preflight_or_numerical',
      candidate_reference_written=prepared.exists(),actual_execution_completed=executed,
      independently_replayed=evidence.get('independently_replayed'),
      execution_receipt=str(execution) if execution.exists() else None,
      current_adopted=False,recovery='Retain prepared/execution artifacts; repair post-execution review without rerunning physics' if executed else 'Inspect failure phase before retry; prior current retained')
