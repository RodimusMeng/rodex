"""Retain verified Prelude receipt bindings when restoring a scene-builder checkpoint."""
from pathlib import Path

from agent_retarget.common import digest


def carry_prelude_receipts(current, previous, prior_plan):
    prior_root = Path(prior_plan).parent.resolve()
    stages = next((path for path in (prior_root, *prior_root.parents)
                   if path.name == 'stages' and path.parent.name == 'run'), None)
    if stages is not None:
        prior_root = stages/'prelude'
    permitted = {prior_root/'SOURCE_INTENT.json', prior_root/'source'/'SOURCE.json'}
    carry = {}
    for filename, expected in previous.items():
        if filename in current:
            if current[filename] != expected:
                raise ValueError(f'Changed prior source binding in continued builder: {filename}')
            continue
        path = Path(filename)
        if path.resolve() not in permitted or not path.is_file() or digest(path) != expected:
            raise ValueError(f'Missing or changed prior source binding in continued builder: {filename}')
        carry[filename] = expected
    return carry
