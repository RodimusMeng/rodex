"""Keep completed, input-bound object measurements across a stopped scene audit."""
import hashlib
import json
from pathlib import Path

from agent_retarget.common import dump, verified_digest


def measure_member(folder, key, uid, compute):
    if key is None:
        folder.mkdir()
        return compute(folder)
    folder.mkdir(exist_ok=True)
    report = folder/'MEMBER.json'
    def checksum(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode()).hexdigest()
    if report.is_file():
        saved = json.loads(report.read_bytes())
        row = saved['row']
        if (saved['key'] != key or saved['object'] != uid or checksum(row) != saved['sha256']
                or any(verified_digest(p) != sig for p, sig in saved['outputs'].items())):
            raise ValueError('Completed geometry measurement changed for ' + uid)
        return row
    # Only the interrupted object gets a new output directory. A sibling object
    # with a completed receipt never enters the numerical provider again.
    index = 0
    while (folder/f'attempt_{index:03d}').exists():
        index += 1
    dest = folder/f'attempt_{index:03d}'
    dest.mkdir()
    row = compute(dest)
    outputs = {str(p): verified_digest(p) for p in dest.rglob('*') if p.is_file()}
    dump(report, dict(key=key, object=uid, sha256=checksum(row), outputs=outputs, row=row))
    return row
