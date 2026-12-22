"""Consume an immutable host-authored committed-owner migration boundary.

The one-time host migration qualifies any historical evidence that the
current reader cannot parse. This module never imports a retired runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agent_retarget import decision_call
from agent_retarget.common import digest
from .session_continuation import round_folders


SCHEMA = 'dex-production-committed-epoch-v1'
HISTORY_SCHEMA = 'dex-production-committed-history-v1'
FILES = ('SESSION.json', 'SESSION_POLICY.json', 'TOOLS.json', 'CONTEXT.json',
         'OUTPUT_CONTRACT.json', 'PACKAGE_SOURCE.json', 'TRANSPORT_POLICY.json')
CONTEXT_EVOLVING = frozenset(('agent_governance', 'library_guidance', 'operation_topics',
    'task_experience', 'reusable_capabilities', 'workbench_python', 'offline_metrics_only'))
POLICY_EVOLVING = frozenset(('developer_prefix_sha256', 'package_source_sha256',
    'compact_native_history', 'append_visual_history', 'compact_repeated_current_context'))


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def bound(reference):
    path = Path(reference['path']).resolve(strict=True)
    if str(path) != reference['path'] or digest(path) != reference['sha256']:
        raise ValueError('Original production migration receipt changed')
    return path


def committed_history(root, reference):
    """Validate the certificate header; per-round evidence is checked on use."""
    if reference is None:
        return {}
    root = Path(root).resolve(strict=True)
    path = bound(reference)
    if not path.is_relative_to(root.parent):
        raise ValueError('Historical proof belongs to another original owner workspace')
    value = read(path)
    if (value['schema'] != HISTORY_SCHEMA or value['session'] != str(root)
            or not value['source_uid'] or type(value['rounds']) is not int):
        raise ValueError('Incorrect committed history scope')
    records = value['records']
    if not isinstance(records, dict) or any(not n.isdecimal() or int(n) >= value['rounds'] for n in records):
        raise ValueError('Invalid historical committed programme index')
    return records


def audit_committed_row(root, number, folder, row, records):
    """Audit with the current reader, or consume an exact old proof once for this row."""
    folder = Path(folder).resolve(strict=True)
    call = read(folder/'model/call.json')
    execution = read(folder/'program/RESULT.json')
    if execution != row['execution']:
        raise ValueError(f'Original programme result differs at round {number}')
    try:
        proposal = decision_call.audit_provenance(folder/'model', call)
    except (OSError, ValueError, KeyError, AssertionError, TypeError, IndexError):
        witness = records.get(str(number))
        proposal = (witness or {}).get('decision')
        if (not isinstance(proposal, dict) or witness.get('folder') != str(folder)
                or witness.get('request_uid') != call.get('request_uid')
                or witness.get('row_sha256') != canonical_sha(row)
                or witness.get('decision_sha256') != canonical_sha(proposal)
                or proposal.get('program') != row['program']
                or ('explanation' in row and proposal.get('explanation') != row['explanation'])):
            raise
        files = witness.get('files') or {}
        required = {'model/call.json', 'program/RESULT.json'}
        if call['status'] != 'complete':
            required.add('model/RETAINED_FINAL_SSE_ITEM.json')
        elif 'provider' in call:
            required.update(('model/response.json', 'model/raw_response.txt', 'model/schema.json'))
        else:
            required.add('model/decision.json')
        if not required <= files.keys() or not witness.get('verified_reader_sha256'):
            raise ValueError('Historical programme proof is incomplete')
        for relative, expected in files.items():
            path = (folder/relative).resolve(strict=True)
            if not path.is_relative_to(folder) or digest(path) != expected:
                raise ValueError(f'Historical programme proof changed at round {number}')
        return proposal
    if proposal['program'] != row['program'] or ('explanation' in row and proposal.get('explanation') != row['explanation']):
        raise ValueError(f'Original programme differs at round {number}')
    return proposal




def resume_proofs(root, stage, implementation_sha256, first_uncommitted):
    """Use the installed owner's sealed data on subsequent recoveries. Never import its former runtime."""
    root = Path(root).resolve(strict=True)
    marker = root / 'RUNTIME_EPOCH.json'
    if not marker.is_file():
        return {}
    epoch = read(marker)
    proof = epoch.get('committed_history')
    if proof is None:
        return {}
    edge = epoch['first_round']
    if (marker.is_symlink() or epoch['status'] != 'applied' or epoch.get('stage', stage) != stage
            or epoch['package_source_sha256'] != implementation_sha256
            or type(edge) is not int or not 0 <= edge <= first_uncommitted):
        raise ValueError('Committed history belongs to a different runtime or owner boundary')
    records = committed_history(root, proof)
    if any(int(number) >= edge for number in records):
        raise ValueError('History receipt extends beyond the adopted owner boundary')
    return records
