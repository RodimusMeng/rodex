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


def load_boundary(reference, root, stage, implementation_sha256):
    root = Path(root).resolve(strict=True)
    path = bound(reference)
    if not path.is_relative_to(root.parent):
        raise ValueError('Production migration boundary is outside its original owner workspace')
    value = read(path)
    if (value['schema'] != SCHEMA or value['session'] != str(root) or value['stage'] != stage
            or value['target_implementation_sha256'] != implementation_sha256
            or set(value['session_files']) != set(FILES)):
        raise ValueError('Production migration targets another original owner or implementation')
    if any(digest(root/name) != checksum for name, checksum in value['session_files'].items()):
        raise ValueError('Original production owner boundary changed')
    state = read(root/'SESSION.json')
    n = value['round']
    if (type(n) is not int or n < 1 or state['stage'] != stage or len(state['rounds']) != n
            or state['status'] != value['status'] or state['model_calls'] != value['model_calls']
            or state['status'] not in ('running', 'infrastructure_or_transport_error', 'budget_exhausted')
            or (root/'SESSION.tail.json').exists() or (root/f'round_{n:03d}').exists()
            or (root/f'round_{n+1:03d}').exists()):
        raise ValueError('Production migration requires an undispatched committed boundary')
    if state.get('task_success') is True or state.get('physical_reference_complete') is True:
        raise ValueError('The original stage has already signed')
    previous = next(round_folders(root, [n-1]))/'program/RESULT.json'
    if bound(value['last_result']) != previous.resolve() or read(previous) != state['rounds'][-1]['execution']:
        raise ValueError('Original last committed programme changed')
    original = read(root/'PACKAGE_SOURCE.json')
    if (original != value['original_package'] or original['sha256'] != read(root/'SESSION_POLICY.json')['package_source_sha256']):
        raise ValueError('Original package and session policy identify different implementations')
    if value.get('parameter_failure') is not None:
        from .parameter_failure import validate_archived
        validate_archived(root, value, path)
    return value


def verify_checkpoint(root, boundary, route, context, policy, output_schema):
    """Verify the original scientific context and all committed results before adoption."""
    root = Path(root).resolve(strict=True)
    state = read(root/'SESSION.json')
    if route.get('account_id') != boundary['account'] or route.get('provider') != boundary['provider']:
        raise ValueError('Production migration changed the provider account')
    failure = boundary.get('parameter_failure')
    if failure is not None and (route.get('model') != failure['proof']['new_model']
                                or route.get('model') == failure['proof']['old_model']):
        raise ValueError('The approved provider parameter correction was not applied.')
    if read(root/'OUTPUT_CONTRACT.json') != output_schema:
        raise ValueError('Original scientific output contract changed')
    old_policy = read(root/'SESSION_POLICY.json')
    if ({k:v for k,v in old_policy.items() if k not in POLICY_EVOLVING}
            != {k:v for k,v in policy.items() if k not in POLICY_EVOLVING}):
        raise ValueError('Original stage policy or budget changed')
    old_context = read(root/'CONTEXT.json')
    if ({k:v for k,v in old_context.items() if k not in CONTEXT_EVOLVING}
            != {k:v for k,v in context.items() if k not in CONTEXT_EVOLVING}):
        raise ValueError('Original stage scientific context changed')
    records = committed_history(root, boundary.get('committed_history'))
    for i, folder in enumerate(round_folders(root, range(boundary['round']))):
        audit_committed_row(root, i, folder, state['rounds'][i], records)
    return state


def epoch_receipt(root, boundary, context, tools, policy, implementation_sha256, *, verify_only):
    """Describe the validated next epoch without rewriting any scientific history.

    The caller uses its ordinary session persistence/lock machinery to apply
    these four documents, and retains their original contents in the boundary
    archive. No model or program has run as part of this operation.
    """
    return dict(status='verified_before_dispatch' if verify_only else 'applied',
        source_uid=boundary['source_uid'], stage=boundary['stage'],
        original_session_sha256=boundary['session_files']['SESSION.json'],
        original_tool_table_sha256=boundary['session_files']['TOOLS.json'],
        original_policy_sha256=boundary['session_files']['SESSION_POLICY.json'],
        first_round=boundary['round'], previous_model_calls=boundary['model_calls'],
        previous_package_source_sha256=boundary['original_package']['sha256'],
        package_source_sha256=implementation_sha256,
        next_tool_table_sha256=canonical_sha([tool.public() for tool in tools]),
        next_policy_sha256=canonical_sha(policy), next_context_sha256=canonical_sha(context),
        committed_history=boundary.get('committed_history'), completed_programs_replayed=False)


def retained_responses_prefix(root, stage):
    """Read the exact original stage prompt, or the last active runtime epoch.
    No history is replayed. Check both the provider receipt and frozen input.
    """
    import hashlib
    root = Path(root)
    policy = read(root/'SESSION_POLICY.json')
    marker = root/'RUNTIME_EPOCH.json'
    first = read(marker)['first_round'] if marker.is_file() else 0
    folder = root/f'round_{first:03d}'/'model'
    text = (folder/'prompt.txt').read_text()
    call = read(folder/'call.json')
    prefix, sep, _ = text.partition('\nCURRENT ROUND INPUT:\n')
    sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
    if (not sep or sha(text)!=call['prompt_sha256']
            or sha(prefix)!=policy.get('developer_prefix_sha256')):
        raise ValueError('Retained Responses epoch prefix does not match its request receipt')
    raw = prefix.split('\nFROZEN PUBLIC STAGE INPUT:\n',1)[1]
    frozen, _ = json.JSONDecoder().raw_decode(raw)
    if (frozen['stage']!=stage or frozen['context']!=read(root/'CONTEXT.json')
            or frozen['tools']!=read(root/'TOOLS.json')
            or frozen['program_output_contract']!=read(root/'OUTPUT_CONTRACT.json')):
        raise ValueError('Retained Responses stage prefix differs from its original public inputs')
    return prefix, frozen['context']



def committed_reference(root, stage):
    import os
    path = os.environ.get('DEX_RUA_COMMITTED_EPOCH')
    if not path:
        return None
    ref = {'path': path, 'sha256': os.environ['DEX_RUA_COMMITTED_EPOCH_SHA256']}
    value = read(bound(ref))
    if value['session'] != str(root) or value['stage'] != stage:
        raise ValueError('The committed boundary must belong to this exact owner.')
    return ref, os.environ.get('DEX_RUA_VERIFY_COMMITTED_EPOCH') == '1'


def record_epoch(root, boundary, context, tools, policy, sha, *, accepted_images, verify_only):
    from agent_retarget.rgbd.visual_evidence import write
    value = epoch_receipt(root, boundary, context, tools, policy, sha, verify_only=verify_only)
    value.update(received_images=accepted_images, developer_prefix_sha256=policy['developer_prefix_sha256'])
    if verify_only:
        return value
    if (root/f"round_{boundary['round']:03d}").exists():
        raise ValueError('An original request was prepared after verification')
    if any(digest(root/name) != checksum for name, checksum in boundary['session_files'].items()):
        raise ValueError('The verified original session changed before adopting its release')
    marker = root/'RUNTIME_EPOCH.json'
    if marker.is_file():
        previous = read(marker)
        if (previous['package_source_sha256'] != value['previous_package_source_sha256']
                or previous['first_round'] >= boundary['round']):
            raise ValueError('The previous stage epoch changed')
        archive = root/f"RUNTIME_EPOCH_{previous['first_round']:03d}.json"
        if archive.exists():
            raise ValueError('An archived epoch already exists at this boundary')
        marker.rename(archive)
    write(root/'CONTEXT.json', context)
    write(root/'TOOLS.json', [tool.public() for tool in tools])
    write(root/'SESSION_POLICY.json', policy)
    write(root/'PACKAGE_SOURCE.json', dict(path=str(Path(__file__).resolve().parent.parent), sha256=sha))
    write(marker, value)
    return value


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
