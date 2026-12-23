"""Preserve completed RUA rounds when only the session index missed its write."""
import json
import os
from pathlib import Path

from agent_retarget.common import digest, dump
from agent_retarget import decision_call


def check_headroom(directory, state, *, estimated=None):
    """Make space for the next atomic session update before reserving a request."""
    from agent_retarget.storage_pressure import wait_for_storage
    wait_for_storage()
    space=os.statvfs(directory)
    expected=(estimated if estimated is not None else len(json.dumps(state).encode()))+1024*1024
    if space.f_bavail*space.f_frsize<expected:
        raise OSError('Stage storage lacks room for the next session receipt. Restore storage before another model request.')


def restore_unfinished_index(directory):
    """Reindex a fully recorded, explicitly nonterminal answer without executing it."""
    directory=Path(directory)
    index_path=directory/'SESSION.json'
    status=json.loads(index_path.read_text())
    if status['status'] not in ('running','infrastructure_or_transport_error'):
        raise ValueError('Use storage recovery only for an interrupted running session')
    number=len(status['rounds'])
    folder=directory/f'round_{number:03d}'
    model=folder/'model'
    call=json.loads((model/'call.json').read_text())
    proposal=decision_call.audit_provenance(model,call)
    execution_path=folder/'program/RESULT.json'
    execution=json.loads(execution_path.read_text())
    received=json.loads((model/'RECEIVED_IMAGES.json').read_text())
    if (received.get('successful_model_response') is not True
            or received['call_sha256']!=digest(model/'call.json')
            or received['attachment_sha256']!=digest(model/'ATTACHED_IMAGES.json')
            or not execution['ok'] or execution.get('value',{}).get('state')!='working'):
        raise ValueError('Storage recovery requires a verified nonterminal model answer, program and image receipt')
    if (directory/f'round_{number+1:03d}').exists():
        raise ValueError('Reconcile only the single missing session index entry')
    journal=directory/f'STORAGE_RECOVERY_{number:03d}.json'
    dump(journal,dict(original_session_sha256=digest(index_path),
        round=number,model_calls_unchanged=status['model_calls'],program_sha256=digest(execution_path),
        model_call_sha256=received['call_sha256'],model_rerequested=False,tools_reexecuted=False))
    status['rounds'].append(dict(round=number,explanation=proposal['explanation'],program=proposal['program'],
        execution=execution,accepted_by_host=False,host_feedback='Recovered recorded working state after storage interruption.'))
    status.update(status='infrastructure_or_transport_error',error='Session stopped after storage write failure')
    dump(index_path,status)


def restore_aborted_tool_round(directory, dependency_receipt, expected_sha256):
    """Index a completed answer whose host program stopped on a repaired dependency."""
    directory=Path(directory)
    index_path=directory/'SESSION.json'
    status=json.loads(index_path.read_text())
    dependency_receipt=Path(dependency_receipt).resolve(strict=True)
    if (status['status']!='infrastructure_or_transport_error'
            or digest(dependency_receipt)!=expected_sha256):
        raise ValueError('Use the stopped scoped session and its exact dependency repair receipt')
    number=len(status['rounds'])
    folder=directory/f'round_{number:03d}'
    model=folder/'model'
    call=json.loads((model/'call.json').read_text())
    proposal=decision_call.audit_provenance(model,call)
    from .image_delivery import verify_received_images

    verify_received_images(model/'RECEIVED_IMAGES.json')
    program=folder/'program'
    execution_path=program/'RESULT.json'
    execution=json.loads(execution_path.read_text())
    trace=json.loads((program/'TOOL_TRACE.json').read_text())
    if (execution.get('ok') is not False
            or execution.get('error')!='InfrastructureToolError: host tool execution unavailable'
            or trace!=execution.get('tool_calls') or not trace
            or trace[-1].get('feedback',{}).get('error')!='Host execution is unavailable'
            or (directory/f'round_{number+1:03d}').exists()):
        raise ValueError('The original model answer must have a sealed host-aborted program and no later round')
    journal=directory/f'INFRASTRUCTURE_RECOVERY_{number:03d}.json'
    dump(journal,dict(original_session_sha256=digest(index_path), round=number,
        program_sha256=digest(execution_path), model_call_sha256=digest(model/'call.json'),
        dependency_receipt=dict(path=str(dependency_receipt),sha256=expected_sha256),
        completed_programs_replayed=False, original_reply_redrawn=False))
    status['rounds'].append(dict(round=number,explanation=proposal['explanation'],program=proposal['program'],
        execution=execution,accepted_by_host=False,
        host_feedback='The previous program stopped on a host dependency. The core reply and tool results were retained. Read the current repair receipt and continue from the actual stage state.'))
    dump(index_path,status)
    return journal
