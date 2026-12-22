"""Bind a repair request initiated by the current Dynamics Agent."""
from pathlib import Path
import json

from .case_workbench import NAME
from .native_dynamics import verify_replay_pair
from .prelude_delivery import bind, dump, read


def request(cycle, preflight_id, phase_id, workbench_file, reason):
    if cycle.selected or phase_id not in cycle.source_phases or not reason.strip():
        raise ValueError('Choose a source phase and describe the unresolved setup before selecting delivery.')
    if preflight_id not in cycle.trials or not NAME.fullmatch(workbench_file):
        raise ValueError('Use an actual replay and a named file written in this owner workbench.')
    root = cycle.root / 'replays' / preflight_id
    prepared, execution = root / 'prepared', root / 'execution'
    verify_replay_pair(prepared, execution)
    workbench = (cycle.root / 'session/workbench/files').resolve(strict=True)
    artifact = (workbench / workbench_file).resolve(strict=True)
    if not artifact.is_relative_to(workbench) or not artifact.is_file():
        raise ValueError('Use a regular artifact contained in this owner workbench.')
    target = cycle.root / 'UPSTREAM_REQUEST.json'
    evidence = dict(kind='native_agent_scene_repair_request_v1',
        phase_id=phase_id, source_card=cycle.operation.binding, source_model=bind(cycle.original/'model.mjb'),
        source_reset=bind(cycle.original/'INITIALIZATION.npz'), preflight_id=preflight_id,
        replay_model=bind(prepared/'model.mjb'), replay=bind(execution/'EXECUTION.json'),
        artifact=bind(artifact), owner_reason=reason, state='requested_by_owner')
    if target.is_file():
        if read(bind(target)) != evidence:
            raise ValueError('An original Dynamics Agent request is already recorded.')
    else:
        dump(target, evidence)
    return dict(status='upstream_requested', request=bind(target), phase_id=phase_id)


def terminal(cycle):
    packet = cycle.root / 'UPSTREAM_REQUEST.json'
    if packet.is_file():
        request = read(bind(packet))
        if request.get('kind') != 'native_agent_scene_repair_request_v1' or request['source_card'] != cycle.operation.binding:
            raise ValueError('The retained upstream request belongs to another dynamics owner.')
        return dict(state='working', reason=request['owner_reason'])
    return None
