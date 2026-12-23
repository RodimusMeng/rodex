"""Recover the host views and query allocation of a compiled-scene reviewer."""
from pathlib import Path
import json

from agent_retarget.common import dump, verified_digest


def read(path):
    return json.loads(Path(path).read_bytes())


class Pending(ValueError):
    """The retained reviewer needs reconciliation before it can spend another request."""


def functional_decisions(root):
    return {p.name:verified_digest(p) for p in sorted((root/'functional_relevance').glob('decision_*.json'))}


def save(root, name, images, observations, queries, frozen):
    path = root/'review_checkpoints'/f'{name}.json'
    record = dict(images={h:dict(path=str(item['path']),record=item['record']) for h,item in images.items()},
                  observations=observations.image_records(),queries=queries,inputs=dict(frozen),
                  functional_decisions=functional_decisions(root))
    if path.exists():
        if read(path) != record:
            raise ValueError('Scene review checkpoint already exists with different evidence')
    else:
        dump(path,record)
    return dict(path=str(path),sha256=verified_digest(path))


def load(root, binding, name):
    try:
        return _load(root, binding, name)
    except (ValueError, OSError, KeyError) as exc:
        raise Pending(f'Cannot restore scene review evidence for {name}: {exc}') from exc


def _load(root, binding, name):
    path = root/'review_checkpoints'/f'{name}.json'
    if Path(binding['path']).resolve() != path.resolve() or verified_digest(path) != binding['sha256']:
        raise ValueError('The scene review checkpoint identity changed')
    record=read(path)
    for file, expected in record['inputs'].items():
        if verified_digest(file) != expected:
            raise ValueError(f'Input changed since scene review checkpoint: {file}')
    for key,item in record['images'].items():
        if item['record']['image_handle'] != key or verified_digest(item['path']) != item['record']['image_sha256']:
            raise ValueError(f'Scene review image changed: {key}')
        item['path']=Path(item['path'])
    return record


def retained_review(root, expected):
    """Verify an existing scene verdict against its actual inputs and reviewer session."""
    try:
        return _retained_review(root, expected)
    except Pending:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Pending(f'Cannot verify the retained scene verdict at {root}: {exc}') from exc


def _retained_review(root, expected):
    report_path = root/'SCENE_REVIEW.json'
    if not expected or verified_digest(report_path)!=expected:
        raise Pending('The original scene handoff does not bind these reviewer verdict bytes')
    record = read(report_path)
    if record.get('scene_acceptance_kind') == 'prelude_owner_functional_acceptance':
        from .scene_owner_acceptance import verify_owner_record
        if not verify_owner_record(record):
            raise Pending('The retained Prelude owner verdict has changed inputs')
        return dict(path=str(report_path),sha256=verified_digest(report_path))
    session = root/'session'/'SESSION.json'
    if not record.get('input_sha256') or verified_digest(session) != record.get('session_sha256'):
        raise Pending('The retained scene review is missing its bound inputs or reviewer session')
    state = read(session)
    if state.get('stage')!='reference.scene_review' or state.get('status')!=record.get('status'):
        raise Pending('The retained scene verdict and original reviewer state differ')
    for name, signature in record['input_sha256'].items():
        if verified_digest(name) != signature:
            raise Pending(f'An input to the retained scene verdict changed: {name}')
    return dict(path=str(report_path),sha256=verified_digest(report_path))


def unstarted_observation_workspace(output):
    """Only the pre-session geometry and zero-query observation receipts may exist."""
    root=Path(output)
    if not root.is_dir() or root.is_symlink():
        return False
    members={path.name for path in root.iterdir()}
    if 'observations' not in members or members.difference({'observations','pair_geometry'}):
        return False
    observations=root/'observations'
    expected={'CONTEXT.json','INPUT_BINDING.json','TOOL_POLICY.json'}
    return (observations.is_dir() and not observations.is_symlink()
            and {path.name for path in observations.iterdir()}==expected
            and all((observations/name).is_file() and not (observations/name).is_symlink() for name in expected))


def resume_state(root):
    """Choose an exact same-session continuation or local result publication."""
    from agent_retarget import decision_call
    from .transport_allowance import no_substantive_output
    root=Path(root)
    session=root/'session'
    status_path=session/'SESSION.json'
    if not status_path.exists() or not (session/'CONTEXT.json').exists():
        raise ValueError('The existing scene review has no terminal session receipt')
    status=read(status_path)
    context=read(session/'CONTEXT.json')
    initial=context.get('initial_scene_checkpoint')
    if status.get('stage') != 'reference.scene_review' or not initial:
        raise ValueError('The original reviewer has no verified host-state checkpoint')
    rows=status['rounds']
    for i,row in enumerate(rows):
        directory=session/f'round_{i:03d}'
        call=read(directory/'model/call.json')
        decision=decision_call.audit_provenance(directory/'model',call)
        if (read(directory/'program/RESULT.json')!=row['execution'] or row['program']!=decision['program']
                or row['round']!=i or not row.get('host_checkpoint')):
            raise ValueError('The recorded scene review program or checkpoint changed')
    if status['status'] == 'stage_complete':
        if not rows or not rows[-1]['accepted_by_host'] or rows[-1]['execution']['value'] != status.get('value'):
            raise ValueError('The completed scene review has no matching accepted result')
        return status,initial
    if status['status'] != 'infrastructure_or_transport_error':
        raise ValueError('The existing reviewer is active or already has a terminal decision')
    pending=session/f'round_{len(rows):03d}'
    model=pending/'model'
    if (pending/'program').exists():
        raise ValueError('The pending program already started; retain its execution for reconciliation')
    retained_answer = False
    if model.exists():
        call=read(model/'call.json')
        if call.get('status') == 'complete':
            decision_call.audit_provenance(model,call)
            retained_answer = True
        else:
            error=read(model/'error.json')
            if (not no_substantive_output(call,error) or decision_call.retry_kind(model) != 'empty_transport'
                    or any((model/name).exists() for name in ('raw_response.txt','decision.json','response.json'))):
                raise ValueError('The pending request has an ambiguous or substantive response')
    budget=read(root/'REVIEW_PROTOCOL.json')['maximum_new_model_calls']
    if not retained_answer and status['model_calls'] >= budget:
        raise ValueError('The original independent scene review request allocation is exhausted')
    return status,initial


def verify_retained_findings(folder, record, compiled):
    """Keep an old negative diagnosis without selecting, charging or re-running its author."""
    session = folder/'session'/'SESSION.json'
    if (record.get('passed') is not False or not record.get('input_sha256')
            or verified_digest(session) != record.get('session_sha256')):
        raise Pending('The retained negative decision lost its original session or inputs')
    state = read(session)
    if state.get('stage') != 'reference.scene_review' or state.get('status') != record.get('status'):
        raise Pending('Wrong original scene decision session')
    for path, signature in record['input_sha256'].items():
        if verified_digest(path) != signature:
            raise Pending('The original scene inputs changed')
    for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'):
        entry = compiled[name]
        if entry['sha256'] not in record['input_sha256'].values():
            raise Pending('The previous measurement concerns another scene')
    verdict = folder/'SCENE_REVIEW.json'
    return dict(path=str(verdict),sha256=verified_digest(verdict),passed=False,
                prepared_model_sha256=compiled['model.mjb']['sha256'],
                reconstruction_requests=record.get('reconstruction_requests', []))
