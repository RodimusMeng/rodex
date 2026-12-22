"""Keep independently reviewed control versions in one source-scoped selection."""
from collections.abc import Mapping
import fcntl
import json
from pathlib import Path

from agent_retarget import decision_call
from agent_retarget.common import dump, verified_digest
from .native_dynamics import verify_replay_pair
from .session_continuation import round_folder

SCHEMA = 'native-reviewed-delivery-selection-v1'


def _read(path):
    return json.loads(Path(path).read_bytes())


def _pin(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=verified_digest(path))


def _verified(record):
    path = Path(record['path']).resolve(strict=True)
    if _pin(path) != record:
        raise ValueError('An independently reviewed delivery binding changed.')
    return path


def scope(operation, manifest, prepared):
    prepared = Path(prepared)
    return dict(source_task_card=operation.binding, source_manifest=_pin(manifest),
                phases={p['id']: p['time_s'] for p in operation.overview()['phases']},
                model_sha256=verified_digest(prepared/'model.mjb'),
                initialization_sha256=verified_digest(prepared/'INITIALIZATION.npz'))


def _measure(delivery, case):
    record = _read(_verified(delivery))
    replay = record['replay']
    prepared = Path(replay['prepared']).resolve(strict=True)
    execution = _verified(record['execution'])
    review_path = _verified(record['source_review'])
    control = _read(_verified(record['exact_control_seal']))
    if (prepared != Path(control['prepared']).resolve() or execution.name != 'EXECUTION.json'
            or execution.parent != Path(replay['execution']).resolve()
            or record['phases'] != case['phases']
            or verified_digest(prepared/'model.mjb') != case['model_sha256']
            or verified_digest(prepared/'INITIALIZATION.npz') != case['initialization_sha256']):
        raise ValueError('Candidate does not belong to this source, scene and initialization.')
    version = verify_replay_pair(prepared, execution.parent, reference_version=replay['reference_version'])
    if version != control['prepared_reference_sha256']:
        raise ValueError('Independent execution and original control version differ.')
    physics = _read(execution)
    report = _read(review_path)
    if report['status'] != record['source_review_status'] or report['outcome'] != record['outcome']:
        raise ValueError('Independent source review differs from its delivery.')
    required = [case['source_task_card'], case['source_manifest'], record['execution'],
                *(_pin(execution.with_name(name)) for name in ('execution.npz','model.mjb','protocol.json'))]
    if any(report['input_sha256'].get(row['path']) != row['sha256'] for row in required):
        raise ValueError('Review did not inspect these exact original observations and replay.')
    session_path = review_path.parent/'session/SESSION.json'
    if verified_digest(session_path) != report['session_sha256']:
        raise ValueError('Independent reviewer session changed.')
    session = _read(session_path)
    if (session['stage'] != 'reference.source_review' or session['status'] != 'stage_complete'
            or session['value'] != report['review'] or not session['rounds'][-1]['accepted_by_host']):
        raise ValueError('Original independent reviewer did not publish a complete disposition.')
    final = session['rounds'][-1]
    round_path = round_folder(session_path.parent, final['round'])
    model = round_path/'model'
    raw = decision_call.audit_provenance(model, _read(model/'call.json'))
    if raw['program'] != final['program'] or _read(round_path/'program/RESULT.json') != final['execution']:
        raise ValueError('Independent disposition does not match the original recorded model and tool result.')
    phase_ids = list(case['phases'])
    findings = report['review']['findings']
    if sorted(f['interval_id'] for f in findings) != list(range(len(phase_ids))):
        raise ValueError('Independent disposition is missing an original phase.')
    failures = [dict(phase_id=phase_ids[f['interval_id']], verdict=f['verdict'], evidence_frames=f['evidence_frames'],
                     explanation=f['explanation']) for f in findings if f['verdict'] != 'preserved']
    passed = (physics['physical_valid'] is True and report['passed'] is True
              and report['outcome'] == 'preserved' and not failures)
    checks = {phase_ids[f['interval_id']]: {
        check['check_id']: dict(verdict=check['verdict'], comparison_frame=check['comparison_frame'])
        for check in f.get('source_checks', [])} for f in findings}
    return dict(reference_version=version, physical_passed=physics['physical_valid'],
                source_review_outcome=report['outcome'], action_passed=passed, failed_phases=failures,
                reviewed_checks=checks,
                delivery=delivery, prepared=str(prepared), execution=record['execution'],
                source_review=record['source_review'])


def _shared_review_conflicts(baseline, candidate, phases):
    """A changed verdict on identical state and rendered evidence cannot prove a regression."""
    import numpy as np

    disputes = []
    for row in candidate['failed_phases']:
        phase = row['phase_id']
        previous = baseline['reviewed_checks'].get(phase, {})
        current = candidate['reviewed_checks'].get(phase, {})
        for check_id, verdict in current.items():
            before = previous.get(check_id)
            if (before is None or before['verdict'] != 'preserved' or verdict['verdict'] != 'violated'
                    or before['comparison_frame'] != verdict['comparison_frame']):
                continue
            frame = verdict['comparison_frame']
            image = f'comparison_{frame:06d}.jpg'
            old_image = Path(baseline['source_review']['path']).with_name(image)
            new_image = Path(candidate['source_review']['path']).with_name(image)
            if not old_image.is_file() or not new_image.is_file():
                continue
            signature = verified_digest(old_image)
            if signature == verified_digest(new_image):
                disputes.append(dict(phase_id=phase, check_id=check_id, source_frame=frame,
                                     same_comparison_sha256=signature, source_phase_end_s=phases[phase][1]))
    if not disputes:
        return []
    old = Path(baseline['execution']['path']).with_name('execution.npz')
    new = Path(candidate['execution']['path']).with_name('execution.npz')
    with np.load(old, allow_pickle=False) as previous, np.load(new, allow_pickle=False) as current:
        clock = previous['reference_source_time_s']
        if not np.array_equal(clock, current['reference_source_time_s']):
            return []
        changed = np.zeros(len(clock), dtype=bool)
        for name in ('ctrl', 'qpos', 'qvel'):
            a, b = previous[name], current[name]
            if a.shape != b.shape or len(a) != len(clock):
                return []
            changed |= np.any(a != b, axis=1)
        indices = np.flatnonzero(changed)
        first_change = float(clock[indices[0]]) if len(indices) else None
    return [dict(row, first_actual_change_s=first_change)
            for row in disputes if first_change is None or row['source_phase_end_s'] < first_change]


def register(path, case, deliveries):
    """Record each complete independent result and retain the last proven action."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        changed = not path.is_file()
        state = (dict(schema=SCHEMA, case=case, selected=None, candidates={})
                 if changed else _read(path))
        if state['schema'] != SCHEMA or state['case'] != case:
            raise ValueError('This selection belongs to a different source or physical model.')
        selected = state['selected']
        for delivery in deliveries:
            if any(row['delivery'] == delivery for row in state['candidates'].values()):
                _verified(delivery)
                continue
            candidate = _measure(delivery, case)
            version = candidate['reference_version']
            if version in state['candidates']:
                raise ValueError('This control version already has an independent disposition.')
            if selected is None and candidate['action_passed']:
                selected = version
                candidate['selection'] = 'selected_independent_action_pass'
            elif not candidate['action_passed']:
                conflicts = (_shared_review_conflicts(state['candidates'][selected], candidate, case['phases'])
                             if selected else [])
                candidate['selection'] = ('review_conflict_keep_baseline' if conflicts else
                    'rejected_keep_verified_baseline' if selected else 'rejected_action_failed')
                if conflicts:
                    candidate['shared_review_conflicts'] = conflicts
            else:
                candidate['selection'] = 'preserve_verified_baseline_until_explicit_refinement_selection'
            state['candidates'][version] = candidate
            changed = True
        state['selected'] = selected
        if changed:
            dump(path, state)
        return _pin(path)


def read_binding(binding: Mapping, case):
    state = _read(_verified(binding))
    if state['schema'] != SCHEMA or state['case'] != case:
        raise ValueError('Selection does not bind the active source, model, and initialization.')
    selected = state['candidates'].get(state['selected'])
    if selected is None or selected['action_passed'] is not True:
        raise ValueError('No verified baseline exists in the supplied independent selection.')
    _verified(selected['delivery'])
    _verified(selected['execution'])
    _verified(selected['source_review'])
    candidate_rows = [
        {k: row[k] for k in ('reference_version', 'selection', 'failed_phases', 'shared_review_conflicts') if k in row}
        for row in state['candidates'].values() if row['failed_phases']]
    contested = any(row.get('shared_review_conflicts') for row in candidate_rows)
    return dict(selected_reference=state['selected'], original_delivery=selected['delivery'],
                source_review=selected['source_review'], nonselected_candidates=candidate_rows,
                selection_status='baseline_retained_review_conflict' if contested else 'verified_baseline',
                **({'next': 'Use the source-bound object measurement at the disputed frame. Preserve the measured '
                            'prefix and resolve the conflicting verdict before accepting a successor.'} if contested else {}))
