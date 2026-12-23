"""Recover only a completed scene from the original Prelude owner."""
import json
from pathlib import Path

from agent_retarget.common import atomic_text, dump, verified_digest
from agent_retarget.retarget.stage_source import load
from .compiled_owner_session import owner_ready
from .scene_completion import SceneCompletionTools, _verified_scene_delivery


def _read(path):
    return json.loads(path.read_bytes())


def _pin(path):
    return dict(path=str(path), sha256=verified_digest(path))


def _snapshot(path, folder):
    """A mutable checkpoint can advance during review. Pin its exact bytes before restoration."""
    value = path.read_text()
    import hashlib
    signature = hashlib.sha256(value.encode()).hexdigest()
    target = folder / (signature + '.json')
    if not target.exists():
        atomic_text(target, value)
    if verified_digest(target) != signature:
        raise ValueError('Different contents at the immutable scene-author checkpoint')
    return target


def resume_delivery(plan_path, stage):
    """Called inside the ordinary intake lock. A negative verdict remains attached to its model."""
    from .prelude_provided_scene import compiled_delivery
    from .scene_review_checkpoint import retained_review
    from .prelude_construction import retained_construction

    stage = Path(stage).resolve()
    root = stage / 'scene_completion'
    plan = _read(plan_path)
    completion_path = root / 'COMPLETION.json'
    state_path = root / 'STATE.json'
    findings_path = root / 'INITIAL_REVIEW_FINDINGS.json'
    if not (plan.get('prelude_raw_origin') and plan.get('source_task_card') and
            state_path.is_file() and findings_path.is_file()):
        return None

    state = _read(state_path)
    completion = _read(completion_path) if completion_path.is_file() else {}
    if completion.get('session'):
        session = Path(completion['session']).resolve()
        if session.parent.parent != root or verified_digest(session) != completion['session_sha256']:
            raise ValueError('Author completion belongs to a different work order or session')
    else:
        # No final author record. Only finish an already installed candidate.
        sessions = list(root.glob('session*/SESSION.json'))
        if not state['scenes'] or len(sessions) != 1:
            return None
        session = sessions[0]
    if not (state['scenes'] or state['registrations'] or state['collision_candidates'] or state.get('appearances')):
        return None
    from .session_continuation import local_round_files
    inputs = list(local_round_files(session.parent,'model/input.json'))
    saved = _read(session)
    if not inputs or not owner_ready(saved):
        return None
    value = saved['value']
    if not value.get('scene_handle'):
        return None
    from .library_closeout import check
    specs = _read(session.parent/'TOOLS.json')
    obligation = next((t for t in specs if t['name'] == 'record_case_retrospective'), None)
    if obligation and 'confirmed_use' in obligation['arguments']['properties'] and not check(session.parent, value):
        raise ValueError('Missing recorded owner Library receipt')

    handoff = stage / 'INPUT.json'
    parent = _read(handoff)
    findings = _read(findings_path)
    review = Path(findings['source_review_path']).resolve()
    bound = parent['input_sha256'].get(str(review))
    if review.parent.parent != stage or bound != findings['source_review_sha256'] or verified_digest(review) != bound:
        raise ValueError('Initial scene finding no longer matches the original model and review')
    original = _read(review)
    if original.get('passed') is not False:
        return None
    if original.get('status') == 'construction_required':
        retained_construction(original, review, bound)
    else:
        retained_review(review.parent, bound)
    source = load(stage / 'source')
    if (source.original_source_id != _read(session.parent/'CONTEXT.json').get('source_id')
            or Path(parent['prepared']).resolve() != stage / 'prepared'):
        raise ValueError('Retained scene author and input belong to different sources')
    storage = stage / 'scene_author_continuations'
    storage.mkdir(exist_ok=True)
    seed_signature = verified_digest(state_path)
    area = storage / seed_signature
    area.mkdir(exist_ok=True)
    request = area / 'PLAN.json'
    # The published provider plan may have been serialized differently. Match its actual values first.
    published = stage / 'PROVIDER_PLAN.json'
    prior_plan = published if published.is_file() else Path(plan_path)
    if _read(prior_plan) != plan:
        raise ValueError('Retained scene author has a different source or provider plan')
    checkpoint = dict(path=str(state_path), sha256=seed_signature, session=str(session), session_sha256=verified_digest(session),
                      prior_plan=str(prior_plan), prior_plan_sha256=verified_digest(prior_plan))
    plan['scene_completion'] = dict(plan['scene_completion'], tool_checkpoint=checkpoint, initial_review=_pin(review))
    if request.exists():
        if _read(request) != plan:
            raise ValueError('The retained scene-author request changed after installation')
    else:
        dump(request, plan)
    destinations = sorted(area.glob('work_*'))
    current = next((d for d in reversed(destinations) if (d/'STATE.json').is_file()), None)
    restoration = None
    if current is None:
        current = area / ('work_%04d' % len(destinations))
    else:
        snapshot = _snapshot(current/'STATE.json', area)
        restoration = area / ('restore_' + snapshot.stem + '.json')
        payload = dict(kind='scene_completion_engineering_restoration', workspace=str(current),
                       source_id=source.original_source_id, completed_tools_replayed=False, original_answers_redrawn=False,
                       snapshot=str(snapshot), input_sha256={str(snapshot):snapshot.stem, str(request):verified_digest(request)})
        if restoration.exists() and _read(restoration) != payload:
            raise ValueError('Unexpected scene author restoration')
        if not restoration.exists():
            dump(restoration, payload)

    work = SceneCompletionTools(request, source, original, current, lambda:inputs[-1],
            prior_model_calls=state['model_calls_by_role']['initial_review'],
            initial_review_source=review, state_restoration=restoration)
    chosen = _verified_scene_delivery(work, value['scene_handle'],
        require_numeric=bool(work.plan.get('reconstruction_audit_required')))
    if not chosen:
        return None
    scene_result = dict(handoff=chosen['handoff'], scene_review=chosen['review'], scene_coverage_passed=True,
                        model_calls=work.model_calls_used, new_environment_identity=True,
                        scene_completion=str(current/'STATE.json'), reconstruction_requests=[])
    delivery = compiled_delivery(scene_result, stage)
    from .pipeline import provided_handoff
    provided_handoff(delivery, stage)
    dump(area/'DELIVERY.json', delivery)
    return delivery
