"""The Prelude scene owner decides. The host binds the exact deliverable."""
import json
import re
from pathlib import Path

from .prelude_delivery import bind, dump, read

KIND = 'prelude_owner_scene_decision_v1'
HANDOFF_FILES = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'protocol.json')
DECISION_HELP = (
    'Review the actual compiled scene with source video, GT when available, project or DexAgent '
    'skills and the workbench. You choose the relevant functional checks. '
    'Set scene_ready=true in review_completed_scene only when the selected scene and reset '
    'are ready for handoff: original/settled/delivered pose fidelity, actual working material interfaces, source-duration passive support, clearance and counterpart stability as relevant. Use the existing workbench capability checks; docked or directly driven motion alone does not prove the source functional interface. Use scene_ready=false to retain a partial conclusion and keep working. '
    'Failed or inconclusive experiments can be kept alongside that decision. '
    'Own the physical scene before handoff: all tracked objects and relevant background supports, their real functional geometry, feasible source paths, and passive initial/terminal poses. Do not leave known scene deficiencies for downstream. Reuse and adapt proven assets and their functional checks. When geometry needs repair, send a targeted author order or select another installed candidate. '
    'Target-hand control and full source action execution belong downstream.'
)


def compiled_files(prepared):
    root = Path(prepared).resolve()
    names = (*HANDOFF_FILES, 'INPUT_ADMISSION.json')
    return {name: bind(root/name) for name in names if name in HANDOFF_FILES or (root/name).is_file()}


def verify_decision(record, *, prepared=None, manifest=None, source_card=None):
    if (record.get('scene_acceptance_kind') != KIND or record.get('status') != 'stage_complete'
            or record.get('passed') is not True or record.get('owner_scene_ready', True) is not True
            or not record.get('owner_signoff')
            or record.get('independent_review_executed') is not False):
        raise ValueError('An explicit current Prelude owner signature is required')
    files = record['compiled']
    if any(record['input_sha256'].get(ref['path']) != ref['sha256'] for ref in
           (*files.values(), record['owner'], record['manifest'], *(record['evidence'] or ()))):
        raise ValueError('Prelude signature omits a declared dependency')
    if prepared is not None and compiled_files(prepared) != files:
        raise ValueError('Prelude signature belongs to a different compiled scene, reset or bindings')
    if manifest is not None and bind(manifest) != record['manifest']:
        raise ValueError('Prelude signature belongs to a different source manifest')
    if source_card is not None and record.get('source_card') != source_card:
        raise ValueError('Prelude signature belongs to a different source card')
    if record.get('source_card') and record['input_sha256'].get(record['source_card']['path']) != record['source_card']['sha256']:
        raise ValueError('Prelude signature omits the source card')
    for path, signature in record['input_sha256'].items():
        if bind(path)['sha256'] != signature:
            raise ValueError('Prelude scene dependency changed: '+path)
    return True


def retained_owner_input(request, *, reason, checks, scene_ready):
    """Read only the exact sealed source-role program when its derived decision is absent."""
    from agent_retarget import decision_call
    from .retained_sse import recover_final_sse_item
    from .program import _check_inputs
    from agent_retarget.common import verified_digest

    model = request.parent
    folder = model.parent
    session = folder.parent
    marker = model/'RETAINED_FINAL_SSE_ITEM.json'
    if (model.name != 'model' or not re.fullmatch(r'round_[0-9]{3,}', folder.name)
            or not marker.is_file() or (model/'response.json').exists()):
        return False
    try:
        stage = json.loads((session/'SESSION.json').read_bytes())['stage']
        call = json.loads((model/'call.json').read_bytes())
        uid = call['request_uid']
        tools = json.loads((session/'TOOLS.json').read_bytes())
        if (stage != 'reference.scene_completion' or call['stage'] != stage
                or call['status'] != 'invalid_response' or call['round'] != int(folder.name[6:])
                or not re.fullmatch(r'[0-9a-f]{32}', uid)
                or verified_digest(request) != call['input_sha256']
                or json.loads(request.read_bytes())['tools'] != tools
                or json.loads((model/'requests'/f'{uid}.json').read_bytes()) != call):
            return False
        item, proof = recover_final_sse_item(model, call)
        if (json.loads(marker.read_bytes()) != proof or not item.get('program')
                or decision_call.audit_provenance(model, call) != item):
            return False
        program = folder/'program'
        if ((program/'program.py').read_text() != item['program']
                or json.loads((program/'TOOLS.json').read_bytes()) != tools):
            return False
        frozen = json.loads((program/'EXECUTION_POLICY.json').read_bytes())['input_sha256']
        if (set(frozen) != {'program.py','CONTEXT.json','TOOLS.json','OUTPUT_CONTRACT.json'}
                or not _check_inputs(program, frozen)['verified']):
            return False
        intent = json.loads((program/'TOOL_INTENT.json').read_bytes())
        tool = intent['tool']
        if (intent['program_sha256'] != frozen['program.py'] or tool['name'] != 'review_completed_scene'):
            return False
        # Confirm that this is the real owner call, including its readiness
        # decision. The ordinary program runtime supplies canonical arguments.
        names = ('scene_handle','reason','functional_checks','scene_ready')
        args, kwargs = tool['args'], tool['kwargs']
        if len(args) > len(names) or set(names[:len(args)]) & kwargs.keys() or set(kwargs) - set(names):
            return False
        given = dict(zip(names,args), **kwargs)
        return (given.get('reason') == reason
                and (given.get('functional_checks') or []) == list(checks)
                and (False if given.get('scene_ready') is None else given['scene_ready']) is scene_ready)
    except (OSError, ValueError, TypeError, KeyError, AssertionError, IndexError):
        return False


def sign(publication, output, *, owner_request, reason, checks=(), scene_ready=False):
    """Persist a decision from a real owner tool call, with no new simulation or review."""
    from .program import ToolFeedbackError
    if type(scene_ready) is not bool:
        raise ToolFeedbackError('Use a boolean for scene_ready.')
    decision = reason.removeprefix('Sign off:').strip()
    if not decision:
        return dict(status='owner_signoff_pending', passed=False, reconstruction_requests=[], model_calls=0,
                    next_action=DECISION_HELP)
    request = Path(owner_request).resolve(strict=True)
    session = request.parents[2]
    owner = bind(request)
    context = json.loads((session/'CONTEXT.json').read_text())
    role = json.loads((session/'SESSION.json').read_text())
    source_id = publication['source_id']
    if (role['stage'] not in ('reference.prelude', 'reference.scene_completion')
            or context.get('source_id') != source_id or request.name != 'input.json'
            or not ((request.parent/'decision.json').is_file()
                    or retained_owner_input(request,reason=reason,checks=checks,scene_ready=scene_ready))):
        raise ValueError('Sign-off request does not belong to the active Prelude scene owner')
    prepared = Path(publication['prepared']).resolve()
    manifest = bind(publication['manifest'])
    source_card = publication.get('source_task_card')
    files = compiled_files(prepared)
    declared = publication['input_sha256']
    frozen = {ref['path']:ref['sha256'] for ref in (*files.values(), manifest)}
    if source_card:
        frozen[source_card['path']] = source_card['sha256']
    if any(declared.get(name) != digest for name,digest in frozen.items()):
        raise ValueError('Scene owner must sign the exact bound source and installed scene')
    for name in ('SUPPORTS.json','RECONSTRUCTED_BACKGROUND.json','ASSETS.json','BACKGROUND_BINDINGS.json',
                 'COLLISION_PROVIDER.json','SCENE_MEMBERSHIP.json','INITIALIZATION.json'):
        path = str((prepared/name).resolve())
        if path in declared:
            frozen[path] = declared[path]
    import mujoco
    import numpy as np
    from .native_initial_boundary import load_compiled_state

    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if model.nu or any(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,name)>=0
                       for name in ('left_palm','right_palm')):
        raise ToolFeedbackError('Choose the compiled object-only scene. Target-hand installation belongs downstream.')
    state = load_compiled_state(model, prepared/'INITIALIZATION.npz')
    if not (np.isfinite(state.qpos).all() and np.isfinite(state.qvel).all()):
        raise ToolFeedbackError('The selected model has a non-finite initial state.')
    evidence = []
    if checks:
        from .prelude_semantic_handoff import SourceOperation
        from .prelude_functional_verifier import TASK_INPUTS, measure_command, seal, submission_scope

        operation = SourceOperation(source_card,publication['manifest']) if source_card else None
        mounted = {name:files[name] for name in TASK_INPUTS}
        if source_card:
            mounted['task_card.json'] = source_card
        folder = Path(output).parent/'evidence'
        for i, entry in enumerate(checks):
            relations=entry.get('relation_ids') or []
            frames=entry.get('source_frames') or []
            if not relations:
                # Owner-provided frame labels on a generic diagnostic do not
                # turn it into a source-relation certificate.
                item = measure_command(session,entry['job'],entry['artifact'],mounted)
                folder.mkdir(parents=True,exist_ok=True)
                path = folder/f'{i:03d}.json'
                dump(path,dict(execution=item,object_id=entry.get('object_id'),kind='owner_workbench_diagnostic',
                               **({'owner_source_frames':frames} if frames else {})))
                ref = bind(path)
            else:
                if not operation:
                    raise ToolFeedbackError('Use a generic workbench receipt without relation labels when no source card exists.')
                if not frames:
                    item=measure_command(session,entry['job'],entry['artifact'],mounted)
                    scope=submission_scope(read(item['measurements']),entry['job'],entry['artifact'])
                    if not scope or scope['object_id']!=entry['object_id'] or set(scope['relation_ids'])!=set(relations):
                        raise ToolFeedbackError('Use the returned scene_review_arguments for the measured relations and frames.')
                    frames=scope['source_frames']
                ref = seal(folder/f'{i:03d}.json',session,entry['job'],entry['artifact'],prepared,operation,
                    source_id,entry['object_id'],relations,frames)
                item = read(ref)['execution']
            evidence.append(ref)
            frozen.update(item['files'])
            frozen[ref['path']] = ref['sha256']
    frozen[owner['path']] = owner['sha256']
    record = dict(schema='dex-source-scene-coverage-v2',scene_acceptance_kind=KIND,
        status='stage_complete' if scene_ready else 'owner_signoff_pending',
        passed=scene_ready,owner_scene_ready=scene_ready,
        geometry_coverage_passed=scene_ready,initialization_passed=scene_ready,
        initialization_verified='readable finite bound compiled state',source=source_id,owner=owner,
        owner_signoff=decision if scene_ready else None,compiled=files,manifest=manifest,source_card=source_card,evidence=evidence,
        input_sha256=frozen,model_calls=0,independent_review_executed=False,reconstruction_requests=[],
        scene_revision_required=False,inventory_complete=scene_ready,images=[],
        review=dict(accepted_by='Prelude scene owner' if scene_ready else None,source_reference_unchanged=True))
    if scene_ready:
        verify_decision(record,prepared=prepared,manifest=publication['manifest'],source_card=source_card)
    else:
        record.update(owner_assessment=decision,next_action=DECISION_HELP)
        for path, signature in frozen.items():
            if bind(path)['sha256'] != signature:
                raise ValueError('Prelude assessment dependency changed: '+path)
    output=Path(output)
    if output.is_file() and read(bind(output)) != record:
        raise ValueError('A different owner decision already occupies this immutable receipt')
    if not output.is_file():
        dump(output,record)
    return record
