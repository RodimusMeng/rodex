"""Finish a raw Prelude author's recorded construction before handing the scene to its reviewer."""
import json
from pathlib import Path

from agent_retarget.common import digest, dump, verified_digest


def _read(path):
    return json.loads(path.read_bytes())


def construction_workspace(root, handle, request):
    """Recover the fully committed scene for this exact request, even before STATE publication."""
    folders = [root/handle, *sorted(root.glob(handle+'_construction_*'))]
    for folder in folders:
        identity = folder/'CONSTRUCTION_REQUEST.json'
        revision = folder/'revision/REVISION.json'
        if identity.is_file() and _read(identity) == request and revision.is_file():
            return folder, revision
    folder = folders[0]
    if folder.exists():
        index = 1
        while (root/f'{handle}_construction_{index:03d}').exists():
            index += 1
        folder = root/f'{handle}_construction_{index:03d}'
    folder.mkdir()
    dump(folder/'CONSTRUCTION_REQUEST.json', request)
    return folder, None


def _requested_construction(session):
    """Use the last actual constructor request from this author, including its original arguments."""
    rounds = {row['round']: row for row in _read(session/'SESSION.json')['rounds']}
    from .session_continuation import local_round_files
    for result_path in local_round_files(session,'program/RESULT.json',reverse=True):
        execution = _read(result_path)
        for call in reversed(execution.get('tool_calls', [])):
            if call['name'] not in ('prepare_completed_scene', 'prepare_collision_revision'):
                continue
            program = result_path.with_name('program.py')
            from agent_retarget.decision_call import audit_provenance
            from .retained_sse import recover_final_sse_item
            model = result_path.parents[1]/'model'
            ledger = _read(model/'call.json')
            if ledger.get('status') == 'complete':
                decision = audit_provenance(model, ledger)
            else:
                prior = model/'RETAINED_FINAL_SSE_ITEM.json'
                if not prior.is_file():
                    raise ValueError('The author has no witnessed final response for its constructor request')
                decision, evidence = recover_final_sse_item(model, ledger)
                if evidence != _read(prior):
                    raise ValueError('Retained scene author response differs from its same-session receipt')
            witnessed = rounds.get(int(result_path.parents[1].name.split('_')[-1]))
            if witnessed and (witnessed['execution'] != execution or witnessed['program'] != decision['program']):
                raise ValueError('Constructor arguments differ from the recorded author round')
            if program.read_text() != decision['program'] or verified_digest(program) != execution['program_sha256']:
                raise ValueError('Scene construction request differs from the recorded author program')
            if not witnessed:
                continue
            return dict(tool=call['name'], args=call.get('args', []), kwargs=call.get('kwargs', {}),
                        failed=call.get('feedback', {}).get('ok') is False,
                        result=str(result_path), result_sha256=digest(result_path))
    return None


def _unique_placements(work):
    """Install only complete, unambiguous placements for this card's specific construction orders."""
    wanted = {}
    for handle, finding in work.initial_entities.items():
        if finding.get('construction_order') and finding.get('card_entity'):
            if finding.get('source_task_card') != work.plan.get('source_task_card'):
                return []
            wanted[handle] = []
    if not wanted:
        return []
    for handle, reg in work.registrations.items():
        entity = reg['entity_handle']
        if entity not in wanted:
            continue
        path = Path(reg['path'])
        if verified_digest(path) != reg['sha256']:
            raise ValueError('Scene registration changed after its author acquired it')
        packet = _read(path)
        index = packet.get('selected')
        if index is None:
            continue
        if type(index) is not int or not 0 <= index < len(packet['objects']):
            raise ValueError('Invalid selection in the registration result')
        fit = packet['objects'][index]
        if fit.get('registration_accepted') is not True:
            continue
        asset = work.assets.get(fit.get('asset_provenance', {}).get('original_asset_id'), {})
        if asset.get('usdcraft_native') and (fit.get('template_shape_estimate')
                                            or fit.get('mesh_sha256') != asset.get('mesh_sha256')):
            continue
        # A signed decision to omit, reuse a plane, or revisit evidence takes precedence.
        wanted[entity].append(handle)
    if any(len(options) != 1 for options in wanted.values()):
        return []
    return [options[0] for options in wanted.values()]


def finish_author(work, session):
    """Use an installed candidate or the author's concrete inputs, preserving the original role budgets."""
    from .program import ToolFeedbackError
    from .scene_completion import _verified_scene_delivery

    if not work.plan.get('prelude_raw_origin') or not work.plan.get('source_task_card'):
        return None
    session = Path(session)
    context = session/'CONTEXT.json'
    log = session/'SESSION.json'
    if not context.is_file() or not log.is_file() or _read(log).get('stage') != 'reference.scene_completion':
        return None
    work.functional_scope_active = 'functional_scene_scope' in _read(context)
    work.verify()
    if work.scenes:
        handle = next(reversed(work.scenes))
    else:
        if work.remaining_calls('revised_review') < 1:
            return None
        request = _requested_construction(session)
        reserved = work.counts['scene_candidates']
        reclaim = False
        if reserved >= work.limits['scene_candidates']:
            # Older hosts charged a slot before starting the compiler. The same failed
            # author request may reclaim that slot only if no real revision was committed.
            parents = {work.root, session.parent}
            cp = work.cfg.get('tool_checkpoint')
            if cp:
                parents.add(Path(cp['path']).parent)
            reclaim = (reserved == 1 and request and request['failed'] and
                       work.role_calls['revised_review'] == 0 and
                       not any(p for root in parents for p in root.glob('scene_*/**/REVISION.json')))
            if not reclaim:
                return None
        if request is None:
            placements = _unique_placements(work)
            if not placements:
                return None
            request = dict(tool='prepare_completed_scene', args=[], kwargs=dict(
                registration_handles=placements, stationary_evidence_frames=[],
                reason='Install the unique qualified placement for every source-bound construction order.'))
        methods = {'prepare_completed_scene': work.prepare_scene, 'prepare_collision_revision': work.prepare_collision_revision}
        from .session import implementation_identity
        path = work.root/'AUTHOR_CONSTRUCTION_HANDOFF.json'
        identity = dict(plan_sha256=verified_digest(work.plan_path), request=request,
                        registrations={k:v['sha256'] for k,v in work.registrations.items()},
                        code=implementation_identity())
        if path.is_file():
            prior = _read(path)
            if prior.get('identity') == identity and prior.get('status') == 'construction_requires_revision':
                return None
        from .session_continuation import local_round_files
        latest_input = next(local_round_files(session,'model/input.json',reverse=True), None)
        if not latest_input:
            return None
        previous_request = work.model_request
        used_input = (Path(request['result']).parents[1]/'model/input.json'
                      if 'result' in request else latest_input)
        work.model_request = lambda: used_input
        if reclaim:
            work.counts['scene_candidates'] -= 1
        try:
            result = methods[request['tool']](*request['args'], **request['kwargs'])
        except ToolFeedbackError as error:
            # Keep a reproducible author precondition as a work item. Provider/infrastructure
            # faults propagate so that the dispatcher can continue the same checkpoint.
            if 'provider' in str(error).lower() or 'timed out' in str(error).lower():
                raise
            dump(path, dict(status='construction_requires_revision', identity=identity, reason=str(error)))
            return None
        finally:
            if reclaim and not work.scenes:
                work.counts['scene_candidates'] = reserved
            work.model_request = previous_request
        handle = result['scene_handle']
        dump(path, dict(status='candidate_installed', identity=identity, scene=handle,
                        revision_sha256=work.scenes[handle]['sha256']))
    row = work.scenes[handle]
    if digest(row['revision']) != row['sha256']:
        raise ValueError('Installed scene changed after construction')
    if row.get('review') is None:
        if not _read(Path(row['revision'])).get('handoff'):
            return None
        # A reviewer may have committed its last answer before updating the scene state.
        verdict = Path(row['revision']).parent/'scene_review/SCENE_REVIEW.json'
        if work.remaining_calls('revised_review') < 1 and not verdict.is_file():
            return None
        work.review_scene(handle, 'Check the installed candidate against the original task in the reserved independent reviewer.')
    return _verified_scene_delivery(work, handle, require_numeric=bool(work.plan.get('reconstruction_audit_required')))
