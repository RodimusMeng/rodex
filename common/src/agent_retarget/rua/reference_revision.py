"""Continue a terminal pre-execution reference session after host-tool repair.

Prior answers, failed tool effects and consumed budgets remain evidence. This
is a new implementation revision, never an exact resume of physical state.
"""
from pathlib import Path
import json
import shutil

from agent_retarget import decision_call
from agent_retarget.rgbd.visual_evidence import digest, write


def _interrupted_hand_state(work, item):
    session = work/'session'
    status_path = session/'SESSION.json'
    state_path = work/'RETAINED_HAND_STATE.json'
    if not status_path.is_file() or not state_path.is_file():
        return None
    status = json.loads(status_path.read_text())['status']
    if status not in {'budget_exhausted', 'no_actionable_progress', 'infrastructure_or_transport_error'}:
        return None
    from agent_retarget.retarget.stage_source import load as load_source

    record = json.loads(state_path.read_text())
    if (record['status'] != status or record['accepted'] is not False
            or Path(record['interrupted_session']).resolve() != session.resolve()):
        raise ValueError('Interrupted hand record does not match its terminal session')
    bundle = Path(record['bundle']).resolve()
    parent = Path(record['prepared']).resolve()
    if not all(path.is_relative_to(item['folder'].resolve()) for path in (bundle, parent)):
        raise ValueError('Interrupted hand state is outside its evolving reference')
    adapter = load_source(bundle)
    if (adapter.original_source_id != item['adapter'].original_source_id
            or digest(adapter.observed_scene) != digest(item['adapter'].observed_scene)
            or digest(parent/'model.mjb') != digest(item['parent']/'model.mjb')
            or digest(adapter.motion_path) != record['motion_sha256']
            or digest(adapter.geometry_path) != record['geometry_sha256']):
        raise ValueError('Interrupted hand state lost its original source, scene or version')
    return dict(adapter=adapter, parent=parent, hand_work=str(work), hand_status=status,
                grounding_pending=True, construction_carry=None)


def _completed_hand_state(item, value):
    from agent_retarget.retarget.stage_source import load as load_source
    from .reference_grounding import validate

    inputs = value['reference_inspection']['input_sha256']
    bundles = [Path(path) for path, sha in inputs.items()
               if Path(path).name == 'BUNDLE.json' and sha == value['source_receipt_sha256']]
    models = [Path(path) for path in inputs if Path(path).name == 'model.mjb']
    folder = item['folder'].resolve()
    if (len(bundles) != 1 or len(models) != 1 or
            not all(p.resolve().is_relative_to(folder) and digest(p) == inputs[str(p)]
                    for p in (*bundles, *models))):
        raise ValueError('Completed hand inspection needs its exact source and model in this reference')
    adapter = load_source(bundles[0].parent)
    parent = models[0].parent
    receipts = []
    for path in sorted(folder.glob('grounding_continuation_*/REFERENCE_GROUNDING.json')):
        proof = json.loads(path.read_text())
        if (proof['reference_motion_sha256'] == digest(adapter.motion_path)
                and proof['reference_geometry_sha256'] == digest(adapter.geometry_path)):
            receipts.append(path)
    if len(receipts) != 1:
        raise ValueError('Successful hand continuation needs one exact grounding receipt')
    validate(receipts[0], adapter)
    return dict(adapter=adapter, parent=parent, hand_work=str(receipts[0].parent),
                grounding_artifact=str(receipts[0]), grounding_pending=False, construction_carry=None)


def prepared_transport_state(output, plan, *,terminal_wait=None,static_preparations=None,static_requests=None,live=False):
    """Restore completed static preparation; never restore a live simulation.

    The saved model/reference/native initialization are reused byte-for-byte.
    A started whole-control search or review requires its own explicit state
    semantics and cannot pass this deliberately narrower restoration path.
    """
    from agent_retarget.retarget.stage_source import load as load_source
    from .reference_preparation import bound, describe
    output = Path(output).resolve()
    if json.loads((output/'PROVIDER_PLAN.json').read_text()) != plan:
        raise ValueError('Transport retry cannot change the provider plan')
    history, scenes, estimates = _history(output, terminal_wait=terminal_wait,
                                        allow_retained_decision=True)
    calls = [call for row in history for call in row['execution'].get('tool_calls', [])]
    forbidden = {'execute_reference', 'solve_reference', 'execute_prepared_reference',
                 'solve_prepared_reference', 'review_reference'}
    if any(call['name'] in forbidden for call in calls):
        raise ValueError('Started numerical execution/review needs separate continuation semantics')
    prepared = {}
    reserved = sorted((output/'candidates').glob('candidate_*'))
    for folder in reserved:
        if (folder/'execution').exists() or (folder/'solver').exists() or (folder/'source_review').exists():
            raise ValueError('A numerical attempt cannot be repeated as static preparation')
        parent = Path((static_preparations or {}).get(folder.name, folder/'prepared'))
        if not (parent/'protocol.json').exists():
            # Failed preparation still consumes its original candidate slot.
            continue
        adapter = load_source(folder/'inputs')
        if (parent/'reference.npz').is_file():bound(parent)
        else:
            protocol=json.loads((parent/'protocol.json').read_text())
            if (protocol.get('target_hand_proposal_owner')!='retarget'
                    or protocol.get('physical_model_sha256')!=digest(parent/'model.mjb')
                    or protocol.get('initialization_sha256')!=digest(parent/'INITIALIZATION.npz')
                    or protocol.get('source_motion_sha256')!=digest(adapter.motion_path)):
                raise ValueError('Static estimated preparation lost its model/source/initialization binding')
        if 'asset_cache' in plan: adapter.asset_cache = Path(plan['asset_cache'])
        request_path = folder/'REQUEST.json'
        request = (json.loads(request_path.read_bytes()) if request_path.is_file()
                   else (static_requests or {}).get(folder.name))
        if request is None:
            raise ValueError('Missing original static preparation request for '+folder.name)
        scene = request.get('scene_handle')
        if scene is None:
            parent_handle = request['parent_candidate']
            if parent_handle not in prepared:
                raise ValueError('Revised preparation has no verified original parent')
            scene = prepared[parent_handle]['scene_handle']
        prepared[folder.name] = dict(folder=folder, parent=parent, adapter=adapter, scene_handle=scene)
    # Check original public preparation/inspection facts against the actual
    # sealed files; do not rerun preparation, initialization, IK or a program.
    for call in calls:
        if not call['feedback']['ok']:
            continue
        result = call['feedback']['value']
        name = call['name']
        # Old tool names are understood only while reading a sealed receipt.
        if name == 'repair_upstream_reference':
            name = 'revise_visual_estimate'
        if name not in {'prepare_reference', 'prepare_provided_reference', 'inspect_prepared_reference',
                        'revise_visual_estimate', 'continue_grounded_reference'}:
            continue
        fields = {
            'prepare_reference': ['scene_handle', 'active_hands', 'hand_translation_camera_m', 'reason'],
            'prepare_provided_reference': ['reason'],
            'inspect_prepared_reference': ['candidate_handle', 'reference_frame_indices'],
            'revise_visual_estimate': ['candidate_handle', 'scene_handle', 'reason', 'reference_procedure'],
            'continue_grounded_reference': ['candidate_handle', 'reason'],
        }[name]
        arguments = dict(zip(fields, call['args']))
        arguments.update(call['kwargs'])
        handle = result.get('candidate_handle', arguments.get('candidate_handle'))
        if handle not in prepared:
            raise ValueError('Saved tool result lacks its actual prepared candidate')
        item = prepared[handle]
        value = result
        if name == 'continue_grounded_reference' and result.get('grounded_review_complete') is True:
            item.update(_completed_hand_state(item, value))
        elif name == 'continue_grounded_reference':
            # Historical inspection beneath this call uses the actual hand
            # version returned in its public workflow state.
            rows = result.get('reference_workflow', {}).get('references', [])
            recorded = next((r for r in rows if r.get('reference_handle') == handle), None)
            if recorded is not None:
                for work in sorted(item['folder'].glob('grounding_continuation_*')):
                    state = _interrupted_hand_state(work, item)
                    if (state is not None and recorded.get('hand_status') == state['hand_status']
                            and recorded['motion_sha256'] == digest(state['adapter'].motion_path)
                            and recorded['geometry_sha256'] == digest(state['adapter'].geometry_path)):
                        item.update(state)
            continue
        if name == 'revise_visual_estimate':
            value = result['inspection']
            expected_inspection = value['reference_inspection']
            matches = [folder for folder in (output/'reference_revisions').glob(f'{handle}_*')
                       if any(json.loads(p.read_text()) == expected_inspection
                              for p in (folder/'REFERENCE_INSPECTION.json', *folder.glob('reference_inspections/*.json'))
                              if p.is_file())]
            if len(matches) != 1:
                raise ValueError('Recorded owner correction needs its exact versioned reference inspection')
            folder = matches[0]
            rebase = json.loads((folder/'HAND_REBASE.json').read_text())
            if (rebase['previous_bundle_sha256'] != digest(item['adapter'].manifest)
                    or rebase['previous_motion_sha256'] != digest(item['adapter'].motion_path)
                    or rebase['previous_geometry_sha256'] != digest(item['adapter'].geometry_path)
                    or not rebase['source_clock_preserved'] or not rebase['hands_preserved']):
                raise ValueError('Restored owner correction lost its actual prior reference')
            item = dict(folder=folder, parent=folder/'prepared', adapter=load_source(folder/'inputs'),
                        scene_handle=result['scene_handle'], upstream_revision=int(folder.name.rsplit('_', 1)[1]))
            prepared[handle] = item
        evidence = result.get('estimate_evidence', result.get('upstream_repair'))
        if name in {'prepare_reference', 'revise_visual_estimate'} and evidence and plan.get('prelude_handoff'):
            from .reference_owner_handoff import retained_owner_state

            hand_work = item['folder']/'hand_refinement'
            state = retained_owner_state(dict(
                hand_session=hand_work/'session/SESSION.json',
                retained_hand_state=hand_work/'RETAINED_HAND_STATE.json',
                diagnosis=hand_work/('ESTIMATE_EVIDENCE.json' if 'estimate_evidence' in result else 'UPSTREAM_REPAIR_REQUIRED.json'),
            ), plan)
            request = dict(evidence)
            # The bridge's local aliases are resolved again against its receipts.
            request.pop('owner_image_handles', None)
            if (request != state['estimate_evidence']
                    or digest(item['adapter'].observed_scene) != digest(state['adapter'].observed_scene)):
                raise ValueError('Retained owner repair differs from the recorded tool result or scene')
            item.update(state)
            item.setdefault('upstream_revision', 0)
        elif name in {'prepare_reference', 'revise_visual_estimate'}:
            state = _interrupted_hand_state(item['folder']/'hand_refinement', item)
            if state is not None:
                item.update(state)
        indices = arguments.get('reference_frame_indices', [0])
        if (item['parent']/'reference.npz').is_file():
            actual = describe(item['parent'], item['adapter'].active_hands, indices)
        else:
            from agent_retarget.retarget.stage_source import inspect_source_reference
            archives = (item['folder']/'REFERENCE_INSPECTION.json', *item['folder'].glob('reference_inspections/*.json'))
            report = value['reference_inspection']
            if not any(path.is_file() and json.loads(path.read_text()) == report for path in archives):
                raise ValueError('Original reference inspection receipt is missing')
            if any(digest(p)!=h for p,h in report['input_sha256'].items()):
                raise ValueError('Original reference inspection binding changed')
            actual=dict(inspect_source_reference(item['adapter'],indices),reference_inspection=report,
                target_hand_proposal_available=False,target_hand_proposal_owner='reference' if live else 'retarget',
                geometry_model_sha256=digest(item['parent']/'model.mjb'),
                initialization=json.loads((item['parent']/'INITIALIZATION.json').read_text()),prepared_reference_executed=False)
        if 'initialization_contacts' not in value:
            actual.pop('initialization_contacts',None)
        expected = {k: v for k, v in value.items() if k in actual}
        if actual != expected:
            raise ValueError('Original preparation/inspection feedback no longer matches sealed inputs')
    if plan.get('prelude_handoff'):
        from .reference_owner_handoff import retained_owner_state

        for item in prepared.values():
            followups = sorted(item['folder'].glob('grounding_continuation_*'))
            if not followups:
                continue
            work = followups[-1]
            session = work/'session/SESSION.json'
            if not session.is_file():
                continue
            status = json.loads(session.read_text())['status']
            if status not in ('estimate_correction', 'upstream_repair_required'):
                state = _interrupted_hand_state(work, item)
                if state is not None:
                    item.update(state)
                continue
            state = retained_owner_state(dict(hand_session=session,
                retained_hand_state=work/'RETAINED_HAND_STATE.json',
                diagnosis=work/('ESTIMATE_EVIDENCE.json' if status == 'estimate_correction' else 'UPSTREAM_REPAIR_REQUIRED.json')), plan)
            if (digest(item['adapter'].observed_scene) != digest(state['adapter'].observed_scene)
                    or digest(item['parent']/'model.mjb') != digest(state['parent']/'model.mjb')):
                raise ValueError('Grounding continuation changed its bound physical scene')
            item.update(state)
    return dict(prepared=prepared, candidate_count=len(reserved), scene_candidates=scenes,
        estimate_inspections=estimates, prior_rounds=history,
        scene_calls_consumed=sum(c['name'] in {'fit_scene_surfaces','fit_scene_cuboid','complete_scene_support','fit_rgb_support'} for c in calls),
        pose_solves_consumed=sum(c['name'] == 'solve_robot_pose' for c in calls),
        estimate_calls_consumed=sum(c['name'] == 'inspect_estimates' for c in calls))


def _history(origin, visited=None, *, terminal_wait=None, allow_retained_decision=False):
    visited=set() if visited is None else visited
    if origin in visited:raise ValueError('Cyclic reference revision')
    visited.add(origin)
    status = json.loads((origin/'session/SESSION.json').read_text())
    if terminal_wait is not None:
        witness=json.loads(Path(terminal_wait).read_text())
        if witness.get('source')!='subprocess.Popen.wait' or type(witness.get('returncode')) is not int:
            raise ValueError('A real terminal host wait is required')
        pending=origin/'session'/f'round_{len(status["rounds"]):03d}'
        if (pending/'program').exists() or (pending/'model/decision.json').exists():
            raise ValueError('Unconsumed substantive work needs exact program continuation, never a redraw')
    elif status['status'] not in {'infrastructure_or_transport_error', 'budget_exhausted','no_actionable_progress'}:
        raise ValueError('Only a terminal reference revision can be continued')
    rounds=status['rounds'];history=[];scenes={};estimates={}
    inherited_path=origin/'CONTINUATION.json'
    if inherited_path.exists():
        inherited=json.loads(inherited_path.read_text());parent=Path(inherited['parent']).resolve()
        if digest(parent/'session/SESSION.json')!=inherited['parent_session_sha256']:
            raise ValueError('Parent session changed after continuation')
        history,scenes,estimates=_history(parent,visited,terminal_wait=inherited.get('parent_wait'))
        if inherited['prior_rounds']!=history:raise ValueError('Inherited history changed')
    for number,row in enumerate(rounds):
        if row['round']!=number:raise ValueError('Noncontiguous original history')
        folder=origin/'session'/f'round_{number:03d}'
        decision_call.audit_provenance(folder/'model',json.loads((folder/'model/call.json').read_text()))
        proposal=json.loads((folder/'model/decision.json').read_text())
        if proposal['program']!=row['program'] or proposal['explanation']!=row['explanation']:
            raise ValueError('History differs from substantive model answer')
        if json.loads((folder/'program/RESULT.json').read_text())!=row['execution']:
            raise ValueError('Original program result differs from history')
        if digest(folder/'program/program.py')!=row['execution']['program_sha256']:
            raise ValueError('Original generated program changed')
        for call in row['execution'].get('tool_calls',[]):
            if call['name'] in {'fit_scene_surfaces','fit_scene_cuboid','complete_scene_support','fit_rgb_support'} and call['feedback']['ok']:
                handle=call['feedback']['value']['scene_handle'];path=origin/'scenes'/handle
                if json.loads((path/'TOOL_RESULT.json').read_text())!=call['feedback']['value']:
                    raise ValueError('Original scene feedback changed')
                scene=json.loads((path/'SCENE.json').read_text())
                from agent_retarget.rgbd.scene_geometry import check_path
                check=json.loads(check_path(path/'SCENE.json').read_text())
                if (check['scene_sha256']!=digest(path/'SCENE.json') or
                    scene['supports']!=call['feedback']['value']['geometry_description']):
                    raise ValueError('Original scene geometry changed')
                if handle in scenes and scenes[handle]!=str(path/'SCENE.json'):
                    raise ValueError('Scene handle reused across revisions')
                scenes[handle]=str(path/'SCENE.json')
            if call['name']=='inspect_estimates' and call['feedback']['ok']:
                matches=[p.parent for p in (origin/'estimates').glob('*/TOOL_RESULT.json')
                         if json.loads(p.read_text())==call['feedback']['value']]
                if len(matches)!=1:raise ValueError('Original estimate inspection changed or ambiguous')
                path=matches[0];handle=path.name
                if handle in estimates:raise ValueError('Estimate handle reused across revisions')
                provenance=json.loads((path/'PROVENANCE.json').read_text())
                if any(digest(p)!=h for p,h in provenance['inputs'].items()):
                    raise ValueError('Original estimate input changed')
                estimates[handle]=str(path)
    if status['status']=='infrastructure_or_transport_error' and terminal_wait is None:
        pending=origin/'session'/f'round_{len(rounds):03d}'/'model'
        ledger=json.loads((pending/'call.json').read_text())
        if allow_retained_decision and ledger['status'] == 'complete' and not (pending.parent/'program').exists():
            from .image_delivery import verify_received_images

            decision_call.audit_provenance(pending, ledger)
            verify_received_images(pending/'RECEIVED_IMAGES.json')
            return history+rounds,scenes,estimates
        if ledger['status']!='transport_failed' or any((pending/n).exists() for n in ('decision.json','response.json','raw_response.txt')):
            raise ValueError('Unconsumed substantive reply cannot be redrawn')
        if decision_call.retry_kind(pending) not in {'empty_transport', 'provider_rejection'}:
            raise ValueError('Retain and handle substantive error response')
    return history+rounds,scenes,estimates


def restore(plan, output):
    origin = Path(plan['prior_revision']).resolve()
    old = json.loads((origin/'PROVIDER_PLAN.json').read_text())
    if set(plan)-set(old)-{'prior_revision','revision_reason'}:
        raise ValueError('Continuation cannot add unreviewed provider fields')
    for key, value in old.items():
        if key in {'prior_revision', 'revision_reason'}:
            continue
        if plan.get(key) != value:
            raise ValueError(f'Continuation changed original provider field: {key}')
    for path, signature in old['input_sha256'].items():
        if plan['input_sha256'].get(path) != signature or digest(path) != signature:
            raise ValueError('Continuation changed frozen source input')
    history,scenes,estimates=_history(origin)
    if not plan.get('revision_reason', '').strip():
        raise ValueError('A host revision must explain its mechanism change')
    traces = [call for row in history for call in row['execution'].get('tool_calls', [])]
    # Numerical execution needs its own checkpoint/continuation semantics. Do
    # not replay it as if a generic JSON session could restore simulator state.
    if any(t['name'] in {'execute_reference', 'solve_reference', 'execute_prepared_reference', 'solve_prepared_reference', 'revise_robot_reference', 'prepare_reference', 'prepare_provided_reference'} for t in traces):
        raise ValueError('A physical attempt requires explicit execution-state continuation')
    if (origin/'candidates').exists() and any((origin/'candidates').iterdir()):
        raise ValueError('Physical candidate artifacts cannot be silently repeated')
    remaining = plan.get('max_rounds', 4) - len(history)
    if remaining < 1:
        raise ValueError('Original logical-round budget is exhausted')
    shutil.copytree(origin/'observations', output/'observations')
    if (origin/'perception').exists():
        # Immutable provider artifacts and consumed calls survive a host-code
        # continuation. Do not infer again or refund a failed provider call.
        shutil.copytree(origin/'perception', output/'perception')
    record = dict(parent=str(origin), parent_session_sha256=digest(origin/'session/SESSION.json'),
                  prior_rounds=history, remaining_logical_rounds=remaining,
                  scene_candidates=scenes,
                  estimate_inspections=estimates,
                  scene_calls_consumed=sum(t['name'] in {'fit_scene_surfaces','fit_scene_cuboid'} for t in traces),
                  exact_physical_resume=False, completed_programs_replayed=False,
                  reason=plan['revision_reason'])
    write(output/'CONTINUATION.json', record)
    return record
