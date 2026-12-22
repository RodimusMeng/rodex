"""Publish an already completed, source-bound native role without repeating its computation."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import time

from agent_retarget.common import dump
from .perception import digest


def load_json(path):
    return json.loads(Path(path).read_bytes())


def seal(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def bound_file(binding):
    path = Path(binding['path']).resolve()
    if digest(path) != binding['sha256']:
        raise ValueError(f'Retained native evidence changed: {path.name}')
    return path


def verify_inputs(inputs, evidence):
    for name, signature in inputs.items():
        path = Path(name).resolve()
        if digest(path) != signature:
            raise ValueError(f'Retained original evidence changed: {path.name}')
        evidence[str(path)] = signature


def verify_source(plan_path, reference):
    from agent_retarget.retarget.upstream import load
    from agent_retarget.retarget.contracts import validate_protocol
    from .prelude_semantic_handoff import SourceOperation
    from .scene_review import verify_live_provided_scene

    task = load_json(plan_path)
    if task.get('execution_route', 'native_dynamics') != 'native_dynamics':
        raise ValueError('A completed native publication belongs to the native execution route')
    plan = (Path(plan_path).parent/task['reference_plan']).resolve()
    original = load_json(plan)
    source, _ = load(reference)
    manifest = Path(source['manifest']).resolve()
    expected = original['input_sha256'].get(original['manifest'])
    if not expected or digest(manifest) != expected or load_json(manifest)['sequence_id'] != task['name']:
        raise ValueError('Native publication differs from the original task source identity')
    protocol = load_json(source['protocol'])['config']
    if protocol != validate_protocol(original['protocol']):
        raise ValueError('Native publication changed the original task physics protocol')
    # Allow old paths moved to approved project storage, but preserve the original
    # strong input content identity (official trajectories, camera, GT and assets).
    current_inputs = {}
    for path, signature in source['input_sha256'].items():
        current_inputs.setdefault(Path(path).name, set()).add(signature)
    for path, signature in original['input_sha256'].items():
        name = Path(path).name
        if name in ('motion.npz', 'geometry.npz', 'camera.npz', 'camera.json',
                    'body_context.npz', 'ORIGINAL_GT.json', 'ASSET_RECEIPT.json'):
            if signature not in current_inputs.get(name, set()):
                raise ValueError(f'Native publication changed the original strong input {name}')
    if not source.get('source_task_card'):
        raise ValueError('Native publication requires its signed source operation')
    operation = SourceOperation(source['source_task_card'], manifest)
    if estimate := source.get('prelude_scene_plan'):
        from .prelude import read_compiled_estimate
        estimate_path = bound_file(estimate)
        if source['input_sha256'].get(str(estimate_path)) != estimate['sha256']:
            raise ValueError('Retained estimated scene plan differs from the reference')
        accepted = read_compiled_estimate(load_json(estimate_path))
        if (accepted['manifest'] != seal(source['manifest']) or
                digest(Path(accepted['prepared'])/'model.mjb') != digest(Path(source['prepared'])/'model.mjb')):
            raise ValueError('Retained estimated scene differs from its accepted compilation')
        review_path = bound_file(accepted['review'])
    else:
        verify_live_provided_scene(source)
        review_path = Path(source['scene_review']).resolve()
    review = load_json(review_path)
    if review.get('status') != 'stage_complete' or review.get('passed') is not True:
        raise ValueError('Native publication requires completed scene acceptance')
    evidence = {}
    verify_inputs(source['input_sha256'], evidence)
    verify_inputs(review['input_sha256'], evidence)
    for path in (plan_path, plan, reference, review_path):
        item = seal(path)
        evidence[item['path']] = item['sha256']
    return task, source, operation, protocol, evidence, review_path


def verify_execution_files(root, execution, evidence):
    from ..retarget.contact_evidence import ReplayContacts
    for name in ('model.mjb', 'execution.npz', 'protocol.json', 'CONTACTS.json',
                 'contact_observations.json', 'OPERATION_CONTACTS.json'):
        if name not in execution['input_sha256']:
            continue
        signature = execution['input_sha256'][name]
        path = root/name
        if name == 'CONTACTS.json' and ReplayContacts.is_indexed(path):
            contacts = ReplayContacts(path, signature)
            verify_inputs(contacts.bindings, evidence)
        else:
            verify_inputs({str(path): signature}, evidence)


def verify_owner_evidence(host, trial, value, completed, evidence):
    for path, receipt in host._owner_phase_receipts(trial).values():
        if receipt['source'] != seal(host.source['manifest']):
            raise ValueError('Owner phase observations belong to another source')
        links = [receipt['source'], *(image[key] for image in receipt['evidence']
                                     for key in ('original_image', 'image', 'request'))]
        links.extend(item for measurement in receipt['matched_measurements'].values()
                     for workbench in measurement.get('workbench', []) for item in workbench['seals'])
        if prefix := receipt.get('identical_prefix'):
            links.extend([prefix['phase_assessment'], prefix['parent_execution']])
            parent_path = bound_file(prefix['parent_execution'])
            parent = load_json(parent_path)
            archives = [parent['input_sha256']['execution.npz'],
                        value['execution']['input_sha256']['execution.npz']]
            if prefix['execution_archives'] != archives:
                raise ValueError('Reused phase refers to a different pair of execution archives')
            links.append(dict(path=str(parent_path.parent/'execution.npz'), sha256=archives[0]))
        evidence[str(path.resolve())] = digest(path)
        for item in links:
            evidence[str(bound_file(item))] = item['sha256']
    gt = value.get('owner_gt_review')
    if gt != completed.get('owner_gt_review'):
        raise ValueError('Published GT certificate differs from the selected replay')
    if gt:
        from .terminal_gt_backtrace import validate_owner_gt_judgments
        path = bound_file(gt)
        certificate = load_json(path)
        ids = certificate['measured_check_ids']
        if (path != (Path(trial['path'])/'OWNER_GT_SIGNOFF.json').resolve() or
                certificate['schema'] != 'owner-source-gt-judgment-v1' or
                certificate['execution'] != trial['execution_receipt'] or
                certificate['source_task_card'] != host.operation.binding or
                not ids or len(set(ids)) != len(ids)):
            raise ValueError('GT certificate differs from the signed source, replay or check set')
        validate_owner_gt_judgments([dict(check_id=check_id) for check_id in ids], certificate['review'])
        evidence[str(path)] = gt['sha256']


def verify_completed_stage(plan_path, reference, stage):
    from agent_retarget import decision_call
    from .native_dynamics import same_source_operation, verify_replay_pair
    from .native_operation_cycle import NativeOperationCycle, binding
    from .session_continuation import round_folder

    stage = Path(stage).resolve()
    result_path = stage/'NATIVE_DYNAMICS_RESULT.json'
    result = load_json(result_path)
    if result.get('operation_status') != 'verified' or result.get('operation_session_status') != 'stage_complete':
        raise ValueError('The original native role has not completed its verified operation')
    task, source, operation, protocol, evidence, scene_review_path = verify_source(plan_path, reference)
    prepared = Path(source['prepared']).resolve()
    initial_receipt = stage/'NATIVE_DYNAMICS_INPUT.json'
    native_input = load_json(initial_receipt)
    if delivery := native_input.get('kinematic_delivery'):
        from .kinematic_retarget import read_prepared
        delivery_path = bound_file(delivery)
        recorded = load_json(delivery_path)
        if not recorded.get('scene_evidence'):
            raise ValueError('Historical kinematic handoff has no retained scene evidence for read-only publication')
        prepared, effective = read_prepared(delivery, reference, return_source=True)
        if (effective['manifest'] != source['manifest'] or
                effective.get('source_task_card') != source.get('source_task_card')):
            raise ValueError('Kinematic delivery belongs to another signed source')
        verify_inputs(effective['input_sha256'], evidence)
        evidence[str(delivery_path)] = delivery['sha256']
        for name in ('owner_session', 'parent_kinematic_delivery', 'kinematic_hand_reset',
                     'target_hand_mount', 'grounded_reference'):
            if link := recorded.get(name):
                evidence[str(bound_file(link))] = link['sha256']
        verify_inputs({str(prepared/name): sha for name, sha in recorded['prepared_sha256'].items()}, evidence)
        source = effective
    if (native_input['reference_sha256'] != digest(reference)
            or native_input['source_manifest_sha256'] != digest(source['manifest'])
            or native_input['first_native_reference_sha256'] != digest(prepared/'reference.npz')
            or not same_source_operation(native_input['source_operation'], operation.overview())
            or (stage/'prepared').resolve() != prepared
            or (stage/'inputs').resolve() != Path(source['bundle']).resolve()):
        raise ValueError('Completed native stage differs from its original published reference')
    cycle = stage/'operation_cycle'
    state_path = cycle/'CYCLE_STATE.json'
    state = load_json(state_path)
    expected = dict(first_reference=binding(prepared/'reference.npz'), first_model=binding(prepared/'model.mjb'),
                    source_task_card=operation.binding)
    for name, val in expected.items():
        if state['inputs'].get(name) != val:
            raise ValueError(f'Native cycle differs from its published {name}')
    selected = state.get('selected')
    if not selected or state.get('pending') is not None or selected not in state['trials']:
        raise ValueError('The native role has no finished selected candidate')
    round_path = bound_file(state['trials'][selected])
    trial = load_json(round_path)
    trial_root = cycle/'replays'/selected
    if round_path != (trial_root/'OPERATION_ROUND.json').resolve() or trial['preflight_id'] != selected:
        raise ValueError('Selected native candidate does not match its sealed operation round')
    # Reuse the normal host's score decision interpretation on the sealed trial.
    host = object.__new__(NativeOperationCycle)
    host.source = source
    host.operation = operation
    host.source_phases = {item['id']: item for item in operation.overview()['phases']}
    host.root, host.original, host.protocol = cycle, prepared, protocol
    host.pending, host.trials, host.plans = None, {}, {}
    adoption_path=cycle/'RETAINED_ADOPTION.json'
    adoption=None
    decision_root=trial_root
    if result.get('retained_adoption') is not None:
        adoption=load_json(adoption_path)
        if (adoption['authorization']!=result['retained_adoption']
                or adoption['trial']!=seal(round_path)
                or adoption['source_task_card']!=operation.binding
                or adoption['additional_physics_runs']!=0):
            raise ValueError('Retained native selection refers to another adoption')
        auth=bound_file(adoption['authorization'])
        auth_record,original_trial,_,original_path,_,original_review=host._verify_retained_adoption(adoption['authorization'])
        if (auth_record.get('case_reference')!=seal(reference) or original_trial!=trial
                or original_path!=round_path or adoption['independent_review']!=seal(original_review)
                or adoption['original_native_program']!=auth_record['bindings']['producer_program']):
            raise ValueError('Retained native adoption does not bind the original producer and replay')
        evidence[str(auth)]=adoption['authorization']['sha256']
        evidence[str(adoption_path)]=digest(adoption_path)
        for ref in auth_record['bindings'].values():
            evidence[str(bound_file(ref))]=ref['sha256']
        decision_root=cycle/'adopted_trial_decisions'/selected
    elif adoption_path.exists():
        raise ValueError('Retained native adoption is missing from the completed result')
    host._restore_source_reassessment(trial)
    host._restore_owner_source(trial)
    host._restore_objective_decision(trial)
    owner_decision = bool(trial.get('owner_source_assessment'))
    if owner_decision and not trial['ready'] and host._owner_publishable(trial):
        # Same restoration as the normal owner when a previously verified
        # candidate was selected after its initial refine decision.
        trial['ready'] = True
        trial.pop('parent_retained', None)
    if not trial['ready'] or trial.get('objective_review_pending'):
        raise ValueError('The selected candidate has not passed its object objective decision')
    inner = bound_file(trial['result'])
    result_leaf = ('OWNER_VERIFIED_RESULT.json' if owner_decision else
                   'NATIVE_DYNAMICS_REASSESSED_RESULT.json' if trial.get('source_reassessment') else
                   'NATIVE_DYNAMICS_RESULT.json')
    if inner != Path(result['result_path']).resolve() or inner != (decision_root/result_leaf).resolve():
        raise ValueError('Native stage result points to another candidate')
    value = load_json(inner)
    execution_path = bound_file(trial['execution_receipt'])
    source_review_path = bound_file(trial['source_review'])
    execution = load_json(execution_path)
    review = load_json(source_review_path)
    expected_review = review
    if owner_decision:
        extension = {'disposition', 'trial', 'execution', 'result', 'source_task_card',
                     'parent_retained', 'baseline_comparison', 'phase_assessments'}
        expected_review = {key: val for key, val in review.items() if key not in extension}
        if (review.get('schema') != 'native-owner-source-assessment-v1' or
                review.get('reviewer_role') != 'reference.native_operation' or
                value.get('task_success') is not True or value.get('source_intent_verified') is not True or
                result.get('task_success') is not True or result.get('source_intent_verified') is not True):
            raise ValueError('Selected replay has no completed original owner acceptance')
    if (value['execution'] != execution or result['execution'] != execution or
            value['source_review'] != expected_review or result['source_review'] != expected_review):
        raise ValueError('Native result differs from the selected independent replay or source review')
    if not (execution.get('independently_replayed') is True and execution.get('full_source_coverage') is True
            and execution.get('physical_valid') is True and not execution.get('failure')
            and review.get('status') == 'stage_complete' and review.get('passed') is True
            and review.get('outcome') == 'preserved'):
        raise ValueError('Native publication requires independent physical and semantic acceptance')
    exec_root = trial_root/'execution'
    if owner_decision:
        expected_review_path = trial_root/'OWNER_SOURCE_DECISION.json'
    else:
        expected_review_path = decision_root/'source_review/SOURCE_REVIEW.json'
    if (execution_path != (exec_root/'EXECUTION.json').resolve() or
            ((owner_decision or not trial.get('source_reassessment')) and
             source_review_path != expected_review_path.resolve())):
        raise ValueError('Independent receipts do not belong to the selected operation round')
    version = verify_replay_pair(trial_root/'prepared', exec_root, reference_version=trial['reference_version'])
    if digest(trial_root/'prepared/model.mjb') != digest(prepared/'model.mjb'):
        raise ValueError('Selected native replay used a different scene model')
    archived = load_json(exec_root/'protocol.json')['config']
    if archived != protocol:
        raise ValueError('Selected native replay used a different physical protocol')
    if owner_decision:
        verify_owner_evidence(host, trial, value, result, evidence)
    else:
        verify_inputs(review['input_sha256'], evidence)
        expected = {digest(p) for p in (source['manifest'], operation.binding['path'], execution_path,
                    exec_root/'model.mjb', exec_root/'execution.npz', exec_root/'protocol.json')}
        if not expected <= set(review['input_sha256'].values()):
            raise ValueError('Semantic review did not bind the exact source, task card and selected replay')
    verify_execution_files(exec_root, execution, evidence)

    def audit_role_round(path, row, kind):
        folder = round_folder(path.parent, row['round'])
        model, program = folder/'model', folder/'program'
        decision = decision_call.audit_provenance(model, load_json(model/'call.json'))
        program_report = load_json(program/'RESULT.json')
        if (program_report != row['execution'] or decision['program'] != row['program']
                or digest(program/'program.py') != program_report['program_sha256']):
            raise ValueError(f'{kind} acceptance disagrees with the original paid decision and program')
        for name in (path, model/'call.json', program/'RESULT.json', program/'program.py'):
            entry = seal(name)
            evidence[entry['path']] = entry['sha256']

    def accepted_role(path, kind):
        session = load_json(path)
        if session.get('stage') != kind or session.get('status') != 'stage_complete' or not session.get('rounds'):
            raise ValueError(f'{kind} has no completed role session')
        last = session['rounds'][-1]
        if last.get('accepted_by_host') is not True:
            raise ValueError(f'{kind} has no original host acceptance')
        audit_role_round(path, last, kind)
        return session

    native_session = cycle/'session/SESSION.json'
    if Path(result['operation_session']).resolve() != native_session.resolve():
        raise ValueError('Native result points to another formal role session')
    role = accepted_role(native_session, 'reference.native_operation')
    if (role.get('value') or {}).get('state') != 'ready':
        raise ValueError('Native role did not finish with a ready operation')
    if owner_decision:
        review_session = native_session
        # The immutable host selection must be the one returned by this
        # original role's actual program, including a prior select round when
        # the owner later closed its Library deposit.
        def selected_by_owner(row):
            for call in (row.get('execution') or {}).get('tool_calls', []):
                feedback = call.get('feedback') or {}
                returned = feedback.get('value') or {}
                if (call['name'] == 'record_operation_source_assessment' and feedback.get('ok') is True
                        and isinstance(returned, dict) and returned.get('ready') is True
                        and returned.get('preflight_id') == selected
                        and returned.get('reference_version') == version):
                    return True
            return False
        original_selection = next((row for row in reversed(role['rounds']) if selected_by_owner(row)), None)
        if original_selection is None:
            raise ValueError('The original owner program did not select the published replay')
        if original_selection is not role['rounds'][-1]:
            audit_role_round(native_session, original_selection, 'reference.native_operation')
        semantic_evidence = dict(owner_source_review=seal(source_review_path),
                                 owner_gt_review=value.get('owner_gt_review'),
                                 independent_physical_replay=True, owner_semantic_acceptance=True)
    else:
        review_session = source_review_path.parent/'session/SESSION.json'
        if digest(review_session) != review['session_sha256']:
            raise ValueError('Semantic review differs from its original independent role session')
        independent_role = accepted_role(review_session, 'reference.source_review')
        if independent_role.get('value') != review.get('review'):
            raise ValueError('Published source findings differ from the independent role acceptance')
        semantic_evidence = dict(independent_source_review=seal(source_review_path),
                                 independent_physical_and_semantic_acceptance=True)
    for name in (result_path, initial_receipt, state_path, round_path, inner, execution_path, source_review_path,
                 decision_root/'OBJECTIVE_DECISION.json', decision_root/'SOURCE_REASSESSMENT.json'):
        if name.is_file():
            entry = seal(name)
            evidence[entry['path']] = entry['sha256']
    evidence[str(bound_file(trial['trial_input']))] = trial['trial_input']['sha256']
    return dict(source_id=task['name'], native_stage=str(stage), reference=seal(reference),
                native_result=seal(inner), selected=selected, selected_reference_sha256=version,
                scene_review=seal(scene_review_path), independent_execution=seal(execution_path),
                native_session=seal(native_session),
                source_review_session=seal(review_session), input_sha256=evidence,
                source_reassessment=trial.get('source_reassessment'), retained_adoption=seal(adoption_path) if adoption else None,
                operation_status='verified', **semantic_evidence,
                **({'kinematic_delivery': delivery} if delivery else {}),
                native_recomputed=False, new_model_calls=0, new_physics_steps=0)


def publish(plan_path, reference, stage, output):
    """Normal pipeline publication of proven existing stage results; never merits a new sample."""
    from .cost import record
    from .pipeline import write_graph
    from .session import implementation_identity

    began = time.monotonic()
    plan_path, reference, stage, output = [Path(p).resolve() for p in (plan_path, reference, stage, output)]
    receipt = verify_completed_stage(plan_path, reference, stage)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.native-publish-') as temporary:
        root = Path(temporary)/'run'
        provenance = root/'provenance'
        provenance.mkdir(parents=True)
        proof_path = provenance/'PUBLISHED_NATIVE.json'
        dump(proof_path, receipt)
        task = load_json(plan_path)
        dump(provenance/'TASK.json', dict(task,input_sha256={str(plan_path):digest(plan_path),str(reference):digest(reference)},
                                         package_source_sha256=implementation_identity(),development=False))
        native_cost = record(stage, wall_s=None, scope='retained_native_stage', output=provenance/'COST.json')
        extra_review_cost = None
        extra_review = receipt.get('independent_source_review')
        extra_review_dir = Path(extra_review['path']).parent if extra_review else None
        if extra_review_dir is not None and not extra_review_dir.is_relative_to(stage):
            extra_path = provenance/'EXTERNAL_REVIEW_COST.json'
            retained_sessions=[]
            if receipt.get('retained_adoption'):
                adoption=load_json(bound_file(receipt['retained_adoption']))
                auth=load_json(bound_file(adoption['authorization']))
                refs=auth['bindings']
                original=load_json(bound_file(refs['trial']))
                original_review=load_json(bound_file(original['source_review']))
                original_session=Path(original['source_review']['path']).parent/'session/SESSION.json'
                if digest(original_session)!=original_review['session_sha256']:
                    raise ValueError('Original semantic review cost differs from its sealed session')
                retained_sessions=[
                    dict(session=refs['native_session_snapshot'],
                         rounds_directory=str(Path(refs['producer_program']['path']).parents[2])),
                    dict(session=seal(original_session),rounds_directory=str(original_session.parent))]
            extra_review_cost = record(extra_review_dir, wall_s=None,
                scope='retained_native_prefix_and_independent_reviews' if retained_sessions else 'retained_independent_review',
                output=extra_path,retained_sessions=retained_sessions)
        cost_binding = dict(path=str(output/'provenance/COST.json'),sha256=digest(provenance/'COST.json'))
        if extra_review_cost is not None:
            cost_binding['external_review'] = dict(path=str(output/'provenance/EXTERNAL_REVIEW_COST.json'),sha256=digest(extra_path))

        # Costs are attributed to the original native stage; earlier attempts and missing source/prelude costs remain separate.
        kinematic = receipt.get('kinematic_delivery')
        source_stage = 'prelude' if kinematic else 'reference'
        stages = [dict(stage=source_stage, state='publication_reused', elapsed_wall_s=None,
                       workspace=str(reference.parent), artifact=str(reference),
                       sha256=receipt['reference']['sha256'], new_model_calls=0)]
        edges = []
        if kinematic:
            stages.append(dict(stage='kinematic_retarget', state='publication_reused',
                               elapsed_wall_s=None, workspace=str(Path(kinematic['path']).parent),
                               artifact=kinematic, new_model_calls=0))
            edges.append(dict(source=source_stage, destination='kinematic_retarget', revision=0,
                              artifact=str(reference), sha256=receipt['reference']['sha256'],
                              payload='Accepted source and actual scene'))
        kinematic_input = kinematic or receipt['reference']
        edges.append(dict(source='kinematic_retarget' if kinematic else source_stage,
                          destination='native_dynamics', revision=0,
                          artifact=kinematic_input['path'], sha256=kinematic_input['sha256'],
                          payload='Published source-bound kinematic reference'))
        stages.append(dict(stage='native_dynamics', state='replayed', elapsed_wall_s=None,
                           workspace=str(stage), physical_valid=True,
                           source_review_outcome='preserved', retained=True, new_model_calls=0))
        flow=dict(schema='dex-rua-task-dataflow-v1',name=task['name'],status='native_dynamics_complete',
                  task_success=True,execution_route='native_dynamics',search_mode=None,development=False,
                  stages=stages, edges=edges,
                  input_route='prelude_scene_to_kinematics' if kinematic else 'rua1_reference_handoff',
                  native_dynamics_result=receipt['native_result']['path'],
                  native_operation_status='verified', native_operation_cycle=str(stage/'NATIVE_DYNAMICS_RESULT.json'),
                  source_review_outcome='preserved', native_publication=dict(path=str(output/'provenance/PUBLISHED_NATIVE.json'),
                      sha256=digest(proof_path)),cost=native_cost,end_to_end_wall_s=None,publication_wall_s=time.monotonic()-began,
                  retained_cost_receipts=cost_binding, external_review_cost=extra_review_cost,
                  cost_scope=('Retained native owner, bound original native snapshot completed rounds and selected candidate review chain; earlier separate case attempts and total original wall excluded' if receipt.get('retained_adoption') else 'Retained native stage and any explicitly linked external review. Total original wall and prior scene/prelude costs not established'),
                  candidates=[],recovery_attempts=[],max_recoveries=0)
        dump(provenance/'DATAFLOW.json',flow)
        # The original stage paths remain authoritative; graph rendering is presentation only.
        write_graph(flow, provenance/'DATAFLOW.mmd')
        root.rename(output)
    return flow
