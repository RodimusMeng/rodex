"""Retarget agent: inspect an executed solution, program skills and search.

Programmed candidate selection consumes actual MPC feedback. The unchanged
SPIDER backend evaluates proposals; independent scoring remains host-only.
Task-local generated skills are not a validated cross-task RSI release.
"""
from pathlib import Path
import json
import os
import shutil

from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.visual_evidence import digest, write
from agent_retarget.retarget.upstream import load
from agent_retarget.retarget.control_seed import ControlSeed
from .observe import obj
from .program import Tool, ToolFeedbackError
from .session import run
from .candidate_program import ProgramLibrary, CandidateProgram, ALLOCATION, SKILL_OUTPUT
from .review_protocol import source_outcome


def _public_interaction_evidence(session_root, image_rows, *, maximum_bytes=1048576):
    """Bind complete prior tool results into the next actual model request.

    History previews can omit numerical samples. Only successfully sealed tool
    results are copied here, with original round identity and receipt hash; no
    private evaluator or host filesystem paths cross this boundary.
    """
    import hashlib
    records={}
    root=Path(session_root)
    from .session_continuation import round_folders
    if (root/'SESSION.json').is_file():
        state=json.loads((root/'SESSION.json').read_text())
        paths = [folder/'program/RESULT.json' for folder in round_folders(root, range(len(state['rounds'])))]
    else:paths=sorted(root.glob('round_*/program/RESULT.json'))
    for path in paths:
        value=json.loads(path.read_text())
        if not value.get('artifact_integrity',{}).get('verified'):
            raise ValueError('Cannot deliver unsealed interaction evidence')
        calls=[]
        for entry in value.get('tool_calls',[]):
            if entry.get('name')=='run_experience' and entry.get('feedback',{}).get('ok') is True:
                nested=entry['feedback'].get('value',{})
                if nested.get('ok') and nested.get('artifact_integrity',{}).get('verified'):
                    calls.extend(nested.get('public_tool_calls',[]))
            else:
                calls.append(entry)
        for entry in calls:
            name=entry.get('name');feedback=entry.get('feedback',{})
            if name in ('inspect_provided_reference','inspect_solution','inspect_calibrated_views','configure_retarget','configure_interaction_trajectories') and feedback.get('ok') is True:
                payload=feedback['value']
                encoded=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                record=dict(round=path.parent.parent.name, result_sha256=digest(path),
                    feedback_sha256=hashlib.sha256(encoded).hexdigest(), value=payload)
                if name in ('inspect_provided_reference','inspect_solution') and name in records:
                    previous=records[name]
                    combined=dict(payload)
                    combined['samples']=previous['value'].get('samples',[])+payload.get('samples',[])
                    record['value']=combined
                    record['value_scope']='Concatenated samples from the separately hashed source receipts; top-level feedback hash identifies the last tool feedback.'
                    record['source_receipts']=previous.get('source_receipts',[dict(round=previous['round'],
                        result_sha256=previous['result_sha256'],feedback_sha256=previous['feedback_sha256'])])+[
                        dict(round=record['round'],result_sha256=record['result_sha256'],feedback_sha256=record['feedback_sha256'])]
                records[name]=record
                if name in ('configure_retarget','configure_interaction_trajectories'):
                    records['compiled_proposal']=records[name]
    result=dict(images=[dict(image_handle=x['image_handle'],image_sha256=x['image_sha256'],
                        frame_index=x['frame_index'],source_time_s=x['source_time_s']) for x in image_rows],
        source_reference=records.get('inspect_provided_reference'), robot_reference=records.get('inspect_solution'),
        calibrated_views=records.get('inspect_calibrated_views'),
        compiled_proposal=records.get('compiled_proposal'),
        scope='Original source observations and authorized source reference; no private final evaluator')
    if len(json.dumps(result,allow_nan=False).encode())>maximum_bytes:
        raise ValueError('Selected interaction evidence exceeds delivery limit; select fewer frames')
    return result


def _require_delivered_compilation(delivered_evidence, reference_conditioning):
    """Require the selected receipt's real compilation feedback in a later model request."""
    proposal=delivered_evidence.get('compiled_proposal') or {}
    if proposal.get('value',{}).get('reference_conditioning_sha256') != digest(reference_conditioning):
        raise ToolFeedbackError('Return working after compiling the selected robot proposal; the next model request must receive its actual compilation feedback before full optimization')


def _complete_review_due(result, checked, *, recovery=False, revision_requested=False):
    """Use the original independent review allocation on every full replay.

    A failed physical check is still a reviewable completed execution. This
    never grants another solve, another review verdict or repair allocation.
    """
    return bool(not recovery and not revision_requested and checked is None
        and result and result.get('full_source_coverage')
        and result.get('independently_replayed') and not result.get('failure')
        and result.get('replay', {}).get('verified'))


def _execution_terminal_status(result, checked):
    """Classify retained execution separately from task success and readiness."""
    if (not result or not result.get('full_source_coverage')
            or not result.get('independently_replayed') or result.get('failure')):
        return None
    if result.get('physical_valid') is False:
        return 'physical_checks_failed'
    if result.get('physical_valid') is not True:
        return None
    if checked and checked.get('status') == 'infrastructure_or_transport_error':
        return 'source_review_infrastructure_error'
    if checked and checked.get('status') == 'budget_exhausted':
        return 'source_evidence_incomplete'
    return {'preserved':'stage_complete','violated':'source_fidelity_violated',
            'undetermined':'source_evidence_incomplete'}.get(source_outcome(checked))


def _working_completion_feedback(result, checked, *, attempted, conditioning_pending=False,
                                 revision_requested=False, revision_available=False, recovery=False,
                                 handoff_available=False, endpoint_inspected=False):
    """Summarize existing public tool state; never execute or accept a stage."""
    execution=result or {}
    status=dict(optimization_attempt_consumed=attempted,
        full_source_coverage=execution.get('full_source_coverage'),
        independently_replayed=execution.get('independently_replayed'),
        physical_valid=execution.get('physical_valid'),
        execution_failure=(execution['failure'] is not None) if 'failure' in execution else None,
        source_review=dict(exists=checked is not None,
            passed=checked.get('passed') if checked is not None else None))
    if recovery:
        status.update(handoff_available=handoff_available,endpoint_inspected=endpoint_inspected)
    if revision_requested:
        action='A versioned upstream revision request already exists. Return state=request_reference_revision; do not optimize again.'
    elif recovery:
        if handoff_available and endpoint_inspected:
            action='The existing recovery handoff and endpoint inspection are available. Return state=ready for the unchanged host check; this is not task success.'
        elif handoff_available:
            action='Inspect the existing measured recovery endpoint before submitting ready; do not rerun recovery.'
        else:
            action=('The consumed recovery attempt has no verified handoff; retain its actual outcome without restarting.' if attempted else
                    'Use the declared recovery tools and existing evidence to construct the permitted handoff.')
    elif not attempted:
        action=('Select the existing configure_retarget interaction recipe, then call optimize_solution once.' if conditioning_pending else
                'Run the declared optimize_solution once after the required task and hand preparation.')
    elif result is None:
        action='The optimization attempt was consumed but no complete result is available. Inspect its recorded tool error; do not rerun it or declare ready.'
    elif (not execution.get('full_source_coverage') or not execution.get('independently_replayed')
          or not execution.get('physical_valid') or execution.get('failure')):
        action='The existing execution does not satisfy the fixed completion checks. Retain its failure and missing checks; do not rerun optimization, request review of an invalid execution, or declare ready.'
        if _execution_terminal_status(result,checked)=='physical_checks_failed':
            action+=' Return state=execution_complete to deliver the complete physical failure without another solve.'
    elif checked is None:
        action='Complete execution, independent replay and physical checks are available. Call review_execution once, then use that retained verdict.'
    elif checked.get('passed') is True:
        action=('Execution and source review satisfy the existing stage checks. Return state=ready with a concise explanation for host acceptance. '
                'No additional optimization, review or history paging is required to finish this stage; final task metrics and v2 improvement remain unclaimed.')
    elif checked.get('passed') is False:
        action='The retained source review did not pass. Return state=execution_complete to deliver its actual violated/undetermined classification to the host; do not declare ready, optimize again or redraw the verdict. '
        if revision_available:
            action+='Request an upstream revision only for a concrete upstream contradiction, not an ordinary manipulation failure.'
    elif checked.get('status') == 'infrastructure_or_transport_error':
        action='The full execution is retained but independent review encountered infrastructure failure. Return state=execution_complete; retain its error and budget. Do not rerun optimization or redraw a substantive answer.'
    else:
        action='Source review was already invoked but has no passing verdict. Inspect its existing result or error; do not declare ready or invoke it again.'
    if checked is not None:
        action+=' The existing review must be retained; review_execution cannot be called again.'
    return 'Current host-observed stage state: '+json.dumps(status,separators=(',',':'))+'. '+action


def retarget(solution_path, output, *, robot_type, embodiment_type,
             world_batch_size=256, program_wall_s=604800, eigen_spec=None,
             experience=None, development=False, recovery_from=None, recovered_handoff=None,
             remaining_reference_revisions=0, search_mode='stock', prior_execution=None,
             source_review_transport_policy=None, resume_preparation=None):
    if search_mode not in ('stock', 'programmed'):
        raise ValueError('Host search mode must be stock or programmed')
    if search_mode == 'stock' and eigen_spec is not None:
        raise ValueError('An Eigen provider requires the explicit programmed search experiment')
    programmed_search = search_mode == 'programmed'
    if type(world_batch_size) is not int or world_batch_size < 1 or program_wall_s <= 0:
        raise ValueError('Explicit positive host capacity and program deadline required')
    if type(remaining_reference_revisions) is not int or remaining_reference_revisions < 0:
        raise ValueError('Upstream revisions need a nonnegative host budget')
    solution_path, output = Path(solution_path).resolve(), Path(output).resolve()
    source, seed = load(solution_path)
    executed_upstream = isinstance(seed, ControlSeed)
    if prior_execution and (recovery_from or recovered_handoff):
        raise ValueError('Prior-task diagnosis belongs to a full original-initial-state attempt, not legacy continuation')
    if (recovery_from or recovered_handoff) and not executed_upstream:
        raise ValueError('Recovery needs a bound actual first execution, not original IK proposals')
    upstream_hash = digest(solution_path)
    if recovery_from and recovered_handoff:raise ValueError('Recovery generation and downstream continuation have separate contexts')
    handoff_hash=digest(recovered_handoff) if recovered_handoff else None
    role = 'recovery' if recovery_from else 'retarget'
    if recovery_from:
        recovery_from = Path(recovery_from).resolve()
        first_report = json.loads((recovery_from/'execution/EXECUTION.json').read_text())
        if first_report.get('failure') or not first_report['full_source_coverage'] or not first_report['independently_replayed']:
            raise ValueError('Program/physics errors must not be treated as recoverable manipulation failures')
    else:
        first_report = None
    protocol_path = Path(source['execution'])/'protocol.json' if executed_upstream else Path(source['protocol'])
    protocol = json.loads(protocol_path.read_text())['config']
    if eigen_spec is not None and eigen_spec['seed'] != protocol['seed']:
        raise ValueError('Independent Eigen RNG must derive from the same declared trial seed')
    continuation=None
    session_root=output/'session'
    if resume_preparation is not None:
        from .retarget_preparation import restore
        continuation=restore(resume_preparation,output,solution_path)
        session_root=output/continuation['session_name']
    else:output.mkdir(parents=True, exist_ok=False)
    resolved_input=None
    if seed is None:
        from agent_retarget.retarget.upstream import resolve_reference_input
        resolved_input=resolve_reference_input(solution_path,output/'target_hand_input')
        source,seed=load(resolved_input)
    observations = ObservationTools(source['manifest'], output/'observations',
        prompt=('Perform full target-hand dynamics retargeting from the published actual executed upstream solution; upstream execution is not a task-success claim.'
                if executed_upstream else
                'Perform full target-hand retargeting from the published source-bound kinematic reference. It is unexecuted and is not a successful task. RUA2 owns interaction/grasp planning, target-hand IK, skill/code adaptation, complete stock dynamics and actual execution review.'),
        max_queries=2, max_frames=16, resume=continuation is not None)
    from agent_retarget.retarget.stage_source import receipt as source_receipt,read_intent
    intent=read_intent(source['manifest'],source['observation'],provided_source=source['bundle'])
    observation=intent['value']
    _, bundle = source_receipt(source['bundle'])
    active_hands = bundle['active_hands']
    prior_evidence = None
    prior_record = None
    if prior_execution is not None:
        import numpy as np
        from agent_retarget.retarget.upstream import bind_executed_parent
        from .repair_evidence import Evidence
        prior_candidate = Path(prior_execution).resolve()
        binding = bind_executed_parent(solution_path, prior_candidate, output/'prior_binding')
        _, previous_seed = load(binding)
        previous_seed.bind(seed.model_path, seed.initial_state, seed.integration_dt_s, seed.control_hold_s)
        if any(not np.array_equal(getattr(previous_seed,key),getattr(seed,key)) for key in
               ('ticks','source_knots','execution_knots')):
            raise ValueError('Prior failed execution must use the original full source/control clock')
        prior_reference = prior_candidate/'prepared/reference.npz'
        original_reference = Path(source['prepared'])/'reference.npz'
        if digest(prior_reference) != digest(original_reference):
            raise ValueError('Prior failure evidence belongs to a different original reference')
        prior_evidence = Evidence(prior_candidate,output/'prior_evidence',active_hands)
        if (prior_evidence.media/'VIDEO_SOURCE.json').is_file():
            media_source=json.loads((prior_evidence.media/'VIDEO_SOURCE.json').read_text())
            if media_source.get('source_manifest_sha256') != digest(source['manifest']):
                raise ValueError('Prior comparison video belongs to different original observations')
            prior_evidence.bind_media(prior_evidence.media)
            endpoint = len(prior_evidence.arrays['ctrl'])-1
            prior_evidence.inspect_video(np.unique(np.linspace(0,endpoint,min(8,endpoint+1),dtype=int)).tolist())
        prior_record = dict(candidate=str(prior_candidate),binding=str(binding),binding_sha256=digest(binding),
            public_evidence=str(prior_evidence.output/'EVIDENCE.json'),
            public_evidence_sha256=digest(prior_evidence.output/'EVIDENCE.json'),
            input_sha256=dict(prior_evidence.hashes),
            original_reference_sha256=digest(original_reference),
            initial_state_and_full_clock_verified=True,prior_controls_used_as_new_seed=False,
            original_current_seed_retained=True,rua1_execution_claimed=False,
            feedback_scope='Read-only previous complete execution and permitted generation-reference agreement; no private scorer or final-test feedback')
        write(output/'PRIOR_EXECUTION.json',prior_record)
    # Reuse v2's model-bound grasp-reference contract independently of the
    # numerical sampling algorithm. Source stages are observations, not agent
    # permissions to rename objects or change hand roles.
    stages_path = Path(source['prepared'])/'stages.json'
    interaction_stages = json.loads(stages_path.read_text()) if stages_path.is_file() else []
    stages_hash = digest(stages_path) if stages_path.is_file() else None
    bindings_path = Path(source['prepared'])/'BINDINGS.json'
    source_objects = ([str(row['object_id']) for row in json.loads(bindings_path.read_text())]
                      if bindings_path.is_file() else [])
    if not source_objects and interaction_stages:
        source_objects = sorted({str(oid) for stage in interaction_stages
                                 for oid in stage.get('annotation', {}).get('obj_list', [])})
    conditioning_available = bool(interaction_stages and source_objects and not recovery_from and not recovered_handoff)
    from agent_retarget.retarget.source_bundle import inspection_scene_context
    # Keep conditioning/target IDs separate from passive scene context.
    inspection_bindings,scene_context=inspection_scene_context(source['prepared'])
    if conditioning_available:
        from agent_retarget.retarget.astra_agent import schema as v2_schema
        grasp_contract = v2_schema(source_objects, [f'stage_{i:03d}' for i in range(len(interaction_stages))],
                                  version='dex-astra-supervisor-v4')['properties']['conditioning']['properties']['grasp_refinement']
    else:
        grasp_contract = None
    trajectory_contract = None
    trajectory_catalog = None
    trajectory_unavailable_reason = None
    if conditioning_available:
        import mujoco
        from agent_retarget.retarget.interaction_trajectory import joint_catalog
        try:
            trajectory_catalog = joint_catalog(mujoco.MjModel.from_binary_path(str(seed.model_path)))
            trajectory_contract = v2_schema(source_objects, [f'stage_{i:03d}' for i in range(len(interaction_stages))],
                version='dex-astra-supervisor-v5', joint_catalog=trajectory_catalog)['properties']['conditioning']['properties']['interaction_trajectories']
        except ValueError as exc:
            trajectory_catalog = None
            trajectory_unavailable_reason = str(exc)
    library = ProgramLibrary(output/'programs')
    experience_entries = []
    if experience:
        from .experience import retrieve
        experience_entries = retrieve(experience, role, output, development=development)
        for entry in experience_entries:
            if programmed_search and entry['kind'] in ('selector', 'skill'):
                library.register(entry['name'], entry['program'], entry['explanation'], entry['kind'], inherited=True)
    delivered_evidence = {}
    view_images = {}
    view_requests = []
    calibrated_view_kind = None
    context = dict(observations.context(), interaction_evidence=delivered_evidence, source_intervals=observation['intervals'],
        source_intent_kind=intent['intent_kind'],
        upstream_solution=dict(source_duration_s=seed.source_knots[-1]-seed.source_knots[0],
            execution_duration_s=seed.duration_s, control_frames=len(seed.controls),
            inherited=(['Actual controls', 'Initial integration state', 'Model', 'Source/execution clocks', 'Contact evidence']
                if executed_upstream else ['Published '+source['source_kind']+' hand/object reference', 'Unexecuted robot compatibility proposal',
                    'Frozen model/initial state', 'Full source/control clocks']),
            upstream_execution_available=executed_upstream,
            target_hand_input_resolved=resolved_input is not None,
            target_hand_resolution_receipt=str(output/'target_hand_input/RESOLUTION.json') if resolved_input is not None else None,
            modified_reference_is_not_gt=True),
        physical_thresholds=protocol['physical_thresholds'],
        search_budget={k: protocol[k] for k in ('num_samples', 'iterations', 'horizon_s', 'commit_window_s')},
        active_hands=active_hands,scene_context=scene_context,
        prior_execution=(dict(summary=prior_evidence.summary,
            scope='Previous failed full RUA2 attempt under the same model, original initial state, reference and clock; not an RUA1 execution',
            controls_inherited=False,current_initialization='Original current RUA1 reference/proposal remains the search input',
            image_handle_prefix='prior_',private_evaluation_used=False,
            instruction='Investigate this actual previous failure before choosing a v2 grasp/interaction recipe. New evidence can justify a different robot reference; it does not grant another physical attempt or a new seed.')
            if prior_evidence else None),
        v2_retarget_conditioning=dict(available=conditioning_available,
            contract=grasp_contract, trajectory_contract=trajectory_contract, joint_catalog=trajectory_catalog, trajectory_unavailable_reason=trajectory_unavailable_reason,
            stages=[dict(stage_id=f'stage_{i:03d}',
                role_intervals_source_s=s.get('role_intervals_source_s',{}),
                hand_objects={side:s.get('annotation',{}).get('obj_list_'+suffix,[])
                              for side,suffix in [('left','lh'),('right','rh')]},
                annotation=s.get('annotation',{})) for i,s in enumerate(interaction_stages)],
            mutable='Robot wrist/finger reference and optional object-relative robot warm start',
            fixed='Original object targets, full clock, initial state, model, physics, stock population, iterations and scoring',
            upstream_artifacts_read_only=True,reference_is_unexecuted=True,
            maximum_robot_reference_proposals=4,
            explicit_selection_required_before_stock_optimization=conditioning_available and not programmed_search,
            unavailable_reason=None if conditioning_available else 'No bound source interaction stages, or legacy continuation scope'),
        search_mode=search_mode,
        implemented_policy=('RUA-written MPC proposal selector, interaction programs and model-bound numerical hand adapter; original SPIDER rollout and objective'
                            if programmed_search else 'Original SPIDER sampling and full fixed budget; optional v2 robot grasp conditioning and object-relative warm start'),
        available_generators=(['stock','local','inherited','skill'] + (['eigen'] if eigen_spec else [])) if programmed_search else ['stock'],
        candidate_program_contract=ALLOCATION if programmed_search else None,
        interaction_skill_contract=SKILL_OUTPUT if programmed_search else None,
        selector_context=('population, source_time_s, window_index, observed intervals, current physical hand/object geometry and contacts, previous optimizer feedback, available skills and numerical budget' if programmed_search else None),
        skill_context=('Current object-relative frames/joint capabilities and observed interaction intervals; no selector history or source identity' if programmed_search else None),
        program_candidate_budget=library.maximum_programs if programmed_search else 0,
        maximum_numerical_skill_calls=64 if programmed_search else 0,
        not_yet_verified=['Dynamic selection task benefit', 'Cross-hand skill transfer', 'RSI release', 'Physical-state recovery'],
        maximum_full_optimizations=1, remaining_reference_revisions=remaining_reference_revisions)
    context.update(role=role, frozen_experience=experience_entries,
        registered_programs=[library.public(h) for h in library.records],
        deferred_experience_programs=([e['name'] for e in experience_entries if e['kind'] in ('selector', 'skill')] if not programmed_search else []),
        recovery_mode='offline_actual_state_continuation' if recovery_from else None,
        recovery_evidence=({k:first_report[k] for k in ('control_frames','full_source_coverage','independently_replayed','failure')} if first_report else None))
    write(output/'MODIFICATION_POLICY.json', dict(
        read_only=['Published upstream artifacts', 'Source observations', 'Scene/model', 'Protocol'],
        mutable_objects=['New downstream control candidates', 'Stage explanations'] +
                        (['Versioned v2 robot grasp conditioning and warm-start recipe'] if conditioning_available else []) +
                        (['Candidate selector programs', 'Object-relative interaction programs'] if programmed_search else []),
        forbidden=['Upstream overwrite', 'Object actuation/state installation', 'Private final evaluator access',
                   'Physics/budget/threshold changes', 'Source truncation'] +
                  ([] if programmed_search else ['Candidate generator or allocation changes']),
        search_mode=search_mode))
    result = None
    checked = None
    attempted = False
    inherited_verified = False
    active_program = None
    reference_conditioning = None
    conditioning_records = []
    recovery_schedule = None
    handoff_record = None
    readiness_objective = None
    recovery_endpoint_inspected = False
    if recovered_handoff:
        from agent_retarget.retarget.recovery import consume_handoff
        recovery_schedule=consume_handoff(seed,recovered_handoff)
        context['recovered_continuation']=dict(recovery_schedule.public(),
            scope='Actual executed prefix and recovered state; continue original remaining task',
            completed_prefix_controls=recovery_schedule.prefix_controls,
            remaining_controls=len(recovery_schedule.controls),previous_recovery_reasoning_available=False)
    correction_request = None
    inspect_queries = 0
    execution_inspections = []
    candidate = output/'candidates/candidate_000'
    if continuation is not None:
        inspect_queries=continuation['inspect_queries']
        view_images.update(continuation['view_images'])
        view_requests.extend(continuation['view_requests'])

    def check_upstream():
        if digest(solution_path) != upstream_hash:
            raise ToolFeedbackError('Published upstream manifest changed')
        load(solution_path)
        if resolved_input is not None:load(resolved_input)
        if stages_hash is not None and digest(stages_path) != stages_hash:
            raise ToolFeedbackError('Published source interaction stages changed')
        if reference_conditioning is not None:
            selected = conditioning_records[-1]
            if digest(reference_conditioning) != selected['receipt_sha256']:
                raise ToolFeedbackError('Selected robot conditioning changed')
        if prior_evidence is not None:
            prior_evidence.check()
            if digest(prior_record['binding']) != prior_record['binding_sha256']:
                raise ToolFeedbackError('Bound prior execution identity changed')
        if recovered_handoff and digest(recovered_handoff)!=handoff_hash:
            raise ToolFeedbackError('Published recovery handoff changed')
        if recovered_handoff:
            record=json.loads(Path(recovered_handoff).read_text())
            if any(digest(p)!=h for p,h in record['input_sha256'].items()):raise ToolFeedbackError('Recovered control/state artifact changed')

    def inspect_solution(control_frame_indices):
        nonlocal inspect_queries
        check_upstream()
        if inspect_queries >= 4:
            raise ToolFeedbackError('Executed-solution inspection budget exhausted')
        inspect_queries += 1
        if not executed_upstream:
            import numpy as np
            from .reference_preparation import describe
            # The tool accepts control-frame indices; source annotations and
            # prepared IK can have another rate. Bind them by the existing
            # clock rather than interpreting e.g. a 100 Hz index as 30 Hz.
            with np.load(Path(source['prepared'])/'reference.npz',allow_pickle=False) as z:
                reference_clock=np.asarray(z['time_s'])
            endpoints=seed.execution_knots[0]+np.cumsum(seed.ticks)*seed.integration_dt_s
            requested=[float(seed.source_at(endpoints[i])) for i in control_frame_indices]
            mapped=[int(np.argmin(np.abs(reference_clock-t))) for t in requested]
            result = describe(source['prepared'], active_hands, sorted(set(mapped)))
            samples={r['reference_frame_index']:r for r in result['samples']}
            result['samples']=[dict(samples[index],control_frame_index=control,
                requested_source_time_s=target,reference_time_difference_s=float(reference_clock[index]-target))
                for control,index,target in zip(control_frame_indices,mapped,requested)]
            return dict(result, provenance='Nearest source-clock robot IK reference; not physical execution or human GT',
                        upstream_execution_available=False,
                        clock_mapping='Control hold endpoint → original source clock → nearest prepared reference frame')
        import numpy as np
        import mujoco
        from agent_retarget.retarget.reference_geometry import snapshot
        model = mujoco.MjModel.from_binary_path(str(seed.model_path))
        bindings = inspection_bindings
        execution_folder = (Path(recovered_handoff).parent if recovered_handoff else
                            recovery_from/'execution' if recovery_from else Path(source['execution']))
        with np.load(execution_folder/'execution.npz', allow_pickle=False) as archive:
            rows = [dict(control_frame_index=i, source_time_s=float(seed.source_at(archive['time_s'][i])),
                native_geometry=snapshot(model, archive['qpos'][i], active_hands, bindings))
                for i in control_frame_indices]
        return dict(samples=rows, provenance='Actual independently replayed control endpoints; no GT')

    def request_reference_revision(reason, observed_conflict):
        nonlocal correction_request
        check_upstream()
        if not remaining_reference_revisions or correction_request is not None or recovery_from or recovered_handoff:
            raise ToolFeedbackError('One versioned request is allowed; recovery continues its declared state without replacing the reference')
        evidence = None
        if attempted:
            if result is None or result.get('failure') or not result['full_source_coverage'] or not result['independently_replayed']:
                raise ToolFeedbackError('Incomplete execution or infrastructure failure cannot be redrawn as a reference correction')
            if not execution_inspections and not (checked and checked.get('status') == 'stage_complete'):
                raise ToolFeedbackError('Inspect actual execution or its original-video review before attributing an upstream conflict')
            evidence = dict(execution_sha256=digest(candidate/'execution/execution.npz'),
                execution_report_sha256=digest(candidate/'execution/EXECUTION.json'),
                model_sha256=seed.model_sha256,
                protocol_sha256=digest(candidate/'execution/protocol.json'),
                full_source_coverage=True, independently_replayed=True,
                physical_valid=result['physical_valid'],
                control_frames=result['control_frames'], execution_samples=execution_inspections,
                source_review=checked.get('review') if checked else None,
                source_review_passed=checked.get('passed') if checked else None,
                original_attempt_retained=True, gt_metrics=False)
        correction_request = dict(reason=reason, observed_conflict=observed_conflict,
            parent_solution_sha256=upstream_hash, upstream_must_publish_new_version=True,
            trigger='executed_feedback' if attempted else 'pre_execution_observation',
            execution_evidence=evidence)
        write(output/'REFERENCE_REVISION_REQUEST.json', correction_request)
        return correction_request

    def inspect_execution(control_frame_indices):
        nonlocal inspect_queries
        check_upstream()
        if result is None or not result['full_source_coverage'] or not result['independently_replayed'] or result.get('failure'):
            raise ToolFeedbackError('Inspect a complete independently replayed execution; program failures are not physical observations')
        if inspect_queries >= 4:
            raise ToolFeedbackError('Shared geometry inspection budget exhausted')
        inspect_queries += 1
        import numpy as np
        import mujoco
        from agent_retarget.retarget.reference_geometry import snapshot
        model = mujoco.MjModel.from_binary_path(str(candidate/'execution/model.mjb'))
        bindings = inspection_bindings
        folder = candidate/'execution'
        from contextlib import nullcontext
        from agent_retarget.retarget.contact_evidence import contact_channel
        contacts = contact_channel(folder, json.loads((folder/'EXECUTION.json').read_text()))
        with (np.load(folder/'execution.npz', allow_pickle=False) as archive,
              (contacts.open() if contacts is not None else nullcontext()) as contact_rows):
            if contacts is not None:
                contacts.validate_clock(archive['reference_source_time_s'])
                if len(contact_rows) != len(archive['ctrl']):
                    raise ValueError('Actual contacts and execution controls have different coverage')
            rows = [dict(control_frame_index=i, source_time_s=float(archive['reference_source_time_s'][i]),
                native_geometry=snapshot(model, archive['qpos'][i], active_hands, bindings),
                velocity=archive['qvel'][i].tolist(), actual_contacts=contact_rows[i] if contact_rows is not None else None)
                for i in control_frame_indices]
        execution_inspections.extend(rows)
        return dict(samples=rows, physical_valid=result['physical_valid'],
            provenance='Actual current-attempt endpoints, not the upstream reference or final evaluator', gt_metrics=False)

    def select_failure_state(control_frame_index, handoff_control_frame_index, diagnosis, readiness):
        nonlocal recovery_schedule, readiness_objective
        if not recovery_from or recovery_schedule is not None or attempted:
            raise ToolFeedbackError('Only one observed failure state may be committed for this recovery')
        commit=round(protocol['commit_window_s']/seed.control_hold_s)
        if not (control_frame_index<handoff_control_frame_index<len(seed.controls)-1) or (handoff_control_frame_index-control_frame_index)%commit:
            raise ToolFeedbackError('Choose a nonempty recovery interval with a remaining tail; its length must be a multiple of the frozen planner commit size')
        from agent_retarget.retarget.recovery import prepare as prepare_recovery, bounded
        recovery_schedule = bounded(prepare_recovery(seed, recovery_from/'execution', control_frame_index, output/'failure_state'),
                                    handoff_control_frame_index,commit)
        readiness_objective=readiness
        write(output/'RECOVERY_DIAGNOSIS.json', dict(diagnosis=diagnosis,
            control_frame_index=control_frame_index, original_candidate=str(recovery_from),
            failure_selected_from_recorded_execution=True, online_detector=False,
            handoff_control_frame_index=handoff_control_frame_index,readiness_objective=readiness,
            fixed_commit_controls=commit))
        return recovery_schedule.public()

    def inspect_recovery_result(control_frame_indices):
        nonlocal recovery_endpoint_inspected
        if not recovery_from or handoff_record is None:raise ToolFeedbackError('No executed recovery handoff exists')
        import numpy as np
        import mujoco
        from agent_retarget.retarget.reference_geometry import snapshot
        folder=candidate/'recovery_handoff'
        model=mujoco.MjModel.from_binary_path(str(seed.model_path))
        bindings=inspection_bindings
        contacts=json.loads((folder/'contact_observations.json').read_text())
        with np.load(folder/'execution.npz',allow_pickle=False) as z:
            if any(not recovery_schedule.prefix_controls<=i<len(z['ctrl']) for i in control_frame_indices):
                raise ToolFeedbackError('Inspect indices inside the actual recovery segment')
            rows=[dict(control_frame_index=i,source_time_s=float(seed.source_at(z['time_s'][i])),
                native_geometry=snapshot(model,z['qpos'][i],active_hands,bindings),
                velocity=z['qvel'][i].tolist(),contacts=contacts[i]) for i in control_frame_indices]
            recovery_endpoint_inspected |= len(z['ctrl'])-1 in control_frame_indices
        return dict(samples=rows,readiness_objective=readiness_objective,
            original_remaining_task_retained=True,task_success=None)

    def register_program(name, program, explanation, kind):
        check_upstream()
        if attempted:
            raise ToolFeedbackError('A running/consumed physical attempt cannot be hot-edited')
        return library.register(name, program, explanation, kind)

    def require_model_visible_interaction_evidence():
        if not executed_upstream and not recovery_from and not recovered_handoff:
            required=('images','source_reference','robot_reference') + (('calibrated_views',) if calibrated_view_kind else ())
            if not all(delivered_evidence.get(key) for key in required):
                raise ToolFeedbackError('Inspect original images, available calibrated views, source hand/object reference and robot reference, then return working so the next model request receives their actual values before choosing the interaction')

    def validate_interaction_citations(evidence_images, source_frame_indices, robot_control_indices):
        if executed_upstream or recovery_from or recovered_handoff:
            return None
        images={row['image_handle'] for row in delivered_evidence.get('images',[])}
        source_samples=delivered_evidence['source_reference']['value'].get('samples',[])
        robot_samples=delivered_evidence['robot_reference']['value'].get('samples',[])
        source_frames={row.get('motion_array_index',row.get('source_array_index')) for row in source_samples}
        robot_frames={row.get('control_frame_index') for row in robot_samples}
        if (not evidence_images or not set(evidence_images)<=images or not source_frame_indices
                or not set(source_frame_indices)<=source_frames or not robot_control_indices
                or not set(robot_control_indices)<=robot_frames):
            raise ToolFeedbackError('Cite model-delivered original image handles, original source frame indices and robot-reference control indices')
        return dict(evidence_images=evidence_images,source_frame_indices=source_frame_indices,
                    robot_control_indices=robot_control_indices)

    def configure_retarget(grasp_refinement, reason, evidence_images=None, source_frame_indices=None, robot_control_indices=None):
        nonlocal reference_conditioning
        check_upstream()
        require_model_visible_interaction_evidence()
        citations=validate_interaction_citations(evidence_images,source_frame_indices,robot_control_indices)
        if attempted or correction_request is not None:
            raise ToolFeedbackError('Select a robot interaction recipe before the full physical attempt is consumed')
        if not conditioning_available:
            raise ToolFeedbackError('V2 robot conditioning needs bound source stages and an original full-task scope')
        if any(action['hand'] not in active_hands for action in grasp_refinement):
            raise ToolFeedbackError('Robot conditioning must use the bound active source hands')
        if len(conditioning_records) >= library.maximum_programs:
            raise ToolFeedbackError('Declared robot-reference proposal budget exhausted')
        if not reason.strip():raise ToolFeedbackError('Explain the observed interaction and robot grasp proposal')
        from agent_retarget.retarget.conditioning import prepare_robot_reference
        receipt = Path(prepare_robot_reference(source['prepared'], interaction_stages, grasp_refinement,
            output/'conditioning'/f'proposal_{len(conditioning_records):03d}'))
        packet = json.loads(receipt.read_text())
        report_path = receipt.parent/'grasp_refinement.json'
        compilation = json.loads(report_path.read_text()) if report_path.is_file() else {}
        record = dict(receipt=str(receipt),receipt_sha256=digest(receipt),reason=reason,
            recipe=grasp_refinement,evidence_citations=citations,upstream_solution_sha256=upstream_hash,
            actual_controls_executed=False,source_objects_and_clock_unchanged=True)
        conditioning_records.append(record)
        reference_conditioning = receipt
        write(output/'RETARGET_CONDITIONING_SELECTION.json',dict(
            algorithm='stock+v2_conditioning' if not programmed_search else 'programmed+v2_conditioning',
            selected=record,proposals=conditioning_records,physical_result_not_established=True))
        return dict(selected=True,recipe=grasp_refinement,
            reference_path_kind='Host-bound independent robot reference; not human GT or physical execution',
            source_object_targets_unchanged=True,initial_state_unchanged=True,
            stock_search_budget_unchanged=True,reference_conditioning_sha256=record['receipt_sha256'],
            robot_reference_changed=packet['robot_reference_changed'],
            live_warmstart_requested=packet['live_warmstart_requested'],
            kinematic_compilation={key:compilation[key] for key in
                ('maximum_flexion_bias_rad','maximum_wrist_ik_residual','initial_state_unchanged','object_reference_unchanged')
                if key in compilation},
            next_action='Inspect source/robot geometry if needed, then call optimize_solution for the complete task')

    def configure_interaction_trajectories(interaction_trajectories, reason, evidence_images=None, source_frame_indices=None, robot_control_indices=None):
        nonlocal reference_conditioning
        check_upstream()
        require_model_visible_interaction_evidence()
        citations=validate_interaction_citations(evidence_images,source_frame_indices,robot_control_indices)
        if attempted or correction_request is not None:
            raise ToolFeedbackError('Select trajectories before the physical attempt')
        if trajectory_contract is None:
            raise ToolFeedbackError('Source-bound trajectories are unavailable')
        if any(action['hand'] not in active_hands for action in interaction_trajectories):
            raise ToolFeedbackError('Trajectory must use bound active hands')
        if len(conditioning_records) >= library.maximum_programs or not reason.strip():
            raise ToolFeedbackError('Provide a reason within the proposal budget')
        from agent_retarget.retarget.conditioning import prepare_robot_reference
        receipt = Path(prepare_robot_reference(source['prepared'], interaction_stages, [],
            output/'conditioning'/f'proposal_{len(conditioning_records):03d}', interaction_programs=interaction_trajectories))
        packet=json.loads(receipt.read_text())
        compilation=json.loads((receipt.parent/'grasp_refinement.json').read_text())
        record=dict(receipt=str(receipt),receipt_sha256=digest(receipt),reason=reason,
            interaction_trajectories=interaction_trajectories,evidence_citations=citations,upstream_solution_sha256=upstream_hash,
            actual_controls_executed=False,source_objects_and_clock_unchanged=True)
        conditioning_records.append(record);reference_conditioning=receipt
        write(output/'RETARGET_CONDITIONING_SELECTION.json',dict(
            algorithm='stock+v2_conditioning' if not programmed_search else 'programmed+v2_conditioning',
            selected=record,proposals=conditioning_records,physical_result_not_established=True))
        return dict(selected=True,source_object_targets_unchanged=True,initial_state_unchanged=True,
            stock_search_budget_unchanged=True,reference_conditioning_sha256=record['receipt_sha256'],
            robot_reference_changed=packet['robot_reference_changed'],
            live_warmstart_requested=packet['live_warmstart_requested'],kinematic_compilation=compilation,
            task_success=None)

    def prior_image_records():
        return [dict(row,image_handle='prior_'+row['image_handle']) for row in prior_evidence.image_records()]

    def inspect_prior_execution(indices):
        check_upstream()
        result = prior_evidence.inspect(indices)
        result['evidence_state']['image_handles']=['prior_'+h for h in result['evidence_state']['image_handles']]
        return dict(result,current_attempt_controls_unchanged=True,prior_failed_attempt=True)

    def inspect_prior_comparison(indices):
        check_upstream()
        result = prior_evidence.inspect_video(indices)
        result['images']=[dict(row,image_handle='prior_'+row['image_handle']) for row in result['images']]
        return dict(result,prior_failed_attempt=True,
            next_action='New comparison frames are attached to the next model request; return working to review them before concluding')

    def optimize_solution(selector_handle, reason):
        nonlocal attempted, result, inherited_verified, active_program, handoff_record
        check_upstream()
        require_model_visible_interaction_evidence()
        if programmed_search:
            library.get(selector_handle, 'selector')
        elif selector_handle is not None:
            raise ToolFeedbackError('Stock search has no agent-written candidate selector')
        if attempted or correction_request is not None:
            raise ToolFeedbackError('The declared full optimization is consumed or a reference revision was requested')
        if not programmed_search and conditioning_available and reference_conditioning is None:
            raise ToolFeedbackError('Before stock optimization, call configure_retarget with an evidence-based interaction reason; an explicitly justified empty recipe may retain the original reference')
        if not executed_upstream and not recovery_from and not recovered_handoff and reference_conditioning is not None:
            _require_delivered_compilation(delivered_evidence,reference_conditioning)
        if recovery_from and recovery_schedule is None:
            raise ToolFeedbackError('Inspect the actual failed execution and commit its failure state before recovery')
        if not os.environ.get('DEX_RGBD_GPU_LEASE'):
            raise ToolFeedbackError('A host-managed GPU lease is required; no hidden queue or GPU takeover')
        if not reason.strip():
            raise ToolFeedbackError('Explain the intended optimization before executing')
        attempted = True
        candidate.mkdir(parents=True)
        shutil.copytree(source['bundle'], candidate/'inputs')
        if resolved_input is not None:
            write(candidate/'TARGET_HAND_INPUT.json',dict(rua1_input=str(solution_path),rua1_input_sha256=upstream_hash,
                resolved_input=str(resolved_input),resolved_input_sha256=digest(resolved_input)))
        # Immutable parent reference, not a second initialization or copied
        # trajectory chosen to replace the actual upstream controls.
        (candidate/'prepared').symlink_to(source['prepared'], target_is_directory=True)
        from agent_retarget.retarget.stage_source import load as load_source
        from agent_retarget.retarget.solver_problem import prepare
        from agent_retarget.retarget.optimize import optimize
        adapter = load_source(candidate/'inputs')
        if source.get('solver_problem'):
            from agent_retarget.retarget.solver_problem import inherit
            problem = json.loads((Path(source['solver_problem'])/'PROBLEM.json').read_text())
            if problem['robot_type'] != robot_type or problem['embodiment_type'] != embodiment_type:
                raise ValueError('Downstream hand descriptor differs from the frozen solved model')
            parent = Path(source['prepared'])
            objects = json.loads((parent/'protocol.json').read_text())['objects']
            mesh_paths = ({oid: spec['source_mesh'] for oid, spec in objects.items()} if isinstance(objects,dict)
                          else {spec['object_id']:spec['source_mesh'] for spec in objects})
            bindings = json.loads((parent/'BINDINGS.json').read_text())
            conditioning_args = dict(reference_conditioning=reference_conditioning) if reference_conditioning else {}
            config, tensors, bindings, inherited = inherit(source['solver_problem'], seed,
                mesh_paths, bindings, candidate/'solver', device='cuda:0', **conditioning_args)
        else:
            conditioning_args = dict(reference_conditioning=reference_conditioning) if reference_conditioning else {}
            config, tensors, bindings, inherited = prepare(source['prepared'], protocol,
                candidate/'solver', device='cuda:0', robot_type=robot_type,
                embodiment_type=embodiment_type, source_sample=adapter.sample(),
                control_seed=seed if executed_upstream else None, **conditioning_args)
        if executed_upstream and inherited is not seed:
            raise RuntimeError('Downstream assembly discarded the executed upstream solution')
        if not executed_upstream:
            import numpy as np
            inherited.bind(seed.model_path, seed.initial_state, seed.integration_dt_s, seed.control_hold_s)
            same = ('ticks','source_knots','execution_knots','initial_state')
            if reference_conditioning is None:
                same += ('controls','terminal_control')
            if ((reference_conditioning is None and inherited.provenance() != seed.provenance())
                    or any(not np.array_equal(getattr(inherited,k),getattr(seed,k)) for k in same)):
                raise ValueError('Direct retarget assembly changed the original proposal')
        inherited_verified = True
        eigen = None
        if eigen_spec is not None:
            from agent_retarget.retarget.eigen_provider import load_eigen
            eigen, receipt = load_eigen(eigen_spec, seed.model_path, config)
            write(candidate/'EIGEN_PROVIDER.json', receipt)
        if programmed_search:
            active_program = CandidateProgram(candidate/'candidate_program', library, selector_handle,
                bindings, observation['intervals'], active_hands, eigen=eigen)
        conditioning_execution = dict(retarget_conditioning=reference_conditioning) if reference_conditioning else {}
        if reference_conditioning:
            write(candidate/'RETARGET_CONDITIONING.json',dict(
                algorithm='stock+v2_conditioning' if not programmed_search else 'programmed+v2_conditioning',
                source_receipt=str(reference_conditioning),source_receipt_sha256=digest(reference_conditioning),
                robot_reference_consumed_by='solver_problem.prepare/inherit',
                live_warmstart_consumed_by='retarget.optimize stock MPC windows',
                inherited_executed_controls_retained=executed_upstream,
                source_object_targets_unchanged=True,initial_state_unchanged=True,
                original_search_mode=search_mode))
        if recovery_from or recovered_handoff:
            from agent_retarget.retarget.optimize import recover
            from agent_retarget.retarget.recovery import combine, publish_handoff
            result = recover(config, tensors, recovery_schedule, protocol, bindings, candidate/'recovery_segment',
                world_batch_size=world_batch_size, candidate_program=active_program)
            if recovery_from and result['scope_complete'] and result['independently_replayed'] and not result['failure']:
                if all(result['replay'][k]<=protocol['physical_thresholds'][k] for k in ('maximum_penetration_m','maximum_joint_limit_violation')):
                    handoff_record=publish_handoff(seed,recovery_schedule,candidate/'recovery_segment',
                        candidate/'recovery_handoff',readiness=readiness_objective)
            elif result['full_source_coverage'] and result['independently_replayed'] and not result['failure']:
                result = combine(seed, recovery_schedule, candidate/'recovery_segment', candidate/'execution')
            else:
                # Keep incomplete segments separate; no whole-source scoring or movie.
                result = dict(result, full_source_coverage=False)
        elif executed_upstream:
            result = optimize(config, tensors, inherited, protocol, bindings, candidate/'execution',
                              world_batch_size=world_batch_size, candidate_program=active_program,
                              **conditioning_execution)
        else:
            from agent_retarget.retarget.optimize import construct
            result = construct(config, tensors, inherited, protocol, bindings, candidate/'execution',
                               world_batch_size=world_batch_size, candidate_program=active_program,
                               **conditioning_execution)
        check_upstream()
        replay = result['replay']
        result['physical_valid'] = bool((result.get('scope_complete') if recovery_from else result['full_source_coverage']) and result['independently_replayed']
            and result['failure'] is None and all(replay[key] <= protocol['physical_thresholds'][key]
                for key in ('maximum_penetration_m', 'maximum_joint_limit_violation')))
        write(candidate/'TOOL_RESULT.json', result)
        feedback={k: result[k] for k in ('status', 'full_source_coverage', 'independently_replayed',
            'physical_valid', 'failure', 'control_frames', 'speculative_microsteps', 'wall_time_s')}
        if recovery_from:feedback.update(handoff_available=handoff_record is not None,
            recovery_endpoint_control_index=handoff_record['prefix_controls']-1 if handoff_record else None,
            remaining_source_s=float(seed.source_knots[-1]-recovery_schedule.source_knots[-1]))
        return feedback

    def review_execution():
        nonlocal checked
        if checked is not None:
            raise ToolFeedbackError('Retain the existing review; a verdict cannot be redrawn')
        if recovery_from:raise ToolFeedbackError('Inspect the actual recovery endpoint and hand it to RUA2; full original-video review follows the completed continuation')
        if not _complete_review_due(result, checked):
            raise ToolFeedbackError('No unreviewed full independently verified execution exists')
        check_upstream()
        from .source_review import review
        checked = dict(status='started')
        try:
            checked = review(source['manifest'], source['observation'], candidate, candidate/'source_review',
                **({'source_review_transport_policy':source_review_transport_policy} if source_review_transport_policy is not None else {}))
        except Exception as exc:
            checked = dict(status='infrastructure_or_transport_error',error=f'{type(exc).__name__}: {exc}')
            raise
        return dict(passed=checked['passed'], review=checked['review'], gt_metrics=False)

    contract = obj(dict(state=dict(enum=['working', 'ready', 'execution_complete', 'request_reference_revision']), explanation=dict(type='string')))

    def accept(value, seen):
        check_upstream()
        if value['state'] == 'request_reference_revision':
            return correction_request is not None, 'A versioned revision request preserves this attempt and its cost; it is feedback, not a trajectory delivery.'
        terminal = None if recovery_from else _execution_terminal_status(result,checked)
        if terminal is not None and correction_request is None:
            return True, 'Host-retained complete execution outcome: '+terminal+'; not task success.'
        if value['state'] == 'execution_complete':
            return terminal is not None, ('Retained complete execution outcome: '+terminal+'; not task success.' if terminal else
                'A complete independently replayed execution and its retained review/physical outcome are required; missing evidence cannot be guessed.')
        if value['state'] != 'ready':
            return False, _working_completion_feedback(result,checked,attempted=attempted,
                conditioning_pending=conditioning_available and reference_conditioning is None and not programmed_search,
                revision_requested=correction_request is not None,
                revision_available=remaining_reference_revisions>0,recovery=bool(recovery_from),
                handoff_available=handoff_record is not None,endpoint_inspected=recovery_endpoint_inspected)
        if recovery_from:
            return (handoff_record is not None and recovery_endpoint_inspected), 'A verified recovery prefix and inspected terminal state may be handed to RUA2; this is not task success.'
        if result is None or not result['physical_valid']:
            return False, 'Complete optimization, fixed physical checks and independent replay are required.'
        if checked is None or checked.get('passed') is not True:
            return False, 'The optimized execution must preserve the original observed interaction.'
        return True, 'Complete optimized controls and execution are ready for independent final metrics; improvement over v2 is not asserted.'

    def inspect_original_frames(indices, reason):
        # Preserve room for source-calibrated cameras in the same image
        # allowance when the agent has not inspected them yet.
        reserved=8 if calibrated_view_kind and not view_images else 0
        if len(observations.image_records())+len(view_images)+len(indices)+reserved>32:
            raise ToolFeedbackError('Combined image budget must reserve room for the available calibrated views; inspect them first')
        return observations.inspect_frames(indices,reason)

    frame = dict(type='integer', minimum=0, maximum=context['frame_count']-1)
    tools = [
        Tool('inspect_frames', 'Read original RGB and available Depth. The separately provided source-reference tool exposes authorized original hand/object reference with provenance; private final evaluator data remains unavailable.',
             inspect_original_frames, obj(dict(indices=dict(type='array', minItems=1, maxItems=8,
                 uniqueItems=True, items=frame), reason=dict(type='string', minLength=1))), dict(type='object')),
        Tool('inspect_solution', ('Read actual upstream control-endpoint geometry.' if executed_upstream else
             'Read original robot IK reference geometry; this is an unexecuted proposal, not actual motion or human GT.')+
             ' At most four geometry queries; no upstream reasoning history or evaluator.',
             inspect_solution, obj(dict(control_frame_indices=dict(type='array', minItems=1, maxItems=8,
                 uniqueItems=True, items=dict(type='integer', minimum=0, maximum=(recovery_schedule.prefix_controls-1 if recovered_handoff else len(seed.controls)-1))))), dict(type='object')),
        Tool('register_program', 'Register immutable generated Python run(context). A selector allocates exact population counts at MPC boundaries using observed phases and real optimizer feedback. A skill returns object-relative frame constraints, solved for the current hand by Mink. Both use the same restricted Python language as this stage. Programs are task-local candidates; registration does not establish success or transfer.',
             register_program, obj(dict(name=dict(type='string', minLength=1), program=dict(type='string', minLength=1, maxLength=64000),
                 explanation=dict(type='string', minLength=1), kind=dict(enum=['selector','skill']))), dict(type='object')),
        Tool('optimize_solution', 'Run fixed-budget SPIDER over the declared scope using the selector at every MPC boundary. Recovery executes its predeclared interval; RUA2 executes to the original task endpoint. Exact inherited controls or recovered optimized overlap initialize search; retain stock centre and full-space candidates. Physics/scoring/per-window budget stay frozen. One attempt is available.',
             optimize_solution, obj(dict(selector_handle=dict(type='string', minLength=1), reason=dict(type='string', minLength=1))), dict(type='object')),
        Tool('review_execution', 'Independently compare actual optimized execution with original RGB/Depth, using the frozen source interaction intervals. No final GT metrics are exposed.',
             review_execution, obj({}), dict(type='object'))]
    if not programmed_search:
        def optimize_stock_solution(reason):
            return optimize_solution(selector_handle=None, reason=reason)
        tools = [tool for tool in tools if tool.name not in ('register_program', 'optimize_solution')]
        tools.append(Tool('optimize_solution',
            'Execute original SPIDER search with the complete frozen candidate/iteration budget and actual inherited controls. When v2_retarget_conditioning.available, first call configure_retarget with an evidence-based interaction reason; an explicitly justified empty recipe may retain the original reference. No generated selector is required or permitted. Recovery uses its declared interval; RUA2 reaches the original task endpoint. One attempt is available.',
            optimize_stock_solution, obj(dict(reason=dict(type='string', minLength=1))), dict(type='object')))
    if recovery_from:
        tools=[tool for tool in tools if tool.name!='review_execution']
        tools.append(Tool('select_failure_state', 'Commit an actual failed endpoint and a later recovery handoff endpoint before the original task end. Interval length must be a multiple of frozen commit controls. State is obtained by independent replay, never an object reset. Declare the recovery readiness objective before execution. RUA2 will consume the recovered state and finish the remaining task.',
            select_failure_state, obj(dict(control_frame_index=dict(type='integer',minimum=0,maximum=len(seed.controls)-2),
                handoff_control_frame_index=dict(type='integer',minimum=1,maximum=len(seed.controls)-2),
                diagnosis=dict(type='string',minLength=1),readiness=dict(type='string',minLength=1))), dict(type='object')))
        tools.append(Tool('inspect_recovery_result','Inspect actually executed recovery controls, endpoint geometry, velocities and contacts. Assess the predeclared readiness objective from measured feedback; inspect its terminal control before handing it downstream. No task success is inferred.',inspect_recovery_result,
            obj(dict(control_frame_indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,
                items=dict(type='integer',minimum=0,maximum=len(seed.controls)-2)))),dict(type='object')))
        context['recovery_commit_controls']=round(protocol['commit_window_s']/seed.control_hold_s)
    elif not recovered_handoff:
        tools.append(Tool('inspect_execution', 'Inspect actual current-attempt geometry, velocities and contacts after complete execution. Shares the solution geometry query budget; no private evaluator or GT. This feedback can justify a versioned upstream correction.', inspect_execution,
            obj(dict(control_frame_indices=dict(type='array', minItems=1, maxItems=8, uniqueItems=True,
                items=dict(type='integer', minimum=0, maximum=len(seed.controls)-1)))), dict(type='object')))
        if remaining_reference_revisions:
            tools.append(Tool('request_reference_revision', 'Return an observed upstream contradiction before optimization or after inspecting its complete execution. The host preserves its controls, media, metrics and cost and enforces the predeclared revision budget. Never overwrite upstream or repeat this physical attempt. A request is not a successful trajectory.', request_reference_revision,
                obj(dict(reason=dict(type='string',minLength=1), observed_conflict=dict(type='string',minLength=1))), dict(type='object')))
    if not executed_upstream:
        from agent_retarget.retarget.stage_source import load as load_source, inspect_source_reference
        adapter = load_source(source['bundle'])
        source_frame_count=len(adapter.sample()['source_time_s'])
        from agent_retarget.retarget.source_observations import calibrated_view_kind as view_kind, export_calibrated_views
        calibrated_view_kind=view_kind(adapter) if hasattr(adapter,'motion_path') else None
        context['calibrated_source_views']=dict(available=calibrated_view_kind is not None,kind=calibrated_view_kind,
            policy='Only actually supplied original views and their calibrated source clock; no inferred extra cameras',
            combined_image_limit=32,view_request_limit=2,reserved_views_before_first_query=8)
        if calibrated_view_kind:
            def inspect_calibrated_views(frame_index, reason):
                check_upstream()
                if not reason.strip() or len(view_requests)>=2:
                    raise ToolFeedbackError('Calibrated view inspection requires a reason and is limited to two source frames')
                serial=len(view_requests);view_requests.append(frame_index)
                path=export_calibrated_views(adapter,output/'source_views'/f'query_{serial:03d}',frame_index)
                data=json.loads(path.read_text());rows=[]
                if not data.get('views'):
                    raise ToolFeedbackError('No original calibrated view was available at this frame')
                if len(view_images)+len(observations.image_records())+len(data['views'])>32:
                    raise ToolFeedbackError('The combined original image budget is exhausted')
                for i,v in enumerate(data['views']):
                    image_path=Path(v['image']);signature=digest(image_path)
                    if signature!=v['image_sha256']:raise ValueError('Original view bytes changed')
                    handle=f'source_view_{serial:03d}_{i:03d}'
                    record=dict(image_handle=handle,image_sha256=signature,frame_index=frame_index,
                        source_time_s=v['source_time_s'],view_id=v['view_id'],kind='original_calibrated_view')
                    view_images[handle]=dict(path=str(image_path),record=record)
                    rows.append(dict(image=record,intrinsics=v['intrinsics'],camera_from_world=v['camera_from_world'],image_size=v['image_size']))
                return dict(views=rows,available_view_count=len(rows),
                    depth_available=data.get('depth_available'),calibration_estimated=data.get('estimated_camera'),
                    source_clock_unchanged=data.get('source_clock_unchanged'))
            tools.append(Tool('inspect_calibrated_views',
                'Inspect actually available calibrated original camera views at a source image frame. Images reach the next model request; absent views are not synthesized.',
                inspect_calibrated_views,obj(dict(frame_index=dict(type='integer',minimum=0,maximum=context['frame_count']-1),
                    reason=dict(type='string',minLength=1))),dict(type='object')))
        tools.append(Tool('inspect_provided_reference',
            'Read published source human/object reference and available calibration with its actual annotation or estimate provenance. This is distinct from robot IK and execution; estimates never become GT.',
            lambda indices:inspect_source_reference(adapter,indices), obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,
                items=dict(type='integer',minimum=0,maximum=source_frame_count-1)))),dict(type='object')))
    citation_fields = (dict(evidence_images=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string')),
        source_frame_indices=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='integer',minimum=0)),
        robot_control_indices=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='integer',minimum=0)))
        if not executed_upstream and not recovery_from and not recovered_handoff else
        {key:dict(type=['array','null']) for key in ('evidence_images','source_frame_indices','robot_control_indices')})
    if conditioning_available:
        tools.append(Tool('configure_retarget',
            'Reuse the v2 robot retarget core before physical optimization. Compile an object-relative wrist/finger grasp recipe with source-bound hand roles, smooth precontact/release timing and optional live-object wrist warm start. This changes only the downstream robot reference/warm start; original object targets, initial state, clock, physics, SPIDER sampler, score and full budget stay frozen. The result is unexecuted; optimize_solution must still run the whole task. Empty recipe deliberately retains the original reference.',
            configure_retarget,obj(dict(grasp_refinement=grasp_contract,
                                       reason=dict(type='string',minLength=1),**citation_fields)),dict(type='object')))
    if trajectory_contract is not None:
        tools.append(Tool('configure_interaction_trajectories',
            'Compile source-bound object-relative palm and articulated finger trajectories through the existing v2 IK/refinement and live-object warm-start. Original object reference, initial state, clock, physics and stock search remain fixed. This is an unexecuted proposal.',
            configure_interaction_trajectories,obj(dict(interaction_trajectories=trajectory_contract,
                reason=dict(type='string',minLength=1),**citation_fields)),dict(type='object')))
    if prior_evidence is not None:
        prior_index=dict(type='integer',minimum=0,maximum=len(prior_evidence.arrays['ctrl'])-1)
        prior_query=obj(dict(indices=dict(type='array',minItems=1,maxItems=8,
                                         uniqueItems=True,items=prior_index)))
        tools.extend([
            Tool('inspect_prior_execution',
                'Inspect the explicitly bound previous complete failed attempt: commands, actual robot/object state, contacts and permitted generation-reference residuals. Read-only evidence; not current controls, not RUA1 execution, not final-test scoring. Cached reads reuse existing evidence.',
                inspect_prior_execution,prior_query,dict(type='object')),
            Tool('inspect_prior_comparison',
                'Read synchronized original RGB above the explicitly bound previous actual execution. Indices use the prior control clock. Newly prepared frames appear in the next model request with prior_ image handles. No replay, new control or hidden evaluator is run.',
                inspect_prior_comparison,prior_query,dict(type='object'))])
    if experience_entries:
        from .experience import procedure_tool
        reusable = procedure_tool(experience_entries, context, tools, output/'experience_calls', wall_s=program_wall_s, resume_calls=continuation['experience_calls'] if continuation else 0)
        if reusable: tools.append(reusable)
    search_instructions = (
        'Inspect actual solution geometry. Write a selector program that allocates exact candidate counts based on interaction phase and real previous optimizer feedback. '
        'Always keep at least two stock samples, including the unchanged centre and full-space random exploration. '
        'local scales stock deviations; inherited biases toward upstream actual controls; eigen adds independent structured finger noise when available; '
        'skill adds a robot-only IK search direction from a registered object-relative constraint program. Every candidate is still scored by original physics. '
        'Write interaction skills when supported by source/geometry evidence; bind model frames from current context rather than memorize joint angles or case IDs. '
        'Skill pose solves are finite; choose their use in the selector instead of exhausting the allowance every window. '
        'Register programs before searching and use actual feedback. '
        if programmed_search else
        'Retain the v2 retarget core: inspect source hand roles, original observations and robot/object geometry, then design a robot grasp and interaction plan before optimize_solution. '
        'When v2_retarget_conditioning.available, use configure_retarget or configure_interaction_trajectories with its source-bound contract and actual joint limits; cite the delivered original image handles, source frames and robot-reference control indices. A generated program or frozen procedure may compute this recipe from current inputs. '
        'Object-frame wrist shifts/rotations, separate thumb/finger biases, precontact lead, release tail and optional actual-object warm starts are real robot-reference tools; use them when supported by evidence rather than merely narrating a plan. An explicitly justified empty recipe is valid when the existing robot reference is appropriate. '
        'When v2_retarget_conditioning.available, the host requires an explicit robot conditioning selection before optimize_solution; a reasoned empty recipe is permitted and is not an interaction improvement claim. After compiling the robot interaction/initialization, return working; inspect the compilation feedback delivered in the next request, then call optimize_solution with a reason. The host fixes original SPIDER sampling and its complete budget. '
        'Do not write or select candidate generators, alter allocation, or request a faster search method. '
        'Robot interaction conditioning is available independently of dynamic candidate selection; do not confuse retaining stock sampling with disabling retarget skills. '
    )
    def image_records():
        originals=observations.image_records() + [row['record'] for row in view_images.values()]
        if len(originals)>32:raise ValueError('Combined original-image budget exceeded')
        packet=_public_interaction_evidence(session_root if session_root.exists() else Path(continuation['prior_session']) if continuation else session_root,originals)
        delivered_evidence.clear();delivered_evidence.update(packet)
        return originals + (prior_image_records() if prior_evidence else [])

    def image_paths(handles):
        paths=[]
        for handle in handles:
            if handle in view_images:
                row=view_images[handle]
                if digest(row['path'])!=row['record']['image_sha256']:raise ValueError('Original view changed')
                paths.append(row['path'])
            elif handle.startswith('prior_'):
                if prior_evidence is None:raise ValueError('Prior comparison image was not issued')
                paths.extend(prior_evidence.image_paths([handle[len('prior_'):]]))
            else:paths.extend(observations.broker_images([handle]))
        return paths

    def terminal_result():
        if correction_request is not None or recovery_from:
            return None
        outcome=_execution_terminal_status(result,checked)
        if outcome is None:return None
        return dict(state='execution_complete',explanation='Host retained '+outcome+
            ' from actual completed execution and review/physical evidence; original program results and errors remain recorded. Not task success.')

    session = run(stage=role, context=context, tools=tools,
        output_schema=contract,
        instructions=(('You are the recovery agent. Inspect the actual first-attempt motion, diagnose its failure, select its actual state and a bounded handoff interval once, then solve recovery under the host search policy. Declare a useful task-consistent readiness objective. Execute recovery, inspect the measured terminal state and return ready only when it is useful for RUA2 to continue. Do not claim task success. Preserve every original failure and its cost. ' if recovery_from else
            'You are RUA2, the retarget agent. '+('Consume the published actual executed initial solution. ' if executed_upstream else
            'Consume the common RUA1 publication: independently bound geometry and complete source reference with its actual annotation/estimate permissions. A robot preprocessing proposal is unexecuted and is not human GT. Perform target-hand adaptation and the first full dynamics search here; never invent an upstream execution or rewrite reliable source annotations. '))+
            ('A recovered handoff is present: preserve its whole executed prefix, continue from its measured state and inherited planning overlap to the original task endpoint, then review the complete original/prefix/recovery/continuation execution. ' if recovered_handoff else '')+
            'Keep source intent and all frozen experimental conditions. For source-provided inputs inspect original images, available calibrated source views, original hand/object reference and robot IK, then return working so the next request receives their full actual values before selecting an interaction proposal. '
            'When prior_execution is present, it is read-only evidence from a previous failed full RUA2 attempt under the same conditions, not an upstream RUA1 execution. Inspect its measured failure and supplied full-timeline comparison before selecting a robot grasp/interaction recipe; do not simply repeat an unsupported nominal plan. Current controls still start from the original RUA1 initialization, not a failure-state restart. '
            + search_instructions +
            'RUA2 requests independent whole-source review after complete execution; recovery inspects its executed endpoint before handoff. '
            'If observations or actual execution reveal an upstream contradiction, inspect the evidence and request a new reference version. Retain the failed attempt; a request does not grant another optimization inside this session. '
            'A failed or incomplete execution remains a failed result; no hidden restart, new seed, easier task or replacement upstream trajectory. '
            'After a complete execution, return execution_complete for a retained violated or undetermined review, a failed physical check, or a recorded review infrastructure error. This is a terminal evidence delivery, not ready or task success. The host routes witnessed manipulation failure to bounded offline repair and keeps uncertainty/infrastructure separate. '
            'Program registration is not a validated RSI release, and available mechanisms do not establish task improvement or cross-hand transfer. '
            'A stage-complete result still needs independent final task metrics and paired v2 comparison.'),
        output=session_root, accept=accept, terminal_result=terminal_result,image_records=image_records,
        image_paths=image_paths, max_rounds=6, program_wall_s=program_wall_s,
        **(dict(continuation_from=continuation['prior_session'],continuation_evidence=resume_preparation)
           if continuation else {}))
    check_upstream()
    # Completion of a physical failure must not silently omit its unused
    # original source review. Run it before metrics and repair selection, so
    # the ordinary publisher can deliver the same full controls autonomously.
    if _complete_review_due(result, checked, recovery=bool(recovery_from),
                            revision_requested=correction_request is not None):
        review_execution()
    terminal_status = (_execution_terminal_status(result,checked)
        if session['status']=='stage_complete' and correction_request is None and not recovery_from else None)
    delivered_status = ('upstream_revision_requested' if correction_request is not None else 'recovery_handoff_ready' if recovery_from else terminal_status or 'stage_complete') if session['status']=='stage_complete' else session['status']
    selected_conditioning=json.loads(Path(reference_conditioning).read_text()) if reference_conditioning else {}
    delivery=dict(status=delivered_status,
        upstream_solution_sha256=upstream_hash, upstream_solution=str(solution_path),
        full_optimization_attempt_consumed=attempted and not bool(recovery_from),
        declared_scope_attempt_consumed=attempted,
        actual_executed_controls_inherited=executed_upstream and inherited_verified,
        kinematic_reference_consumed=not executed_upstream and inherited_verified,
        original_provided_reference_consumed=not executed_upstream and inherited_verified and source.get('source_kind')=='provided_human_reference',
        upstream_execution_available=executed_upstream,
        full_execution=bool(result and result['full_source_coverage']),
        independent_replay=bool(result and result['independently_replayed']),
        source_review_passed=bool(checked and checked.get('passed')),
        source_review_outcome=source_outcome(checked),
        source_review_error=checked.get('error') if checked else None,
        execution_sha256=digest(candidate/'execution/execution.npz') if (candidate/'execution/execution.npz').is_file() else None,
        session_sha256=digest(session_root/'SESSION.json'),
        session_path=str(session_root),
        final_task_success=None, paired_v2_non_regression_verified=False,
        search_mode=search_mode,
        dynamic_candidate_programs_executed=bool(active_program and active_program.windows),
        candidate_program_windows=active_program.windows if active_program else 0,
        numerical_skill_calls=active_program.pose_solves if active_program else 0,
        v2_reference_conditioning_selected=reference_conditioning is not None,
        v2_reference_conditioning_receipt=str(reference_conditioning) if reference_conditioning else None,
        v2_reference_conditioning_sha256=digest(reference_conditioning) if reference_conditioning else None,
        v2_reference_conditioning_proposals=len(conditioning_records),
        v2_robot_reference_changed=selected_conditioning.get('robot_reference_changed'),
        v2_live_warmstart_requested=selected_conditioning.get('live_warmstart_requested'),
        prior_execution_evidence=str(output/'PRIOR_EXECUTION.json') if prior_record else None,
        prior_execution_evidence_sha256=digest(output/'PRIOR_EXECUTION.json') if prior_record else None,
        prior_execution_used_as_current_seed=False,
        cross_hand_transfer_verified=False, rsi_release_verified=False,
        recovery_from_actual_state=bool(recovery_schedule), online_recovery_claimed=False,
        recovered_handoff_consumed=str(recovered_handoff) if recovered_handoff else None,
        handoff=str(candidate/'recovery_handoff/HANDOFF.json') if handoff_record else None,
        handoff_sha256=digest(candidate/'recovery_handoff/HANDOFF.json') if handoff_record else None,
        recovery_endpoint_inspected=recovery_endpoint_inspected)
    write(output/('RECOVERY_DELIVERY.json' if recovery_from else 'RETARGET_DELIVERY.json'),delivery)
    session=dict(session,**{key:delivery[key] for key in (
        'v2_reference_conditioning_selected','v2_reference_conditioning_receipt',
        'v2_reference_conditioning_sha256','v2_reference_conditioning_proposals',
        'v2_robot_reference_changed','v2_live_warmstart_requested')})
    if correction_request is not None and session['status'] == 'stage_complete':
        return dict(session, status='upstream_revision_requested')
    if recovery_from and session['status']=='stage_complete':
        return dict(session,status='recovery_handoff_ready',handoff=str(candidate/'recovery_handoff/HANDOFF.json'))
    if terminal_status:
        return dict(session,status=terminal_status,source_review_outcome=source_outcome(checked),
            source_review_error=checked.get('error') if checked else None)
    return session


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for name in ('solution', 'output', 'robot-type', 'embodiment-type'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--world-batch-size', type=int, default=256)
    p.add_argument('--program-wall-s', type=float, default=604800)
    p.add_argument('--search-mode', choices=('stock', 'programmed'), default='stock')
    p.add_argument('--prior-execution',type=Path,
        help='Host-selected previous complete attempt, used as read-only diagnosis evidence after identity checks')
    args = vars(p.parse_args())
    args['solution_path'] = args.pop('solution')
    result = retarget(**args)
    print(json.dumps(dict(status=result['status'], task_success=None)))
