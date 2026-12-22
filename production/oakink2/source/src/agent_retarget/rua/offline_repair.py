"""Evidence-driven robot-control repair, always from the original initial state.

This is an outer loop around the existing program runner, ControlSeed and
SPIDER. It does not implement a simulator, scorer, dataset loader or recovery
controller. New algorithms are labelled stock+offline_repair.
"""
from pathlib import Path
import json
import os
import shutil
import time
import hashlib
import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from agent_retarget.retarget.upstream import load, bind_executed_parent
from agent_retarget.retarget.control_seed import ControlSeed
from .observe import obj
from .program import Tool, ToolFeedbackError, execute
from .offline_contracts import configuration, Budget, complete, prefer
from .repair_evidence import Evidence
from .session import run


HYPOTHESIS = obj({k:dict(type='string',minLength=1,maxLength=4000) for k in
    ('observed_fact','candidate_cause','alternative_explanation','intervention',
     'predicted_measurement','falsification')})
HYPOTHESIS['properties'].update(
    window=dict(type='array',minItems=2,maxItems=2,items=dict(type='integer',minimum=0)),
    evidence_indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,
                          items=dict(type='integer',minimum=0)))
HYPOTHESIS['required'] += ['window','evidence_indices']


def compile_knots(value, controls, source_times):
    """Robot actuator residuals only. No clipping or target clock alteration."""
    knots=value['knots']
    times=np.asarray([k['source_s'] for k in knots],dtype=np.float64)
    delta=np.asarray([k['delta'] for k in knots],dtype=np.float64)
    if (len(times)<2 or delta.shape!=(len(times),controls.shape[1])
            or not np.isfinite(delta).all() or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or times[0]<source_times[0] or times[-1]>source_times[-1]):
        raise ValueError('Residual knots need increasing original source times and finite robot commands')
    # Zero endpoint deltas join the unchanged prefix/tail without a new step.
    if np.any(delta[[0,-1]] != 0):
        raise ValueError('Residual support endpoints must be zero for unchanged prefix/tail continuity')
    result=controls.copy()
    for j in range(controls.shape[1]):
        result[:,j]+=np.interp(source_times,times,delta[:,j],left=0,right=0)
    return result


def sealed_numerical_inputs(candidate):
    """Bind completed numerical work before any fallible media/model review."""
    candidate=Path(candidate).resolve();folder=candidate/'execution'
    report=json.loads((folder/'EXECUTION.json').read_text())
    if not complete(report) or digest(folder/'execution.npz')!=report.get('execution_sha256'):
        raise ValueError('Complete independently replayed numerical archive required for postprocessing continuation')
    return {str(folder/name):digest(folder/name) for name in ('EXECUTION.json','execution.npz','model.mjb','protocol.json')}


def physical_failure_parent(solution, baseline_candidate):
    """Recover only the original legal schedule; failed controls remain evidence."""
    solution,baseline_candidate=Path(solution).resolve(),Path(baseline_candidate).resolve()
    source,original=load(solution);parent_input=solution
    if original is None:
        normalization=json.loads((baseline_candidate/'TARGET_HAND_INPUT.json').read_text())
        parent_input=Path(normalization['resolved_input']).resolve()
        if normalization['rua1_input_sha256']!=digest(solution) or normalization['resolved_input_sha256']!=digest(parent_input):
            raise ValueError('Original target-hand normalization changed')
        source,original=load(parent_input)
    if original is None:raise ValueError('Physical repair requires the original legal robot schedule')
    execution=baseline_candidate/'execution'
    if digest(execution/'model.mjb')!=original.model_sha256:
        raise ValueError('Failed execution model differs from original schedule')
    with np.load(execution/'execution.npz',allow_pickle=False) as z:
        for key,expected in (('initial_integration_state',original.initial_state),('ticks',original.ticks),
                ('source_clock_knots_s',original.source_knots),('execution_clock_knots_s',original.execution_knots)):
            if not np.array_equal(z[key],expected):raise ValueError('Failed execution changed original initial state or clock: '+key)
    execution_protocol=json.loads((execution/'protocol.json').read_text())['config']
    if isinstance(original,ControlSeed):original.require_protocol(execution_protocol)
    elif execution_protocol!=json.loads(Path(source['protocol']).read_text())['config']:
        raise ValueError('Failed execution changed original protocol')
    return source,original,parent_input


def _postprocessing_evidence(draft,candidate,output,active_hands):
    """Retry only derived public evidence, retaining any interrupted output.

    Evidence computes reference agreement; it never executes controls. Its
    constructor is intentionally exclusive, so a partial failed construction
    gets a separate bounded continuation directory, never an in-place erase.
    """
    existing=draft.get('postprocessing_evidence')
    if existing is not None:
        existing.check();return existing
    attempts=draft.setdefault('evidence_constructions',[])
    candidate,output=Path(candidate),Path(output)
    target=output/(candidate.name if not attempts else f'{candidate.name}_continuation_{len(attempts):02d}')
    if target.exists():raise ValueError('Unowned public evidence output already exists')
    attempts.append(str(target))
    result=Evidence(candidate,target,active_hands)
    draft['postprocessing_evidence']=result
    return result


def repair(solution, baseline_candidate, output, *, options, robot_type,
           embodiment_type, world_batch_size, experience=None, development=False,
           infrastructure_carry=None, user_repair_request=None, prior_budget=None):
    import mujoco
    from agent_retarget.retarget.execution import audit_replay
    from agent_retarget.retarget.draft_seed import create_draft, replay_draft
    from agent_retarget.retarget.solver_problem import inherit
    from agent_retarget.retarget.optimize import optimize
    from agent_retarget.retarget.stage_source import receipt, read_intent
    from .source_review import review, ContactTimeline
    from .review_protocol import source_outcome
    options=configuration(options)
    if infrastructure_carry is not None and prior_budget is not None:
        raise ValueError('Choose one existing repair accounting authority')
    solution,baseline_candidate,output=map(lambda p:Path(p).resolve(),(solution,baseline_candidate,output))
    review_path=baseline_candidate/'source_review/SOURCE_REVIEW.json'
    baseline_review=json.loads(review_path.read_text()) if review_path.is_file() else None
    baseline_report=json.loads((baseline_candidate/'execution/EXECUTION.json').read_text())
    from .pipeline import _failed_baseline
    _failed_baseline(baseline_candidate,user_repair_request=user_repair_request)
    thresholds=json.loads((baseline_candidate/'execution/protocol.json').read_text())['config']['physical_thresholds']
    physical_failure=any(baseline_report['replay'][k]>thresholds[k] for k in ('maximum_penetration_m','maximum_joint_limit_violation'))
    if not physical_failure and source_outcome(baseline_review) != 'violated' and user_repair_request is None:
        raise ValueError('Physical repair requires an existing witnessed source violation; missing/undetermined review needs evidence, not another solve')
    if baseline_review is not None and any(digest(p)!=h for p,h in baseline_review['input_sha256'].items()):
        raise ValueError('Baseline source review changed')
    carry=None
    if infrastructure_carry is not None:
        carry=json.loads(Path(infrastructure_carry).read_text())
        for name in ('budget','baseline_replay','task_snapshot'):
            if digest(carry[name+'_path']) != carry[name+'_sha256']:
                raise ValueError('Infrastructure retry evidence changed: '+name)
    output.mkdir(parents=True,exist_ok=False)
    source,original,normalized_input=physical_failure_parent(solution,baseline_candidate)
    if physical_failure:
        # Failed controls are evidence, never a seed. Bind the original RUA1
        # schedule (or its already-recorded target-hand normalization).
        parent_input=normalized_input
        baseline_seed=original
        execution=baseline_candidate/'execution'
        bound=dict(input_sha256={str(p):digest(p) for p in (solution,parent_input,execution/'EXECUTION.json',execution/'execution.npz',execution/'model.mjb',execution/'protocol.json')})
    else:
        parent_input=bind_executed_parent(solution,baseline_candidate,output/'inputs/baseline_binding')
        bound,baseline_seed=load(parent_input)
        baseline_seed.bind(original.model_path,original.initial_state,original.integration_dt_s,original.control_hold_s)
    if (not np.array_equal(baseline_seed.source_knots,original.source_knots)
            or not np.array_equal(baseline_seed.execution_knots,original.execution_knots)):
        raise ValueError('Offline repair cannot change original task time mapping')
    _,bundle=receipt(source['bundle'])
    intent=read_intent(source['manifest'],source['observation'],provided_source=source['bundle'])
    stages_path=Path(source['prepared'])/'stages.json'
    stages=json.loads(stages_path.read_text()) if stages_path.is_file() else []
    grasp_contract=None
    if stages:
        from agent_retarget.retarget.astra_agent import schema as v2_schema
        object_ids=[str(b['object_id']) for b in json.loads((Path(source['prepared'])/'BINDINGS.json').read_text())]
        grasp_contract=v2_schema(object_ids,[f'stage_{i:03d}' for i in range(len(stages))],
            version='dex-astra-supervisor-v4')['properties']['conditioning']['properties']['grasp_refinement']
    budget=Budget(int(baseline_report['speculative_microsteps']),int(baseline_seed.ticks.sum()),
                  options,output/'provenance/BUDGET.json',
                  carry_from=carry['budget_path'] if carry else prior_budget,
                  started_unix_s=carry['started_unix_s'] if carry else None)
    fixed=dict(bound['input_sha256'])
    physical_problem=None
    if physical_failure:
        physical_problem=baseline_candidate/'solver'
        if not (physical_problem/'PROBLEM.json').is_file():
            inherited_path=physical_problem/'INHERITED_PROBLEM.json'
            inherited=json.loads(inherited_path.read_text())
            physical_problem=Path(inherited['parent_problem']).resolve()
            metadata=json.loads((physical_problem/'PROBLEM.json').read_text())
            if (inherited['parent_problem_sha256']!=digest(physical_problem/'PROBLEM.json')
                    or inherited['objective_sha256']!=metadata['objective_sha256']
                    or inherited['all_objectives_and_clocks_preserved'] is not True):
                raise ValueError('Failed execution inherited another solver problem')
            fixed[str(inherited_path)]=digest(inherited_path)
        metadata=json.loads((physical_problem/'PROBLEM.json').read_text())
        for p in (physical_problem/'PROBLEM.json',physical_problem/'objective.npz',physical_problem/metadata['schedule_file']):
            fixed[str(p)]=digest(p)
        if digest(physical_problem/'objective.npz')!=metadata['objective_sha256']:
            raise ValueError('Original solver objective changed')
        if digest(physical_problem/metadata['schedule_file'])!=metadata['schedule_sha256']:
            raise ValueError('Original solver schedule changed')
    # Bind the full upstream dependency graph, not only the manifest text.
    for p in (solution,Path(source['manifest']),Path(source['observation']),
              Path(source['prepared'])/'protocol.json',Path(source['prepared'])/'reference.npz',
              Path(source['prepared'])/'BINDINGS.json'):
        fixed[str(p)]=digest(p)
    if stages_path.is_file():fixed[str(stages_path)]=digest(stages_path)
    if experience:
        from .experience import load as load_library
        lib=load_library(experience,allow_candidate=development)
        fixed[str(Path(experience).resolve())]=digest(experience)
    else: lib=None
    write(output/'provenance/TASK_SNAPSHOT.json',dict(input_sha256=fixed,
        source=str(solution),baseline=str(baseline_candidate),library=lib['content_sha256'] if lib else None,
        initial_state_sha256=hashlib.sha256(np.asarray(baseline_seed.initial_state,dtype='<f8').tobytes()).hexdigest(),
        initial_state_encoding='MuJoCo integration state, float64 little-endian contiguous',
        baseline_execution_sha256=digest(baseline_candidate/'execution/execution.npz'),
        algorithm='stock+offline_repair',original_initial_state_required=True,
        objective_contract='Original passive/object targets, stock score, source clock and interaction specification; declared robot reference/initialization may be versioned',
        public_selection='Physical gates; no position/rotation agreement regression; source interaction fidelity; Pareto improvement',
        source_intent=intent['value'],backend_capabilities=dict(control_seed=True,
            v2_interaction_initialization=grasp_contract is not None,
            sealed_candidate_postprocessing_resume=True,maximum_postprocessing_attempts=3,
            proposal_hook=False,window_budget=False,preselector=False,local_probe=False),
        unsupported_capabilities_are_errors=True,private_gt_available_to_repair=False))
    if carry:
        prior=json.loads(Path(carry['task_snapshot_path']).read_text())
        current=json.loads((output/'provenance/TASK_SNAPSHOT.json').read_text())
        # Only audited, additive engineering capabilities may differ; every prior identity and policy must remain byte-equivalent.
        comparable=json.loads(json.dumps(current))
        capabilities=comparable.get('backend_capabilities',{})
        old_capabilities=prior.get('backend_capabilities',{})
        for key in ('sealed_candidate_postprocessing_resume','maximum_postprocessing_attempts'):
            if key not in old_capabilities:capabilities.pop(key,None)
        if prior != comparable:
            raise ValueError('Infrastructure retry cannot change frozen task identity or policies')
        write(output/'provenance/INFRASTRUCTURE_CARRY.json',dict(carry,
            receipt=str(Path(infrastructure_carry).resolve()),receipt_sha256=digest(infrastructure_carry)))
    write(output/'MODIFICATION_POLICY.json',dict(read_only=list(fixed),
        mutable_objects=['Isolated robot-control initializer programs and numerical drafts',
                         'Versioned v2 robot interaction/reference and live warm-start proposals'],
        forbidden=['Model, initial state, original source/passive targets, stock score, physics and private scorer changes',
                   'Passive object commands','Released library writes'],
        public_selection='No physical violation, no position/rotation regression, then source fidelity and Pareto improvement'))
    baseline_evidence=Evidence(baseline_candidate,output/'evidence/baseline',bundle['active_hands'])
    if physical_failure and not (baseline_evidence.media/'VIDEO_SOURCE.json').is_file():
        # The normal source review is intentionally skipped on physical
        # failure. Render the archived states for repair evidence only; this
        # neither performs physics nor creates a source-review verdict.
        from agent_retarget.retarget.reference_media import render
        media=output/'evidence/baseline_media'
        render(source['manifest'],baseline_candidate,media)
        baseline_evidence.bind_media(media)
    if carry:
        replay=json.loads(Path(carry['baseline_replay_path']).read_text())
        if (not replay.get('verified') or replay.get('microsteps') != budget.r0
                or not any(r['kind']=='independent_baseline_replay' and r['status']=='complete'
                    and r['actual_microsteps']==budget.r0 for r in budget.rows)):
            raise ValueError('Infrastructure retry requires the original charged full baseline replay')
        write(output/'provenance/BASELINE_REPLAY.json',replay)
    else:
        token=budget.reserve('independent_baseline_replay',budget.r0)
        try:
            replay=audit_replay(mujoco.MjModel.from_binary_path(str(baseline_seed.model_path)),
                baseline_seed.initial_state,baseline_evidence.arrays,baseline_evidence.bindings,
                assemblies=baseline_evidence.protocol.get('passive_assemblies'))
            replay.pop('contact_observations',None)
            write(output/'provenance/BASELINE_REPLAY.json',replay)
            if not replay['verified']: raise ValueError('Baseline independent replay did not verify')
            budget.settle(token,int(replay['microsteps']),'complete')
        except Exception:
            budget.settle(token,None,'error');raise
    if baseline_review and (baseline_evidence.media/'VIDEO_SOURCE.json').exists():
        baseline_evidence.bind_media(baseline_evidence.media)
    best_path=baseline_candidate
    best_selection=baseline_evidence.public_selection(baseline_review)
    parent_evidence=baseline_evidence
    results=[];program_hashes=set();round_records=[]
    started=time.monotonic()
    status='search_exhausted'

    def check():
        budget.check()
        if any(digest(p)!=h for p,h in fixed.items()):
            raise ValueError('Frozen repair task or library changed')
        load(solution)
        if experience:
            if load_library(experience,allow_candidate=development)['content_sha256'] != lib['content_sha256']:
                raise ValueError('Frozen library dependency changed')

    def save():
        value=dict(schema='dex-offline-repair-v1',status=status,algorithm='stock+offline_repair',
            baseline_candidate=str(baseline_candidate),selected_candidate=str(best_path),
            baseline_public_selection=baseline_evidence.public_selection(baseline_review),
            selected_public_selection=best_selection,candidates=results,rounds=round_records,
            original_initial_state=True,source_revision=False,independent_source_increment=0,
            official_task_success=None,wall_s=time.monotonic()-started)
        write(output/'REPAIR_RESULT.json',value)
        return value

    try:
        for round_id in range(options['max_rounds']):
            check()
            if budget.baseline+budget.reserved+budget.c0+4*budget.r0>budget.limit:
                break
            folder=output/'rounds'/f'round_{round_id:02d}'
            folder.mkdir(parents=True)
            evidence=parent_evidence
            current_parent=(parent_input if evidence.candidate==baseline_candidate else
                bind_executed_parent(solution,evidence.candidate,folder/'parent_binding'))
            current_source,_=load(current_parent)
            current_problem=(physical_problem if physical_failure and evidence.candidate==baseline_candidate else Path(current_source['solver_problem']))
            current_problem_record=json.loads((current_problem/'PROBLEM.json').read_text())
            prior_conditioning=current_problem_record.get('robot_reference_conditioning')
            inherited_conditioning=None
            if prior_conditioning:
                inherited_conditioning=Path(prior_conditioning['receipt']).resolve()
                if digest(inherited_conditioning)!=prior_conditioning['sha256']:
                    raise ValueError('Parent robot-conditioning identity changed')
                from agent_retarget.retarget.conditioning import load_robot_reference
                load_robot_reference(inherited_conditioning,parent=source['prepared'])
            endpoint=len(evidence.arrays['ctrl'])-1
            overview=np.unique(np.linspace(0,endpoint,min(8,endpoint+1),dtype=int)).tolist()
            evidence.inspect_video(overview)
            hypotheses={};drafts={};full_count=0;visible=set()
            model=evidence.model
            actuator_info=[dict(index=i,name=model.actuator(i).name,
                joint=model.joint(int(model.actuator_trnid[i,0])).name,
                unit='m' if model.jnt_type[int(model.actuator_trnid[i,0])]==mujoco.mjtJoint.mjJNT_SLIDE else 'rad',
                limited=bool(model.actuator_ctrllimited[i]),limits=model.actuator_ctrlrange[i].tolist())
                for i in range(model.nu)]
            context=dict(role='retarget.offline_repair',round=round_id,task=intent['value'],
                evidence=evidence.summary,actuators=actuator_info,
                retained_source_review=(json.loads((evidence.candidate/'source_review/SOURCE_REVIEW.json').read_text()) if (evidence.candidate/'source_review/SOURCE_REVIEW.json').is_file() else None),
                complete_execution_contact_overview=ContactTimeline(
                    evidence.arrays['reference_source_time_s'],evidence.contacts).overview(),
                retained_evidence=evidence.state(),prior_repair_rounds=round_records,
                capabilities=dict(initializer=True,full_stock_solve=True,proposal_hook=False,
                    v2_interaction_initialization=grasp_contract is not None,
                    sealed_candidate_postprocessing_resume=True,maximum_postprocessing_attempts=3,
                    window_budget=False,preselector=False,local_probe=False),
                mutable_objects=['Robot-control initialization programs and their numerical output'],
                forbidden=['Object state writes','Source/model/physics/GT changes','Library publication'],
                initializer_contract='Python run(context) returns {knots:[{source_s,delta:[one actuator residual each]}]}; zero delta at support endpoints. math and ordinary loops available. Units per actuator. No imports/files/GT.',
                v2_retarget_conditioning=dict(available=grasp_contract is not None,contract=grasp_contract,
                    stages=[dict(stage_id=f'stage_{i:03d}',
                        role_intervals_source_s=s.get('role_intervals_source_s',{}),
                        annotation=s.get('annotation',{})) for i,s in enumerate(stages)],
                    output='Python run(context) returns {grasp_refinement:[actions using the current bound schema]}. Existing v2 code compiles robot reference deltas and optional actual-object wrist warm starts.',
                    semantics='Replace the parent robot-reference recipe, not add its offsets twice. No object target/clock/model/initial-state changes. The draft still needs complete independent replay before stock search.'),
                parent_robot_conditioning=(dict(
                    recipe=json.loads(Path(json.loads(inherited_conditioning.read_text())['recipe_path']).read_text()),
                    residual_initializer_inherits=True,interaction_initializer_replaces=True)
                    if inherited_conditioning else None),
                original_initial_state=True,max_hypotheses=options['max_hypotheses'],
                user_requested_repair=(json.loads(Path(user_repair_request).read_text()) if user_repair_request else None))
            write(folder/'MODIFICATION_POLICY.json',dict(read_only=list(fixed),
                mutable_objects=context['mutable_objects'],forbidden=context['forbidden']))

            def model_gate():
                nonlocal visible
                check();budget.model_call();visible=set(evidence.image_indices)

            def hypothesis(value):
                check()
                if len(hypotheses)>=options['max_hypotheses']:
                    raise ToolFeedbackError('Hypothesis budget exhausted')
                lo,hi=value['window']
                if not 0<=lo<hi<=endpoint:
                    raise ToolFeedbackError('Hypothesis interval must belong to actual control timeline')
                if not set(value['evidence_indices'])<=evidence.read_indices:
                    raise ToolFeedbackError('Uninspected citations: '+json.dumps(sorted(
                        set(value['evidence_indices'])-evidence.read_indices))+
                        '; retained evidence: '+json.dumps(evidence.state()))
                coverage=evidence.window_evidence(value['window'],visible,cited=value['evidence_indices'])
                if coverage['missing_phases']:
                    raise ToolFeedbackError('Missing observed pre/event/post coverage: '+json.dumps(coverage))
                handle=f'hypothesis_{len(hypotheses):02d}'
                hypotheses[handle]=value
                write(folder/'hypotheses'/f'{handle}.json',dict(value,parent_attempt=str(evidence.candidate)))
                return dict(handle=handle,prediction_is_hypothesis_not_fact=True)

            def initializer(hypothesis_handle,program):
                check()
                if hypothesis_handle not in hypotheses: raise ToolFeedbackError('Unknown hypothesis')
                key=hashlib.sha256(program.encode()).hexdigest()
                invocation=(key,digest(evidence.candidate/'execution/execution.npz'),
                    hashlib.sha256(json.dumps(hypotheses[hypothesis_handle],sort_keys=True).encode()).hexdigest())
                if invocation in program_hashes:raise ToolFeedbackError('Duplicate program on the same input; retain its prior evidence')
                program_hashes.add(invocation)
                handle=f'draft_{round_id:02d}_{len(drafts):02d}'
                path=folder/'programs'/handle
                pub=dict(context,baseline_controls=evidence.arrays['ctrl'].tolist(),
                    source_time_s=evidence.arrays['reference_source_time_s'].tolist(),
                    hypothesis=hypotheses[hypothesis_handle],
                    inspected_samples=[json.loads(p.read_text()) for p in sorted(evidence.output.glob('query_*.json'))])
                schema=obj(dict(knots=dict(type='array',minItems=2,maxItems=256,items=obj(dict(
                    source_s=dict(type='number'),delta=dict(type='array',minItems=model.nu,maxItems=model.nu,
                        items=dict(type='number')))))))
                executed=execute(program,pub,[],path,output_schema=schema,wall_s=60)
                if not executed['ok']:raise ToolFeedbackError('Initializer program failed; inspect retained program result')
                controls=compile_knots(executed['value'],evidence.arrays['ctrl'],
                    evidence.arrays['reference_source_time_s'])
                if np.array_equal(controls,evidence.arrays['ctrl']):
                    raise ToolFeedbackError('Unchanged initializer cannot be counted as a repair')
                draft=create_draft(current_parent,controls,folder/'drafts'/handle,
                    program_evidence={str(path/'program.py'):digest(path/'program.py'),
                                      str(path/'RESULT.json'):digest(path/'RESULT.json')})
                drafts[handle]=dict(path=draft,hypothesis=hypothesis_handle,program=path,consumed=False,
                    conditioning=inherited_conditioning)
                write(folder/'recipes'/f'{handle}.json',dict(kind='full_robot_control_initialization',
                    program_sha256=key,draft=str(draft),original_objective=True,stock_budget=True))
                return dict(handle=handle,controls_changed=True,physical_execution_verified=False)

            def interaction_initializer(hypothesis_handle,program):
                check()
                if grasp_contract is None:
                    raise ToolFeedbackError('No source-bound v2 interaction stages are available')
                if hypothesis_handle not in hypotheses:raise ToolFeedbackError('Unknown hypothesis')
                key=hashlib.sha256(program.encode()).hexdigest()
                invocation=('v2_interaction',key,digest(evidence.candidate/'execution/execution.npz'),
                    hashlib.sha256(json.dumps(hypotheses[hypothesis_handle],sort_keys=True).encode()).hexdigest())
                if invocation in program_hashes:raise ToolFeedbackError('Duplicate program on the same input; retain its prior evidence')
                program_hashes.add(invocation)
                handle=f'draft_{round_id:02d}_{len(drafts):02d}'
                path=folder/'programs'/handle
                pub=dict(context,hypothesis=hypotheses[hypothesis_handle],
                    inspected_samples=[json.loads(p.read_text()) for p in sorted(evidence.output.glob('query_*.json'))])
                executed=execute(program,pub,[],path,
                    output_schema=obj(dict(grasp_refinement=grasp_contract)),wall_s=60)
                if not executed['ok']:raise ToolFeedbackError('Interaction initializer program failed; inspect retained program result')
                if any(action['hand'] not in bundle['active_hands'] for action in executed['value']['grasp_refinement']):
                    raise ToolFeedbackError('Interaction initializer must use the bound active source hands')
                from agent_retarget.retarget.conditioning import prepare_offline_grasp_draft
                prepared=prepare_offline_grasp_draft(current_parent,stages,executed['value']['grasp_refinement'],
                    folder/'drafts'/handle,program_evidence={str(path/'program.py'):digest(path/'program.py'),
                        str(path/'RESULT.json'):digest(path/'RESULT.json')})
                drafts[handle]=dict(path=prepared['draft_path'],hypothesis=hypothesis_handle,
                    program=path,consumed=False,conditioning=prepared['conditioning_path'])
                write(folder/'recipes'/f'{handle}.json',dict(kind='v2_robot_interaction_initialization',
                    program_sha256=key,**{k:str(v) if isinstance(v,Path) else v for k,v in prepared.items()},
                    original_objective=True,stock_budget=True))
                return dict(handle=handle,controls_changed=prepared['controls_changed'],
                    live_warmstart_requested=prepared['live_warmstart_requested'],
                    physical_execution_verified=False,task_success=None)

            def finish_candidate(draft):
                nonlocal best_path,best_selection,parent_evidence
                candidate=Path(draft['candidate']);row=results[draft['result_index']]
                if not draft.get('sealed_numerical_inputs') or any(
                        digest(path)!=signature for path,signature in draft['sealed_numerical_inputs'].items()):
                    raise ToolFeedbackError('Complete numerical candidate identity changed; do not rerun or reuse its review')
                if draft.get('postprocessing_result') is not None:
                    return dict(draft['postprocessing_result'],selected=best_path==candidate,postprocessing_reused=True)
                if row.get('postprocessing_attempts',0)>=3:
                    raise ToolFeedbackError('Postprocessing retry allowance exhausted; retain the complete numerical candidate')
                row['postprocessing_attempts']=row.get('postprocessing_attempts',0)+1
                ev=_postprocessing_evidence(draft,candidate,output/'evidence',bundle['active_hands'])
                reviewed=None
                if ev.metrics['physical_valid']:
                    reviewed=review(source['manifest'],source['observation'],candidate,
                        candidate/'source_review',before_model_call=budget.model_call)
                    ev.bind_media(candidate/'source_review/media')
                choice=ev.public_selection(reviewed)
                row.update(public_selection=choice,physical_valid=choice['physical_valid'],
                    status='full_replay_complete',source_review_passed=choice['source_review_passed'])
                if prefer(choice,best_selection):
                    best_path,best_selection,parent_evidence=candidate,choice,ev
                # Evidence supports a measured improvement; causal claims
                # remain unresolved until a distinct intervention test.
                write(candidate/'EXPERIENCE.json',dict(row,
                    original_task_input=str(solution),hypothesis_record=hypotheses[draft['hypothesis']],
                    initializer_program=str(draft['program']/'program.py'),
                    draft=str(draft['path']),draft_sha256=digest(draft['path']),
                    v2_retarget_conditioning=str(draft['conditioning']) if draft.get('conditioning') else None,
                    v2_retarget_conditioning_sha256=digest(draft['conditioning']) if draft.get('conditioning') else None,
                    execution_sha256=digest(candidate/'execution/execution.npz'),
                    budget_record=str(budget.output),reservation=draft['reservation'],
                    parent_public_selection=evidence.public_selection(
                        json.loads((evidence.candidate/'source_review/SOURCE_REVIEW.json').read_text())
                        if (evidence.candidate/'source_review/SOURCE_REVIEW.json').exists() else None)))
                value=dict(public_selection=choice,status=row['status'],
                    selected=best_path==candidate,causal_conclusion='unresolved',private_gt_used=False)
                draft['postprocessing_result']=value
                return value

            def solve(draft_handle):
                nonlocal full_count,best_path,best_selection,parent_evidence
                check()
                if draft_handle not in drafts:
                    raise ToolFeedbackError('Unknown draft')
                draft=drafts[draft_handle]
                if draft['consumed']:
                    if not draft.get('sealed_numerical_inputs'):
                        raise ToolFeedbackError('Consumed draft has no complete sealed execution; no hidden numerical retry')
                    row=results[draft['result_index']]
                    try:return finish_candidate(draft)
                    except Exception as exc:
                        row.update(status='postprocessing_error',error=f'{type(exc).__name__}: {exc}')
                        row.setdefault('postprocessing_errors',[]).append(row['error'])
                        raise ToolFeedbackError('Complete numerical execution is retained; media/review continuation failed without new physics') from exc
                    finally:budget.save();save()
                if full_count>=options['max_full_solves_per_round']:
                    raise ToolFeedbackError('Full solve branch budget exhausted')
                if not os.environ.get('DEX_RGBD_GPU_LEASE'):
                    raise ToolFeedbackError('Host numerical resource lease required')
                # Reserve the entire draft+solve+replay before any physical work.
                ticket=budget.reserve('draft_and_full_solve',budget.c0+4*budget.r0)
                draft=drafts[draft_handle];draft['consumed']=True;full_count+=1
                candidate=output/'candidates'/f'candidate_{len(results):03d}'
                candidate.mkdir(parents=True)
                row=dict(path=str(candidate),kind='full_solve',round=round_id,
                    parent_candidate=str(evidence.candidate),hypothesis=draft['hypothesis'],
                    program_sha256=digest(draft['program']/'program.py'),status='running',
                    algorithm='stock+offline_repair+v2_conditioning' if draft.get('conditioning') else 'stock+offline_repair',
                    causal_conclusion='unresolved',task_success=None)
                results.append(row)
                draft.update(candidate=str(candidate),result_index=len(results)-1,reservation=ticket)
                save()
                actual=None
                try:
                    r=replay_draft(draft['path'],candidate/'draft_replay')
                    actual=r['actual_physics_microsteps']
                    if r['status']!='seed_ready':
                        row.update(status=r['status'],physical_valid=False)
                        return dict(status=row['status'],physical_valid=False,private_gt_used=False)
                    seed=ControlSeed.load(r['seed_source'],r['seed_evidence'])
                    (candidate/'prepared').symlink_to(source['prepared'],target_is_directory=True)
                    shutil.copytree(source['bundle'],candidate/'inputs')
                    load(current_parent)
                    source_problem=current_problem
                    prepared_protocol=json.loads((Path(source['prepared'])/'protocol.json').read_text())
                    specs=prepared_protocol['objects']
                    mesh_paths=({oid:Path(o['source_mesh']) for oid,o in specs.items()} if isinstance(specs,dict)
                        else {o['object_id']:Path(o['source_mesh']) for o in specs})
                    config,tensors,bindings,inherited=inherit(source_problem,seed,mesh_paths,
                        evidence.bindings,candidate/'solver',device='cuda:0',
                        reference_conditioning=draft.get('conditioning'))
                    if inherited is not seed:raise RuntimeError('Numerical assembly discarded generated control seed')
                    if draft.get('conditioning'):
                        write(candidate/'RETARGET_CONDITIONING.json',dict(
                            source_receipt=str(draft['conditioning']),source_receipt_sha256=digest(draft['conditioning']),
                            algorithm='stock+offline_repair+v2_conditioning',
                            actual_consumers=['solver_problem.inherit','optimize.V2LiveGrasp'],
                            draft_independently_replayed=True,full_task_success=None))
                    measured_draft=actual
                    actual=None  # A provider exception may have performed unreported work.
                    report=optimize(config,tensors,seed,evidence.protocol['config'],bindings,
                        candidate/'execution',world_batch_size=world_batch_size,budget_check=budget.check,
                        assemblies=evidence.protocol.get('passive_assemblies'),
                        retarget_conditioning=draft.get('conditioning'))
                    if measured_draft is not None and not report.get('failure') and report.get('replay'):
                        actual=int(measured_draft+report['speculative_microsteps']+
                                   report['executed_microsteps']+report['replay']['microsteps'])
                    row.update(status=report['status'],full_source_coverage=report['full_source_coverage'],
                               independently_replayed=report['independently_replayed'])
                    if not complete(report):return dict(status=row['status'],full_source_coverage=row['full_source_coverage'],private_gt_used=False)
                    draft['sealed_numerical_inputs']=sealed_numerical_inputs(candidate)
                    row['numerical_complete']=True
                    save()
                    return finish_candidate(draft)
                except Exception as exc:
                    pending=bool(draft.get('sealed_numerical_inputs'))
                    row.update(status='postprocessing_error' if pending else 'infrastructure_or_execution_error',
                        error=f'{type(exc).__name__}: {exc}')
                    if pending:
                        row.setdefault('postprocessing_errors',[]).append(row['error'])
                        raise ToolFeedbackError('Complete numerical execution is retained; retry solve_complete with this same draft to finish media/review without new physics') from exc
                    raise
                finally:
                    budget.settle(ticket,actual,row['status']);save()

            tools=[Tool('inspect_evidence','Read measured geometry, commands, responses, contacts and public residuals.',
                evidence.inspect,obj(dict(indices=dict(type='array',minItems=1,maxItems=8,
                    items=dict(type='integer',minimum=0,maximum=endpoint)))),dict(type='object')),
                Tool('inspect_comparison','View original RGB above actual execution at control endpoints; images appear on next model call.',
                evidence.inspect_video,obj(dict(indices=dict(type='array',minItems=1,maxItems=8,
                    items=dict(type='integer',minimum=0,maximum=endpoint)))),dict(type='object')),
                Tool('inspect_window','Prepare numerical evidence and comparison images covering before/within/after a suspected control interval. Reuses cached evidence. Return working afterward so the next model call can see the images, then propose a hypothesis citing returned indices.',
                    evidence.inspect_window,obj(dict(window=dict(type='array',minItems=2,maxItems=2,
                        items=dict(type='integer',minimum=0,maximum=endpoint)))),dict(type='object')),
                Tool('evidence_status','Read cached numerical indices, image handles and remaining observation budgets across repair rounds; no new observation cost.',
                    evidence.state,obj({}),dict(type='object')),
                Tool('propose_hypothesis','Commit a falsifiable hypothesis grounded in inspected pre/event/post evidence.',
                    hypothesis,obj(dict(value=HYPOTHESIS)),dict(type='object')),
                Tool('build_initializer','Run generated Python run(context) to construct robot actuator residual knots. No imports; math is available. Host interpolates and checks a full control seed; passive objects and all physical settings are immutable.',
                    initializer,obj(dict(hypothesis_handle=dict(type='string'),program=dict(type='string',minLength=1,maxLength=64000))),dict(type='object')),
                Tool('solve_complete','Execute draft, validate ControlSeed, then original complete SPIDER search and independent source review from original initial state. All work is charged. If this draft already has complete sealed numerical results, the same handle only continues its media/review (at most three postprocessing attempts), without another physical search or reservation. A completed negative review is not redrawn. No partial trajectory success.',
                    solve,obj(dict(draft_handle=dict(type='string'))),dict(type='object'))]
            if grasp_contract is not None:
                tools.append(Tool('build_interaction_initializer',
                    'Run a generated Python run(context) returning grasp_refinement under context.v2_retarget_conditioning.contract. Reuse v2 object-relative wrist/finger reference and live-object wrist warm starts. Compile a full robot-control draft around the actual parent controls; do not modify passive targets. solve_complete still executes and independently replays the draft before full stock search. No new search distribution or physics.',
                    interaction_initializer,obj(dict(hypothesis_handle=dict(type='string'),
                        program=dict(type='string',minLength=1,maxLength=64000))),dict(type='object')))
            if experience:
                from .experience import retrieve,procedure_tool
                entries=retrieve(experience,'retarget',folder,development=development)
                reusable=procedure_tool(entries,context,tools,folder/'experience_calls',wall_s=options['wall_s'])
                if reusable:tools.append(reusable)
            def accept(value,seen):
                return (value['state']=='done' and any(d['consumed'] for d in drafts.values()),
                        'Deliver actual complete solve evidence or retain an explicit failed attempt; explanations alone are not delivery.')
            session=run(stage='retarget.offline_repair',context=context,tools=tools,
                output_schema=obj(dict(state=dict(enum=['working','done']),explanation=dict(type='string'))),
                instructions='A host-provided user repair request authorizes testing; it does not change any independent source review verdict or establish a cause or success. Preserve undetermined/missing original review and seek evidence through tools. Repair the complete task OFFLINE from the same original initial state. Do not perform failure-state recovery. Read the retained independent source-review findings and complete contact overview; infrastructure faults and undetermined visibility are not proven manipulation failures. Use recorded contact/support changes to locate a testable interval, then inspect full overview and source/execution endpoints and numerical and visual pre/event/post evidence. Contact force alone does not prove grasp, and endpoint logging does not show every microstep. Prefer inspect_window(window) to prepare both channels; return working so the next model request receives its images before propose_hypothesis. Pre/event/post require coverage, not exact midpoint indices. Cached reads are free even after new-query budget is exhausted; evidence_status and retained_evidence disclose what is available. Prior repair rounds and their errors remain in context: do not repeat a rejected proposal without resolving the specific feedback. Use measured residuals and alternatives to write a reusable initializer program; no case-ID branches or hidden object assistance. Register hypothesis, then build_initializer for actuator residuals OR build_interaction_initializer for the bound v2 object-relative grasp/reference/live-warm-start capability, and solve_complete. A live-only recipe can leave the draft control array unchanged and alter robot warm starts during the actual stock search; it is not already a successful trajectory. Original passive targets, score, complete clock and stock search budget are immutable; only the declared robot reference/initialization may change. Unsupported plugins are unavailable. New controls must preserve demonstrated hand roles and interaction; source review cannot be replaced by object error alone. A hypothesis is not a causal fact. No private GT or evaluator access. Retain failed trials and costs.',
                output=folder/'session',accept=accept,image_records=evidence.image_records,
                image_paths=evidence.image_paths,max_rounds=options['session_rounds'],
                program_wall_s=max(1,budget.options['wall_s']-(time.monotonic()-budget.started)),
                before_model_call=model_gate,max_transport_retries=0)
            feedback=[]
            for retained in sorted((folder/'session').glob('round_*/program/RESULT.json')):
                execution=json.loads(retained.read_text())
                for call in execution.get('tool_calls',[]):
                    error=call.get('feedback',{}).get('error')
                    if error:feedback.append(dict(tool=call['name'],error=str(error)[:2400]))
            round_records.append(dict(round=round_id,status=session['status'],full_solves=full_count,
                hypotheses=list(hypotheses.values()),tool_failures=feedback[-8:],
                retained_evidence=evidence.state()))
            if best_path!=baseline_candidate and best_selection['source_review_passed']:
                status='repaired_main_path_complete';break
            if session['status']=='infrastructure_or_transport_error':
                status='infrastructure_or_transport_error';break
            save()
    except Exception as exc:
        status='infrastructure_or_execution_error'
        write(output/'ERROR.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        save()
    return save()
