"""Prelude ownership of compiled, provided scene preparation and independent scene review."""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
import json
import os

from agent_retarget.rgbd.visual_evidence import digest, write
from .program import ToolFeedbackError

def published_pair_findings(publication, workspace):
    from agent_retarget.retarget.stage_source import load
    from .pair_mating_evidence import installed_audit, review_gaps
    reviewed = json.loads(Path(publication['scene_review']).read_bytes())
    from .prelude_scene_owner import KIND
    from .scene_owner_acceptance import verify_owner_record
    if (reviewed.get('scene_acceptance_kind') == KIND
            or (reviewed.get('owner_signoff') and reviewed.get('passed') is True and verify_owner_record(reviewed))):
        from .scene_review import verify_live_provided_scene
        verify_live_provided_scene(publication)
        return []
    from .scene_owner_acceptance import mating_receipt, verify_owner_record
    from .prelude_delivery import read
    cached = mating_receipt(reviewed) or reviewed.get('installed_mating_geometry')
    numeric = read(reviewed['numerical_geometry_evidence']) if reviewed.get('numerical_geometry_evidence') else None
    profile = numeric.get('profile') if numeric else None
    from .prelude_semantic_handoff import SourceOperation
    binding = publication.get('source_task_card')
    operation = SourceOperation(binding,publication['manifest']) if binding else None
    adapter = load(publication['bundle'])
    reused, measured = installed_audit(adapter,publication['prepared'],workspace,profile=profile,
                                       operation=operation,retained=cached)
    gaps = review_gaps(measured) if measured else []
    if (gaps and cached and reused == cached and reviewed.get('passed') is True
            and reviewed.get('initialization_passed') is True and verify_owner_record(reviewed)):
        return []
    if gaps and operation and numeric and (proof := reviewed.get('functional_verifier_evidence')):
        from .prelude_functional_verifier import verify_review_delivery, separate_raw_mating_findings
        from .scene_review import numerical_geometry_findings
        if verify_review_delivery(reviewed,publication['prepared'],operation,numeric,
                                  numerical_geometry_findings(numeric),adapter.original_source_id):
            gaps, _ = separate_raw_mating_findings(gaps,proof['measurements'],operation,installed_audit=measured)
    return gaps


@timed("prelude.scene_handoff")
def prepare_scene(plan_path, output, *, experience=None, development=False, resume_scene_review=False,
                  resume_scene_completion=None, direct_source_ledger=None, completion_policy=None,
                  prepared_handoff=None, cached_geometry_audit=None, cached_initial_review=None,
                  review_evidence=None, source_binding=None):
    if completion_policy is not None:
        from .completion_policy import load_completion_policy

    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = json.loads(plan_path.read_bytes())
    live = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
    if not plan.get('provided_source'):
        raise ToolFeedbackError('Prelude needs the bound source adapter for provided scene preparation')
    if live and (not plan.get('source_task_card') or not (plan.get('scene_review') or plan.get('scene_completion'))):
        raise ToolFeedbackError('Bind the reviewed source card and compiled scene review to the Prelude plan')
    # Reuse complete source fields through the common audit/publication.
    # Missing independent geometry still goes through scene completion.
    from agent_retarget.retarget.upstream import prepare_provided
    if prepared_handoff is not None:
        from agent_retarget.retarget.upstream import load
        if not isinstance(prepared_handoff,dict) or set(prepared_handoff)!={'path','sha256'}:raise ValueError('Prepared handoff needs an exact immutable reference')
        handoff=Path(prepared_handoff['path']).resolve()
        if handoff!=output/'INPUT.json' or digest(handoff)!=prepared_handoff['sha256']:raise ValueError('Prepared handoff must be the unchanged original output')
        record,_=load(handoff)
        if record.get('input_sha256',{}).get(str(plan_path))!=digest(plan_path) or Path(record['prepared']).resolve()!=output/'prepared':
            raise ValueError('Prepared handoff does not bind this plan and original prepared model')
    elif resume_scene_completion:
        from agent_retarget.retarget.upstream import load
        handoff=output/'INPUT.json';load(handoff)
    elif resume_scene_review:
        from agent_retarget.retarget.upstream import load
        handoff=output/'INPUT.json';record,_=load(handoff)
        if record.get('input_sha256',{}).get(str(plan_path))!=digest(plan_path):raise ToolFeedbackError('Original RUA1 input/plan identity changed')
        prior_review=(Path(resume_scene_review['prior_review_output']).resolve()
            if isinstance(resume_scene_review,dict) and resume_scene_review.get('prior_review_output') else output/'scene_review')
        receipt_path=output/'SCENE_REVIEW_REPRESENTATION_CONTINUATION.json'
        serial=0
        while receipt_path.exists():
            serial+=1;receipt_path=output/f'SCENE_REVIEW_REPRESENTATION_CONTINUATION_{serial:03d}.json'
        write(receipt_path,dict(
            kind='Unanswered transport representation continuation, not exact resume',
            prior_review=str(prior_review),prior_session_sha256=digest(prior_review/'session/SESSION.json'),
            original_input_sha256=digest(handoff),original_plan_sha256=digest(plan_path),
            source_geometry_reference_recomputed=False,source_gt_or_physics_changed=False))
    else:
        handoff = prepare_provided(plan_path, output, experience=experience, development=development, source_binding=source_binding)
    # Optional scene completion has its own builder context, measured tools,
    # new upstream versions and independent review. Legacy reuse is unchanged
    # when the host has not registered this capability.
    from .scene_completion import review_and_complete
    import time
    recovery_started=time.monotonic()
    recovery_wall=(min(86400,load_completion_policy(completion_policy)['batch_wall_s']*6) if completion_policy is not None else 0)
    optional_scene_inputs = {
        key: value for key, value in {
            'direct_source_ledger': direct_source_ledger,
            'completion_policy': completion_policy,
            'cached_geometry_audit': cached_geometry_audit,
            'cached_initial_review': cached_initial_review,
        }.items() if value is not None
    }
    def interrupted_builder_reason():
        work=output/'scene_completion';sessions=[p for p in work.glob('session*') if (p/'SESSION.json').is_file()]
        states={p.resolve():json.loads((p/'SESSION.json').read_text()) for p in sessions}
        parents={Path(v['continuation_of']).resolve() for v in states.values() if v.get('continuation_of')}
        leaves=[p for p in states if p not in parents]
        if len(leaves)!=1:return None
        prior=leaves[0];state=states[prior]
        if state.get('status')=='completion_batch_wall_exhausted':return 'wall_checkpoint'
        if state.get('status')!='infrastructure_or_transport_error':return None
        model=prior/f"round_{len(state['rounds']):03d}"/'model'
        if not (model/'call.json').is_file() or not (model/'error.json').is_file():return None
        call=json.loads((model/'call.json').read_text());error=json.loads((model/'error.json').read_text())
        from .transport_allowance import no_substantive_output,billing_rejection
        if no_substantive_output(call,error):return 'empty_transport'
        if billing_rejection(call,error) and not any((model/n).exists() for n in ('decision.json','response.json','raw_response.txt','response_retention.json','stream_events.json')):return 'billing_rejection'
        return None
    while True:
        sessions_before={p.resolve() for p in (output/'scene_completion').glob('session*') if (p/'SESSION.json').is_file()}
        try:
            scene_result=review_and_complete(plan_path,output,handoff,experience=experience,development=development,checkpoint_review=live,prior_review_output=(Path(resume_scene_review['prior_review_output']).resolve() if isinstance(resume_scene_review,dict) and resume_scene_review.get('prior_review_output') else output/'scene_review') if resume_scene_review else None,builder_continuation=resume_scene_completion,review_continuation_evidence=review_evidence,**optional_scene_inputs)
        except Exception:
            sessions_after={p.resolve() for p in (output/'scene_completion').glob('session*') if (p/'SESSION.json').is_file()}
            reason=interrupted_builder_reason() if completion_policy is not None and sessions_after-sessions_before else None
            if reason is None or time.monotonic()-recovery_started>=recovery_wall:raise
        else:
            sessions_after={p.resolve() for p in (output/'scene_completion').glob('session*') if (p/'SESSION.json').is_file()}
            reason=interrupted_builder_reason() if completion_policy is not None and sessions_after-sessions_before else None
            if reason!='wall_checkpoint' or time.monotonic()-recovery_started>=recovery_wall:break
        from .completion_policy import prepare_builder_batch
        ledger_ref=(dict(path=str(Path(direct_source_ledger).resolve()),sha256=digest(direct_source_ledger)) if direct_source_ledger is not None else None)
        time.sleep(2)
        resume_scene_completion=prepare_builder_batch(plan_path,output,completion_policy,direct_source_ledger=ledger_ref,automatic_reason=reason)
    handoff=Path(scene_result['handoff'])
    if resume_scene_completion:
        from .session_continuation import retained_guidance
        retained_guidance(resume_scene_completion['continuation_from'],'reference',output)
    else:
        from .experience import guidance
        guidance('reference',output)
    delivery = compiled_delivery(scene_result, output)
    write(output/'PROVIDER_PLAN.json', plan)
    write(output/'MODIFICATION_POLICY.json',dict(read_only=['Original dataset inputs',
        'Frozen physical model', 'Original reference and initialization', 'Protocol'],
        mutable_objects=['Attributed prepared stage input'],
        forbidden=['Human/object GT smoothing, offset or contact projection','Annotation overwrite','Pretend physical execution','Duplicate full dynamics search'],
        allowed_source_transforms=['Explicit units','Explicit coordinates','Explicit source-clock conversion'],
        target_hand_ik_and_action_plan_owner='retarget',
        mode='provided_reference_reuse'))
    write(output/'REFERENCE_DELIVERY.json', delivery)
    return delivery


def compiled_delivery(scene_result, output):
    """Publish the original, independently checked scene contract for both new and retained candidates."""
    live = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
    handoff = Path(scene_result['handoff'])
    handoff_record = json.loads(handoff.read_text())
    covered=scene_result['scene_coverage_passed']
    if live and covered is True:
        from .scene_review import verify_live_provided_scene

        verify_live_provided_scene(handoff_record)
    accepted=covered is True if live else covered is not False
    return dict(status='stage_complete' if accepted else 'scene_revision_required', reference_mode='kinematic_reference_publication',
        handoff_kind='kinematic_reference',handoff=str(handoff),handoff_sha256=digest(handoff),
        stage_delivery_complete=accepted,physical_reference_complete=False,
        model_calls=scene_result['model_calls']+len(list((output/'hand_refinement').glob('**/model/call.json')))+len(list((output/'hand_refinement_projection').glob('**/model/call.json'))),reconstruction_repeated=False,source_modified=False,
        scene_review=scene_result['scene_review'],scene_coverage_passed=covered,
        scene_completion=scene_result.get('scene_completion'),new_environment_identity=scene_result['new_environment_identity'],
        inherited_review_model_calls=scene_result.get('inherited_review_model_calls',0),
        reconstruction_requests=scene_result.get('reconstruction_requests',[]),
        reference_authority=handoff_record.get('reference_authority'),
        human_or_object_reference_modified=False,reference_repair_performed=False,
        geometry_contract_independent_of_reference_and_execution=True,
        robot_proposal_kind=('deferred_to_kinematic_retarget' if (handoff_record.get('reference_artifact') or {}).get('robot_proposal') is None
                             else 'provided_preexisting_reference'),
        target_hand_adaptation_owner='retarget',
        upstream_executed_controls_available=False,first_dynamics_owner='retarget',
        source_intent_kind=handoff_record.get('source_intent_kind'),final_task_success=None)
