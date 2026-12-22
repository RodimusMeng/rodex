"""One source/geometry/reference workbench with a common publication boundary.

Private provider paths never enter the agent context. Published solutions are
not fabricated from tool completion; incomplete capabilities remain explicit.
"""
from pathlib import Path
import json
import shutil
import os
import numpy as np

from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.estimated_motion import convert
from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
from agent_retarget.rgbd.visual_evidence import digest,write
from agent_retarget.retarget.reference_execution import execute
from .program import Tool, ToolFeedbackError
from .reference_rgb_support import bind as bind_rgb_scene
from .session import continuous_refinement, run
from .observe import obj


def carry_reviewed_asset(previous, bundle):
    """Keep an explicitly reviewed estimated asset across later pose and scene fixes."""
    from agent_retarget.scene_init.source import source_times

    asset = previous.record.get('estimated_asset_rebind')
    if not asset:
        return
    path = Path(asset['path'])
    if digest(path) != asset['sha256']:
        raise ToolFeedbackError('The reviewed estimated asset or its earlier source evidence changed')
    review = json.loads(path.read_text())
    uid = review['object_id']
    mesh = review['asset']
    if (previous.record['object_assets'].get(uid) != mesh['path']
            or digest(mesh['path']) != mesh['sha256']):
        raise ToolFeedbackError('The reviewed mesh does not match the retained estimate')
    record_path = bundle / 'BUNDLE.json'
    record = json.loads(record_path.read_text())
    if uid not in record['object_assets'] or record.get('given_initial_state'):
        raise ToolFeedbackError('The reviewed mesh belongs to another estimate or a supplied fixture')
    motion_path = bundle / 'MOTION.npz'
    with np.load(motion_path, allow_pickle=False) as saved:
        motion = {name: saved[name].copy() for name in saved.files}
    if not np.array_equal(source_times(motion), source_times(previous.motion)):
        raise ToolFeedbackError('Retain the complete clock when carrying an estimated asset')
    index = list(motion['object_ids']).index(uid)
    old_index = list(previous.motion['object_ids']).index(uid)
    motion['object_transforms'][:, index] = previous.motion['object_transforms'][:, old_index]
    np.savez_compressed(motion_path, **motion)
    record['object_assets'][uid] = mesh['path']
    record['estimated_asset_rebind'] = asset
    bindings = [asset, mesh, review['compiled'], *review.get('compiler_dependencies', [])]
    if collision := previous.record.get('compiled_rigid_collisions', {}).get(uid):
        record.setdefault('compiled_rigid_collisions', {})[uid] = collision
        bindings.append(collision)
    for item in bindings:
        if digest(item['path']) != item['sha256']:
            raise ToolFeedbackError('A reviewed authored asset input changed')
        record['input_sha256'][item['path']] = item['sha256']
    record['input_sha256'][str(motion_path)] = digest(motion_path)
    write(record_path, record)


def reference(plan_path,output,*,resume_transport=False,resume_source_package=None,resume_extra_rounds=0,
              experience=None,development=False,resume_scene_review=False,resume_scene_completion=None,
              direct_source_ledger=None,resume_direct_source=None,direct_source_transport_policy=None,completion_policy=None,completion_original_package=None,completed_direct_ledger=None,prepared_handoff=None,cached_geometry_audit=None,cached_initial_review=None,engineering_cache=None,engineering_state=None,prelude_scene_owner=None,scene_only=False):
    plan_path,output=Path(plan_path).resolve(),Path(output).resolve()
    plan=json.loads(plan_path.read_text())
    if type(resume_extra_rounds) is not int or resume_extra_rounds<0 or (resume_extra_rounds and not resume_transport):
        raise ValueError('Additional rounds require a resumed reference session')
    def bind_asset_cache(adapter):
        if plan.get('asset_cache'):
            adapter.asset_cache=Path(plan['asset_cache'])
        elif 'prepared_asset_cache' not in adapter.record:
            adapter.asset_cache=output/'physical_assets'

    live = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
    if live and 'solver' in plan:
        raise ToolFeedbackError('Remove the retired solver field from the reference plan. '
                                'Use native dynamics for live tasks or --mode archive to reproduce a solver run.')
    if live and (plan.get('direct_source') is not None or completion_policy is not None):
        raise ToolFeedbackError('Live reference requires the current source or reviewed Prelude handoff. '
                                'Use --mode archive with the original package for direct-source completion.')
    prelude=None
    source_operation=None
    if plan.get('prelude_handoff'):
        from .prelude import load_reference_handoff
        plan,prelude=load_reference_handoff(plan)
    if plan.get('prelude_intake_only'):
        if prelude is None:
            raise ValueError('Kinematic intake requires a published Prelude handoff')
        from .prelude_intake import verify_readback
        return verify_readback(plan,prelude,output)
    if prelude is not None:
        from agent_retarget.retarget.contracts import validate_protocol

        if live:
            plan.setdefault('reference_event_grounding',True)
        template_path = plan.get('robot_template')
        if not template_path or not Path(template_path).is_file():
            raise ToolFeedbackError('Bind the existing robot-only hand template before opening the reference session')
        if 'protocol' not in plan:
            raise ToolFeedbackError('Bind the existing native physics and acceptance protocol before opening the reference session')
        validate_protocol(plan['protocol'])
        if plan.get('asset_cache') and Path(plan['asset_cache']).exists() and not Path(plan['asset_cache']).is_dir():
            raise ToolFeedbackError('The optional asset cache must name a directory')
    depth_evidence=None
    if plan.get('estimated_multiview_rgbd'):
        path=Path(plan['estimated_multiview_rgbd'])
        if plan['input_sha256'].get(str(path))!=digest(path):raise ValueError('Bind the full estimated RGB-D version')
    if engineering_cache is not None:
        from .reference_engineering import validate_cache
        cache_path=Path(engineering_cache).resolve();cache=validate_cache(cache_path,plan_path)
        plan=dict(plan,perception_cache=str(cache_path),input_sha256=dict(plan['input_sha256'],**{str(cache_path):digest(cache_path)}))
    if completion_policy is not None:
        from .completion_policy import load_completion_policy
        policy=load_completion_policy(completion_policy)
        original=Path(policy['original_plan']).resolve()
        if plan_path!=original and (direct_source_ledger is None or plan.get('input_sha256',{}).get(str(original))!=policy['original_plan_sha256']):
            raise ValueError('Completion policy must bind this original plan or its verified direct-source derivation')
    provided=plan.get('provided_source')
    if live and provided:
        if not plan.get('source_task_card'):
            raise ToolFeedbackError('Run the live Prelude with original RGB to bind an independently reviewed source task card.')
        if not (plan.get('scene_review') or plan.get('scene_completion')):
            raise ToolFeedbackError('Live provided reference requires scene and initialization review, including missing functional geometry.')
    direct=plan.get('direct_source')
    if direct is not None:
        if completion_policy is not None and direct_source_transport_policy is None:
            direct_source_transport_policy={'schema':'dex-rua-role-transport-allowance-v1','extra_limit':2}
        if provided or direct_source_ledger is not None or resume_transport or resume_source_package or resume_scene_review or resume_scene_completion or plan.get('prior_revision'):
            raise ToolFeedbackError('Direct source preparation requires one fresh original workflow; never reset its prior model calls')
        if set(direct)!={'source_package'}:raise ValueError('Bind exactly one original direct source package')
        for path,signature in plan['input_sha256'].items():
            if digest(path)!=signature:raise ToolFeedbackError('Frozen direct source input changed')
        from agent_retarget.retarget.direct_assembly import SourcePackageView
        from .direct_observation import observe_direct_source
        source=SourcePackageView(direct['source_package'])
        if resume_direct_source is not None:
            if not isinstance(resume_direct_source,dict) or not {'continuation_from','continuation_evidence','state_restoration'}<=set(resume_direct_source) or not set(resume_direct_source)<={'continuation_from','continuation_evidence','state_restoration','engineering_repair'}:
                raise ValueError('Direct continuation must bind prior session, host evidence and restored state')
        if completed_direct_ledger is not None:
            if completion_policy is None or resume_direct_source is not None:
                raise ValueError('A completed direct ledger requires completion policy and cannot redraw the direct session')
            from .direct_observation import verify_direct_observation
            ledger_path=Path(completed_direct_ledger).resolve();verified=verify_direct_observation(ledger_path,plan_path,completion_policy=completion_policy)
            record=json.loads(ledger_path.read_text())
            if record['source_id']!=source.original_source_id or Path(record['source_package']).resolve()!=Path(source.manifest).resolve():
                raise ValueError('Completed direct ledger does not bind this original source')
            direct_result=dict(status='stage_complete',ledger=str(ledger_path),ledger_sha256=digest(ledger_path),model_calls=verified['prior_builder_calls'],scene_coverage_passed=False)
        else:
            direct_result=observe_direct_source(plan_path,source,output/'direct_source_observation',transport_policy=direct_source_transport_policy,completion_policy=completion_policy,**(resume_direct_source or {}))
        delivery_path=output/'REFERENCE_DELIVERY.json'
        if resume_direct_source is not None:
            serial=0
            while delivery_path.exists():
                serial+=1;delivery_path=output/f'REFERENCE_DELIVERY_direct_continuation_{serial:03d}.json'
        if direct_result['status']!='stage_complete':
            delivery=dict(status='source_geometry_incomplete',scene_coverage_passed=False,
                direct_source_observation=direct_result,model_calls=direct_result['model_calls'],
                stage_delivery_complete=False,physical_reference_complete=False,source_or_gt_modified=False)
            write(delivery_path,delivery);return delivery
        from agent_retarget.retarget.direct_assembly import prepare
        cfg=plan['scene_completion'];ledger=Path(direct_result['ledger']).resolve()
        assembled=Path(prepare(source.manifest,output/'direct_source_preparation',cfg['robot_template'],cfg['cache'],
            direct_source_ledger=ledger,workflow_plan=plan_path))
        assembly=json.loads((assembled.parent/'ASSEMBLY_RESULT.json').read_text())
        if assembly.get('status')!='prepared_source_consumed':
            delivery=dict(status='direct_source_initialization_not_admitted',scene_coverage_passed=False,
                direct_source_observation=direct_result,model_calls=direct_result['model_calls'],stage_delivery_complete=False,physical_reference_complete=False,source_or_gt_modified=False)
            write(delivery_path,delivery);return delivery
        # Publish a derived immutable plan without changing the original
        # source, model-call policy, source frames or physics parameters.
        derived=dict(plan);derived.pop('direct_source');derived['provided_source']=dict(annotated_preparation=str(assembled),active_hands=assembly['active_hands'])
        derived['input_sha256']={**plan['input_sha256'],str(plan_path):digest(plan_path),str(ledger):digest(ledger),str(assembled):digest(assembled)}
        derived_path=output/'DIRECT_REFERENCE_PLAN.json';write(derived_path,derived)
        delivery=reference(derived_path,output/'reference',experience=experience,development=development,direct_source_ledger=ledger,completion_policy=completion_policy,completion_original_package=completion_original_package)
        delivery=dict(delivery,direct_source_observation=direct_result,original_direct_plan_sha256=digest(plan_path))
        write(delivery_path,delivery);return delivery
    if resume_direct_source is not None or direct_source_transport_policy is not None or completed_direct_ledger is not None:raise ValueError('Direct source options require the original direct source plan')
    if completion_policy is not None and provided and resume_scene_completion is None and (output/'INPUT.json').is_file() and (output/'scene_completion/STATE.json').is_file():
        from .completion_policy import prepare_builder_batch
        ledger_ref=(dict(path=str(Path(direct_source_ledger).resolve()),sha256=digest(direct_source_ledger)) if direct_source_ledger is not None else None)
        resume_scene_completion=prepare_builder_batch(plan_path,output,completion_policy,direct_source_ledger=ledger_ref,original_package=completion_original_package)
    review_evidence=None
    if isinstance(resume_scene_review,dict):
        if not {'continuation_evidence'}<=set(resume_scene_review) or set(resume_scene_review)-{'continuation_evidence','prior_review_output'}:raise ToolFeedbackError('Explicit review continuation authorization and prior stage only')
        review_evidence=resume_scene_review['continuation_evidence']
    if resume_scene_completion and (not provided or resume_transport or resume_scene_review or plan.get('prior_revision')):
        raise ToolFeedbackError('Builder engineering continuation uses the same existing provided-source publication, not another stage mode')
    if isinstance(resume_scene_review,dict) and resume_scene_review.get('prior_review_output'):
        prior=Path(resume_scene_review['prior_review_output']).resolve()
        if prior.parent!=output or not prior.name.startswith('scene_review'):
            raise ToolFeedbackError('Continuation must retain this task original review lineage')
    if resume_scene_review and (not provided or resume_transport or plan.get('prior_revision')):
        raise ToolFeedbackError('Unanswered scene-review representation recovery needs the same original provided input, not another stage mode')
    if provided and any(plan.get(k) for k in ('hands','objects')):
        raise ToolFeedbackError('Partial hand/object estimate merging into this original-source adapter is unsupported; use a BUNDLE with actual per-field provenance, never silently overwrite supplied trajectories')
    if provided and any(plan.get(k) for k in ('scenes','gravity','arena_ground','arena_ground_policy','prepared_input')):
        raise ToolFeedbackError('The selected source already binds model/frame/initial state; independent missing scene geometry uses scene_completion, not an ambiguous replacement model')
    given_bundle=Path(plan['given_initialized_bundle']).resolve() if plan.get('given_initialized_bundle') else None
    if given_bundle and plan['input_sha256'].get(str(given_bundle/'BUNDLE.json'))!=digest(given_bundle/'BUNDLE.json'):
        raise ToolFeedbackError('Bind the exact given-initialization reference bundle to this plan')
    if given_bundle and (plan.get('arena_ground') or plan.get('arena_ground_policy')):
        raise ToolFeedbackError('Given original initialization already supplies its floor/environment; do not reconstruct or replace it')
    ground_policy=plan.get('arena_ground_policy')
    if ground_policy not in (None,'observed_scene_workspace'):
        raise ToolFeedbackError('Unknown host arena ground policy')
    if ground_policy and plan.get('arena_ground') is not None:
        raise ToolFeedbackError('Declare one arena ground authority')
    if (plan.get('arena_ground') is not None or ground_policy) and plan.get('prepared_input') is not None:
        raise ToolFeedbackError('A new arena ground requires fresh scene construction, not a frozen prepared input')
    for path,signature in plan['input_sha256'].items():
        if digest(path)!=signature:raise ToolFeedbackError('Frozen provider input changed')
    if provided and (not resume_transport or 'hand_ablation_preparation' in provided) and not plan.get('prior_revision'):
        from .prelude_provided_scene import prepare_scene

        return prepare_scene(plan_path, output, experience=experience, development=development,
            resume_scene_review=resume_scene_review, resume_scene_completion=resume_scene_completion,
            direct_source_ledger=direct_source_ledger, completion_policy=completion_policy,
            prepared_handoff=prepared_handoff, cached_geometry_audit=cached_geometry_audit,
            cached_initial_review=cached_initial_review, review_evidence=review_evidence)
    sealed_scene = None
    if plan.get('prelude_compiled_geometry'):
        from .prelude import read_compiled_estimate, retained_estimate_findings
        sealed_scene = read_compiled_estimate(plan)
        findings = retained_estimate_findings(plan,sealed_scene,output.parent/(output.name+'_scene_checks'))
        if findings:
            return dict(status='scene_revision_required',physical_reference_complete=False,
                        reconstruction_requests=findings,scene_review=sealed_scene['review']['path'])
    transport_state = None
    if resume_transport:
        from .reference_revision import prepared_transport_state
        static_requests = {}
        if sealed_scene:
            adapter = EstimatedSimSource(Path(sealed_scene['bundle']))
            origin = next((i for i,file in enumerate(plan['scenes']) if digest(file)==digest(adapter.observed_scene)), None)
            if origin is None:
                raise ValueError('The accepted Prelude scene is missing from the restored plan')
            static_requests['candidate_000'] = dict(scene_handle=f'scene_{origin:03d}',
                active_hands=adapter.active_hands,hand_target_completion=(prelude or {}).get('hand_completion'))
        transport_state = prepared_transport_state(output, json.loads(plan_path.read_text()), live=live,
            static_preparations={'candidate_000':sealed_scene['prepared']} if sealed_scene else None,
            static_requests=static_requests)
    else:
        output.mkdir(parents=True,exist_ok=False)
        write(output/'PROVIDER_PLAN.json',json.loads(plan_path.read_text()))
    continuation=None
    if plan.get('estimated_multiview_rgbd'):
        from .multiview_depth_evidence import DepthEvidence
        depth_evidence=DepthEvidence(plan['estimated_multiview_rgbd'],output/'estimated_rgbd')
    if engineering_state is not None:
        if engineering_cache is None or resume_transport or 'prior_revision' in plan:
            raise ValueError('Host state restoration requires one validated same-source engineering cache')
        from .reference_engineering import restore_reference_state
        continuation=restore_reference_state(plan,output,engineering_state)
    if 'prior_revision' in plan:
        from .reference_revision import restore
        continuation=restore(plan,output)
    observations=ObservationTools(plan['manifest'],output/'observations',
        prompt=plan['prompt'],max_queries=3,max_frames=24,resume=continuation is not None or resume_transport,
        extend_for_new_queries=continuous_refinement('reference'))
    from agent_retarget.rgbd.observations import load as load_observations
    source_frames=load_observations(plan['manifest'])['frames']
    calibrated_video=None
    if plan.get('calibrated_observation_binding'):
        from .calibrated_video import CalibratedVideo
        calibrated_video=CalibratedVideo(plan['calibrated_observation_binding'],output/'calibrated_video',resume=(output/'calibrated_video').is_dir())
        if not calibrated_video.records():
            calibrated_video.inspect(sorted(set([0,len(source_frames)//2,len(source_frames)-1])),
                'Compare the complete original endpoints and middle across all supplied cameras; identify hand roles, relevant objects, initial supports/containers and contact-event uncertainties.')
    provided_adapter=None
    if provided:
        from agent_retarget.retarget.stage_source import bind_provided, load as load_source
        provided_adapter=(load_source(output/'provided_source') if resume_transport else
            bind_provided(provided,output/'provided_source',plan['manifest'], camera_handoff=plan.get('calibrated_camera_handoff')))
        if not plan.get('observation'):
            observation_path=output/'SOURCE_INTENT.json'
            if not observation_path.exists():provided_adapter.bind_intent(observation_path)
            plan=dict(plan,observation=str(observation_path),input_sha256={
                **plan['input_sha256'],str(observation_path):digest(observation_path)})
            write(output/'RESOLVED_INPUTS.json',dict(original_plan_sha256=digest(plan_path),
                source_intent=str(observation_path),source_intent_sha256=digest(observation_path)))
    perception=None
    def model_request():
        calls=sorted((output/'session').glob('round_*/model/input.json'))
        if not calls:raise ToolFeedbackError('No actual model observation request exists')
        return calls[-1]
    if plan.get('perception'):
        from .perception import PerceptionTools
        perception=PerceptionTools(plan,output/'perception',model_request,
            resume=resume_transport or continuation is not None)
    def current_estimates():
        if perception:return perception.current()
        paths={k:Path(plan[k]) for k in ('hands','objects','seeds','masks','metric_manifest') if plan.get(k)}
        for path in paths.values():
            if digest(path)!=plan['input_sha256'][str(path)]:raise ToolFeedbackError('Frozen estimate changed')
        return paths
    def geometry_manifest():
        return perception.metric_manifest() if perception else Path(plan.get('metric_manifest',plan['manifest']))

    retained_gravity = None
    if prelude and plan.get('scenes') and not plan.get('gravity') and not plan.get('calibration_frame_convention'):
        from agent_retarget.rgbd.gravity_evidence import load as load_gravity

        parent_scene = Path(plan['scenes'][0])
        binding = json.loads(parent_scene.read_text())['input_sha256']
        for name,sha in binding.items():
            path=Path(name)
            if path.name != 'GRAVITY.json' or not path.is_file() or digest(path) != sha:
                continue
            try:
                load_gravity(path,geometry_manifest())
            except ValueError:
                continue
            retained_gravity=path
            break

    def gravity_path():
        from agent_retarget.rgbd.gravity_evidence import resolve
        if retained_gravity and not perception:
            return retained_gravity
        return resolve(plan,geometry_manifest,output,
            lambda:perception.gravity_path() if perception else Path(plan['gravity']))
    def hand_coverage(path):
        hand=json.loads(Path(path).read_text())
        return hand, {s:sum(any(h['side_estimate']==s for h in f['hands']) for f in hand['frames']) for s in ('left','right')}
    hand,counts=hand_coverage(plan['hands']) if plan.get('hands') else ({'frames':[]},{})
    from agent_retarget.retarget.stage_source import read_intent
    intent=read_intent(plan['manifest'],plan['observation'],
        provided_source=provided_adapter.bundle if provided_adapter else None)
    source_observation=intent['value']
    given_adapter=EstimatedSimSource(given_bundle) if given_bundle else None
    scenes=({'scene_000':given_adapter.observed_scene} if given_adapter else {'scene_000':provided_adapter.scene} if provided_adapter else
        {f'scene_{i:03d}':Path(path) for i,path in enumerate(plan['scenes'])})
    if continuation:scenes.update({key:Path(path) for key,path in continuation['scene_candidates'].items()})
    if transport_state:scenes.update({key:Path(path) for key,path in transport_state['scene_candidates'].items()})
    summaries=[]
    for handle,path in scenes.items():
        if given_adapter:
            summaries.append(dict(handle=handle,source_kind='given_original_initialized_scene',frozen_scene=True,estimated_from_depth=False,
                evidence='Original physical model and complete native initial state supplied unchanged. Only later motion is reconstructed from video.'))
            continue
        if provided_adapter:
            summaries.append(dict(handle=handle,source_kind='provided_human_reference',
                frozen_scene=True,estimated_from_depth=False,
                evidence='Original model, source motion, full object scope and initialization are hash-bound'))
            continue
        from agent_retarget.rgbd.scene_geometry import check_summary
        summaries.append(dict(handle=handle,**check_summary(path),
            geometry_description=json.loads(path.read_text())['supports']))
    context=dict(observations.context(),source_interaction_specification=source_observation,
        source_intent_kind=intent['intent_kind'],
        estimated_hand_coverage=counts,hand_estimation_frames=len(hand['frames']),
        target_hand=plan.get('target_hand','Host-declared robot template; inspect prepared model joint/site catalog; inactive side parked'),
        scene_candidates=summaries,physical_thresholds=plan['protocol']['physical_thresholds'],
        capability_status='Reuse reliable fields and repair source estimates. Publish inspected geometry and full-clock kinematics for native dynamics and independent replay.',
        maximum_reference_candidates=2)
    if intent['intent_kind']=='visual_observation_hypothesis':
        context['observation_hypothesis']=source_observation
    if prelude:
        context['prelude'] = dict(initial_scene_handle='scene_000', active_hands=prelude['active_hands'],
                                  remaining=prelude['remaining'],
                                  source_clock_preserved=True)
        context['estimated_object_initialization'] = dict(
            supplied_initial_state=bool(given_adapter or plan.get('given_initial_state')),
            revision_rule=('A supplied state is fixed. A writable estimate at frame 0 can be revised in '
                'correct_object_pose or reconstruct_object_trajectory using received original material evidence. '
                'Recheck initialization, support and approach with the new geometry before native publication.'))
    source_card=plan.get('source_task_card')
    if source_card:
        from .prelude_semantic_handoff import SourceOperation

        source_operation=SourceOperation(source_card,plan['manifest'])
        plan['source_task_card']=source_card
        context['source_operation']=source_operation.overview()
        context['source_operation_use']=(
            'Call read_source_operation for the relevant phase. Start with the source estimates and the reviewed initial '
            'and approach states. Preserve contact, support, function, posture and direction. Adapt paths and joint motion '
            'for the selected hand. Compare the changed references on the original clock before adopting a correction.')
    context['previous_execution_evidence']=plan.get('previous_execution_evidence',[])
    if plan.get('reference_event_grounding'):
        from .reference_acceptance import agent_contract
        context['engineering_acceptance']=agent_contract()
        if plan.get('single_evolving_reference'):
            context.pop('maximum_reference_candidates',None)
            context['reference_construction_mode']='One evolving reference handle; interruptions/owner corrections retain it rather than making a candidate pool.'
    if perception:context['perception']=perception.context()
    if provided_adapter:
        context['provided_reference']=dict(active_hands=provided_adapter.active_hands,
            object_ids=provided_adapter.record['object_ids'],duration_s=provided_adapter.duration,
            source_motion_frames=provided_adapter.record['source_frame_count'],
            original_camera_files_available='camera.npz' in provided_adapter.record['additional_original_inputs'],
            label_provenance=provided_adapter.label_provenance,
            available=provided_adapter.label_provenance,
            reference_authority=getattr(provided_adapter,'reference_authority',None),
            original_reference_read_only=True,solved_controls_provided=False)
    if experience:
        if resume_transport or continuation:
            if engineering_state is None or not continuation:
                raise ValueError('Experience cannot be introduced into an existing agent session')
            from .reference_engineering import restore_experience
            context['frozen_experience']=restore_experience(experience,continuation['parent'],output,development=development)
        else:
            from .experience import retrieve
            context['frozen_experience'] = retrieve(experience, 'reference', output, development=development)
    context['arena_ground']=plan.get('arena_ground')
    if plan.get('given_initial_state'):
        from .initial_conditions import load as load_initial
        initial_path=Path(plan['given_initial_state']).resolve()
        if plan['input_sha256'].get(str(initial_path))!=digest(initial_path):raise ValueError('Given initial state changed')
        context['given_initial_state']=load_initial(initial_path)
        context['initial_state_policy']='Exact supplied hand/object initial state at source t=0 is fixed. Reconstruct later motion from RGB only; do not infer that the initial pose persists, use future GT or move the fixed initial state to compensate for a reconstruction error.'
    context['base_infrastructure']=dict(
        supplied_calibration_read_only=True,
        declared_calibration_frame_available=bool(plan.get('calibration_frame_convention')),
        up_authority=('Supplied measured extrinsics plus explicit calibration coordinate convention; visual gravity cannot override it'
            if plan.get('calibration_frame_convention') else 'Inspect available source authority; unknown up requires attributed visual/multiview evidence'),
        reuse='Reuse supplied calibration, coordinate conventions, robot/assets and valid environment inputs. Estimate only missing fields. Do not reconstruct an input merely because a model is available.',
        scene_owner='Use one frame for source estimates, environment, gravity, native target-hand preview and handoff. Correct writable estimates; do not tune supplied calibration to rescue tracking.',
        unavailable_is_not_forbidden=True,trajectory_GT_generation_allowed=False)
    if ground_policy:
        context['arena_ground_policy']='Fixed robosuite workspace-to-ground prior, bound automatically to the selected observed scene workspace and independent gravity before model freeze. Not a measured support or a tunable floor.'
    if continuation:
        context['prior_revision_evidence']=dict(completed_round_count=len(continuation['prior_rounds']),
            history_access='read_previous_reference_history with exact old round and JSON pointer; full original evidence is retained',
            host_tool_revision=continuation['reason'],
            remaining_logical_rounds=continuation['remaining_logical_rounds'],
            prior_failures_retained=True,physical_execution_repeated=False)
    context['scene_reconstruction_capability']=('Measured patches, cuboids, or completed convex components. Measured patches describe visible faces, not complete objects. Use complete_scene_support to keep their planes fixed and close hidden extents using RGB-supported hypotheses; separate solids preserve gaps. Hidden geometry is inferred, not measured. All providers consume the same three-scene budget and full-source depth checks; none establishes dynamic feasibility'
        if 'gravity' in plan or plan.get('calibration_frame_convention') or (perception and 'geocalib' in perception.providers) else 'Only supplied scene hypotheses are available')
    if not provided_adapter:
        context['reference_correction_library']=dict(
            use='Optionally pass a frozen reference procedure name as reference_procedure to prepare_reference for writable estimated fields.',
            timing='Applied to the new estimated bundle before scene/IK freeze; consumes the same candidate slot.',
            tools=['observe_reference(start, stop)','translate_object(object_id, translation_m)',
                'correct_object_pose(object_id, knots)', 'reconstruct_object_trajectory(object_id, keyframes)',
                'set_object_pose_window(object_id, start_index, T_world_object)'],
            pose_residual_knots=dict(arguments=['object_id','knots'],knot_fields=['time_s','translation_world_m','rotation_vector_world_rad'],
                frame='World-frame residual translation and axis-angle rotation about the current object origin; not absolute poses or source-frame offsets',
                requirements='2..128 increasing finite knots spanning the exact full clock; derive only from current legal observations; fixed initial anchor is reapplied before handoff',
                feedback='Return reference_handle=working_reference plus bounded diagnostics; both the feedback and new current revision are exposed to the owner'),
            output=dict(reference_handle='working_reference',
                example='def run(context):\n    return set_object_pose_window(object_id, first_source_frame, world_poses)',
                contract='Compute the proposal, call a mutating tool and return its receipt. Returned raw arrays do not update the reference.'),
            status='Complete estimated reference; the common geometry/reference publication does not require dynamics.')
        if recovery := plan.get('retained_procedure_diagnostic'):
            diagnostic = Path(recovery['path']).resolve(strict=True)
            if plan['input_sha256'].get(str(diagnostic)) != recovery['sha256'] or digest(diagnostic) != recovery['sha256']:
                raise ToolFeedbackError('Retained procedure diagnosis does not match the bound repair plan')
            report = json.loads(diagnostic.read_text())
            if (report.get('source_manifest_sha256') != digest(plan['manifest'])
                    or report.get('retained_owner_repair') != plan.get('retained_owner_repair')):
                raise ToolFeedbackError('Retained procedure diagnosis belongs to a different source or repair')
            context['reference_procedure_recovery'] = report['agent_context']
    policy=dict(read_only=['RGB/Depth','observation hypotheses','raw hand/object estimates','supplied measured calibration and declared coordinate convention','robot','protocol'],
        writable=['new versions of writable estimated reference fields through frozen reference programs','new observed or explicitly completed geometry hypotheses','new attributed perception estimates when providers are registered'],
        forbidden=['source truncation','object actuation','physics/threshold/budget changes','final evaluator access','parent overwrite'])
    if provided_adapter:
        context['scene_reconstruction_capability']='Frozen provided physical scene; no depth reconstruction or scene editing'
        policy['read_only']+=['Protocol-provided human/object reference','Original scene and source initialization']
        policy['writable']=['New scene versions for actual geometry gaps; original annotation fields remain read-only']
    if given_adapter:
        context['scene_reconstruction_capability']='Given original initialized physical environment; preserve exact model and native checkpoint. Reconstruct only subsequent motion from video.'
        context['supplied_initialization_motion_workflow']=dict(
            next='Inspect given_reference object windows, initial anchors, original multiview event images and available estimated RGB-D before the first nested hand construction. Reconstruct visibly defective object motion using observation-grounded absolute pose anchors, then prepare ONE evolving reference in supplied scene_000. After any responsible-owner correction repeat current target-hand review before publication.',
            completed_perception=plan.get('completed_perception_provenance',{}),
            development_epoch=plan.get('development_epoch'),
            raw_estimates='Third-party outputs are retained proposals. They do not override the fixed given initial state or prove later contact. Correct later hands in the hand workbench; correct observed later object pose defects with a registered current-input reference procedure and same-handle owner rebase.',
            authoritative_geometry='Given original model, supports, floor and native checkpoint; do not ask DA3/FP to reconstruct a supplied field.')
        context['supplied_initialization_motion_workflow']['collision_proxy_policy']='Supplied static supports may be collision proxies rather than photorealistic reconstructions. RGB silhouette identity alone is not a blocking criterion. Inspect actual functional support, clearance and contact under the supplied model; retain every original physical/kinematic threshold. Do not replace given geometry or compensate for measured penetration. Report genuinely impossible demonstrated interactions explicitly.'
        context['supplied_initialization_motion_workflow']['object_motion_before_hand_work']='Inspect the original multiview event structure and given_reference object window BEFORE launching a nested hand construction. Independent FP is a proposal, not compulsory per-frame motion. For observed stationary segments reconstruct an absolute hold from the supplied initial pose. For carry/place use observed pose anchors and explicit timing laws, optionally numerical fit_reference_object_pose from actual multiview material-feature measurements. A low-frequency residual added to a jumping FP track does not remove its jitter. Use a registered procedure in prepare_reference, then the same-handle target-hand review; never move hands to compensate for an object defect.'
        policy['read_only']+=['Given original compiled model, environment, native initial state and fixed t=0 hand/object inputs']
        policy['writable']=['Current estimated post-initial hand/object motion from original images, then current-version target-hand review']
    write(output/'MODIFICATION_POLICY.json',policy)
    results={};prepared={};executions=set();reviews={};published={};count=0;scene_count=0 if continuation is None else continuation['scene_calls_consumed'];scene_images={}
    local_reference_entries=[]
    if continuation or resume_transport:
        for p in sorted((output/'reference_programs').glob('*.json')):
            value=json.loads(p.read_text())
            if value.get('kind')=='task_local_estimated_reference_procedure':local_reference_entries.append(value['entry'])
    if continuation and continuation.get('prepared_bindings'):
        from agent_retarget.retarget.stage_source import load as load_stage_source
        count=continuation['candidate_count']
        for handle,row in continuation['prepared_bindings'].items():
            prepared[handle]=dict(folder=Path(row['folder']),parent=Path(row['parent']),
                adapter=load_stage_source(row['source_bundle']),scene_handle=row['scene_handle'],
                construction_carry=row.get('construction_carry'),hand_work=row.get('hand_work'),
                upstream_repair=row.get('upstream_repair'),upstream_revision=row.get('upstream_revision',0))
            bind_asset_cache(prepared[handle]['adapter'])
        context['restored_prepared_references']=[dict(candidate_handle=h,scene_handle=i['scene_handle'],
            requires_grounded_review=bool(i.get('construction_carry'))) for h,i in prepared.items()]
    if transport_state:
        prepared.update(transport_state['prepared'])
        for item in prepared.values():
            bind_asset_cache(item['adapter'])
            if item.get('upstream_revision', 0):
                from .reference_owner_handoff import scene_guidance_root

                original = output/'original_guidance'
                adapter = item['adapter']
                adapter.original_guidance_root = scene_guidance_root(original, adapter, item['parent'])
                request = item.get('upstream_repair', {})
                if request.get('owner') == 'scene_geometry' and adapter.original_guidance_root != original:
                    hand_work = Path(item['hand_work'])
                    hand_session = json.loads((hand_work/'session/SESSION.json').read_text())
                    errors = (call['feedback'].get('error', '') for row in hand_session['rounds']
                              for call in row['execution'].get('tool_calls', []) if not call['feedback']['ok'])
                    if any('Original native model differs; explicitly create a new embodiment or scene epoch'
                           in error for error in errors):
                        write(item['folder']/'SCENE_GUIDANCE_RECOVERY.json', dict(
                            original_diagnosis_sha256=digest(hand_work/'UPSTREAM_REPAIR_REQUIRED.json'),
                            scene_epoch_sha256=digest(adapter.original_guidance_root/'SCENE_EPOCH.json'),
                            motion_sha256=digest(adapter.motion_path), scene_changed=False,
                            grounding_required=True, prior_hand_results_retained=True))
                        item.pop('upstream_repair')
                        item['grounding_pending'] = True
        count=transport_state['candidate_count'];scene_count=transport_state['scene_calls_consumed']
        # Exact original public context; newly created tools remain available
        # through their retained original feedback, not rewritten model history.
        context=json.loads((output/'session/CONTEXT.json').read_text())
    if repair_binding:=plan.get('retained_owner_repair'):
        if not prelude or continuation or not plan.get('reference_event_grounding'):
            raise ToolFeedbackError('Restore an upstream diagnosis on its current live Prelude reference')
        from .reference_owner_handoff import restore_owner_repair

        if not prepared.get('candidate_000', {}).get('upstream_revision'):
            prepared['candidate_000']=restore_owner_repair(repair_binding,plan,scenes,output)
            count=1
        if not transport_state:
            item=prepared['candidate_000']
            request=item['upstream_repair']
            context['retained_owner_repair']=dict(candidate_handle='candidate_000',
                owner=request['owner'],object_ids=request['object_ids'],diagnosis=request['diagnosis'],
                next='Read the actual transferred source evidence. Register a locally justified correction, '
                     'then apply it to this same handle with repair_upstream_reference. Recheck the corrected version.')
            handle=item['scene_handle']
            if all(summary['handle'] != handle for summary in summaries):
                from agent_retarget.rgbd.scene_geometry import check_summary

                path=scenes[handle]
                summaries.append(dict(handle=handle,**check_summary(path),
                    geometry_description=json.loads(path.read_text())['supports']))
            if request['owner']=='scene_geometry':
                from agent_retarget.rgbd.observed_scene import inspect_compiled_supports
                from agent_retarget.rgbd.rgbd_contract import InputError

                try:
                    support=inspect_compiled_supports(item['adapter'],item['parent'])
                except InputError as exc:
                    support=dict(status='binding_mismatch',repair=str(exc))
                if support is not None:
                    context['retained_owner_repair']['compiled_support_binding']=support

    def register_overlays(handle,folder):
        times={i:r['source_time_s'] for i,r in enumerate(source_frames)}
        for i,row in enumerate(json.loads((folder/'OVERLAYS.json').read_text())):
            key=f'{handle}_overlay_{i}'
            if digest(folder/row['path'])!=row['sha256']:raise ToolFeedbackError('Saved scene overlay changed')
            scene_images[key]=dict(path=folder/row['path'],record=dict(image_handle=key,
                image_sha256=row['sha256'],frame_index=row['frame_index'],
                source_time_s=times[row['frame_index']],kind='estimated_scene_overlay',scene_handle=handle))

    for handle,path in scenes.items():
        if (path.parent/'OVERLAYS.json').exists():register_overlays(handle,path.parent)

    estimate_calls=0
    if continuation:
        estimate_calls=sum(t['name']=='inspect_estimates' for row in continuation['prior_rounds']
                           for t in row['execution'].get('tool_calls',[]))

    def register_estimates(handle,folder,images):
        for i,row in enumerate(images):
            key=f'{handle}_{i}'
            if digest(folder/row['path'])!=row['sha256']:raise ToolFeedbackError('Saved estimate overlay changed')
            scene_images[key]=dict(path=folder/row['path'],record=dict(image_handle=key,
                image_sha256=row['sha256'],frame_index=row['frame_index'],source_time_s=row['source_time_s'],
                kind='third_party_estimate_overlay_not_GT'))

    if continuation:
        for handle,path in continuation['estimate_inspections'].items():
            folder=Path(path);register_estimates(handle,folder,json.loads((folder/'IMAGES.json').read_text()))
    if transport_state:
        estimate_calls=transport_state['estimate_calls_consumed']
        for handle,path in transport_state['estimate_inspections'].items():
            folder=Path(path);register_estimates(handle,folder,json.loads((folder/'IMAGES.json').read_text()))

    def inspect_estimates(indices,reason):
        nonlocal estimate_calls
        if estimate_calls>=3 and not continuous_refinement('reference'):
            raise ToolFeedbackError('Declared estimate-inspection budget exhausted')
        seen={row['frame_index'] for row in observations.image_records()}
        missing=[i for i in indices if i not in seen]
        raw_evidence=(observations.inspect_frames(missing,'Original RGB/Depth accompanying estimate inspection: '+reason)
                      if missing else None)
        estimates=perception.inspectable() if perception else current_estimates()
        if digest(plan['manifest'])!=plan['input_sha256'][plan['manifest']]:raise ToolFeedbackError('Frozen source changed')
        from agent_retarget.rgbd.estimate_inspection import inspect
        handle=f'estimate_query_{estimate_calls:03d}';estimate_calls+=1
        folder=output/'estimates'/handle
        result,images=inspect(estimates.get('metric_manifest',plan['manifest']),estimates.get('hands'),estimates.get('objects'),indices,folder)
        register_estimates(handle,folder,images)
        result.update(reason=reason,remaining_queries=max(0,3-estimate_calls),original_observations=raw_evidence)
        write(folder/'TOOL_RESULT.json',result)
        return result

    def reserve_scene_handle():
        nonlocal scene_count
        index=len(plan['scenes'])+scene_count
        while (handle:=f'scene_{index:03d}') in scenes:
            index+=1
        scene_count+=1
        return handle

    def build_scene(provider,arguments,frame_indices,reason):
        if given_adapter:raise ToolFeedbackError('Original initialized environment is supplied; repair video-derived motion rather than replacing its supports')
        if scene_count>=3 and not continuous_refinement('reference'):
            raise ToolFeedbackError('Declared scene-candidate budget exhausted')
        seen={row['frame_index'] for row in observations.image_records()}
        if not set(frame_indices)<=seen:
            raise ToolFeedbackError('Inspect source frames before specifying scene evidence')
        handle=reserve_scene_handle()
        folder=output/'scenes'/handle
        result=provider(geometry_manifest(),gravity_path(),**arguments,output=folder)
        scenes[handle]=folder/'SCENE.json'
        description=json.loads(scenes[handle].read_text())['supports']
        summaries.append(dict(handle=handle,**result,geometry_description=description))
        result.update(scene_handle=handle,geometry_description=description,reason=reason)
        register_overlays(handle,folder)
        write(folder/'TOOL_RESULT.json',result)
        return result

    def fit_scene_surfaces(patches,reason):
        from agent_retarget.rgbd.scene_surfaces import fit_surfaces
        arguments = dict(patches=patches)
        scene_path = Path(plan['scenes'][0])
        initial_scene = json.loads(scene_path.read_text())
        if camera := initial_scene.get('camera_trajectory'):
            arguments.update(camera_trajectory=camera, source_manifest=initial_scene['camera_source_manifest'],
                             inherited_scene=scene_path)
        return build_scene(fit_surfaces,arguments,
            [r['frame_index'] for p in patches for r in p['regions']],reason)

    def fit_scene_cuboid(regions,top_edges,hidden_depth_ratio,completion_evidence,reason):
        from agent_retarget.rgbd.scene_geometry import fit_cuboid
        result=build_scene(fit_cuboid,dict(regions=regions,top_edges=top_edges,
            hidden_depth_ratio=hidden_depth_ratio),
            [r['frame_index'] for r in regions+top_edges],reason)
        # Preserve the model's completion rationale separately from measured factors.
        folder=scenes[result['scene_handle']].parent
        result['completion_evidence']=completion_evidence
        write(folder/'COMPLETION_RATIONALE.json',dict(evidence=completion_evidence,
            hidden_depth_is_prior=True,source='agent_observation_hypothesis_not_GT'))
        write(folder/'TOOL_RESULT.json',result)
        return result

    def complete_scene_support(scene_handle,solids,reason):
        from agent_retarget.rgbd.scene_completion import complete_surfaces
        if scene_handle not in scenes:
            raise ToolFeedbackError('Unknown measured scene handle')
        parent=scenes[scene_handle]
        selected = json.loads(parent.read_text())
        if selected.get('geometry_family') != 'measured_planar_patches':
            raise ToolFeedbackError('This scene is not a set of measured Depth faces. For a calibrated RGB surface use '
                                    'fit_rgb_support or the rectangular/round support refiner when offered. Read the available scene handles and compare the projection overlays.')
        frames=[r['frame_index'] for r in json.loads((parent.parent/'OVERLAYS.json').read_text())]
        def provider(manifest,gravity,output):
            binding=json.loads(parent.read_text())['input_sha256']
            if binding.get(str(Path(manifest).resolve()))!=digest(manifest) or binding.get(str(Path(gravity).resolve()))!=digest(gravity):
                raise ToolFeedbackError('Measured scene must belong to the same source and gravity')
            return complete_surfaces(parent,solids,output)
        return build_scene(provider,{},frames,reason)

    rgb_scene_tools=[]
    rgb_scene_images={}
    receive_rgb_scene=lambda rows: None
    if prelude and (retained_gravity or plan.get('gravity') or plan.get('calibration_frame_convention')):
        first_scene=json.loads(Path(plan['scenes'][0]).read_text())
        binding=first_scene.get('camera_trajectory')
        rgb_allowed_tools = None if not resume_transport else {
            row['name'] for row in json.loads((output/'session/TOOLS.json').read_text())}
        rgb_scope = rgb_allowed_tools is None or 'fit_rgb_support' in rgb_allowed_tools or (sealed_scene and 'inspect_rectified_rgb' in rgb_allowed_tools)
        if binding and rgb_scope:
            camera_record=json.loads(Path(binding['receipt']).read_text())
            if camera_record.get('schema')=='dex-visual-sparse-map-v1':
                from agent_retarget.rgbd.scene_geometry import validate_scene

                def register_rgb_scene(folder,result):
                    scene=validate_scene(folder/'SCENE.json',require_consistent=False)
                    signature=digest(folder/'SCENE.json')
                    for path in scenes.values():
                        saved=path.parent/'TOOL_RESULT.json'
                        if saved.is_file() and digest(path)==signature:
                            return json.loads(saved.read_text())
                    handle=reserve_scene_handle()
                    archived=output/'scenes'/handle
                    shutil.copytree(folder,archived)
                    scenes[handle]=archived/'SCENE.json'
                    geometry_consistent=scene['state']=='proposed'
                    result=dict(result,scene_handle=handle,geometry_description=scene['supports'],
                                geometry_consistent=geometry_consistent)
                    register_overlays(handle,archived)
                    write(archived/'TOOL_RESULT.json',result)
                    return result

                rgb_scene_tools,rgb_scene_images,receive_rgb_scene=bind_rgb_scene(
                    output/'calibrated_scene',plan['manifest'],binding,geometry_manifest,gravity_path,register_rgb_scene,
                    scenes=scenes,allowed_tools=rgb_allowed_tools)

    from .evidence_bridge import EvidenceBridge
    from .reference_evidence import ReferenceEvidence, retained_hand_roots, retained_native_preview
    owner_evidence=EvidenceBridge(output/'owner_evidence')
    evidence_roots=[output,*sorted({root for item in prepared.values() if item.get('hand_work')
        for root in retained_hand_roots(item['hand_work']) if not root.is_relative_to(output)})]
    retained_evidence=ReferenceEvidence(output/'retained_reference_evidence',evidence_roots)
    legacy_adoptions_path=output/'retained_reference_evidence/AUTO_ADOPTIONS.json'
    legacy_adoptions=set(json.loads(legacy_adoptions_path.read_text()) if legacy_adoptions_path.exists() else [])
    def inspect_retained_reference_evidence(candidate_handle):
        if candidate_handle not in prepared:raise ToolFeedbackError('Choose the current reference handle')
        item=prepared[candidate_handle]
        if not item.get('hand_work'):raise ToolFeedbackError('No retained hand observations for this reference yet')
        return retained_evidence.inventory(item)
    def sync_owner_evidence():
        for item in prepared.values():
            request=item.get('upstream_repair')
            if request and request.get('evidence_packet'):
                request['owner_image_handles']=owner_evidence.adopt(request['evidence_packet'])
            elif request and item.get('hand_work'):
                # Legacy successful repair requests predate explicit packets.
                # Reuse their exact checkpoint/query receipts, never resolve
                # a local hand-workbench handle in this outer workbench.
                key=str(item['hand_work'])+'|'+request['motion_sha256']+'|'+request['geometry_sha256']
                if key in legacy_adoptions:continue
                inventory=retained_evidence.inventory(item);cited=set(request['image_handles'])
                images=[r for r in inventory['images'] if r['original_image_handle'] in cited]
                if {r['original_image_handle'] for r in images}!=cited:
                    raise ToolFeedbackError('Retained owner request has missing actual image bytes; diagnose its original broker')
                for start in range(0,len(images),12):
                    retained_evidence.request([r['image_handle'] for r in images[start:start+12]],request['diagnosis'])
                request['owner_image_handles']={r['original_image_handle']:r['image_handle'] for r in images}
                legacy_adoptions.add(key);write(legacy_adoptions_path,sorted(legacy_adoptions))
    def images_received(seen):
        receive_rgb_scene(seen)
        if calibrated_video:
            for row in seen:
                h=row['image_handle']
                if row.get('kind','').startswith('original_calibrated_') and row.get('calibration_binding_sha256'):
                    if h.startswith('owner_evidence_'):calibrated_video.import_received(row,owner_evidence.paths([h])[0])
                    elif h.startswith('retained_reference_'):calibrated_video.import_received(row,retained_evidence.paths([h])[0])
            calibrated_video.mark_received(seen)
        owner_evidence.mark_received(seen)
        retained_evidence.mark_received(seen)
    def image_records():
        sync_owner_evidence()
        return observations.image_records()+(calibrated_video.records() if calibrated_video else [])+[row['record'] for row in scene_images.values()]+(
            [row['record'] for row in perception.images] if perception else [])+owner_evidence.records()+retained_evidence.records()+(depth_evidence.records() if depth_evidence else [])+[row['record'] for row in rgb_scene_images.values()]

    def image_paths(handles):
        paths=[]
        generated={row['record']['image_handle']:row for row in perception.images} if perception else {}
        for handle in handles:
            if handle.startswith('estimated_rgbd_') and depth_evidence:
                paths.extend(depth_evidence.paths([handle]));continue
            if handle.startswith('owner_evidence_'):
                paths.extend(owner_evidence.paths([handle]));continue
            if handle.startswith('retained_reference_'):
                paths.extend(retained_evidence.paths([handle]));continue
            if handle.startswith('calibrated_video_'):
                paths.extend(calibrated_video.paths([handle]));continue
            if handle in rgb_scene_images:
                row=rgb_scene_images[handle]
                if digest(row['path'])!=row['record']['image_sha256']:raise ToolFeedbackError('Calibrated RGB scene evidence changed')
                paths.append(Path(row['path']))
                continue
            if handle in scene_images or handle in generated:
                row=scene_images[handle] if handle in scene_images else generated[handle]
                if digest(row['path'])!=row['record']['image_sha256']:raise ToolFeedbackError('Scene overlay changed')
                paths.append(row['path'])
            else:paths.extend(observations.broker_images([handle]))
        return paths

    scene_baseline = None
    def prepare_candidate(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion=None,reference_procedure=None,_rebase_from=None,_geometry_only=False):
        nonlocal count
        if scene_baseline and _rebase_from is None and not _geometry_only:
            handle, folder, parent, adapter = scene_baseline
            if (scene_handle != prepared[handle]['scene_handle'] or active_hands != adapter.active_hands
                    or reference_procedure or any(hand_translation_camera_m)):
                raise ToolFeedbackError('Start from the accepted Prelude scene and source clock. Send a witnessed geometry defect back to Prelude before changing its assembly.')
            if prepared[handle].get('grounding_pending') and not prepared[handle].get('hand_status'):
                return finish_hand(handle, folder, parent, adapter, scene_handle, 0, None, reason, None)
            return handle,folder,prepared[handle]['parent'],prepared[handle]['adapter']
        previous=prepared.get(_rebase_from) if _rebase_from else None
        if plan.get('single_evolving_reference') and prepared and previous is None:
            raise ToolFeedbackError('RUA1 maintains one evolving reference. Use its current handle and responsible-owner repair; do not create a reference candidate pool')
        if count>=2 and not previous:raise ToolFeedbackError('Declared reference-construction budget exhausted')
        if previous:
            recorded_request = previous['folder']/'REQUEST.json'
            if recorded_request.is_file():
                hand_completion=json.loads(recorded_request.read_bytes()).get('hand_target_completion')
            elif sealed_scene and _rebase_from == 'candidate_000':
                hand_completion=(prelude or {}).get('hand_completion')
            else:
                raise ToolFeedbackError('Recover the original preparation request for this candidate before rebasing.')
        if scene_handle not in scenes:raise ToolFeedbackError('Unknown attributed scene')
        initial_prelude = prelude and count == 0 and not previous
        if initial_prelude:
            if scene_handle != 'scene_000' or active_hands != prelude['active_hands'] or hand_completion is not None:
                raise ToolFeedbackError(
                    f'Load the reviewed Prelude baseline with scene_handle="scene_000", '
                    f'active_hands={json.dumps(prelude["active_hands"])}, and omit hand_completion. '
                    'The host inherits the sealed completion policy. Revise with current source evidence after loading.')
            hand_completion=prelude.get('hand_completion')
        estimates=current_estimates()
        if previous and hand_completion is None and prelude and prelude.get('hand_completion'):
            sealed_hands = prelude['inputs']['hands']
            current_hands = Path(estimates['hands']).resolve()
            if (current_hands == Path(sealed_hands['path']).resolve()
                    and digest(current_hands) == sealed_hands['sha256']
                    and active_hands == prelude['active_hands']):
                hand_completion = prelude['hand_completion']
        if given_adapter and scene_handle!='scene_000':raise ToolFeedbackError('Use the given original physical environment')
        # Reject an incomplete selection before consuming a construction slot.
        # These are source identities, not inferred motion or a private score.
        from agent_retarget.rgbd.rgbd_contract import load_manifest
        declared={a['object_id'] for a in load_manifest(geometry_manifest())['object_assets']}
        object_data=json.loads(Path(estimates['objects']).read_text())
        seen={o['object_id'] for f in object_data['frames'] for o in f['object_estimates']}
        if seen != declared:
            raise ToolFeedbackError('Selected object reference is incomplete: missing='+str(sorted(declared-seen))+
                '; unexpected='+str(sorted(seen-declared))+'. Read perception_inventory, then select a complete collection or use combine_object_tracks. No construction slot consumed.')
        hand,counts=hand_coverage(estimates['hands'])
        if not active_hands or any(counts.get(s,0)<2 for s in active_hands):
            raise ToolFeedbackError('Each selected hand requires independent observed anchors')
        if not given_adapter and hand_completion is None and any(counts.get(s,0)!=len(hand['frames']) for s in active_hands):
            raise ToolFeedbackError('Sparse hand observations require an explicit full-clock target-construction policy; original observations must stay missing where unobserved')
        offset=np.asarray(hand_translation_camera_m,dtype=float)
        if offset.shape!=(3,) or not np.isfinite(offset).all() or np.linalg.norm(offset)>.1:
            raise ToolFeedbackError('Camera translation correction outside declared 10 cm estimation range')
        if _rebase_from and (previous is None or not previous.get('upstream_repair')):
            raise ToolFeedbackError('Rebase only the registered current reference with a witnessed upstream repair request')
        if previous:
            handle=_rebase_from;revision=max([previous.get('upstream_revision',0)]+[int(p.name.rsplit('_',1)[1]) for p in (output/'reference_revisions').glob(_rebase_from+'_*')])+1
            folder=output/'reference_revisions'/(handle+'_'+str(revision).zfill(3))
        else:
            handle=f'candidate_{count:03d}';count+=1;revision=0
            folder=output/'candidates'/handle
        folder.mkdir(parents=True)
        write(folder/'REQUEST.json',dict(scene_handle=scene_handle,active_hands=active_hands,
            hand_translation_camera_m=offset.tolist(),reason=reason,
            hand_target_completion=hand_completion,reference_procedure=reference_procedure,
            perception_inputs={k:dict(path=str(p),sha256=digest(p)) for k,p in estimates.items()}))
        bundle=folder/'inputs'
        # A procedure over the same evidence must start from the current
        # reference, including earlier repairs to unrelated estimated objects.
        retained=previous['adapter'] if previous and reference_procedure is not None and not given_adapter else None
        same_retained_source=(retained is not None and
            digest(retained.observed_scene)==digest(scenes[scene_handle]) and
            all(key in estimates and Path(estimates[key]).resolve()==Path(retained.record[field]).resolve()
                for key,field in (('hands','hand_reference'),('objects','object_reference'),
                                  ('metric_manifest','metric_manifest')) if field in retained.record))
        if given_adapter or same_retained_source:
            base=previous['adapter'].bundle if previous else given_bundle
            bundle.mkdir()
            for name in ('MOTION.npz','GEOMETRY.npz','CONTEXT.json','BUNDLE.json'):shutil.copy2(base/name,bundle/name)
        else:
            convert(plan['manifest'],estimates['hands'],estimates['objects'],bundle,
                plan['observation'],scenes[scene_handle],seeds_path=estimates.get('seeds'),masks_path=estimates.get('masks'),
                active_hands=active_hands,robot_template=plan['robot_template'],diagnostic=True,
                **({'physical_assets':plan['physical_assets']} if plan.get('physical_assets') else {}),
                **({'hand_completion':hand_completion} if hand_completion is not None else {}),
                **({'object_completion':prelude['object_completion']}
                   if prelude and prelude.get('object_completion')
                   and digest(estimates['objects']) == prelude['inputs']['objects']['sha256'] else {}),
                **({'metric_manifest':estimates['metric_manifest']} if 'metric_manifest' in estimates else {}))
        if initial_prelude:
            from .prelude import _verified
            # The common converter binds the native template and physical assets.
            # Carry the exact validated source arrays into the writable candidate.
            for name in ('MOTION.npz', 'GEOMETRY.npz'):
                shutil.copyfile(_verified(prelude['outputs'][name]), bundle/name)
        if prelude:
            receipt=json.loads((bundle/'BUNDLE.json').read_text())
            receipt['prelude_source_handoff']=plan['prelude_handoff']
            if operation_revision := plan.get('prelude_scene_operation_revision'):
                receipt['prelude_scene_operation_revision'] = operation_revision
                receipt['input_sha256'][operation_revision['path']] = operation_revision['sha256']
            if assembly := plan.get('prelude_scene_assembly'):
                from agent_retarget.scene_init.background import load_prelude_assembly

                load_prelude_assembly(assembly,plan['manifest'],scenes[scene_handle])
                receipt['prelude_scene_assembly']=assembly
            write(bundle/'BUNDLE.json',receipt)
        if plan.get('calibration_frame_convention'):
            from agent_retarget.rgbd.gravity_evidence import bind_bundle
            bind_bundle(bundle,plan,gravity_path())
        if plan.get('calibrated_observation_binding'):
            binding_path=Path(plan['calibrated_observation_binding'])
            if plan['input_sha256'].get(str(binding_path))!=digest(binding_path):
                raise ToolFeedbackError('Bind all-view observations to this video-only input')
            from agent_retarget.rgbd.observations import load as load_observation_manifest
            camera=load_observation_manifest(plan['manifest'])['camera']
            if camera.get('extrinsic_source')!='measured' or 'T_world_camera' not in camera:
                raise ToolFeedbackError('Explicit measured camera-to-observation frame required')
            receipt=json.loads((bundle/'BUNDLE.json').read_text())
            receipt.update(additional_original_inputs={'calibrated_observation_source.json':str(binding_path)},
                observation_source_from_reference_source=camera['T_world_camera'])
            receipt['input_sha256'][str(binding_path)]=digest(binding_path)
            write(bundle/'BUNDLE.json',receipt)
        if plan.get('arena_ground') is not None or ground_policy:
            from agent_retarget.rgbd.ground import ArenaGround
            ground=(ArenaGround.record_from_scene(scenes[scene_handle]) if ground_policy else plan['arena_ground'])
            ArenaGround.from_record(ground)
            receipt=json.loads((bundle/'BUNDLE.json').read_text())
            receipt['arena_ground']=ground
            write(bundle/'BUNDLE.json',receipt)
        fields=json.loads((bundle/'BUNDLE.json').read_text()).get('reference_authority',{}).get('fields',{})
        if np.any(offset) and fields.get('human_reference',{}).get('source_read_only') is True:
            raise ToolFeedbackError('This human-reference field is read-only; only writable estimates may be translated')
        if reference_procedure is not None and fields.get('object_reference',{}).get('source_read_only') is True:
            raise ToolFeedbackError('This object-reference field is read-only; an estimate repair procedure cannot edit it')
        # New candidate version only. The original estimates remain read-only.
        for name in ['MOTION.npz','GEOMETRY.npz']:
            with np.load(bundle/name,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
            for side in active_hands:
                key=side+('_wrist_positions' if name=='MOTION.npz' else '_joints')
                arrays[key]=arrays[key]+offset
            np.savez_compressed(bundle/name,**arrays)
        write(bundle/'CORRECTION.json',dict(kind='camera_translation_of_estimated_hands',translation_m=offset.tolist(),
            raw_inputs_modified=False,object_reference_modified=False,reason=reason))
        construction_carry=None
        if previous:
            old=previous['adapter']
            with np.load(bundle/'MOTION.npz',allow_pickle=False) as z:new_motion={k:z[k].copy() for k in z.files}
            from agent_retarget.scene_init.source import source_times
            if not np.array_equal(source_times(new_motion),source_times(old.motion)):
                raise ToolFeedbackError('Upstream repair cannot change the source clock or hand coordinate frame')
            for filename,prior in [('MOTION.npz',old.motion),('GEOMETRY.npz',old.geometry)]:
                with np.load(bundle/filename,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
                for key,value in prior.items():
                    if any(key.startswith(side+'_') for side in active_hands):values[key]=value.copy()
                np.savez_compressed(bundle/filename,**values)
            carry_reviewed_asset(old, bundle)
            rebase=folder/'HAND_REBASE.json'
            write(rebase,dict(previous_bundle=str(old.manifest),previous_bundle_sha256=digest(old.manifest),previous_motion_sha256=digest(old.motion_path),
                previous_geometry_sha256=digest(old.geometry_path),
                current_motion_sha256=digest(bundle/'MOTION.npz'),current_geometry_sha256=digest(bundle/'GEOMETRY.npz'),
                hands_preserved=True,new_estimated_objects=True,source_clock_preserved=True))
            receipt=json.loads((bundle/'BUNDLE.json').read_text())
            receipt['input_sha256'][str(rebase)]=digest(rebase)
            write(bundle/'BUNDLE.json',receipt)
            hand_work=Path(previous['hand_work']);prior_session=hand_work/'session'
            construction_carry=folder/'CONSTRUCTION_CARRY.json'
            files=[prior_session/'SESSION.json',prior_session/'SESSION_POLICY.json',old.manifest,old.motion_path,old.geometry_path]
            write(construction_carry,dict(prior_session=str(prior_session),input_sha256={str(p):digest(p) for p in files},
                source='Same evolving reference after witnessed upstream repair',
                hand_arrays_preserved=True,source_clock_preserved=True,budgets_reset=False))
        if reference_procedure is not None:
            from .reference_development import repair_estimated_bundle
            edit_scope = None
            if source_operation and previous:
                book = operation_tasks['book']
                authorized = book.before_mutation('repair_upstream_reference')
                subject = previous['upstream_repair']
                edit_scope = dict(object_ids=subject['object_ids'], source_task_card=source_operation.binding,
                    frame_ranges={phase['id']: phase['frame_range'] for phase in source_operation.overview()['phases']
                                  if phase['id'] in authorized['event_ids']},
                    book_task_sha256=authorized['task_sha256'], current_reference=authorized['reference_version'])
            repair_estimated_bundle(bundle,[*context.get('frozen_experience',[]),*local_reference_entries],reference_procedure,
                folder/'reference_correction',wall_s=plan.get('solver',{}).get('program_wall_s',7200),
                preserve_initial=bool(given_adapter or plan.get('given_initial_state')),source_edit_scope=edit_scope)
        if previous and reference_procedure is not None and not np.any(offset):
            from .reference_checkpoints import version as reference_version
            from agent_retarget.rgbd.native_target_reference import bind_object_repair_hand_parent

            preview = Path(previous['hand_work'])/'checkpoints'/('preview_'+reference_version(old)[:16])/'PREVIEW.json'
            with np.load(bundle/'MOTION.npz', allow_pickle=False) as revised_motion:
                same_start = np.array_equal(revised_motion['object_transforms'][0], old.motion['object_transforms'][0])
            if same_start and same_retained_source and preview.is_file():
                bind_object_repair_hand_parent(bundle, old, preview)
        if plan.get('given_initial_state'):
            from .initial_conditions import bind_bundle as bind_initial
            bind_initial(bundle,plan)
        if estimates.get('multiview_rgbd'):
            receipt=json.loads((bundle/'BUNDLE.json').read_text());path=Path(estimates['multiview_rgbd'])
            receipt['estimated_multiview_rgbd']=str(path);receipt['input_sha256'][str(path)]=digest(path)
            write(bundle/'BUNDLE.json',receipt)
        if given_adapter:
            from .original_initialization import copy_scene
            copy_scene(bundle)
        adapter=EstimatedSimSource(bundle)
        # Pose and scene revisions reuse the same content-addressed collision assets.
        bind_asset_cache(adapter)
        parent=folder/'prepared'
        prior_guidance = getattr(previous['adapter'], 'original_guidance_root', None) if previous else None
        adapter.original_guidance_root=prior_guidance or output/'original_guidance'
        adapter.prepare_parent(parent)
        if previous:
            from .reference_owner_handoff import scene_guidance_root

            adapter.original_guidance_root = scene_guidance_root(adapter.original_guidance_root, adapter, parent)
        prepared[handle]=dict(folder=folder,parent=parent,adapter=adapter,scene_handle=scene_handle,
            upstream_revision=revision,hand_work=str(folder/'hand_refinement'),
            construction_carry=construction_carry,grounding_pending=bool(plan.get('reference_event_grounding')))
        if _geometry_only:
            return handle,folder,parent,adapter
        if prelude_scene_owner is not None:
            verdict = prelude_scene_owner(plan,adapter,parent)
            if verdict['passed'] is not True:
                if verdict.get('status') == 'scene_review_checkpoint_pending':
                    raise ToolFeedbackError(f"Resume the retained Prelude reviewer at {verdict['path']}: {verdict['reason']}")
                raise ToolFeedbackError('Prelude geometry revision required: '+str(verdict['reconstruction_requests']))
        return finish_hand(handle, folder, parent, adapter, scene_handle, revision, construction_carry, reason, reference_procedure)

    def finish_hand(handle,folder,parent,adapter,scene_handle,revision,construction_carry,reason,reference_procedure):
        if plan.get('reference_event_grounding'):
            from .hand_refinement import refine
            from .reference_repair_request import UpstreamRepairRequired
            from .reference_interruption import HandConstructionInterrupted
            # Geometry is already built from attributed visual estimates. The
            # same RUA1 now repairs/reviews its reference before any handoff.
            try:
                from .evidence_bridge import owner_handoff
                handoff=owner_handoff(adapter,reason=reason,procedure=(output/'reference_programs'/(reference_procedure+'.json') if reference_procedure else None),
                    measurements=list(calibrated_video.output.glob('features_*.json')) if calibrated_video else [])
                adapter,parent=refine(plan,adapter,parent,folder/'hand_refinement',
                    experience=experience,development=development,construction_carry=construction_carry,owner_handoff=handoff)
            except UpstreamRepairRequired as request:
                prepared[handle]=dict(folder=folder,parent=request.parent,adapter=request.adapter,scene_handle=scene_handle,
                    upstream_repair=request.request,hand_work=str(request.work),upstream_revision=revision)
                return handle,folder,request.parent,request.adapter
            except HandConstructionInterrupted as request:
                prepared[handle].update(parent=request.parent,adapter=request.adapter,
                    hand_work=str(request.work),grounding_pending=True,hand_status=request.status.get('status'))
                return handle,folder,request.parent,request.adapter
        prepared[handle].update(parent=parent,adapter=adapter,grounding_pending=False,construction_carry=None)
        return handle, folder, parent, adapter

    def record_result(handle, scene_handle, folder, result):
        result.update(candidate_handle=handle,scene_handle=scene_handle)
        results[handle]=result
        write(folder/'TOOL_RESULT.json',result)
        public={k:v for k,v in result.items() if k not in ['input_sha256','windows']}
        if 'windows' in result:
            public['planning_summary']=dict(completed_windows=len(result['windows']),
                last_window=result['windows'][-1] if result['windows'] else None,
                full_window_records_retained=True)
        return public

    def describe_reference(item, indices):
        from .reference_preparation import describe,initialization_contacts
        from .reference_development import inspect_reference_input
        from agent_retarget.rgbd.observed_scene import inspect_compiled_supports
        from agent_retarget.rgbd.rgbd_contract import InputError
        from agent_retarget.retarget.stage_source import receipt

        audit = item['folder']/'REFERENCE_INSPECTION.json'
        source_receipt, _ = receipt(item['adapter'].bundle)
        if audit.is_file():
            previous = json.loads(audit.read_text())['input_sha256']
            model = (Path(item['parent'])/'model.mjb').resolve()
            if previous.get(str(source_receipt.resolve())) != digest(source_receipt) or previous.get(str(model)) != digest(model):
                audit = item['folder']/'reference_inspections'/f'{digest(source_receipt)}-{digest(model)}.json'
                audit.parent.mkdir(exist_ok=True)
        inspection=inspect_reference_input(item['adapter'],item['parent'],audit)
        try:
            support_binding=inspect_compiled_supports(item['adapter'],item['parent'])
        except InputError as exc:
            support_binding=dict(status='binding_mismatch', repair=str(exc))
        if support_binding is not None:
            from .native_motion_evidence import passive_support_placement
            inspection=dict(inspection,compiled_support_binding=support_binding,
                passive_support_placement=passive_support_placement(item['parent'],support_binding))
        if (Path(item['parent'])/'reference.npz').is_file():
            return dict(describe(item['parent'],item['adapter'].active_hands,indices),reference_inspection=inspection)
        from agent_retarget.retarget.stage_source import inspect_source_reference
        return dict(inspect_source_reference(item['adapter'],indices),reference_inspection=inspection,
            target_hand_proposal_available=False,target_hand_proposal_owner='reference' if live else 'retarget',
            geometry_model_sha256=digest(Path(item['parent'])/'model.mjb'),
            initialization=json.loads((Path(item['parent'])/'INITIALIZATION.json').read_text()),
            initialization_contacts=initialization_contacts(item['parent']) if 0 in indices else None,
            prepared_reference_executed=False)

    def prepare_reference(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion=None,reference_procedure=None):
        from .reference_preparation import describe
        handle,folder,parent,adapter=prepare_candidate(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion,reference_procedure)
        # Initialization feedback is available without starting full SPIDER search.
        result=describe_reference(prepared[handle],[0])
        return dict(reference_workflow=workflow_state(),**result,candidate_handle=handle,scene_handle=scene_handle,
                    upstream_repair=prepared[handle].get('upstream_repair'),reference_accepted=False,
                    remaining_candidates=2-count)

    def repair_upstream_reference(candidate_handle,scene_handle,reason,reference_procedure=None):
        item=prepared.get(candidate_handle)
        if item is None or not item.get('upstream_repair'):
            raise ToolFeedbackError('Use the current reference handle returned with an upstream repair request')
        if sealed_scene and item['upstream_repair'].get('owner') == 'scene_geometry':
            raise ToolFeedbackError('Prelude owns this compiled scene. Return the witnessed geometry defect with its source node and model identity.')
        handle,folder,parent,adapter=prepare_candidate(scene_handle,item['adapter'].active_hands,[0.,0.,0.],reason,
            reference_procedure=reference_procedure,_rebase_from=candidate_handle)
        correction=folder/'reference_correction/CORRECTION.json'
        feedback=json.loads(correction.read_text()).get('procedure_feedback') if correction.exists() else None
        return dict(candidate_handle=handle,scene_handle=scene_handle,upstream_repair=prepared[handle].get('upstream_repair'),
            procedure_feedback=feedback,
            hand_arrays_preserved=True,original_hand_budget_inherited=True,
            inspection=describe_reference(prepared[handle],[0]),reference_accepted=False)

    def prepare_provided_reference(reason):
        nonlocal count
        from .reference_preparation import describe
        if provided_adapter is None or count>=2:
            raise ToolFeedbackError('Provided reference unavailable or candidate budget exhausted')
        provided_adapter.verify_inputs()
        handle=f'candidate_{count:03d}';count+=1
        folder=output/'candidates'/handle;folder.mkdir(parents=True)
        write(folder/'REQUEST.json',dict(scene_handle='scene_000',reason=reason,
            source_kind='provided_human_reference',original_inputs_modified=False))
        shutil.copytree(provided_adapter.bundle,folder/'inputs')
        from agent_retarget.retarget.stage_source import load as load_source
        adapter=load_source(folder/'inputs');parent=folder/'prepared'
        adapter.prepare_parent(parent)
        prepared[handle]=dict(folder=folder,parent=parent,adapter=adapter,scene_handle='scene_000')
        return dict(describe_reference(prepared[handle],[0]),candidate_handle=handle,
            scene_handle='scene_000',remaining_candidates=2-count,
            reference_kind='Provided human reference; robot IK remains an unexecuted proposal')

    def inspect_prepared_reference(candidate_handle,reference_frame_indices):
        from .reference_preparation import describe
        if candidate_handle not in prepared:raise ToolFeedbackError('Unknown prepared candidate')
        item=prepared[candidate_handle]
        return describe_reference(item,reference_frame_indices)

    def continue_grounded_reference(candidate_handle,reason):
        if candidate_handle not in prepared or not reason.strip():raise ToolFeedbackError('Choose the restored reference and explain its remaining observation/correction work')
        item=prepared[candidate_handle];carry=item.get('construction_carry')
        if not carry and item.get('grounding_pending'):
            from .reference_workflow_state import hand_carry
            carry=hand_carry(item,item['folder']/('HAND_CARRY_'+str(len(list(item['folder'].glob('HAND_CARRY_*')))).zfill(3)+'.json'))
        if not carry:raise ToolFeedbackError('No interrupted grounded construction is bound to this reference')
        target=item['folder']/('grounding_continuation_'+str(len(list(item['folder'].glob('grounding_continuation_*')))+1).zfill(3))
        if target.exists():raise ToolFeedbackError('This continuation is already reserved; preserve its results and original budgets')
        from .hand_refinement import refine
        from .reference_interruption import HandConstructionInterrupted
        from .reference_repair_request import UpstreamRepairRequired
        try:
            adapter,parent=refine(plan,item['adapter'],item['parent'],target,experience=experience,
                development=development,construction_carry=carry)
        except UpstreamRepairRequired as request:
            item.update(adapter=request.adapter,parent=request.parent,upstream_repair=request.request,
                hand_work=str(request.work),construction_carry=None,grounding_pending=True)
            return dict(candidate_handle=candidate_handle,grounded_review_complete=False,reference_accepted=False,reference_workflow=workflow_state())
        except HandConstructionInterrupted as request:
            item.update(adapter=request.adapter,parent=request.parent,hand_work=str(request.work),
                construction_carry=None,grounding_pending=True,hand_status=request.status.get('status'))
            return dict(candidate_handle=candidate_handle,grounded_review_complete=False,reference_accepted=False,reference_workflow=workflow_state())
        item.update(adapter=adapter,parent=parent,construction_carry=None,
            grounding_artifact=str(target/'REFERENCE_GROUNDING.json'),hand_work=str(target),grounding_pending=False)
        return dict(describe_reference(item,[0]),candidate_handle=candidate_handle,grounded_review_complete=True)

    def workflow_state():
        from .reference_workflow_state import snapshot
        value=snapshot(prepared,scenes,model_round_limit=plan.get('max_rounds',4))
        value['task_local_reference_procedures']=[{k:e[k] for k in ('name','conditions','explanation')} for e in local_reference_entries]
        return value

    def register_reference_procedure(name,program,explanation,conditions,evidence_handles):
        import re
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',name) or not evidence_handles:
            raise ToolFeedbackError('Name a current-input procedure and cite received original images')
        from .image_delivery import verify_received_images
        receipts=sorted((output/'session').glob('round_*/model/RECEIVED_IMAGES.json'),reverse=True)
        seen=[row for receipt in receipts for row in verify_received_images(receipt)]
        delivered = {row['image_handle']: row for row in seen}
        if missing := sorted(set(evidence_handles) - delivered.keys()):
            raise ToolFeedbackError('These source handles have no successful receipt here. Request and receive them first: '
                                    + ', '.join(missing))
        def source_frame(handle):
            row = delivered[handle]
            kind = row.get('kind')
            if kind is None or kind.startswith('original_calibrated_'):
                return True
            # Rectification transfers the original measurement into a known
            # pixel grid. A rendered projection cannot supply that evidence.
            current = rgb_scene_images.get(handle)
            return (kind == 'calibrated_rgb_of_original_frame' and current is not None
                    and current['record'] == row and digest(current['path']) == row['image_sha256'])

        generated = [handle for handle in evidence_handles if not source_frame(handle)]
        if generated:
            raise ToolFeedbackError('Cite received original RGB as measurement evidence. These handles are derived views: '
                                    + ', '.join(generated))
        from .program_worker import validate_program
        validate_program(program,('observe_reference','translate_object','correct_object_pose',
                                  'reconstruct_object_trajectory','set_object_pose_window'))
        entry=dict(name=name,role='reference',kind='procedure',program=program,explanation=explanation,conditions=conditions,dependencies=[])
        if any(e['name']==name for e in context.get('frozen_experience',[])):
            raise ToolFeedbackError('A task-local proposal cannot replace a frozen library entry')
        for prior in local_reference_entries:
            if prior['name']==name:
                if prior==entry:return dict(procedure_name=name,task_local=True,transfer_validated=False)
                raise ToolFeedbackError('A registered program revision is immutable; use another name')
        from .session import continuous_refinement
        if not continuous_refinement('reference') and len(local_reference_entries)>=plan.get('max_rounds',4):
            raise ToolFeedbackError('Task-local program registry is bounded by the original reference allocation')
        local_reference_entries.append(entry)
        from .evidence_bridge import packet_from_receipts
        evidence=packet_from_receipts(seen,image_paths,evidence_handles,receipts=receipts,
            source_version=dict(source_manifest_sha256=digest(plan['manifest']),role='scene_or_object_owner'))
        write(output/'reference_programs'/(name+'.json'),dict(entry=entry,model_input_sha256=digest(model_request()),
            evidence_handles=evidence_handles,evidence_packet=evidence,kind='task_local_estimated_reference_procedure',cross_task_release=False))
        return dict(procedure_name=name,task_local=True,transfer_validated=False,
            procedure_output_contract='Call a mutation inside run(context), then return its working_reference receipt. '
                'For computed per-frame world poses use return set_object_pose_window(object_id, first_source_frame, poses).',
            use='Pass as reference_procedure to repair_upstream_reference on the same existing handle. Use current world-frame measurements; no GT, clock, hand, asset or physics edit.')

    pose_solves=sum(t['name']=='solve_robot_pose' for row in continuation['prior_rounds']
                    for t in row['execution'].get('tool_calls',[])) if continuation else 0
    if transport_state:pose_solves=transport_state['pose_solves_consumed']

    def solve_robot_pose(candidate_handle,reference_frame_index,hand,targets,reason):
        nonlocal pose_solves
        from .reference_preparation import solve_pose
        if candidate_handle not in prepared:raise ToolFeedbackError('Unknown prepared candidate')
        if pose_solves>=24:raise ToolFeedbackError('Declared numerical pose-solve allowance exhausted')
        item=prepared[candidate_handle];directory=output/'pose_solves'/f'pose_{pose_solves:03d}'
        pose_solves+=1
        result=solve_pose(item['parent'],item['adapter'].active_hands,reference_frame_index,hand,targets,directory)
        result.update(reason=reason,remaining_pose_solves=24-pose_solves)
        write(directory/'TOOL_RESULT.json',result)
        return result

    def revise_robot_reference(candidate_handle,programs,reason):
        nonlocal count
        from .reference_preparation import revise,describe
        from agent_retarget.retarget.interaction_trajectory import ReferenceProgramError
        if candidate_handle not in prepared:raise ToolFeedbackError('Unknown prepared candidate')
        if count>=2:raise ToolFeedbackError('Declared reference-candidate budget exhausted')
        original=prepared[candidate_handle];adapter=original['adapter']
        handle=f'candidate_{count:03d}';count+=1
        folder=output/'candidates'/handle;folder.mkdir(parents=True)
        write(folder/'REQUEST.json',dict(parent_candidate=candidate_handle,programs=programs,reason=reason))
        parent=folder/'prepared'
        try:
            report=revise(original['parent'],adapter.scene,adapter.active_hands,programs,parent)
        except ReferenceProgramError as exc:
            write(folder/'PREPARATION_ERROR.json',dict(candidate_handle=handle,
                error=str(exc),candidate_prepared=False,execution_started=False,
                remaining_candidates=2-count,budget_refunded=False))
            raise ToolFeedbackError(f'{handle} trajectory validation failed: {exc}. '
                f'No prepared trajectory or execution exists; remaining candidates: {2-count}.') from exc
        inputs=folder/'inputs';inputs.mkdir()
        for source in adapter.bundle.iterdir():
            if source.is_file():shutil.copy2(source,inputs/source.name)
        prepared[handle]=dict(folder=folder,parent=parent,adapter=adapter,scene_handle=original['scene_handle'])
        result=dict(describe(parent,adapter.active_hands,[0]),candidate_handle=handle,
                    parent_candidate=candidate_handle,compilation=report,remaining_candidates=2-count)
        write(folder/'PREPARATION_RESULT.json',result)
        return result

    def execute_prepared_reference(candidate_handle):
        if candidate_handle not in prepared:raise ToolFeedbackError('Unknown prepared candidate')
        if candidate_handle in executions:raise ToolFeedbackError('Candidate execution already consumed')
        executions.add(candidate_handle);item=prepared[candidate_handle]
        result=execute(item['parent'],plan['protocol'],item['folder']/'execution')
        return record_result(candidate_handle,item['scene_handle'],item['folder'],result)

    def execute_reference(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion=None,reference_procedure=None):
        handle,_,_,_=prepare_candidate(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion,reference_procedure)
        return execute_prepared_reference(handle)

    def solve_reference(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion=None,reference_procedure=None):
        if not os.environ.get('DEX_RGBD_GPU_LEASE'):
            raise ToolFeedbackError('A host-managed shared GPU lease is required for search')
        handle,_,_,_=prepare_candidate(scene_handle,active_hands,hand_translation_camera_m,reason,hand_completion,reference_procedure)
        return solve_prepared_reference(handle)

    def solve_prepared_reference(candidate_handle):
        if not os.environ.get('DEX_RGBD_GPU_LEASE'):
            raise ToolFeedbackError('A host-managed shared GPU lease is required for search')
        if candidate_handle not in prepared:raise ToolFeedbackError('Unknown prepared candidate')
        if candidate_handle in executions:raise ToolFeedbackError('Candidate execution already consumed')
        executions.add(candidate_handle);item=prepared[candidate_handle]
        handle=candidate_handle;folder=item['folder'];parent=item['parent'];adapter=item['adapter'];scene_handle=item['scene_handle']
        from agent_retarget.retarget.solver_problem import prepare
        from agent_retarget.retarget.optimize import construct
        profile=plan['solver']
        cfg,tensors,bindings,proposal=prepare(parent,plan['protocol'],folder/'solver',
            device='cuda:0',robot_type=profile['robot_type'],embodiment_type=profile['embodiment_type'],
            source_sample=adapter.sample())
        result=construct(cfg,tensors,proposal,plan['protocol'],bindings,folder/'execution',
                         world_batch_size=profile['world_batch_size'])
        replay=result['replay'];thresholds=plan['protocol']['physical_thresholds']
        result['physical_valid']=bool(result['full_source_coverage'] and result['independently_replayed']
            and not result['failure'] and all(replay[key]<=thresholds[key]
                for key in ('maximum_penetration_m','maximum_joint_limit_violation')))
        result['source_duration_s']=float(proposal.source_knots[-1])
        result['initialization']=json.loads((parent/'INITIALIZATION.json').read_text())
        result['source_intent_verified']=False
        result['generation_method']='full_budget_spider_from_unverified_proposal'
        return record_result(handle,scene_handle,folder,result)

    def review_reference(candidate_handle):
        from .source_review import review
        if candidate_handle not in results or candidate_handle not in prepared:
            raise ToolFeedbackError('No complete executed candidate is available for review')
        if candidate_handle in reviews:
            raise ToolFeedbackError('Retain the original independent review; do not redraw a substantive verdict')
        result=results[candidate_handle]
        if not result['full_source_coverage'] or not result['independently_replayed'] or not result['physical_valid']:
            raise ToolFeedbackError('Full execution and fixed physical criteria must pass before publication review')
        item=prepared[candidate_handle]
        from agent_retarget.retarget.stage_source import verify_scene
        verify_scene(item['folder']/'inputs',scenes[item['scene_handle']],item['parent'])
        folder=item['folder']/'source_review'
        # Reserve before invoking the reviewer. A transport failure is not
        # permission to sample another substantive review of this candidate.
        reviews[candidate_handle]=folder/'SOURCE_REVIEW.json'
        report=review(plan['manifest'],plan['observation'],item['folder'],folder)
        return dict(candidate_handle=candidate_handle,passed=report['passed'],
            method=report['method'],findings=report['review'],gt_metrics=False,
            actual_full_video_retained=True)

    frame=dict(type='integer',minimum=0,maximum=context['frame_count']-1)
    candidate_schema=obj(dict(scene_handle=dict(type='string',pattern='^scene_[0-9]{3}$'),active_hands=dict(type='array',minItems=1,maxItems=2,uniqueItems=True,items=dict(enum=['left','right'])),
        hand_translation_camera_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number',minimum=-.1,maximum=.1)),
        reason=dict(type='string',minLength=1)))
    candidate_schema['properties']['reference_procedure']=dict(type=['string','null'])
    candidate_schema['properties']['hand_completion']=dict(anyOf=[dict(type='null'),obj(dict(
        interpolation=dict(enum=['linear','pchip']),outside_observed_span=dict(const='hold_nearest_observed'),
        reason=dict(type='string',minLength=1)))])
    waypoint=obj(dict(source_s=dict(type='number',minimum=0),
        phase=dict(enum=['approach','acquire','manipulate','release','recover']),
        palm_position_object_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),
        palm_quaternion_object_wxyz=dict(type='array',minItems=4,maxItems=4,items=dict(type='number')),
        finger_joint_targets_rad=dict(type='object',minProperties=1,additionalProperties=dict(type='number'))))
    robot_program=obj(dict(stage_id=dict(type='string'),hand=dict(enum=['left','right']),
        anchor_object_id=dict(type='string'),transition_s=dict(type='number',exclusiveMinimum=0),
        waypoints=dict(type='array',minItems=2,items=waypoint),
        track_actual_object_pose=dict(const=False),warmstart_mix=dict(const=0)))
    frame_target=obj(dict(frame_type=dict(enum=['site','geom']),frame_name=dict(type='string',minLength=1),
        anchor_object_id=dict(type='string',minLength=1),
        position_object_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),
        quaternion_object_wxyz=dict(type='array',minItems=4,maxItems=4,items=dict(type='number')),
        position_cost=dict(type='number',minimum=0,maximum=200),orientation_cost=dict(type='number',minimum=0,maximum=200)))
    tools=[Tool('inspect_frames','Read source RGB and registered Depth across the unchanged complete source.',observations.inspect_frames,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('inspect_estimates','Inspect third-party hand joints/MANO predictions and object poses for requested source frames; project them onto original RGB. Previously unseen frames automatically include original RGB/Depth using the existing observation budget. Returns selected camera-frame geometry, raw registered-depth comparisons and overlay images for the next model round. No estimates are changed, no GT or evaluator data are loaded, and depth differences do not certify contact. Up to three queries.',inspect_estimates,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('prepare_reference','Prepare the selected scene and complete source human/object reference, then report full-clock source checks. Optional hand_completion fills missing estimated human joints from at least two observed anchors per hand with an explicit interpolation/edge policy. Raw observations stay unchanged; estimated completion is attributed. '+
             ('Prepare and review the target hand in this stage before publication to native dynamics.' if live else
              'Target-hand IK/actions are prepared by RUA2. Consumes one of two reference candidates; no full rollout or SPIDER.'),
             prepare_reference,candidate_schema,dict(type='object')),
        Tool('inspect_prepared_reference','Inspect selected full-reference frames: object-relative palm/site positions, exact joint limits, native hand-object collision distances and closest points, static support/floor collision permissions, and original initialization feedback. Kinematic geometry is not grasp/force certification. Does not modify or execute the reference.',inspect_prepared_reference,
            obj(dict(candidate_handle=dict(type='string'),reference_frame_indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=dict(type='integer',minimum=0)))),dict(type='object')),
        Tool('solve_robot_pose','Use the existing Mink/DAQP solver to fit explicit object-relative robot site/geom targets at a prepared reference frame. Only the selected observed hand can move; model, objects, other hand and physical limits remain fixed. Returns actual residuals and object-relative palm/finger values suitable for a full-source robot reference program. This is a numerical proposal, not contact certification or execution. At most 24 queries, 256 iterations each; explain observation/geometry evidence for requested targets, never guess joint angles or edit a floor.',solve_robot_pose,
            obj(dict(candidate_handle=dict(type='string'),reference_frame_index=dict(type='integer',minimum=0),hand=dict(enum=['left','right']),
                targets=dict(type='array',minItems=1,maxItems=8,items=frame_target),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('revise_robot_reference','Compile explicit object-relative hand waypoint programs into a new complete-source robot reference. Reuses existing smooth trajectory and wrist IK tools. Before the episode freezes, the initial robot configuration may change; passive source objects, model/material/gravity, source duration and thresholds cannot. Returns actual original-duration native hold feedback. This consumes the next reference candidate; no full task success is inferred. Programs use the inspected stage IDs, active hands and exact joint catalog; specify source_s, phase, palm_position_object_m, palm_quaternion_object_wxyz and finger_joint_targets_rad at each waypoint, with stage_id, hand, anchor_object_id, transition_s, track_actual_object_pose=false and warmstart_mix=0. Program choice must preserve observed intent.',revise_robot_reference,
            obj(dict(candidate_handle=dict(type='string'),programs=dict(type='array',minItems=1,items=robot_program),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('execute_prepared_reference','Run full diagnostic control playback and independent replay for an existing prepared candidate exactly once; not SPIDER search.',execute_prepared_reference,obj(dict(candidate_handle=dict(type='string'))),dict(type='object')),
        Tool('execute_reference','Compile the complete target-hand reference and physically execute every control to the source endpoint, then independently replay. Returns actual collisions and estimated-target error. An inconsistent scene may be tested for diagnosis; it cannot be published. Optional hand translation creates a new estimated candidate, never modifies source or physics. This is direct control rollout, not SPIDER optimization.',execute_reference,
        candidate_schema,dict(type='object')),
        Tool('review_reference','Independently review original RGB/Depth against the actual full committed execution and measured contacts. Uses a separate reviewer context with frozen source intervals; no builder reasoning, corrected-reference GT or final evaluator. Called once per physically valid candidate; all violated and undetermined findings remain. A pass enables publication of real controls, not a GT task-success claim.',
            review_reference,obj(dict(candidate_handle=dict(type='string'))),dict(type='object'))]
    # Admitting new tools changes the scoped model session. Existing sessions
    # keep their original catalogue on an exact continuation.
    restored_scene_tools = (not resume_transport or any(
        row['name']=='fit_scene_surfaces' for row in json.loads((output/'session/TOOLS.json').read_text())))
    if not given_adapter and ('gravity' in plan or plan.get('calibration_frame_convention')
            or (retained_gravity and restored_scene_tools) or (perception and 'geocalib' in perception.providers)):
        point=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1))
        region=obj(dict(frame_index=frame,polygon=dict(type='array',minItems=3,maxItems=12,items=point)))
        patch=obj(dict(regions=dict(type='array',minItems=1,maxItems=8,items=region),evidence=dict(type='string',minLength=1)))
        tools.append(Tool('fit_scene_surfaces',
            'Fit finite measured planar surfaces from chosen original RGB regions and registered Depth. Orientations are measured rather than forced horizontal/vertical; separate patches may represent different physical boundaries. Uses only observed inlier hulls, existing collider thickness and unchanged full-source depth checks. Returns measured geometry, residuals and RGB overlays; does not certify support or execution. Choose visible regions from already inspected frames and explain their geometric role.',
            fit_scene_surfaces,obj(dict(patches=dict(type='array',minItems=1,maxItems=4,items=patch),reason=dict(type='string',minLength=1))),dict(type='object')))
        vector=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))
        plane=obj(dict(outward_normal_camera=vector,point_camera_m=vector,evidence=dict(type='string',minLength=1)))
        solid=obj(dict(measured_faces=dict(type='array',minItems=1,maxItems=4,uniqueItems=True,items=dict(type='string')),
            surface_face=dict(type='string'),hidden_planes=dict(type='array',minItems=1,maxItems=12,items=plane),
            evidence=dict(type='string',minLength=1)))
        tools.append(Tool('complete_scene_support',
            'Complete a measured_planar_patches scene into closed convex solids using SciPy/Qhull. Read the measured patch IDs, camera-space vertices and outward normals from its geometry description. Select measured_faces and a surface_face; their planes remain fixed. Supply hidden_planes as outward normals and metric camera points with RGB/occlusion rationale: solid interior satisfies normal dot (x-point)<=0. Each component must be closed; keep table legs, slabs or separated supports as separate components to preserve empty spaces. No arbitrary enclosing box is added. All observed selected patch vertices must remain covered within the original sensor bound. Uses unchanged complete-source Depth checks and one shared scene-candidate slot; inspect the returned overlay before downstream use. Do not infer dimensions from desired object motion or execution success.',
            complete_scene_support,obj(dict(scene_handle=dict(type='string'),solids=dict(type='array',minItems=1,maxItems=4,items=solid),
                reason=dict(type='string',minLength=1))),dict(type='object')))
        edge=obj(dict(frame_index=frame,endpoints=dict(type='array',minItems=2,maxItems=2,items=point)))
        tools.append(Tool('fit_scene_cuboid',
            'Fit a solid cuboid only when observed shape supports this hypothesis. Uses metric visible-face regions, visible top-edge segments and independent visual gravity; rear depth/width ratio is an explicit inferred shape prior. Explain its RGB/occlusion evidence, do not select it to rescue execution or use desired object trajectories. Full-source depth checks, physics and the shared three-scene budget are unchanged. Returns geometry and overlays for inspection; it does not establish physical feasibility. Use measured patches for surfaces inconsistent with this shape family.',
            fit_scene_cuboid,obj(dict(regions=dict(type='array',minItems=1,maxItems=8,items=region),
                top_edges=dict(type='array',minItems=1,maxItems=8,items=edge),
                hidden_depth_ratio=dict(type='number',minimum=.1,maximum=4),
                completion_evidence=dict(type='string',minLength=1),reason=dict(type='string',minLength=1))),dict(type='object')))
    if 'solver' in plan:
        profile=plan['solver']
        if set(profile)!={'robot_type','embodiment_type','world_batch_size','program_wall_s'}:
            raise ToolFeedbackError('Host solver profile must explicitly declare embodiment, capacity and deadline')
        if type(profile['world_batch_size']) is not int or profile['world_batch_size']<1 or profile['program_wall_s']<=0:
            raise ToolFeedbackError('Invalid host solver capacity/deadline')
        tools.append(Tool('solve_prepared_reference','Construct the complete trajectory with the unchanged SPIDER budget from the exact prepared candidate, without rebuilding initialization or reference. Returns full execution and independent replay. Each candidate can execute once.',solve_prepared_reference,obj(dict(candidate_handle=dict(type='string'))),dict(type='object')))
        tools.append(Tool('solve_reference',
            'Construct a full-source control candidate using the frozen SPIDER search budget. Does not require a prior direct rollout or a successful trajectory. Physics, object targets, clock and search protocol are unchanged; selected robot commands are committed and independently replayed. A completed search is not source-intent verification or stage publication.',
            solve_reference,candidate_schema,dict(type='object')))
    if provided_adapter:
        tools=[t for t in tools if t.name not in {'inspect_estimates','prepare_reference',
            'execute_reference','solve_reference','fit_scene_surfaces','fit_scene_cuboid','complete_scene_support'}]
        tools.append(Tool('prepare_provided_reference',
            'Compile the permitted original full human/object reference using the existing source/IK adapter. Preserve original model, objects, clock and initialization. '+
            ('Reuse the supplied source without rerunning perception. Review the compiled target hand before publication to native dynamics.' if live else
             'No perception rerun or altered source reference; target-hand adaptation belongs to RUA2. This consumes one of the same candidate slots; complete source-bound geometry/reference is sufficient for publication, without full dynamics.'),
            prepare_provided_reference,obj(dict(reason=dict(type='string',minLength=1))),dict(type='object')))
        tools.append(Tool('inspect_provided_reference',
            'Read field-attributed human joints, original object transforms and exact-frame camera calibration. Consult reference_authority: estimated hands are never MANO GT. Indices address the original motion array, not RGB or robot IK frames. No inference, robot action solution or evaluator result is substituted for this original reference.',
            provided_adapter.inspect_reference,obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,
                items=dict(type='integer',minimum=0,maximum=provided_adapter.record['source_frame_count']-1)))),dict(type='object')))
    if 'prepared_input' in plan and not plan.get('prelude_compiled_geometry'):
        # A frozen preparation is an input, never an implicit execution resume.
        # Consume its original candidate slot and forbid re-executing it here.
        if continuation:raise ToolFeedbackError('Prepared input and session restoration are distinct entry modes')
        source=Path(plan['prepared_input']['candidate']).resolve()
        scene_handle=plan['prepared_input']['scene_handle']
        if scene_handle not in scenes:raise ToolFeedbackError('Prepared input scene is not registered')
        required=[source/'inputs/BUNDLE.json',source/'prepared/protocol.json',source/'prepared/model.mjb',
                  source/'prepared/reference.npz',source/'prepared/INITIALIZATION.npz']
        if any(plan['input_sha256'].get(str(p))!=digest(p) for p in required):
            raise ToolFeedbackError('Prepared input lacks exact host-owned file bindings')
        receipt=json.loads(required[0].read_text())
        for field,key in [('source_manifest','manifest'),('hand_reference','hands'),('object_reference','objects')]:
            if (Path(receipt[field]).resolve()!=Path(plan[key]).resolve()
                or receipt['input_sha256'].get(receipt[field])!=digest(plan[key])):
                raise ToolFeedbackError('Prepared input belongs to another sensor or estimate source')
        if receipt['observed_scene_sha256']!=digest(scenes[scene_handle]):
            raise ToolFeedbackError('Prepared input and scene candidate differ')
        if receipt.get('robot_template_sha256')!=digest(plan['robot_template']):
            raise ToolFeedbackError('Prepared input robot differs')
        adapter=EstimatedSimSource(source/'inputs')
        bind_asset_cache(adapter)
        from .reference_preparation import bound,describe
        binding=bound(source/'prepared')
        handle='candidate_000';folder=output/'candidates'/handle;folder.mkdir(parents=True)
        write(folder/'PREPARED_INPUT.json',dict(source_candidate=str(source),binding=binding,
            reused_static_preparation=True,execution_resumed=False,execution_available=False))
        prepared[handle]=dict(folder=folder,parent=source/'prepared',adapter=adapter,scene_handle=scene_handle)
        executions.add(handle);count=1
        context['prepared_input']=dict(describe(source/'prepared',adapter.active_hands,[0]),candidate_handle=handle,
            scene_handle=scene_handle,read_only_input=True,execution_available=False,remaining_candidates=1,
            reason='Reuse exact static preparation for numerical revision. Its prior execution remains separate; no duplicate execution or hidden state resume.')

    contract=obj(dict(state=dict(enum=['working','ready']),candidate_handle=dict(type=['string','null']),explanation=dict(type='string')))
    if sealed_scene:
        handle = 'candidate_000'
        parent = Path(sealed_scene['prepared'])
        if handle in prepared:
            item = prepared[handle]
            if digest(item['parent']/'model.mjb') != digest(parent/'model.mjb'):
                raise ValueError('The restored kinematic checkpoint uses another Prelude model')
            if not item.get('construction_carry') and not item.get('upstream_repair') and not item.get('hand_status'):
                item['grounding_pending'] = bool(plan.get('reference_event_grounding') and
                    not (Path(item.get('hand_work') or item['folder']/'hand_refinement')/'REFERENCE_GROUNDING.json').is_file())
        else:
            folder = output/'candidates'/handle
            folder.mkdir(parents=True,exist_ok=False)
            adapter = EstimatedSimSource(Path(sealed_scene['bundle']))
            bind_asset_cache(adapter)
            scene_handle = next((s for s,file in scenes.items() if digest(file)==digest(adapter.observed_scene)),None)
            if scene_handle is None:
                raise ValueError('Restore the source scene named in the accepted Prelude bundle')
            request = dict(scene_handle=scene_handle,active_hands=adapter.active_hands,
                           hand_target_completion=(prelude or {}).get('hand_completion'))
            if sealed_scene.get('preparation_request'):
                bound = sealed_scene['preparation_request']
                if digest(bound['path']) != bound['sha256']:
                    raise ValueError('The Prelude preparation request changed')
                request = json.loads(Path(bound['path']).read_bytes())
                if request['scene_handle'] not in scenes or digest(scenes[request['scene_handle']]) != digest(adapter.observed_scene) or request['active_hands'] != adapter.active_hands:
                    raise ValueError('The prepared source request binds another scene or hand')
            write(folder/'REQUEST.json',request)
            (folder/'inputs').symlink_to(adapter.bundle,target_is_directory=True)
            item = dict(folder=folder,parent=parent,adapter=adapter,scene_handle=request['scene_handle'],
                        upstream_revision=0,hand_work=str(folder/'hand_refinement'),
                        construction_carry=None,grounding_pending=bool(plan.get('reference_event_grounding')))
            prepared[handle] = item
        scene_baseline = handle,item['folder'],item['parent'],item['adapter']
        count = max(1,count)
        context['stage_owner'] = 'kinematic_retarget'
        context['prelude_compiled_scene'] = sealed_scene['review']
        tools = [t for t in tools if t.name not in ('fit_scene_surfaces','fit_scene_cuboid','complete_scene_support')]
    elif prelude_scene_owner is not None and not resume_transport and not continuation:
        if 'prepared_input' in plan:
            item = prepared['candidate_000']
            scene_baseline = 'candidate_000',item['folder'],item['parent'],item['adapter']
        else:
            acting = prelude['active_hands'] if prelude else given_adapter.active_hands
            scene_baseline = prepare_candidate('scene_000',acting,[0.,0.,0.],
                'Compile the reviewed source scene at its source initial state.',_geometry_only=True)
        handle, folder, parent, adapter = scene_baseline
        verdict = prelude_scene_owner(plan,adapter,parent)
        if verdict['passed'] is not True:
            return dict(status=verdict.get('status','scene_revision_required'),physical_reference_complete=False,
                        reconstruction_requests=verdict['reconstruction_requests'],scene_review=verdict['path'],
                        reason=verdict.get('reason'))
        if scene_only:
            return dict(status='scene_ready',physical_reference_complete=False,bundle=str(adapter.bundle),
                        prepared=str(parent),review=verdict)
        context['prelude_compiled_scene'] = verdict
        tools = [t for t in tools if t.name not in ('fit_scene_surfaces','fit_scene_cuboid','complete_scene_support')]

    def accept(value,seen):
        if value['state']!='ready':return False,'Complete missing geometry/reference fields or reuse the reliable fields.'
        item=prepared.get(value['candidate_handle'])
        if item is None:return False,'No complete prepared geometry/reference candidate exists.'
        scene=next(s for s in summaries if s['handle']==item['scene_handle'])
        if not provided_adapter and not scene.get('geometry_consistent',scene.get('sensor_consistent')):
            return False,'Geometry has not satisfied its source-observation specification.'
        from .reference_development import inspect_reference_input
        inspection=inspect_reference_input(item['adapter'],item['parent'],item['folder']/'REFERENCE_INSPECTION.json')
        if not inspection['reference_trusted']:
            return False,'Complete the reference inspection/correction using the actual observations: '+str(inspection['reasons'])
        from agent_retarget.retarget.upstream import publish_reference
        publication_plan=plan_path
        if plan.get('reference_event_grounding'):
            from .reference_grounding import validate as validate_grounding
            from .reference_acceptance import evaluate as evaluate_acceptance
            gpath=Path(item.get('grounding_artifact',str(item['folder']/'hand_refinement/REFERENCE_GROUNDING.json')))
            if not gpath.is_file():
                return False,'Finish current-reference event observation, correction and target-hand review before publication; no current grounding certificate exists.'
            try:
                g=validate_grounding(gpath,item['adapter'])
                verdict=evaluate_acceptance(item['adapter'],item['parent'],inspection,
                    json.loads(Path(g['checkpoint_path']).read_text()),
                    json.loads(Path(g['session_path']).read_text())['value']['findings'])
            except (ValueError,FileNotFoundError) as exc:
                return False,'Current engineering acceptance needs completion/correction: '+str(exc)
            write(output/('RUA1_ACCEPTANCE_'+value['candidate_handle']+'.json'),verdict)
            if not verdict['accepted']:
                return False,'Repair the responsible RUA1 owner: '+str([
                    dict(check=c['name'],owner=c['responsible'],measured=c['measured']) for c in verdict['checks'] if not c['passed']])
            publication_plan=output/'GROUNDED_REFERENCE_PLAN.json'
            write(publication_plan,dict(plan,reference_grounding_artifact=item.get('grounding_artifact',str(item['folder']/'hand_refinement/REFERENCE_GROUNDING.json')),
                input_sha256=dict(plan['input_sha256'],**{str(plan_path):digest(plan_path)})))
        handoff=publish_reference(publication_plan,item['adapter'],item['parent'],plan['observation'],output,
                                  **({'source_task_card':source_operation.binding} if source_operation else {}))
        published.update(handoff=str(handoff),handoff_sha256=digest(handoff))
        return True,'Complete geometry and source-bound reference published for native dynamics diagnostics.'
    # Target-hand action/IK/control tools remain in the existing RUA2 backend.
    # Historical implementations above are not capabilities of a new RUA1 run.
    tools=[t for t in tools if t.name not in {'solve_robot_pose','revise_robot_reference',
        'execute_reference','execute_prepared_reference','solve_reference',
        'solve_prepared_reference','review_reference'}]
    if perception:tools.extend(perception.tools())
    tools.extend(t for t in rgb_scene_tools if not sealed_scene or t.name == 'inspect_rectified_rgb')
    if calibrated_video:tools.extend([calibrated_video.tool(),*calibrated_video.extra_tools()])
    if depth_evidence:tools.extend(depth_evidence.tools())
    if calibrated_video and given_adapter:
        from .reference_pose_measurements import tools as measured_pose_tools
        tools.extend(measured_pose_tools(prepared,given_adapter,calibrated_video,output))
    if (perception or given_adapter or prelude) and plan.get('reference_event_grounding'):
        repair_schema=obj(dict(candidate_handle=dict(type='string'),scene_handle=dict(type='string'),reason=dict(type='string',minLength=1),reference_procedure=dict(type=['string','null'])))
        repair_schema['required'].remove('reference_procedure')
        tools.append(Tool('repair_upstream_reference','After using the responsible perception/scene tools to correct a witnessed upstream defect, rebase the SAME reference handle onto the new current object estimates/scene. Preserves edited hands and original remaining hand observation/model budgets. Invalidates old-version approvals; repeats current target-hand review. No new candidate pool or hand-trajectory restart.',
            repair_upstream_reference,repair_schema,dict(type='object')))
        tools.append(Tool('register_reference_procedure','Register immutable current-image-grounded code. run(context) may observe_reference, translate_object, correct_object_pose (residuals), reconstruct_object_trajectory (absolute anchors and interval laws), or set_object_pose_window (computed consecutive world poses). Call the mutating tool and return its working_reference receipt. Raw returned arrays leave the scene unchanged. Preserve hands, original clock, assets, calibration and any authoritative initial pose. Use the procedure in prepare_reference or repair_upstream_reference on the same handle. Recheck the current native scene and original RGB.',
            register_reference_procedure,obj(dict(name=dict(type='string'),program=dict(type='string',minLength=1,maxLength=64000),
                explanation=dict(type='string',minLength=1,maxLength=4000),conditions=dict(type='string',minLength=1,maxLength=4000),
                evidence_handles=dict(type='array',minItems=1,maxItems=24,uniqueItems=True,items=dict(type='string')))),dict(type='object')))
    if plan.get('reference_event_grounding'):
        from .reference_coordinates import object_window
        def inspect_reference_object_window(candidate_handle,reference_frame_indices,object_ids):
            adapter=prepared[candidate_handle]['adapter'] if candidate_handle in prepared else given_adapter if candidate_handle=='given_reference' else None
            if adapter is None:raise ToolFeedbackError('Use the current reference handle or given_reference before preparation')
            return object_window(adapter,reference_frame_indices,object_ids)
        tools.append(Tool('inspect_reference_object_window','Read a compact current object-only pose window in reference/world coordinates and the exact calibration chain. No hand arrays, provider rerun, geometry edit, GT trajectory or automatic correction.',
            inspect_reference_object_window,obj(dict(candidate_handle=dict(type='string'),reference_frame_indices=dict(type='array',minItems=1,maxItems=8,items=dict(type='integer',minimum=0)),object_ids=dict(type='array',minItems=1,items=dict(type='string')))),dict(type='object')))
        tools.append(Tool('inspect_retained_reference_evidence','Inventory actual original-camera crops/sequences and current/historical target-hand event pictures from this same reference hand workbench. Returns source time, camera IDs, current-version flags and owner diagnosis. No new image query, rendering or approval.',
            inspect_retained_reference_evidence,obj(dict(candidate_handle=dict(type='string'))),dict(type='object')))
        tools.append(Tool('request_retained_reference_views','Select inventoried pictures and the geometric question for the next model request. Transfers original bytes and preserves raw/generated kinds and source-version metadata; no source-observation query or model-budget refill.',
            retained_evidence.request,obj(dict(image_handles=dict(type='array',minItems=1,maxItems=12,items=dict(type='string')),question=dict(type='string',minLength=1))),dict(type='object')))
        tools.append(Tool('reference_workflow_state','Read compact LIVE current reference handles, responsible-owner diagnosis, interruption status, original remaining hand allocation, scene checks and local program names. Do this before paging old preparation joint arrays. This is state and next-action feedback, not approval or a new observation.',workflow_state,obj({}),dict(type='object')))
        if not resume_transport:
            context['current_reference_workflow']=workflow_state()
    if plan.get('reference_event_grounding') or any(i.get('construction_carry') for i in prepared.values()):
        tools.append(Tool('continue_grounded_reference','Finish the restored current reference using its original remaining hand-construction rounds and observation/query counters. Reuses completed edits, geometry and providers; performs fresh current-version source-view and target-hand checks before handoff. Does not reset budgets or run dynamics.',continue_grounded_reference,
            obj(dict(candidate_handle=dict(type='string'),reason=dict(type='string',minLength=1))),dict(type='object')))
    if continuation:
        from .history import reader
        prior_reader=reader(continuation['prior_rounds'])
        tools.append(Tool('read_previous_reference_history','Read original completed public evidence from the prior reference stage by exact old round/JSON pointer. Prefer live reference_workflow_state for current handles and next actions. No inference or numerical work is repeated.',prior_reader.function,prior_reader.arguments,prior_reader.returns))
    if experience:
        from .experience import procedure_tool
        reusable=procedure_tool(context['frozen_experience'],context,tools,output/'experience_calls',
            wall_s=plan.get('solver',{}).get('program_wall_s',7200))
        if reusable: tools.append(reusable)
    model_budget={}
    if continuation:
        from .hand_allocation import allocation,request_guard
        prior_budget=allocation(Path(continuation['parent'])/'session')
        if prior_budget['remaining_rounds']!=continuation['remaining_logical_rounds']:
            raise ValueError('Restored outer reference allocation differs from its real history')
        model_budget=dict(before_model_call=request_guard(prior_budget,output/'session'),
            max_transport_retries=prior_budget['remaining_transport_allowance'],
            role_transport_allowance=prior_budget['remaining_transport_allowance'])
    from .operation_task import make_session_hooks
    def operation_current():
        if not prepared:return {}
        item=prepared[sorted(prepared)[-1]]
        parent=Path(item['parent'])
        if not (parent/'reference.npz').is_file():
            parent=retained_native_preview(item) or parent
        ref=parent/'reference.npz'
        return dict(reference_version=digest(ref) if ref.is_file() else digest(parent/'model.mjb'),prepared=str(parent))
    operation_upstream=json.loads(Path(plan['observation']).read_text()).get('operation_task')
    mutation_tools={'solve_robot_pose','revise_robot_reference'}
    if source_operation:
        mutation_tools.add('repair_upstream_reference')
    operation_tasks=make_session_hooks(plan['manifest'],observations.context(),output/'operation_task',observations.image_records,
        current_provider=operation_current,upstream=operation_upstream,
        reviewed_operation=source_operation,mutation_tools=mutation_tools,
        source_adapter=lambda: provided_adapter)
    if source_operation:
        def source_stage(phase_id):
            from .object_revision import node_context
            prepared_state=operation_current().get('prepared')
            bounds=source_operation.node(phase_id,('kinematics',))['time_s'] if phase_id else None
            info=node_context(prepared_state,bounds) if prepared_state else {'status':'awaiting_compiled_scene'}
            estimate_names = ('source', 'metric', 'scene', 'scene_plan', 'depth_review', 'hands', 'objects', 'seeds', 'masks')
            bindings = dict(prelude['inputs']) if prelude else {}
            if plan.get('prelude_scene_operation_revision'):
                bindings['scene'] = dict(sha256=digest(plan['scenes'][0]))
            deliveries = prelude.get('deliveries', {}) if prelude else {}
            coarse = json.loads(Path(deliveries['tracks']['path']).read_text()) if deliveries else {}
            return dict(compiled_object_context=info,versions={name: bindings[name]['sha256'] for name in estimate_names if name in bindings},
                        prelude_deliveries={key:row['sha256'] for key,row in deliveries.items()},
                        provisional_object_windows=coarse.get('object_windows',[]),
                        provisional_hand_windows=coarse.get('hand_completion',{}),
                        current_reference_version=operation_current().get('reference_version'),
                        unresolved=prelude['remaining'] if prelude else [],
                        first_estimates_have_original_clock=prelude is not None)

        tools.extend(source_operation.tools(('kinematics',),inspect=observations.inspect_frames,
                                            current=source_stage,on_read=operation_tasks['book'].record_source_read))
    from .case_workbench import compiled_inputs
    def case_inputs():
        values={'source.json':plan['manifest']}
        if source_operation:
            values['task_card.json']=source_operation.binding['path']
        if prepared:
            item=next(reversed(prepared.values()))
            values.update(compiled_inputs(item['adapter'],prepared=item.get('parent')))
        elif given_adapter:
            values.update(compiled_inputs(given_adapter))
        return values

    session=run(operation_tasks=operation_tasks,stage='reference',context=context,tools=tools,output_schema=contract,
        instructions=(('You own kinematic retarget for the independently reviewed Prelude scene. Use its exact model, object tracks, and source clock to fit the target hand. Report measured assembly defects to Prelude. '
            if sealed_scene else 'You are RUA1 in one pipeline with two independent responsibilities: scene geometry and source reference. ')
            + 'Inventory actual fields and permissions. Reuse complete reliable fields, call tools for actual gaps, and repair only writable estimated reference fields. '
            'Geometry is judged by observations/assets/calibration, dimensions, units/frames, parts/cavities, pose and collision representation, independently of trajectory loss or downstream success. '
            'Original annotations are read-only; explicit unit/frame/clock conversion is allowed, smoothing/offset/contact projection of GT is not. A detector anomaly first calls for import/frame/geometry/tool diagnosis and RSI evidence. '
            'Use prepare_reference or the original-source adapter according to available fields, then inspect the complete kinematic preparation. Existing preprocessing robot IK is only a compatibility proposal, not human GT. '
            'Publish the source-bound kinematic reference for the separate native dynamics diagnostic and independent replay. '
            'When perception is needed, call the registered providers and bind their attributed estimates; preserve original and revised versions. '
            'Use perception_inventory for live handles and asset identities; initial context is a snapshot. Use reference_workflow_state for current reference/owner status instead of repeatedly dumping preparation history. If interrupted hand work is retained, continue_grounded_reference on that same handle; do not create another preparation. If current source measurements establish an estimated-object pose defect, you may register_reference_procedure with current-input code and rebase via repair_upstream_reference. An empty registry is not a restriction to repeatedly rerun perception. Task-local code is not a validated cross-task skill. Once geometry and complete reference are available, inspect_prepared_reference and publish ready without additional hypothetical dynamics certification. Programs may branch on actual tool-returned completion: return ready after the exact current reference passes its hand review and source/scene requirements, rather than spend another round merely restating success. '
            'Scene geometry and reference permissions remain independent: changing one does not authorize changing the other. '
            'A SAM prompt must refer to an actually attached source image. Return working after requesting images. '
            'Never truncate the source, change physics/clocks/budget, actuate source objects or substitute an easier task. '
            'Return ready only when the selected prepared candidate contains the full source-bound geometry/reference; host publication validates the actual inputs.'),
        output=output/'session',accept=accept,image_records=image_records,
        on_images_received=images_received,case_inputs=case_inputs,
        recovery_state=workflow_state if plan.get('reference_event_grounding') else None,
        image_paths=image_paths,max_rounds=continuation['remaining_logical_rounds'] if continuation else plan.get('max_rounds',4),program_wall_s=plan.get('solver',{}).get('program_wall_s',7200),
        resume=resume_transport,resume_source_package=resume_source_package,
        resume_extra_rounds=resume_extra_rounds,**model_budget)
    session['physical_reference_complete']=False
    scene_returns = [item['upstream_repair'] for item in prepared.values() if
                     (item.get('upstream_repair') or {}).get('owner') == 'scene_geometry'] if sealed_scene else []
    if scene_returns and not published:
        session.update(status='scene_revision_required',reconstruction_requests=scene_returns)
    if published:
        session.update(handoff_kind='kinematic_reference',handoff=published['handoff'],
            handoff_sha256=published['handoff_sha256'],stage_delivery_complete=True,
            reference_mode='kinematic_reference_publication',upstream_executed_controls_available=False,
            next_stage='native_dynamics')
        write(output/'session/SESSION.json',session)
        write(output/'REFERENCE_DELIVERY.json',dict(session,final_task_success=None))
    return session


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume-transport',action='store_true')
    p.add_argument('--resume-source-package',type=Path)
    p.add_argument('--resume-extra-rounds',type=int,default=0)
    a=p.parse_args()
    if os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1' and not a.resume_transport:
        p.error('Start new work through Prelude or pipeline. Reference is retained for its original transport checkpoints and archive reproductions.')
    result=reference(a.plan,a.output,resume_transport=a.resume_transport,
        resume_source_package=a.resume_source_package,resume_extra_rounds=a.resume_extra_rounds)
    print(json.dumps(dict(status=result['status'],physical_reference_complete=result['physical_reference_complete'])))
