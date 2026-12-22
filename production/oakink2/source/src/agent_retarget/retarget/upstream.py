"""Common geometry/kinematic publication, with historical executed readers.

Source adapters preserve each field's provenance and permissions. RUA1 reuses
reliable fields and constructs/checks estimated fields before the same published
boundary. Optional robot proposals are compatibility inputs; RUA2 prepares any
missing target-hand proposal and owns dynamics. No annotation certifies success.
"""
from pathlib import Path
import json
import numpy as np

from agent_retarget.rgbd.visual_evidence import write
from agent_retarget.common import verified_digest as digest
from .control_proposal import ControlProposal
from .control_seed import ControlSeed


PROVIDED = 'dex-provided-retarget-input-v1'
ATTEMPT = 'dex-provided-retarget-executed-parent-v1'
EXECUTED = 'dex-retarget-executed-parent-v1'


def _reference_adapter(record):
    """Verify geometry and reference independently through existing adapters."""
    from .stage_source import load as load_source, receipt, verify_scene
    adapter = load_source(record['bundle'])
    source_file, source_record = receipt(record['bundle'])
    parent = Path(record['prepared'])
    if source_file.name == 'SOURCE.json':
        verify_scene(record['bundle'], record['scene'], parent)
    else:
        verify_scene(record['bundle'], record['scene'])
        if digest(parent/'model.mjb') != digest(adapter.scene/'model.mjb'):
            raise ValueError('Published geometry differs from the selected source model')
        if (parent/'reference.npz').is_file():
            from .reference_execution import replay_binding_scope

            with np.load(parent/'reference.npz', allow_pickle=False) as archive:
                reference = {k:archive[k] for k in archive.files}
            tracked, _ = replay_binding_scope(parent, reference)
            adapter.validate_truth(reference, tracked,
                json.loads((parent/'stages.json').read_text()), json.loads((parent/'source_scope.json').read_text()))
    expected = 'provided_human_reference' if source_file.name == 'SOURCE.json' else 'estimated_reference'
    if record['source_kind'] != expected:
        raise ValueError('Reference provenance differs from its actual source receipt')
    sample=adapter.sample();clock=np.asarray(sample['source_time_s']);ids=list(map(str,sample['object_ids']))
    if (clock.ndim!=1 or len(clock)<2 or clock[0]!=0 or not np.isfinite(clock).all()
            or np.any(np.diff(clock)<=0) or abs(float(clock[-1])-adapter.duration)>1e-8
            or ids!=list(map(str,adapter.motion['object_ids']))
            or np.asarray(sample['object_transforms']).shape!=(len(clock),len(ids),4,4)
            or not np.isfinite(sample['object_transforms']).all()):
        raise ValueError('Incomplete or misbound source reference')
    canonical=record.get('geometry_artifact',{}).get('canonical_source')
    if canonical:
        from agent_retarget.rua.reference_development import reference_arrays
        # PreparedSource.sample retains original dataset coordinates, whereas
        # other adapters expose world coordinates. Compare the explicit common
        # conversion, never infer this convention from the receipt format.
        world_reference=reference_arrays(adapter)
        path=Path(canonical['path'])
        if digest(path)!=canonical['sha256']:raise ValueError('Geometry source-frame binding changed')
        with np.load(path,allow_pickle=False) as z:
            if (list(map(str,z['object_ids']))!=ids or not np.array_equal(z['time_s'],clock)
                    or not np.allclose(z['object_transforms_world'],world_reference['object_transforms'],atol=1e-8,rtol=0)):
                raise ValueError('Source reference and geometry source units/frame/object axis differ; diagnose the importer without modifying GT')
    for side in adapter.active_hands:
        if not np.isfinite(sample['hand_joints_world_m'][:,['left','right'].index(side)]).all():
            raise ValueError('An observed source hand reference is incomplete')
    return adapter, source_file, source_record


def publish_reference(plan_path, adapter, prepared, observation, output, *, source_task_card=None, defer_estimated_hand=False, kinematic_parent=None):
    """One unexecuted geometry/reference publication for all source adapters.

    This does not reconstruct geometry, edit motion, solve robot actions or run
    dynamics. Complete fields may be reused; estimated fields are frozen only
    after their explicit construction/correction tools have produced them.
    """
    from .contracts import validate_protocol
    from .stage_source import receipt, read_intent
    from agent_retarget.rua.reference_development import inspect_reference_input, inspect_prelude_objects
    plan_path, prepared, observation, output = map(lambda p:Path(p).resolve(),
        (plan_path,prepared,observation,output))
    from agent_retarget.rua.native_instance_identity import compiled_scene_membership
    # Reject an older inventory before allocating inspection or independent review.
    # Older preparations without an inventory follow their existing adapter checks.
    compiled_scene_membership(prepared)
    plan=json.loads(plan_path.read_text());protocol=validate_protocol(plan['protocol'])
    source_file, source_record=receipt(adapter.bundle)
    source_file=source_file.resolve()
    original=source_file.name=='SOURCE.json'
    intent=read_intent(plan['manifest'],observation,provided_source=adapter.bundle)
    from agent_retarget.rua.reference_spatial import SPATIAL_SCHEMA
    inspection_path = output/'REFERENCE_INSPECTION.json'
    if inspection_path.is_file():
        previous = json.loads(inspection_path.read_bytes())
        if previous.get('spatial_inspection', {}).get('schema') != SPATIAL_SCHEMA:
            inspection_path = output/'reference_inspections'/f'{SPATIAL_SCHEMA}.json'
    scene_only = original and getattr(adapter,'admission',{}).get('scene_model_scope') == 'objects_only'
    if scene_only:
        inspection = inspect_prelude_objects(adapter, prepared, output/'PRELUDE_OBJECT_INPUT.json')
        inspection_path = output/'PRELUDE_OBJECT_INPUT.json'
    else:
        inspection = inspect_reference_input(adapter,prepared,inspection_path)
    if defer_estimated_hand and (not original or getattr(adapter,'input_condition',None) != 'object_GT_with_estimated_hands'):
        raise ValueError('Only a declared mixed hand estimate can be deferred to kinematics')
    if not inspection['reference_trusted'] and not defer_estimated_hand:
        raise ValueError('Estimated reference requires observation-backed correction: '+str(inspection['reasons']))
    proposal=(ControlProposal.from_reference(prepared,prepared/'reference.npz',protocol)
        if (prepared/'reference.npz').is_file() and not defer_estimated_hand else None)
    write(output/'protocol.json',dict(config=protocol))
    files=[plan_path,Path(plan['manifest']),observation,source_file,output/'protocol.json',
        adapter.motion_path,adapter.geometry_path,adapter.context_path,inspection_path,*adapter.meshes.values()]
    files += [p for p in prepared.rglob('*') if p.is_file()]
    files += [Path(p) for p in source_record.get('input_sha256',{})]
    grounding=None;acceptance=None
    if plan.get('reference_event_grounding') and not defer_estimated_hand:
        from agent_retarget.rua.reference_grounding import validate
        grounding_path=Path(plan.get('reference_grounding_artifact',output/'hand_refinement/REFERENCE_GROUNDING.json'))
        grounding=validate(grounding_path,adapter)
        from agent_retarget.rua.reference_acceptance import evaluate
        acceptance=evaluate(adapter,prepared,inspection,
            json.loads(Path(grounding['checkpoint_path']).read_text()),
            json.loads(Path(grounding['session_path']).read_text())['value']['findings'])
        acceptance_path=output/'RUA1_ACCEPTANCE.json'
        write(acceptance_path,acceptance)
        if not acceptance['accepted']:
            raise ValueError('Integrated RUA1 acceptance requires correction: '+str([
                dict(check=c['name'],owner=c['responsible'],measured=c['measured']) for c in acceptance['checks'] if not c['passed']]))
        files += [acceptance_path,*map(Path,acceptance['input_sha256'])]
        files += [grounding_path,Path(grounding['checkpoint_path']),Path(grounding['session_path'])]
        files += [Path(p) for p in grounding['input_sha256']]
    scene=adapter.scene if original else adapter.observed_scene
    if Path(scene).is_file():files.append(Path(scene))
    declared=source_record.get('reference_authority',{}).get('fields',{})
    reference_fields={}
    for name in ('human_reference','object_reference'):
        entry=dict(declared.get(name,dict(origin='original_annotations' if original else 'attributed_estimate',source_read_only=original)))
        if entry.get('origin')=='original_annotations' and not original:
            path=entry.get('source');signature=entry.get('sha256')
            if not path or source_record.get('input_sha256',{}).get(path)!=signature or digest(path)!=signature:
                raise ValueError('An original reference field needs its actual bound source identity')
            entry['source_read_only']=True
        entry.update(source_receipt=str(source_file),source_receipt_sha256=digest(source_file),published_read_only=True)
        reference_fields[name]=entry
    canonical=Path(adapter.scene)/'CANONICAL_SOURCE.npz'
    if canonical.is_file():files.append(canonical)
    record=dict(schema=PROVIDED,source_kind='provided_human_reference' if original else 'estimated_reference',
        prepared=str(prepared),bundle=str(Path(adapter.bundle).resolve()),scene=str(Path(scene).resolve()),manifest=str(Path(plan['manifest']).resolve()),
        observation=str(observation),source_intent_kind=intent['intent_kind'],protocol=str(output/'protocol.json'),
        execution=None,solver_problem=None,control_schedule=proposal.provenance() if proposal is not None else None,
        robot_proposal_status='available_compatibility_proposal' if proposal is not None else 'requires_target_hand_preparation',
        source_receipt=str(source_file),
        physical_execution_verified=False,upstream_executed_controls_available=False,
        original_reference_read_only=original,input_sha256={str(Path(p).resolve()):digest(p) for p in files},
        stage='reference',reference_mode='kinematic_reference_publication',
        reference_authority=dict(fields=reference_fields,allowed_transforms=['Explicit units','Explicit coordinates','Explicit source-clock conversion'],
            robot_proposal=dict(kind='Compatibility preprocessing IK proposal, not human/object reference',owner='retarget'),
            geometry_acceptance_independent_of_trajectory=True),
        reference_inspection=dict(path=str(inspection_path),sha256=digest(inspection_path)),
        reference_grounding=dict(path=str(grounding_path.resolve()),sha256=digest(grounding_path)) if grounding else None,
        reference_acceptance=dict(path=str(acceptance_path),sha256=digest(acceptance_path),standard=acceptance['standard']) if acceptance else None,
        geometry_artifact=dict(model=str(prepared/'model.mjb'),model_sha256=digest(prepared/'model.mjb'),
            canonical_source=dict(path=str(canonical.resolve()),sha256=digest(canonical)) if canonical.is_file() else None,
            acceptance_scope='Source geometry specifications, independent from reference losses and execution'),
        reference_artifact=dict(source_motion=str(adapter.motion_path),source_motion_sha256=digest(adapter.motion_path),
            source_geometry=str(adapter.geometry_path),source_geometry_sha256=digest(adapter.geometry_path),
            robot_proposal=str(prepared/'reference.npz') if proposal is not None else None,
            robot_proposal_sha256=digest(prepared/'reference.npz') if proposal is not None else None,
            source_receipt=str(source_file),human_or_object_gt_modified=False),
        route='Kinematic reference followed by native dynamics diagnostics',final_task_success=None)
    if plan.get('prelude_compiled_geometry'):
        from agent_retarget.rua.prelude import read_compiled_estimate
        approved = read_compiled_estimate(plan)
        if digest(Path(approved['prepared'])/'model.mjb') != digest(prepared/'model.mjb'):
            raise ValueError('The kinematic publication changed the compiled Prelude scene')
        record['prelude_scene_plan'] = dict(path=str(plan_path),sha256=digest(plan_path))
    if kinematic_parent is not None:
        previous = Path(kinematic_parent).resolve(strict=True)
        record['kinematic_parent'] = dict(path=str(previous),sha256=digest(previous))
        record['input_sha256'][str(previous)] = record['kinematic_parent']['sha256']
    if defer_estimated_hand:
        record['pending_kinematic_hand'] = dict(plan=str(plan_path),sha256=digest(plan_path))
    task_card=source_task_card or plan.get('source_task_card')
    if task_card:
        from agent_retarget.rua.prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(task_card,record['manifest'])
        task_path=str(Path(operation.binding['path']).resolve())
        record['input_sha256'][task_path]=operation.binding['sha256']
        record['source_task_card']=dict(path=task_path,sha256=operation.binding['sha256'])
    _reference_adapter(record)
    write(output/'INPUT.json',record)
    return output/'INPUT.json'


def rebind_source_initialization(adapter,prepared):
    """Freeze source-first object state even when no geometry was missing.

    This updates only the new prepared copy. The reliable annotations, source
    scene and selected robot compatibility proposal are never modified.
    """
    import mujoco
    from agent_retarget.scene_init.context_revision import _extend_initialization
    prepared=Path(prepared);model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if digest(prepared/'model.mjb')!=digest(adapter.scene/'model.mjb'):
        raise ValueError('Initial source binding must precede independent geometry revisions')
    report=_extend_initialization(model,model,adapter.scene,prepared,model.qpos0.copy(),np.zeros(model.nv),source=adapter)
    write(prepared/'SOURCE_INITIAL_BINDING.json',report)
    admission_path=prepared/'INPUT_ADMISSION.json'
    admission=json.loads(admission_path.read_text());admission['initial_state_sha256']=digest(prepared/'INITIALIZATION.npz')
    write(admission_path,admission)
    protocol_path=prepared/'protocol.json';protocol=json.loads(protocol_path.read_text())
    protocol.update(initialization_sha256=digest(prepared/'INITIALIZATION.npz'),input_admission_sha256=digest(admission_path),
        source_initial_binding_sha256=digest(prepared/'SOURCE_INITIAL_BINDING.json'),
        physical_initial_state_unchanged=not report['initialization_condition_changed'],
        initial_state_origin=('Reliable source first-frame object state; scene contains only objects'
            if admission.get('scene_model_scope') == 'objects_only' else
            'Reliable source first-frame object state; original robot channels preserved'),
        initialization_condition_changed=report['initialization_condition_changed'])
    write(protocol_path,protocol)
    return report


def prepare_provided(plan_path, output, *, experience=None, development=False, source_binding=None):
    """Compatibility source adapter: reuse complete fields in the same pipeline."""
    from .stage_source import bind_provided
    plan_path,output=Path(plan_path).resolve(),Path(output).resolve();plan=json.loads(plan_path.read_text())
    if not plan.get('provided_source'):raise ValueError('An explicit source adapter is required')
    if any(plan.get(k) for k in ('hands','objects')):
        raise ValueError('Partial hand/object estimate merging into this original-source adapter is unsupported; bind mixed field provenance in a BUNDLE rather than silently overwrite source trajectories')
    if any(plan.get(k) for k in ('scenes','gravity','arena_ground','arena_ground_policy','prepared_input')):
        raise ValueError('This source adapter already binds its model/frame/initial state; use scene_completion for independent missing scene geometry, not a second replacement model authority')
    for path,signature in plan['input_sha256'].items():
        if digest(path)!=signature:raise ValueError('Source input changed')
    resuming=output.exists() and 'hand_ablation_preparation' in plan['provided_source']
    output.mkdir(parents=True,exist_ok=resuming)
    from .stage_source import load as load_stage_source
    if source_binding is not None and not resuming:
        # This reference is returned by the same Prelude invocation that bound the plan.
        # Keep the old source/ location usable for builder continuations without a second import.
        source = Path(source_binding['path']).resolve(strict=True)
        if source.name != 'SOURCE.json' or digest(source) != source_binding['sha256']:
            raise ValueError('Provided source changed between Prelude intake and scene preparation')
        (output/'source').symlink_to(source.parent, target_is_directory=True)
    if resuming or source_binding is not None:
        adapter = load_stage_source(output/'source')
    else:
        adapter = bind_provided(plan['provided_source'], output/'source', plan['manifest'],
                                camera_handoff=plan.get('calibrated_camera_handoff'))
    observation=Path(plan['observation']).resolve() if plan.get('observation') else adapter.bind_intent(output/'SOURCE_INTENT.json')
    parent=output/'prepared' if resuming else adapter.prepare_parent(output/'prepared')
    if not resuming and getattr(adapter,'admission',{}).get('scene_model_scope') != 'objects_only':
        rebind_source_initialization(adapter,parent)
    if getattr(adapter,'input_condition',None)=='object_GT_with_estimated_hands':
        if __import__('os').environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
            return publish_reference(plan_path,adapter,parent,observation,output,defer_estimated_hand=True)
        # New mixed-input work always requires the complete observation/repair
        # flow; older sealed runs keep their frozen implementation and handoff.
        if not plan.get('reference_event_grounding'):
            plan=dict(plan,reference_event_grounding=True)
            resolved_plan=output/'GROUNDED_REFERENCE_PLAN.json'
            write(resolved_plan,dict(plan,input_sha256=dict(plan['input_sha256'],**{str(plan_path):digest(plan_path)})))
            plan_path=resolved_plan
        from agent_retarget.rua.hand_refinement import refine
        if __import__('os').environ.get('DEX_REFERENCE_PROJECTION_REPAIR')=='1':
            prior=output/'hand_refinement/session_continued'
            if not (prior/'SESSION.json').exists():prior=output/'hand_refinement/session'
            adapter,parent=refine(plan,adapter,parent,output/'hand_refinement_projection',projection_repair=True,prior_session=prior,
                experience=experience or plan.get('experience'),development=development or plan.get('development',False))
        else:adapter,parent=refine(plan,adapter,parent,output/'hand_refinement',
            experience=experience or plan.get('experience'),development=development or plan.get('development',False))
    return publish_reference(plan_path,adapter,parent,observation,output)


def _provided(path):
    """Read the common unexecuted handoff; retain its historical schema name."""
    path=Path(path).resolve();record=json.loads(path.read_text())
    if (record.get('schema')!=PROVIDED or record.get('source_kind') not in ('provided_human_reference','estimated_reference')
            or record.get('upstream_executed_controls_available') is not False
            or record.get('physical_execution_verified') is not False):
        raise ValueError('A kinematic reference cannot masquerade as an executed solution')
    for name,signature in record['input_sha256'].items():
        if digest(name)!=signature:raise ValueError('Immutable published reference input changed')
    required=[str(Path(record[k]).resolve()) for k in ('source_receipt','protocol','manifest','observation')]
    required += [str(Path(record['prepared'])/n) for n in
        ('model.mjb','INITIALIZATION.npz','protocol.json','BINDINGS.json')]
    if record.get('control_schedule') is not None:required.append(str(Path(record['prepared'])/'reference.npz'))
    if not set(required)<=set(record['input_sha256']):raise ValueError('Reference handoff is missing numerical inputs')
    if task_card:=record.get('source_task_card'):
        from agent_retarget.rua.prelude_semantic_handoff import SourceOperation
        if record['input_sha256'].get(task_card['path'])!=task_card['sha256']:
            raise ValueError('Published source operation card is not bound to this reference')
        SourceOperation(task_card,record['manifest'])
    adapter,_,_ = _reference_adapter(record)
    pending = record.get('pending_kinematic_hand')
    if pending and (getattr(adapter,'input_condition',None) != 'object_GT_with_estimated_hands' or
                    record['input_sha256'].get(pending['plan']) != pending['sha256'] or
                    record.get('control_schedule') is not None or record.get('reference_grounding')):
        raise ValueError('Invalid pending kinematic hand binding')
    grounding=record.get('reference_grounding')
    if grounding:
        from agent_retarget.rua.reference_grounding import validate
        gpath=Path(grounding['path'])
        if record['input_sha256'].get(str(gpath))!=grounding['sha256'] or digest(gpath)!=grounding['sha256']:
            raise ValueError('Reference event grounding was not bound to this handoff')
        from .stage_source import load as load_stage_source
        validated_grounding=validate(gpath,load_stage_source(record['bundle']))
        if validated_grounding.get('acceptance_standard') and not record.get('reference_acceptance'):
            raise ValueError('Current RUA1 grounding requires its computed engineering acceptance, not just agent ready')
    inspection=record.get('reference_inspection')
    if inspection is not None:
        inspection_path=Path(inspection['path'])
        if record['input_sha256'].get(str(inspection_path))!=inspection['sha256'] or digest(inspection_path)!=inspection['sha256'] or (not pending and json.loads(inspection_path.read_text()).get('reference_trusted') is not True):
            raise ValueError('Published complete-reference inspection is missing or changed')
    acceptance=record.get('reference_acceptance')
    if acceptance:
        from agent_retarget.rua.reference_acceptance import evaluate
        from .stage_source import load as load_stage_source
        apath=Path(acceptance['path']);saved=json.loads(apath.read_text())
        if record['input_sha256'].get(str(apath))!=acceptance['sha256'] or digest(apath)!=acceptance['sha256']:
            raise ValueError('Published engineering acceptance is unbound or changed')
        g=json.loads(Path(record['reference_grounding']['path']).read_text())
        actual=evaluate(load_stage_source(record['bundle']),record['prepared'],
            json.loads(Path(inspection['path']).read_text()),json.loads(Path(g['checkpoint_path']).read_text()),
            json.loads(Path(g['session_path']).read_text())['value']['findings'])
        if actual!=saved or saved.get('accepted') is not True:
            raise ValueError('RUA2 consumption requires the exact measured RUA1 acceptance')
    authority=record.get('reference_authority',{})
    for entry in authority.get('fields',{}).values():
        if entry.get('source_receipt')!=record['source_receipt'] or entry.get('source_receipt_sha256')!=digest(record['source_receipt']) or entry.get('published_read_only') is not True:
            raise ValueError('Published reference provenance or permissions changed')
    protocol=json.loads(Path(record['protocol']).read_text())['config']
    if record.get('control_schedule') is None:
        if record.get('robot_proposal_status') not in ('requires_target_hand_preparation',
                                                       'requires_rua2_target_hand_preparation'):
            raise ValueError('Missing robot proposal must be explicit; no fabricated control schedule')
        return record,None
    proposal=ControlProposal.from_reference(record['prepared'],Path(record['prepared'])/'reference.npz',protocol)
    if proposal.provenance()!=record['control_schedule']:raise ValueError('Published robot compatibility proposal changed')
    return record,proposal



def resolve_reference_input(path, output):
    """RUA2 materializes a missing robot proposal; load() remains read-only."""
    import time
    from .stage_source import load as load_source
    from agent_retarget.rgbd.estimated_sim_source import prepare_robot_proposal
    path,output=Path(path).resolve(),Path(output).resolve();source,proposal=load(path)
    if source.get('pending_kinematic_hand'):
        raise ValueError('Resolve the observed mixed hand in the kinematic retarget stage first')
    if proposal is not None:return path
    started=time.monotonic();adapter=load_source(source['bundle'])
    prepared=prepare_robot_proposal(adapter,output/'target_hand')
    plan=output/'PLAN.json';effective=dict(manifest=source['manifest'],protocol=json.loads(Path(source['protocol']).read_text())['config'])
    if source.get('reference_grounding'):
        effective.update(reference_event_grounding=True,reference_grounding_artifact=source['reference_grounding']['path'])
    write(plan,effective)
    resolved=publish_reference(plan,adapter,prepared,source['observation'],output)
    record=json.loads(resolved.read_text());record.update(rua1_input=str(path),rua1_input_sha256=digest(path))
    record['input_sha256'][str(path)]=digest(path);write(resolved,record)
    write(output/'RESOLUTION.json',dict(stage='retarget',original_input=str(path),original_input_sha256=digest(path),
        resolved_input=str(resolved),resolved_input_sha256=digest(resolved),
        target_hand_preparation=str(output/'target_hand/TARGET_HAND_PREPARATION.json'),
        geometry_rebuilt=False,human_or_object_reference_modified=False,physics_steps=0,wall_s=time.monotonic()-started))
    return resolved


def load(path):
    path = Path(path).resolve(); record = json.loads(path.read_text())
    if record.get('schema') == PROVIDED:
        return _provided(path)
    if record.get('schema') not in (ATTEMPT, EXECUTED):
        from .solution import load as load_solution
        return load_solution(path)
    for name, signature in record['input_sha256'].items():
        if digest(name) != signature:
            raise ValueError('Executed retarget parent changed')
    parent_input=record['upstream_input'] if record['schema']==EXECUTED else record['provided_input']
    required=[parent_input,record['replay_witness']]
    required += [str(Path(record['execution'])/name) for name in
                 ('EXECUTION.json','model.mjb','execution.npz','protocol.json')]
    problem=Path(record['solver_problem'])
    metadata=json.loads((problem/'PROBLEM.json').read_text())
    required += [str(problem/name) for name in ('PROBLEM.json','objective.npz',metadata['schedule_file'])]
    if not set(required)<=set(record['input_sha256']):
        raise ValueError('Actual retarget parent is missing bound source, controls or solver artifacts')
    source, proposal = (load(record['upstream_input']) if record['schema'] == EXECUTED else
                        _provided(record['provided_input']))
    seed = ControlSeed.load(record['execution'], record['replay_witness'])
    protocol_path=Path(proposal.origin)/'protocol.json' if isinstance(proposal,ControlSeed) else Path(source['protocol'])
    protocol = json.loads(protocol_path.read_text())['config']
    seed.require_protocol(protocol)
    seed.bind(proposal.model_path, proposal.initial_state, proposal.integration_dt_s, proposal.control_hold_s)
    if not (np.array_equal(seed.ticks, proposal.ticks) and
            np.array_equal(seed.source_knots, proposal.source_knots) and
            np.array_equal(seed.execution_knots, proposal.execution_knots)):
        raise ValueError('Actual failed execution changed the original source scope/clock')
    if seed.provenance() != record['control_seed']:
        raise ValueError('Actual failed-attempt controls changed')
    return dict(source, execution=record['execution'], replay_witness=record['replay_witness'],
                solver_problem=record['solver_problem'], upstream_executed_controls_available=True), seed


def bind_executed_parent(upstream_input, candidate, output):
    """Bind the actual latest failed RUA2 controls, for either input route.

    The original RUA1 source remains immutable. Each recovery inherits its
    actual failed execution rather than reverting to older upstream controls.
    """
    upstream_input, candidate, output = map(lambda p:Path(p).resolve(), (upstream_input,candidate,output))
    rua1_input=upstream_input
    source, proposal = load(upstream_input)
    if proposal is None:
        normalization=json.loads((candidate/'TARGET_HAND_INPUT.json').read_text())
        resolved=Path(normalization['resolved_input'])
        if normalization.get('rua1_input_sha256')!=digest(rua1_input) or normalization.get('resolved_input_sha256')!=digest(resolved):
            raise ValueError('Executed target-hand input normalization changed')
        upstream_input=resolved;source,proposal=load(resolved)
    execution = candidate/'execution'
    report = json.loads((execution/'EXECUTION.json').read_text())
    if (not report['full_source_coverage'] or not report['independently_replayed']
            or report.get('failure') or report['execution_sha256'] != digest(execution/'execution.npz')):
        raise ValueError('Recovery requires a complete actual independently replayed first attempt')
    output.mkdir(parents=True, exist_ok=False)
    witness = dict(report['replay'], full_source_coverage=True, error=None,
        control_frames=report['control_frames'],
        input_sha256={n:digest(execution/n) for n in ('model.mjb','execution.npz','protocol.json')})
    write(output/'REPLAY_WITNESS.json', witness)
    seed = ControlSeed.load(execution, output/'REPLAY_WITNESS.json')
    problem = candidate/'solver'
    files = [upstream_input,rua1_input, execution/'EXECUTION.json', output/'REPLAY_WITNESS.json']
    files += [execution/n for n in ('model.mjb','execution.npz','protocol.json')]
    if not (problem/'PROBLEM.json').exists():
        # A continued RUA2 inherits the unchanged objective; its own solver
        # directory records that edge rather than copying the full problem.
        receipt=problem/'INHERITED_PROBLEM.json'
        inherited=json.loads(receipt.read_text())
        parent=inherited.get('parent_problem') or source.get('solver_problem')
        if not parent:raise ValueError('Inherited failed execution lacks its actual parent problem')
        problem=Path(parent).resolve()
        metadata=json.loads((problem/'PROBLEM.json').read_text())
        if (inherited.get('parent_problem_sha256')!=digest(problem/'PROBLEM.json')
                or inherited.get('objective_sha256')!=metadata['objective_sha256']
                or inherited.get('all_objectives_and_clocks_preserved') is not True):
            raise ValueError('Failed execution inherited another numerical problem')
        files.append(receipt)
    problem_record = json.loads((problem/'PROBLEM.json').read_text())
    files += [problem/n for n in ('PROBLEM.json','objective.npz',problem_record['schedule_file'])]
    record = dict(schema=EXECUTED, upstream_input=str(upstream_input),rua1_input=str(rua1_input), execution=str(execution),
        solver_problem=str(problem), replay_witness=str(output/'REPLAY_WITNESS.json'),
        control_seed=seed.provenance(), task_success=None, rua1_execution_claimed=False,
        actual_failed_candidate=str(candidate),
        input_sha256={str(p):digest(p) for p in files})
    write(output/'PARENT.json', record)
    load(output/'PARENT.json')
    return output/'PARENT.json'
