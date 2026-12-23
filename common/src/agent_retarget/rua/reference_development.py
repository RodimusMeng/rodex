"""RSI-only full-array reference repair tasks with private original targets.

Perturbations are copies. Task programs see corrupted references, original hand
observations and local asset geometry, never injection vectors or original
object trajectories. This evaluates reference reconstruction, not dynamics.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.rgbd.visual_evidence import digest, write
from agent_retarget.scene_init.source import source_times, world_from_source, points_to_world
from .experience import load, procedure_tool
from .observe import obj
from .program import Tool, ToolFeedbackError


SCHEMA = 'dex-reference-perturbation-development-v1'


def task_definition(task):
    plan = json.loads(Path(task['task_plan']).read_text())
    config = plan.get('reference_development') or {}
    required = {'schema','source_spec','object_translations_m','procedure_name','position_tolerance_m',
                'rotation_tolerance_rad','program_wall_s'}
    if set(config) != required or config['schema'] != SCHEMA:
        raise ValueError('Reference development needs an explicit private perturbation specification')
    if not isinstance(config['procedure_name'], str) or not config['procedure_name'].strip():
        raise ValueError('A named reference procedure is required')
    for key in ('position_tolerance_m','rotation_tolerance_rad','program_wall_s'):
        if type(config[key]) not in (int,float) or not np.isfinite(config[key]) or config[key] < 0:
            raise ValueError('Fixed finite reference-development budgets and tolerances required')
    if config['program_wall_s'] <= 0:
        raise ValueError('Program budget must be positive')
    if not isinstance(config['object_translations_m'],dict):
        raise ValueError('Translations must preserve original object identities')
    for value in config['object_translations_m'].values():
        shift=np.asarray(value,dtype=float)
        if shift.shape!=(3,) or not np.isfinite(shift).all():
            raise ValueError('Only finite metric translations are supported')
    return plan, config


def validate_reference_tasks(plan):
    # A clean control for every source prevents a universal shift from looking
    # useful by construction. Same source identities remain within one split.
    for split in ('development','validation','test'):
        sources={}
        for task in plan[split]:
            _,config=task_definition(task)
            values=list(config['object_translations_m'].values())
            clean=not values or all(np.all(np.asarray(v)==0) for v in values)
            sources.setdefault(task['source_id'],set()).add('clean' if clean else 'perturbed')
        if any(kinds!={'clean','perturbed'} for kinds in sources.values()):
            raise ValueError('Every reference-development source needs clean and perturbed tasks in its own split')


def reference_arrays(source):
    """Read any source through its explicit metric frame and complete clock."""
    clock=source_times(source.motion).copy()
    transform=world_from_source(source.motion)
    poses=transform[None,None]@np.asarray(source.motion['object_transforms'],dtype=float)
    hands=np.stack([points_to_world(source.motion,source.geometry.get(side+'_joints',
        np.full((len(clock),21,3),np.nan))) for side in ('left','right')],axis=1)
    ids=list(map(str,source.motion['object_ids']))
    if poses.shape!=(len(clock),len(ids),4,4) or not np.isfinite(poses).all():
        raise ValueError('Complete original rigid object trajectories required')
    # Numerical SE(3) validity is an import check, not a reconstruction-error
    # tolerance or a reason to alter supplied GT.
    from agent_retarget.scene_init.source import source_rigid_transforms_valid
    if not source_rigid_transforms_valid(poses):
        raise ValueError('Invalid source object SE(3); diagnose source/frame import without repairing GT')
    if hands.shape!=(len(clock),2,21,3):
        raise ValueError('Original hand observations do not match the reference clock')
    return dict(time_s=clock,object_ids=np.asarray(ids),object_transforms=poses,hand_joints_world_m=hands)


def reference_workbench(working, meshes, *, estimated_pose_tools=False, preserve_initial=True):
    """The same public array tools in development and fresh estimated RUA1 candidates."""
    ids=list(map(str,working['object_ids']))
    # Local mesh geometry has no original world pose or original hand-object offset.
    import trimesh
    assets={}
    for uid,path in meshes.items():
        mesh=trimesh.load(path,force='mesh',process=False)
        vertices=np.asarray(mesh.vertices,dtype=float)
        if not len(vertices) or not np.isfinite(vertices).all():raise ValueError('Invalid original asset geometry')
        assets[uid]=dict(local_bounds_m=[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()],
                         vertex_count=len(vertices))
    context=dict(reference_handle='working_reference',frame_count=len(working['time_s']),
        duration_s=float(working['time_s'][-1]),object_ids=ids,units='metres, seconds',
        coordinates='Frozen source-to-world transform applied consistently to hands and objects',
        asset_geometry=assets,available_tools=['observe_reference','translate_object'],
        goal='Audit and correct the object reference from supplied observations; preserve already-correct inputs.',
        missing_capabilities=['No new depth reconstruction or dynamics acceptance in this development task'])

    def observe_reference(start,stop):
        if type(start) is not int or type(stop) is not int or not 0<=start<stop<=len(working['time_s']) or stop-start>256:
            raise ToolFeedbackError('Read a valid window of at most 256 original frames; the complete clock remains available')
        hands=working['hand_joints_world_m'][start:stop]
        return dict(time_s=working['time_s'][start:stop].tolist(),object_ids=ids,
            object_transforms=working['object_transforms'][start:stop].tolist(),
            hand_joints_world_m=np.where(np.isfinite(hands),hands,None).tolist())

    def translate_object(object_id,translation_m):
        shift=np.asarray(translation_m,dtype=float)
        if object_id not in ids or shift.shape!=(3,) or not np.isfinite(shift).all():
            raise ToolFeedbackError('Provide a known object and a finite 3D metric translation')
        working['object_transforms'][:,ids.index(object_id),:3,3]+=shift
        return dict(reference_handle='working_reference',updated_frames=len(working['time_s']),
                    object_id=object_id,complete_clock_preserved=True)

    tools=[Tool('observe_reference','Read corrupted/current object poses and actual original hand observations. No original object targets or injection answers.',
        observe_reference,obj(dict(start=dict(type='integer'),stop=dict(type='integer'))),dict(type='object')),
        Tool('translate_object','Apply a program-computed translation to all frames of one object; original rotations, time and hand observations remain fixed.',
        translate_object,obj(dict(object_id=dict(enum=ids),translation_m=dict(type='array',minItems=3,maxItems=3,
            items=dict(type='number')))),dict(type='object'))]
    if estimated_pose_tools:
        from .object_pose_correction import apply, reconstruct, set_window
        def reconstruct_observed(object_id,keyframes):
            try:return reconstruct(working,object_id,keyframes,preserve_initial=preserve_initial)
            except ValueError as exc:raise ToolFeedbackError(str(exc)) from None

        def apply_observed(object_id, knots):
            if preserve_initial and knots and (any(knots[0]['translation_world_m'])
                    or any(knots[0]['rotation_vector_world_rad'])):
                raise ToolFeedbackError('Preserve the supplied time-zero anchor; correct later estimates only')
            return apply(working,object_id,knots)

        initial_authority = ('Preserve the supplied time-zero pose exactly.' if preserve_initial else
            'Time zero is a writable estimate. A source-evidenced correction becomes a new initialization '
            'for the required current-version kinematic review before anything is frozen for dynamics.')
        context['time_zero_object_pose_authority'] = initial_authority
        knot=obj(dict(time_s=dict(type='number'),translation_world_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),
            rotation_vector_world_rad=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))))
        tools.append(Tool('correct_object_pose','Apply current-observation-derived rigid pose residual knots to one writable estimated object. Translation is in the declared world frame; axis-angle rotation is about its current body origin. Exact full-clock endpoints required. '+initial_authority+' No hand, asset, calibration, clock, physics or acceptance edit.',
            apply_observed,obj(dict(object_id=dict(enum=ids),knots=dict(type='array',minItems=2,maxItems=128,items=knot))),dict(type='object')))
        context['available_tools'].append('correct_object_pose')
        context['pose_correction_convention']='World-frame translation and rotation-vector residuals about the object origin, interpolated on every original timestamp. Derive values from current measurements; no GT residuals or per-source answer lookup.'
        anchor=obj(dict(time_s=dict(type='number'),T_world_object=dict(type='array',minItems=4,maxItems=4,items=dict(type='array',minItems=4,maxItems=4,items=dict(type='number'))),transition_to_next=dict(enum=['hold','linear','minimum_jerk'])))
        tools.append(Tool('reconstruct_object_trajectory','Replace ONE writable estimated object trajectory using observed absolute world-frame pose anchors and explicit interval laws. A hold needs identical endpoint poses and observed stationarity. Minimum-jerk intervals stop at both anchors; choose them only where the event supports that timing. '+initial_authority+' Preserve the full source clock. Use current original-image/feature evidence and recheck all affected events.',
            reconstruct_observed,obj(dict(object_id=dict(enum=ids),keyframes=dict(type='array',minItems=2,maxItems=128,items=anchor))),dict(type='object')))
        context['available_tools'].append('reconstruct_object_trajectory')
        def set_observed_window(object_id, start_index, T_world_object):
            try:
                return set_window(working, object_id, start_index, T_world_object,
                                  preserve_initial=preserve_initial)
            except ValueError as error:
                raise ToolFeedbackError(str(error)) from None

        transform = anchor['properties']['T_world_object']
        tools.append(Tool('set_object_pose_window', 'Apply a program-computed consecutive SE(3) sequence to one writable world-frame object. Use the exact original start index and at most 256 poses. Outside the selected window all values stay identical. Review the joins. '+initial_authority,
            set_observed_window,obj(dict(object_id=dict(enum=ids),start_index=dict(type='integer',minimum=0),
                T_world_object=dict(type='array',minItems=1,maxItems=256,items=transform))),dict(type='object')))
        context['available_tools'].append('set_object_pose_window')
    context['tool_api']={t.name:dict(description=t.description,arguments=t.arguments,returns=t.returns) for t in tools}
    return context, tools


def execute_reference_task(task, experience, output, *, development=False):
    """Run the actual frozen/candidate procedure and evaluate all original frames."""
    from agent_retarget.retarget.source_bundle import open_provided_source
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();plan,config=task_definition(task)
    source=open_provided_source(config['source_spec'])
    if source.original_source_id != task['source_id']:
        raise ValueError('Task source identity must be the original provider identity')
    original=reference_arrays(source)
    ids=list(map(str,original['object_ids']))
    if not set(config['object_translations_m'])<=set(ids):
        raise ValueError('Perturbation cannot silently add or omit source objects')
    bound={str(Path(task['task_plan']).resolve()):digest(task['task_plan']),
           str(Path(experience).resolve()):digest(experience)}
    for name in ('motion_path','geometry_path','context_path','manifest'):
        path=getattr(source,name,None)
        if path is not None:bound[str(Path(path).resolve())]=digest(path)
    for path in source.meshes.values():bound[str(Path(path).resolve())]=digest(path)
    # Private records are not capabilities: the isolated program has no filesystem API.
    write(output/'PRIVATE_INPUTS.json',dict(input_sha256=bound,source_id=source.original_source_id,
        perturbation=config['object_translations_m'],scope='RSI development fixture; never task-stage context'))
    working={k:v.copy() for k,v in original.items()}
    for uid,shift in config['object_translations_m'].items():
        working['object_transforms'][:,ids.index(uid),:3,3]+=np.asarray(shift)
    inputs=output/'inputs';inputs.mkdir()
    atomic_npz(np.savez_compressed, inputs/'PERTURBED_REFERENCE.npz',**working)
    context,tools=reference_workbench(working,source.meshes)
    write(output/'PUBLIC_CONTEXT.json',context)
    library=load(experience,allow_candidate=development)
    entries=[entry for entry in library['entries'] if entry['role']=='reference']
    chosen=next((entry for entry in entries if entry['name']==config['procedure_name']),None)
    stage=output/'stages/reference/revision_00'
    result=dict(ok=True,value=dict(reference_handle='working_reference'),error=None)
    baseline_identity=chosen is None and library['status']=='released'
    if chosen is None and not baseline_identity:
        result=dict(ok=False,value=None,error='Candidate did not provide the configured reference procedure')
    elif chosen is not None:
        invoke=procedure_tool(entries,context,tools,stage/'experience_calls',wall_s=config['program_wall_s'])
        result=invoke.invoke([],dict(name=config['procedure_name'],arguments={}))
        if result['ok'] and (result.get('value') or {}).get('reference_handle')!='working_reference':
            result=dict(ok=False,value=None,error='Procedure did not deliver the complete working reference handle')
    numeric=np.isfinite(working['object_transforms']).all()
    if any(digest(path)!=signature for path,signature in bound.items()):
        raise ValueError('Private source, task or frozen program changed during development')
    execution=output/'execution';execution.mkdir()
    atomic_npz(np.savez_compressed, execution/'REFERENCE.npz',**working)
    complete=bool(result['ok'] and numeric and working['object_transforms'].shape==original['object_transforms'].shape)
    position=np.linalg.norm(working['object_transforms'][...,:3,3]-original['object_transforms'][...,:3,3],axis=-1)
    a=Rotation.from_matrix(working['object_transforms'][...,:3,:3].reshape(-1,3,3))
    b=Rotation.from_matrix(original['object_transforms'][...,:3,:3].reshape(-1,3,3))
    rotation=(a*b.inv()).magnitude().reshape(position.shape)
    atomic_npz(np.savez_compressed, output/'OBJECT_ERRORS.npz',time_s=original['time_s'],object_ids=original['object_ids'],
                        position_m=position,rotation_rad=rotation)
    passed=bool(complete and position.max()<=config['position_tolerance_m'] and rotation.max()<=config['rotation_tolerance_rad'])
    measured=dict(evaluation_scope='reference_reconstruction_only',physical_valid=None,physical_execution_verified=False,
        reference_reconstruction_valid=passed,object_position_m=float(position.mean()),object_rotation_rad=float(rotation.mean()),
        object_max_position_m=float(position.max()),object_max_rotation_rad=float(rotation.max()),
        source_frames=len(original['time_s']),source_objects=len(ids),source_duration_s=float(original['time_s'][-1]),
        complete_source_coverage=complete,original_source_unchanged=True,baseline_identity=baseline_identity,
        input_sha256=bound)
    write(output/'METRICS.json',measured)
    write(stage/'REFERENCE_DELIVERY.json',dict(kind='reference_development_only',complete=complete,
        reference_sha256=digest(execution/'REFERENCE.npz'),original_source_unchanged=True,
        physical_execution_verified=False,procedure_result=result))
    row=dict(name=task['name'],source_id=task['source_id'],task_kind='reference_improvement',
        returncode=0 if complete else 1,status='reference_reconstruction_verified' if passed else 'reference_reconstruction_failed',
        score=dict(complete=complete,source_consistent=passed,program_ok=bool(result['ok']),artifacts_complete=complete),
        metrics=measured,peer_metrics=None,wall_s=time.monotonic()-started,task_output=str(output),
        task_result=str(output/'RESULT.json'),counts_as_independent_source=False,development=development,
        input_sha256=dict(bound,**{str(p):digest(p) for p in (execution/'REFERENCE.npz',output/'OBJECT_ERRORS.npz',output/'METRICS.json')}))
    write(output/'RESULT.json',row)
    return row


def run_reference_batch(tasks,experience,output,*,development=False):
    """Same RSI batch protocol, using complete numerical references rather than GPU dynamics."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for index,task in enumerate(tasks):
        import re
        label=re.sub(r'[^\w-]+','_',task['name'].strip()).strip('_-')
        folder=output/f'task_{index:03d}_{label[:60]}'
        started=time.monotonic()
        try:
            row=execute_reference_task(task,experience,folder,development=development)
        except Exception as exc:
            row=dict(name=task['name'],source_id=task['source_id'],task_kind='reference_improvement',
                returncode=1,status='reference_development_error',score=dict(complete=False,source_consistent=False,
                program_ok=False,artifacts_complete=False),metrics=None,peer_metrics=None,wall_s=time.monotonic()-started,
                task_output=str(folder),task_result=str(folder/'RESULT.json'),error_type=type(exc).__name__,error=str(exc),
                counts_as_independent_source=False,development=development)
            write(folder/'RESULT.json',row)
        rows.append(row)
        write(output/'BATCH.json',dict(rows=rows,expected=len(tasks),attempted=len(rows),
            source_denominator=len({t['source_id'] for t in tasks}),task_denominator=len(tasks),
            scientific_success_claimed=False,task_kind='reference_improvement'))
    return rows


def repair_estimated_bundle(bundle, entries, procedure_name, output, *, wall_s, preserve_initial=False,
                            source_edit_scope=None):
    """Consume learned reference code before the existing estimated scene/IK build.

    No perturbation generator, original-object target or evaluator is loaded.
    The supplied candidate is fresh and unpublished; its source estimates remain
    untouched. The common RUA1 reference audit and native replay decide delivery.
    """
    import shutil
    from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
    from .experience import fingerprint
    bundle=Path(bundle).resolve();output=Path(output).resolve()
    if (bundle/'scene').exists() or (bundle/'SELECTED_SCENE.json').exists():
        raise ToolFeedbackError('Reference correction needs a fresh candidate before scene or IK preparation')
    adapter=EstimatedSimSource(bundle)  # Existing loader, existing frame/asset authority.
    selected=next((e for e in entries if e['name']==procedure_name and e['role']=='reference' and e['kind']=='procedure'),None)
    if selected is None:
        raise ToolFeedbackError('The selected reference correction is absent from the frozen stage library')
    output.mkdir(parents=True,exist_ok=False)
    before=reference_arrays(adapter)
    working={k:v.copy() for k,v in before.items()}
    preserve_initial = preserve_initial or bool(adapter.record.get('given_original_initialization')
                                                or adapter.record.get('given_initial_state_sha256'))
    context,tools=reference_workbench(working,adapter.meshes,estimated_pose_tools=True,
                                      preserve_initial=preserve_initial)
    world=world_from_source(adapter.motion)
    context['world_from_reference_source']=world.tolist()
    calibration_from_source=adapter.record.get('observation_source_from_reference_source')
    if calibration_from_source is not None:
        context['world_from_calibration_source']=(world@np.linalg.inv(np.asarray(calibration_from_source,float))).tolist()
    context['source_coordinates_immutable']=True
    write(output/'PUBLIC_CONTEXT.json',context)
    shutil.copy2(bundle/'MOTION.npz',output/'INPUT_MOTION.npz')
    result=procedure_tool(entries,context,tools,output/'experience_calls',wall_s=wall_s).invoke(
        [],dict(name=procedure_name,arguments={}))
    value = result.get('value') or {}
    if (not result['ok'] or value.get('reference_handle')!='working_reference'
            or np.array_equal(working['object_transforms'], before['object_transforms'])):
        write(output/'CORRECTION_ERROR.json',dict(program_result=result,output_published=False))
        if not result['ok']:
            raise ToolFeedbackError(f'Reference procedure failed: {str(result.get("error"))[:600]}')
        keys = ', '.join(list(value)[:12]) or 'none'
        raise ToolFeedbackError('Reference arrays were not committed from the procedure result. '
            f'Returned fields: {keys}. Call a mutating tool inside run(context), for example '
            'return set_object_pose_window(object_id, first_source_frame, world_poses). '
            'For measured full-clock anchors use return reconstruct_object_trajectory(object_id, keyframes). '
            'The tool must return reference_handle=working_reference and change the chosen object.')
    if not np.isfinite(working['object_transforms']).all():
        raise ToolFeedbackError('Reference correction produced nonfinite arrays')
    if source_edit_scope is not None:
        affected = np.any(abs(working['object_transforms'] - before['object_transforms']) > 1e-10, axis=(-2,-1))
        admitted = np.zeros_like(affected, dtype=bool)
        ids = list(map(str, before['object_ids']))
        objects = source_edit_scope['object_ids']
        for lo, hi in source_edit_scope['frame_ranges'].values():
            admitted[lo:hi+1, [ids.index(identity) for identity in objects]] = True
        if (outside := np.argwhere(affected & ~admitted)).size:
            frame, column = outside[0]
            write(output/'CORRECTION_ERROR.json', dict(program_result=result, source_edit_scope=source_edit_scope,
                first_outside_scope=dict(frame=int(frame), object_id=ids[column]), output_published=False))
            raise ToolFeedbackError(f'Proposed change to {ids[column]!r} at source frame {frame} falls outside '
                                    'the witnessed repair scope. Restrict the program to the approved window and object, '
                                    'or read the additional source nodes and authorize a new repair plan.')
        working['object_transforms'][~admitted] = before['object_transforms'][~admitted]
    initial_changed = not np.array_equal(working['object_transforms'][0],before['object_transforms'][0])
    if preserve_initial and initial_changed:
        raise ToolFeedbackError('The procedure changed an authoritative time-zero object pose')
    world=world_from_source(adapter.motion)
    delta=working['object_transforms'][...,:3,3]-before['object_transforms'][...,:3,3]
    motion={k:v.copy() for k,v in adapter.motion.items()}
    # Preserve clock, original source frame, rotations, wrists and joint data
    # exactly. Only the explicit program's object translation is introduced.
    motion['object_transforms'][...,:3,3]+=delta@world[:3,:3]
    changed_rotation=np.any(working['object_transforms'][...,:3,:3]!=before['object_transforms'][...,:3,:3],axis=(-2,-1))
    if changed_rotation.any():
        converted=np.einsum('ij,tnjk->tnik',world[:3,:3].T,working['object_transforms'][...,:3,:3])
        motion['object_transforms'][...,:3,:3][changed_rotation]=converted[changed_rotation]
    atomic_npz(np.savez_compressed, output/'REFERENCE.npz',**working)
    atomic_npz(np.savez_compressed, bundle/'MOTION.npz',**motion)
    record=dict(schema='dex-reference-program-correction-v1',procedure_name=procedure_name,
        procedure_sha256=fingerprint(selected),input_motion_sha256=digest(output/'INPUT_MOTION.npz'),
        corrected_motion_sha256=digest(bundle/'MOTION.npz'),reference_sha256=digest(output/'REFERENCE.npz'),
        output_frames=len(working['time_s']),source_duration_s=float(working['time_s'][-1]),
        maximum_translation_m=float(np.linalg.norm(delta,axis=-1).max()),
        initial_object_estimate_changed=initial_changed, initial_object_pose_authoritative=preserve_initial,
        source_estimates_modified=False,clock_rotations_hands_preserved=not bool(changed_rotation.any()),
        clock_and_hands_preserved=True,estimated_object_rotations_corrected=bool(changed_rotation.any()),
        private_evaluation_truth_loaded=False,perturbation_generator_used=False,
        physical_execution_verified=False,downstream_acceptance='Common complete-reference audit and source/geometry publication before native replay')
    record['procedure_feedback']=result.get('value')
    if source_edit_scope is not None:
        record['source_edit_scope'] = source_edit_scope
    receipt=json.loads((bundle/'BUNDLE.json').read_text())
    from agent_retarget.rgbd.native_target_reference import retain_superseded

    if retired:=retain_superseded(receipt,bundle/'MOTION.npz',bundle/'GEOMETRY.npz'):
        record['superseded_native_target_proposal']=retired
    write(output/'CORRECTION.json',record)
    receipt['reference_correction']=dict(record=str(output/'CORRECTION.json'),sha256=digest(output/'CORRECTION.json'))
    receipt['input_sha256'].update({str(bundle/'MOTION.npz'):digest(bundle/'MOTION.npz'),
        str(output/'CORRECTION.json'):digest(output/'CORRECTION.json'),
        str(output/'INPUT_MOTION.npz'):digest(output/'INPUT_MOTION.npz')})
    write(bundle/'BUNDLE.json',receipt)
    return record


def _measure_episode_start(prepared, arrays, given_initial):
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.reference_execution import initial_object_alignment
    from agent_retarget.scene_init.pipeline import restore

    model, data = restore(prepared)
    records = json.loads((prepared/'BINDINGS.json').read_text())
    by_id = {str(row['object_id']):row for row in records}
    if len(by_id) != len(records):
        raise ValueError('Duplicate compiled object identity in episode initialization')
    bindings = [by_id[str(uid)] for uid in arrays['object_ids']]
    for row in bindings:
        if model.body(row['body_id']).name != row['body_name']:
            raise ValueError('The initialization object binding does not identify its compiled body')
    transforms = arrays['object_transforms'][0]
    desired = np.column_stack([transforms[:, :3, 3], Rotation.from_matrix(transforms[:, :3, :3]).as_quat(scalar_first=True)])
    rows = initial_object_alignment(data, bindings, desired)
    from agent_retarget.retarget.execution import restore_integration_state

    channels = {}
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as initial:
        for name in ('source_initial_state', 'settled_state', 'episode_initial_state'):
            if name not in initial:
                continue
            state = data if name == 'episode_initial_state' else restore_integration_state(model, initial[name])
            checks = initial_object_alignment(state, bindings, desired)
            channels[name] = [dict(object_id=item['object_id'], position_error_m=item['position_error_m'],
                                   rotation_error_rad=item['rotation_error_rad'],
                                   position_world_m=item['episode_position_world_m'],
                                   quaternion_world_wxyz=item['episode_quaternion_world_wxyz'])
                              for item in checks]
    receipt = json.loads((prepared/'INITIALIZATION.json').read_text())
    for row in rows:
        row['source_time_s'] = float(arrays['time_s'][0])
        row['recorded_settling'] = receipt.get('object_motion', {}).get(row['object_id'])
    return dict(objects=rows, given_initial_state=bool(given_initial),
                initialization_channels=channels, comparison_basis='bound source.motion first pose in native world',
                episode_origin=receipt.get('source_object_initialization_origin'),
                geometry_settling_before_target_hand=receipt.get('geometry_settling_not_reexecuted'),
                review='Compare on the same source frame the restored object, native hand, calibrated image and actual support. A large change during preparation is a staging discrepancy. For estimated already-held starts, inspect the initial regions, declare their observed ownership and test the attributable source-held initialization. Preserve any given state, and verify sustained support separately.')

def inspect_prelude_objects(adapter, prepared, output):
    """Bind released object data and the installed scene without a hand-contact scan."""
    from agent_retarget.retarget.stage_source import receipt
    from agent_retarget.rua.scene_review import prelude_object_reset_scope
    prepared, output = Path(prepared).resolve(), Path(output)
    source, record = receipt(adapter.bundle)
    if source.name not in ('SOURCE.json','BUNDLE.json'):
        raise ValueError('Object-only intake requires a bound source adapter')
    original = source.name=='SOURCE.json'
    fixed = {str(p):digest(p) for p in (
        source, adapter.motion_path, adapter.geometry_path, adapter.context_path,
        *(prepared/name for name in ('model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json',
                                      'SCENE_MEMBERSHIP.json','INPUT_ADMISSION.json')),
    )}
    scope = prelude_object_reset_scope(prepared, fixed)
    if not scope:
        raise ValueError('Bind the actual object-only scene before publication')
    if output.is_file():
        previous = json.loads(output.read_bytes())
        if previous.get('input_sha256') != fixed or previous.get('scope') != 'prelude_objects':
            raise ToolFeedbackError('Prelude object intake changed')
        return previous
    arrays = reference_arrays(adapter)
    clock = np.asarray(arrays['time_s'])
    ids = list(map(str, arrays['object_ids']))
    if (ids != list(map(str,adapter.motion['object_ids'])) or clock.ndim != 1 or len(clock) < 2
            or clock[0] != 0 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)):
        raise ToolFeedbackError('Prelude object intake has inconsistent source IDs or time')
    initial = _measure_episode_start(prepared, arrays, True)
    initial['review'] = 'Check the source-aligned object state, assembly and actual supporting geometry.'
    result = dict(schema='dex-source-reference-inspection-v1', scope='prelude_objects', input_sha256=fixed,
        source_frames=len(clock),full_source_duration_s=float(clock[-1]),reference_trusted=True,
        reliable_original_fields_reused=original,original_gt_modified=False,
        original_reference_fields=dict(human_reference=original,object_reference=original),
        reasons=[], initial_source_alignment=initial, scene_reset=scope,
        reference_spatial_review_owner='kinematics',robot_ik_or_dynamics_executed=False,
        geometry_acceptance_affected=False)
    write(output,result)
    return result


def inspect_reference_input(adapter,prepared,output):
    """The production audit uses the same source arrays/tools as RSI development."""
    from agent_retarget.scene_init.source_screening import reference_features
    from agent_retarget.retarget.stage_source import receipt
    prepared,output=Path(prepared),Path(output)
    source_file,record=receipt(adapter.bundle)
    files=[source_file,adapter.motion_path,adapter.geometry_path,adapter.context_path,
        prepared/'model.mjb',prepared/'SUPPORTS.json',*adapter.meshes.values()]
    files.extend(prepared/name for name in ('BACKGROUND_BINDINGS.json','ARENA_GROUND.json')
                 if (prepared/name).is_file())
    fixed={str(Path(p).resolve()):digest(p) for p in files}
    initial_files=[prepared/name for name in ('INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json')]
    can_measure_start=all(path.is_file() for path in initial_files)
    original_files=dict(fixed)
    if can_measure_start:
        fixed.update({str(path.resolve()):digest(path) for path in initial_files})
    if output.exists():
        previous=json.loads(output.read_text())
        previous_inputs=previous.get('input_sha256')
        upgrading=(can_measure_start and previous_inputs==original_files and 'initial_source_alignment' not in previous)
        if previous_inputs!=fixed and not upgrading:
            raise ToolFeedbackError('Reference audit identity changed')
        from .reference_acceptance import STANDARD
        if 'spatial_inspection' not in previous or previous.get('acceptance_standard')!=STANDARD:
            raise ToolFeedbackError('Legacy audit predates full-reference spatial checks; use a new reference revision workspace')
        if not upgrading:
            return previous
    arrays=reference_arrays(adapter)
    from agent_retarget.scene_init.source import hand_targets
    for side in adapter.active_hands:
        hand_targets(adapter.motion,adapter.geometry,side)
    if list(map(str,arrays['object_ids']))!=list(map(str,adapter.motion['object_ids'])):
        raise ToolFeedbackError('Reference audit source object axis changed')
    diagnostic=reference_features(adapter.motion,adapter.geometry,adapter.meshes,prepared,adapter.active_hands)
    fields=record.get('reference_authority',{}).get('fields',{})
    original_fields={}
    for name in ('human_reference','object_reference'):
        field=fields.get(name,{})
        if source_file.name=='SOURCE.json' and not field:
            original_fields[name]=True  # Verified original-source adapter.
        elif field.get('origin')=='original_annotations' and field.get('source_read_only') is True:
            path=field.get('source');signature=field.get('sha256')
            original_fields[name]=bool(path and signature and record.get('input_sha256',{}).get(path)==signature and digest(path)==signature)
            if not original_fields[name]:raise ToolFeedbackError('Original reference authority lacks its bound source identity')
        else:original_fields[name]=False
    reliable=all(original_fields.values())
    from .reference_spatial import inspect as inspect_spatial
    spatial = inspect_spatial(adapter, prepared, reliable_source=reliable)
    diagnostic=dict(diagnostic,legacy_diagnostic_reasons=list(diagnostic['reasons']),reasons=list(spatial['reasons']))
    from .reference_acceptance import STANDARD,input_admission
    result=dict(schema='dex-source-reference-inspection-v1',acceptance_standard=STANDARD,input_sha256=fixed,
        complete_source_arrays=True,source_frames=len(arrays['time_s']),full_source_duration_s=float(arrays['time_s'][-1]),
        reference_trusted=input_admission(spatial),
        reliable_original_fields_reused=reliable,original_reference_fields=original_fields,original_gt_modified=False,
        diagnostic_for_rsi=bool(diagnostic['legacy_diagnostic_reasons']),
        anomaly_policy='For reliable original data diagnose import/frame/geometry/detector first; never edit GT to silence the checker',
        robot_ik_or_dynamics_executed=False,geometry_acceptance_affected=False,**diagnostic)
    result.update(import_checks=['Complete elapsed source clock and object axis','Explicit metric source-to-world conversion',
        'Finite proper object SE(3)','Complete active-hand joints, wrists and proper rotations'],
        trust_basis='Complete attributed source arrays and native gross-spatial admission; final RUA1 acceptance also requires current Sharpa and witnessed interaction checks',
        observation_validation='Existing source observations and bound source geometry; this report does not claim an unavailable calibrated reprojection measurement',
        diagnostic_threshold_scope='Existing peer-derived preprocessing heuristics; reliable-source anomalies remain visible RSI evidence, not geometry rejection or permission to modify GT')
    if can_measure_start:
        result['initial_source_alignment']=_measure_episode_start(prepared,arrays,source_file.name=='SOURCE.json' or record.get('given_initial_state') or record.get('given_original_initialization'))
    result['spatial_inspection']=spatial
    result['mixed_field_check_scope']='Legacy contact/support heuristics remain visible diagnostics. They are not universal gates for arbitrary shapes/supports. Read-only estimates are not GT; final acceptance requires the integrated measured scene/kinematic/interaction report.'
    write(output,result);return result
