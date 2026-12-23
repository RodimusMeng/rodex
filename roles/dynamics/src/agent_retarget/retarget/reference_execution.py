"""Full diagnostic control execution of a RUA reference candidate.

The candidate is not an upstream solution: only robot actuator commands are
committed, passive objects evolve physically, and independent replay follows.
This capability gives RUA actual dynamics feedback before solution publication.
"""
from agent_retarget.storage_pressure import atomic_npz
from agent_retarget.case_phase_timing import timed
from pathlib import Path
from agent_retarget.common import copy_frozen_model_artifact, verified_digest
import fcntl
import json
import shutil
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from .contracts import validate_protocol
from .execution import ControlExecutor, assert_passive_objects, audit_replay, integration_state
from .archive import checkpoint
from .operation_progress import OperationProgress
from .contact_ipc import ArrowContactWriter
from .reference import resample, resample_targets
from agent_retarget.scene_init.pipeline import restore
from agent_retarget.scene_init.source_frame_registration import source_pose_observations
from agent_retarget.rgbd.visual_evidence import digest, write


def replay_binding_scope(parent, raw=None):
    """Validate the tracked target axis and all registered physical bodies."""
    parent = Path(parent)
    if raw is None:
        with np.load(parent/'reference.npz', allow_pickle=False) as values:
            raw = {key: values[key] for key in ('object_ids','object_poses','qpos') if key in values}
    from .source_bundle import inspection_scene_context

    physical, scene = inspection_scene_context(parent, reference=raw)
    return physical[:len(scene['tracked_reference_objects'])], physical


def initial_object_alignment(data, bindings, desired):
    """Measure the restored episode against the registered first-frame body poses."""
    if len(bindings) != len(desired):
        raise ValueError('Compare one first-frame pose for each tracked object identity')
    rows=[]
    body_ids=[binding['body_id'] for binding in bindings]
    observed=source_pose_observations(
        np.column_stack((data.xpos[body_ids],data.xquat[body_ids])),bindings)
    for i, binding in enumerate(bindings):
        offset=observed[i,:3]-desired[i,:3]
        rotation=float(np.clip(abs(np.dot(observed[i,3:],desired[i,3:])),0.,1.))
        rows.append(dict(object_id=binding['object_id'],source_time_s=0.,
            source_position_world_m=desired[i,:3].tolist(),
            episode_position_world_m=observed[i,:3].tolist(),
            episode_quaternion_world_wxyz=observed[i,3:].tolist(),
            position_error_m=float(np.linalg.norm(offset)),
            rotation_error_rad=float(2*np.arccos(rotation)),
            actual_center_linear_velocity_world_mps=(
                data.qvel[binding['dof_address']:binding['dof_address']+3].tolist()
                if binding.get('kind')=='free_component' and 'dof_address' in binding else None)))
    return rows


@timed("dynamics.independent_execution")
def execute(parent, protocol, output, *, operation_contacts=None, diagnostic=False, primary_diagnostic=None):
    parent,output=Path(parent).resolve(),Path(output).resolve()
    validate_protocol(protocol)
    if diagnostic and primary_diagnostic is not None:
        raise ValueError('A full diagnostic must execute its own primary controls.')
    output.mkdir(parents=True,exist_ok=False)
    progress=OperationProgress(output/'PROGRESS.json', 'native_reference_execution')
    progress.transition('prepare_execution', control_frames=0)
    try:
        return _execute(parent, protocol, output, operation_contacts, progress, diagnostic=diagnostic,
                        primary_diagnostic=primary_diagnostic)
    except Exception as exc:
        progress.finish('error', error_type=type(exc).__name__)
        raise


def control_schedule(model, data, raw, bindings, protocol):
    """Derive the exact clamped actuator commands and hold lengths used for primary execution."""
    import mujoco
    q,_,source_clock=resample(model,raw,bindings,protocol['control_hold_s'],0)
    ticks=np.diff(np.ceil((source_clock-1e-10)/model.opt.timestep).astype(int))
    if np.any(ticks<1):raise ValueError('Degenerate control clock')
    if 'position_command_targets' in raw:
        targets = raw['position_command_targets']
        if targets.shape != (len(raw['time_s']), model.nu) or not np.isfinite(targets).all():
            raise ValueError('Invalid explicit position commands for the compiled actuator and source clocks')
        if not np.allclose(targets[0], data.ctrl, rtol=0, atol=1e-9):
            raise ValueError('Explicit first command must preserve the frozen initial control')
        commands = np.column_stack([np.interp(source_clock[1:], raw['time_s'], column)
                                    for column in targets.T]) if model.nu else np.empty((len(ticks), 0))
        command_authority = 'explicit_position_command_targets'
    else:
        joints = np.asarray(model.actuator_trnid[:, 0], dtype=int)
        if (np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT) or
                np.any(model.jnt_type[joints] < 2)):
            raise ValueError('Scalar joint actuator mapping required for position-derived commands')
        commands = q[1:, model.jnt_qposadr[joints]].copy()
        command_authority = 'scalar_joint_position_targets'
    limited=model.actuator_ctrllimited.astype(bool)
    clipped=int(np.count_nonzero((commands[:,limited]<model.actuator_ctrlrange[limited,0])|
                                (commands[:,limited]>model.actuator_ctrlrange[limited,1])))
    excess=np.maximum(np.maximum(model.actuator_ctrlrange[limited,0]-commands[:,limited],
                                commands[:,limited]-model.actuator_ctrlrange[limited,1]),0)
    clipping=dict(raw_changed_values=clipped,maximum_target_excess=float(excess.max(initial=0)),
        values_exceeding_original_joint_tolerance=int(np.count_nonzero(excess>protocol['physical_thresholds']['maximum_joint_limit_violation'])),
        interpretation='Raw count includes floating-point boundary corrections; use magnitude before attributing failure')
    commands[:,limited]=np.clip(commands[:,limited],model.actuator_ctrlrange[limited,0],model.actuator_ctrlrange[limited,1])
    return source_clock,commands,ticks,command_authority,clipping


def _reuse_primary(parent, output, receipt, reference_version, protocol, initial, commands, ticks, timing, dt):
    """Use the exact prior integration archive solely as input to a fresh solver audit."""
    import errno
    import os

    report_path = Path(receipt['path']).resolve(strict=True)
    if report_path.name != 'EXECUTION.json' or verified_digest(report_path) != receipt['sha256']:
        raise ValueError('The full diagnostic receipt changed before independent execution.')
    diagnostic = json.loads(report_path.read_bytes())
    if (diagnostic.get('status') != 'diagnostic_executed'
            or diagnostic.get('scope') != 'full_control_draft_diagnostic'
            or not diagnostic.get('full_source_coverage') or diagnostic.get('failure')
            or diagnostic.get('independently_replayed') is not False
            or diagnostic.get('control_frames') != len(commands)):
        raise ValueError('Only a complete single-pass full diagnostic can supply the primary integration.')
    bound = diagnostic['input_sha256']
    for name in ('execution.npz', 'model.mjb', 'protocol.json'):
        if verified_digest(report_path.parent/name) != bound[name]:
            raise ValueError(f'The diagnostic {name} differs from its sealed receipt.')
    settings = json.loads((report_path.parent/'protocol.json').read_bytes())
    if (settings['reference_sha256'] != reference_version or settings['config'] != protocol
            or bound['model.mjb'] != verified_digest(parent/'model.mjb')):
        raise ValueError('The diagnostic used a different reference, model or physics protocol.')
    archive_path = report_path.parent/'execution.npz'
    with np.load(archive_path, allow_pickle=False) as saved:
        archive = {key: saved[key] for key in saved.files}
    times = timing.source_at(timing.execution_knots[0] + np.cumsum(ticks)*dt)
    if (not np.array_equal(archive['initial_integration_state'], initial)
            or not np.array_equal(archive['ctrl'], commands) or not np.array_equal(archive['ticks'], ticks)
            or not np.array_equal(archive['source_clock_knots_s'], timing.source_knots)
            or not np.array_equal(archive['execution_clock_knots_s'], timing.execution_knots)
            or times.shape != archive['reference_source_time_s'].shape
            or not np.allclose(archive['reference_source_time_s'], times, rtol=0, atol=1e-8)):
        raise ValueError('The diagnostic reset, actuation samples or clock differ from this candidate.')
    destination = output/'execution.npz'
    try:
        os.link(archive_path, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(archive_path, destination)
    if verified_digest(destination) != bound['execution.npz']:
        raise ValueError('The retained primary integration changed during handoff.')
    return archive


def _execute(parent, protocol, output, operation_contacts, progress, *, diagnostic=False, primary_diagnostic=None):
    import mujoco

    model,data=restore(parent)
    if abs(model.opt.timestep-protocol['integration_dt_s'])>1e-12:
        raise ValueError('Frozen model and protocol integration clocks differ')
    with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    bindings,replay_bindings=replay_binding_scope(parent,raw)
    assert_passive_objects(model,data,replay_bindings)
    source_clock,commands,ticks,command_authority,clipping=control_schedule(model,data,raw,bindings,protocol)
    clipped=clipping["raw_changed_values"]
    desired=resample_targets(model,raw,bindings,source_clock,0)
    initial=integration_state(model,data)
    reset_qpos=data.qpos.copy()
    initial_alignment=initial_object_alignment(data,bindings,desired[0])
    start=float(data.time);duration=float(source_clock[-1])
    timing=SimpleNamespace(source_knots=np.array([0.,duration]),execution_knots=np.array([start,start+duration]),
        source_at=lambda t:np.interp(t,[start,start+duration],[0.,duration]))
    copy_frozen_model_artifact(parent/'model.mjb',output/'model.mjb')
    parent_protocol=json.loads((parent/'protocol.json').read_text())
    provided=parent_protocol.get('input_condition')=='provided_human_reference'
    prepared_reference_sha=digest(parent/'reference.npz')
    write(output/'protocol.json',dict(config=protocol,object_bindings=bindings,
        passive_scene_bindings=[row for row in replay_bindings if row not in bindings],
        parent_protocol=parent_protocol,
        source_scope=dict(start_s=0.,end_s=duration,whole_parent=True,source_reset_count=0),
        purpose='RUA full control draft diagnostic' if diagnostic else 'RUA full candidate dynamics feedback',
        initialization='original_source_robot_ik_actuator_targets' if provided else 'estimated_robot_ik_actuator_targets',
        command_authority=command_authority, reference_sha256=prepared_reference_sha,
        downstream_search_budget_consumed=0,physical_candidate_is_published=False))
    began=time.monotonic()
    failure=None
    draft_response = None
    first_limit = None
    if diagnostic:
        from .draft_response import DraftResponse
        draft_response = DraftResponse(model, replay_bindings)
    if primary_diagnostic is not None:
        progress.transition('reuse_primary_integration', total_control_frames=len(commands))
        archive = _reuse_primary(parent, output, primary_diagnostic, prepared_reference_sha, protocol,
                                 initial, commands, ticks, timing, model.opt.timestep)
        primary_steps = int(ticks.sum())
    else:
        prefix = (operation_contacts or {}).get('draft_prefix') if diagnostic else None
        resumed = 0
        if prefix is not None:
            resumed, restored = prefix.restore(model,initial,commands,ticks,source_clock)
            if resumed:
                data = restored
        executor=ControlExecutor(model,data)
        if resumed:
            first_limit = prefix.hydrate(executor,draft_response)
        progress.transition('primary_integration', total_control_frames=len(commands),
                            total_solver_microsteps=int(ticks.sum()), source_duration_s=duration,
                            source_time_s=float(source_clock[resumed]), primary_solver_microsteps=executor.microsteps)
        try:
            for i,(command,n) in enumerate(zip(commands[resumed:],ticks[resumed:]),resumed):
                executor.apply(command,int(n))
                if diagnostic:
                    draft_response.sample(data)
                    if prefix is not None and ((i+1) % prefix.stride == 0 or i+1 == len(commands)):
                        prefix.capture(i+1,executor)
                    if first_limit is None:
                        for field, value in (('maximum_penetration_m', executor.maximum_penetration_m),
                                             ('maximum_joint_limit_violation', executor.maximum_joint_limit_violation)):
                            limit = protocol['physical_thresholds'][field]
                            if value > limit:
                                first_limit = dict(field=field, observed=value, limit=limit,
                                                   source_window_s=source_clock[i:i+2].tolist())
                                break
                if i%100==0:
                    if not diagnostic:
                        checkpoint(output/'execution_checkpoint.npz',model,executor,initial,timing=timing)
                    progress.heartbeat(force=True, control_frames=i+1,
                        source_time_s=float(timing.source_at(data.time)), primary_solver_microsteps=executor.microsteps)
        except Exception as exc:
            failure=dict(type=type(exc).__name__,message=str(exc))
        progress.transition('archive_primary', control_frames=len(executor.rows['ctrl']),
            primary_solver_microsteps=executor.microsteps, source_time_s=float(timing.source_at(data.time)))
        archive=checkpoint(output/'execution.npz',model,executor,initial,timing=timing)
        primary_steps = executor.microsteps
    complete=failure is None and len(archive['ctrl'])==len(commands)
    physical_inputs={name:digest(output/name) for name in ('model.mjb','execution.npz','protocol.json')}
    replay=None
    pair_summary=None
    if complete and not diagnostic:
        progress.transition('independent_replay', independent_control_frames=0,
                            independent_solver_microsteps=0, independent_source_time_s=0.0)
        replay_model=mujoco.MjModel.from_binary_path(str(output/'model.mjb'))
        witness=None
        if operation_contacts is not None:
            from .operation_contacts import ReplayWitness
            witness=ReplayWitness(replay_model,replay_bindings,timing.source_at,
                                  operation_contacts['phases'],operation_contacts['relations'],
                                  motion_limits=operation_contacts.get('motion_limits'))
        def replay_progress(control_frames, microsteps, simulation_time_s):
            progress.heartbeat(independent_control_frames=control_frames,
                independent_solver_microsteps=microsteps,
                independent_source_time_s=float(timing.source_at(simulation_time_s)))

        with ArrowContactWriter(output/'CONTACTS.json',source_times=archive['reference_source_time_s'],
                ticks=archive['ticks'],sim_times=archive['time_s'],
                dependencies={'inputs':physical_inputs.copy(),'runtime_mujoco':mujoco.__version__,
                    'reference_sha256':prepared_reference_sha,'object_ids':[b['object_id'] for b in replay_bindings],
                    'integration_dt_s':protocol['integration_dt_s'],'producer':'independent_native_replay'}) as contacts:
            replay=audit_replay(replay_model,initial,archive,replay_bindings,
                observer=witness.observe if witness else None, progress=replay_progress,
                contact_writer=contacts)
            progress.transition('contact_artifacts', independent_control_frames=len(archive['ctrl']),
                independent_solver_microsteps=replay['microsteps'],
                independent_source_time_s=float(archive['reference_source_time_s'][-1]))
        replay.pop('contact_observations')
        if witness:
            pair_summary=witness.report()
            from .operation_contact_index import write_report
            pair_sha, pair_index = write_report(output/'OPERATION_CONTACTS.json', pair_summary)
    progress.transition('object_metrics')
    # These are public generation-reference residuals, not GT task metrics.
    object_rows=[];d=mujoco.MjData(model)
    draft_poses = []
    for state in archive['qpos']:
        d.qpos[:] = state
        mujoco.mj_kinematics(model, d)
        object_rows.append([d.xpos[b['body_id']].copy() for b in bindings])
        if diagnostic:
            draft_poses.append(np.column_stack((d.xpos[draft_response.bodies], d.xquat[draft_response.bodies])))
    positions=np.asarray(object_rows)
    residual=np.linalg.norm(positions-desired[1:len(positions)+1,:,:3],axis=-1) if len(positions) else np.empty((0,len(bindings)))
    thresholds=protocol['physical_thresholds']
    physical=bool(complete and replay and replay['verified'] and
        replay['maximum_penetration_m']<=thresholds['maximum_penetration_m'] and
        replay['maximum_joint_limit_violation']<=thresholds['maximum_joint_limit_violation'])
    report=dict(status='executed_candidate' if complete else 'execution_error',failure=failure,
        full_source_coverage=complete,source_duration_s=duration,control_frames=len(archive['ctrl']),
        expected_control_frames=len(commands),microsteps=primary_steps,wall_s=time.monotonic()-began,
        independently_replayed=bool(replay and replay['verified']),replay=replay,
        command_authority=command_authority,
        physical_valid=physical,clipped_actuator_target_values=clipped,actuator_clipping=clipping,
        initialization=json.loads((parent/'INITIALIZATION.json').read_text()),
        initial_source_alignment=initial_alignment,
        initial_source_alignment_basis='prepared/reference.npz object_poses at source_time_s[0]; use reference input inspection for independent coarse-source alignment',
        physical_thresholds=thresholds,physics_modified=False,search_budget_modified=False,
        task_success=None,source_intent_verified=False,reference_solution_published=False,
        gate='Full execution is feedback; physics, observation fidelity and intent are required before handoff',
        input_sha256=dict(physical_inputs))
    if complete and not diagnostic:
        report['input_sha256']['CONTACTS.json']=contacts.sealed_sha256()
        report['contact_archive']=dict(file='CONTACTS.json',format='dex.contact-arrow.v1',
            sha256=contacts.sealed_sha256(),endpoints=contacts.count,shards=len(contacts.shards),
            batches=len(contacts.batches),payload_bytes=sum(s['bytes'] for s in contacts.shards),
            manifest_bytes=contacts.path.stat().st_size,producer_digest_readback_bytes=0)
    if pair_summary is not None:
        report['input_sha256']['OPERATION_CONTACTS.json']=pair_sha
        report['operation_phase_index']=pair_index
    report['provided_object_position_error_m' if provided else 'estimated_object_position_error_m']=(
        dict(mean=float(residual.mean()),maximum=float(residual.max()),final=residual[-1].tolist()) if len(residual) else None)
    report['reference_kind']='provided_human_reference' if provided else 'estimated_observation'
    if complete and not diagnostic and 'object_poses' in raw and parent_protocol.get('objects'):
        from .object_surface_metrics import tracking_metrics

        matched_clock = np.r_[0., archive['reference_source_time_s']]
        object_targets = resample_targets(model, raw, bindings, matched_clock, 0)
        scores = tracking_metrics(model, bindings, np.r_[reset_qpos[None], archive['qpos']], object_targets,
                                  matched_clock, parent_protocol['objects'], report['reference_kind'])
        if scores is not None:
            scores['prepared_reference_sha256'] = prepared_reference_sha
            path = output/'OBJECT_SURFACE_METRICS.json'
            write(path, scores)
            report['object_surface_metrics'] = dict(file=path.name, sha256=digest(path))
            report['input_sha256'][path.name] = report['object_surface_metrics']['sha256']
    if primary_diagnostic is not None:
        report.update(primary_diagnostic=primary_diagnostic, new_primary_solver_microsteps=0)
    if diagnostic:
        if complete:
            report['status'] = 'diagnostic_executed'
        report.update(scope='full_control_draft_diagnostic', physical_valid=None,
                      gate='Single integration for debugging. Final independent replay and source acceptance remain separate.')
        response_path = output/'DRAFT_RESPONSE.npz'
        times = archive['reference_source_time_s']
        report['draft_phase_motion'] = draft_response.save(
            response_path, times, draft_poses, (operation_contacts or {}).get('phases', {}),
            desired[1:len(times)+1], bindings)
        report['input_sha256'][response_path.name] = digest(response_path)
        report['first_physical_limit'] = first_limit
        if prefix is not None and complete:
            prefix.seal(output,report)
        elif prefix is not None and prefix.reuse:
            report['reused_diagnostic_prefix'] = prefix.reuse
            report['new_primary_solver_microsteps'] = primary_steps-prefix.reuse['microsteps']
        report['response_sampling'] = 'World pose at each control endpoint. Wrenches use contacts at its last solver step, in world coordinates about the rigid component COM. Other includes movable supports. Offsets use the mounted motion reference; source intent is judged by the owner.'
        report['draft_load_scopes'] = {oid: scope.describe() for oid, scope in draft_response.objects.items()}
        if failure:
            report['failure_source_window_s'] = source_clock[len(times):len(times)+2].tolist()
    progress.transition('sealed_output')
    write(output/'EXECUTION.json',report)
    progress.finish(report['status'])
    return report


def prepare_source_held_start(parent, held_object_ids, output):
    """Build an attributed alternative start for already held, estimated objects."""
    import mujoco
    from agent_retarget.scene_init.bindings import target_poses
    from .execution import restore_integration_state

    parent, output = Path(parent), Path(output)
    previous = json.loads((parent/'protocol.json').read_text())
    if previous.get('input_condition') == 'provided_human_reference' or previous.get('physical_initial_state_unchanged') is False:
        raise ValueError('Use an attributed estimated episode with its original preparation state')
    with np.load(parent/'reference.npz', allow_pickle=False) as data:
        reference = {name:data[name].copy() for name in data.files}
    with np.load(parent/'INITIALIZATION.npz', allow_pickle=False) as data:
        states = {name:data[name].copy() for name in data.files}
    if 'source_initial_state' not in states:
        raise ValueError('No sealed pre-settling source position and velocity were retained')
    tracked, _ = replay_binding_scope(parent, reference)
    model = mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    source = restore_integration_state(model, states['source_initial_state'])
    episode = restore_integration_state(model, states['episode_initial_state'])
    desired = target_poses(model, reference, tracked)[0]
    rows = []
    for identity in held_object_ids:
        matches = [(i, item) for i,item in enumerate(tracked) if item['object_id'] == identity]
        if len(matches) != 1 or matches[0][1]['kind'] != 'free_component':
            raise ValueError('Held-start diagnosis requires a named free tracked object')
        i, item = matches[0]
        a, d = item['qpos_address'], item['dof_address']
        body = item['body_id']
        if (not np.allclose(source.xpos[body], desired[i,:3], atol=1e-8, rtol=0.)
                or abs(np.dot(source.xquat[body], desired[i,3:])) < 1.-1e-8):
            raise ValueError('Pre-settling object state no longer matches its source first-frame pose')
        rows.append(dict(object_id=identity, settled_position_world_m=episode.xpos[body].tolist(),
                         source_position_world_m=source.xpos[body].tolist()))
        episode.qpos[a:a+7] = source.qpos[a:a+7]
        episode.qvel[d:d+6] = source.qvel[d:d+6]
        episode.qacc_warmstart[d:d+6] = 0.
        reference['qpos'][0,a:a+7] = episode.qpos[a:a+7]
        reference['qvel'][0,d:d+6] = episode.qvel[d:d+6]
    mujoco.mj_forward(model,episode)
    states['episode_initial_state'] = integration_state(model,episode)
    shutil.copytree(parent,output,copy_function=copy_frozen_model_artifact)
    atomic_npz(np.savez_compressed, output/'reference.npz', **reference)
    atomic_npz(np.savez_compressed, output/'INITIALIZATION.npz', **states)
    previous.update(reference_sha256=digest(output/'reference.npz'),
                    initialization_sha256=digest(output/'INITIALIZATION.npz'))
    write(output/'protocol.json',previous)
    report = json.loads((parent/'INITIALIZATION.json').read_text())
    report.update(initialization_sha256=digest(output/'INITIALIZATION.npz'), alternative_source_held_start=rows,
                  original_initialization_sha256=digest(parent/'INITIALIZATION.npz'),
                  episode_state_resets_after_start=0)
    write(output/'INITIALIZATION.json',report)
    return output


def diagnose_preview(preview, protocol, output, *, active_hands, held_start_object_ids=()):
    """Run or reuse a physical diagnostic of one sealed native preview."""
    import hashlib
    import mujoco
    from .hand_model import verify_object_contact_paths

    preview = Path(preview).resolve()
    seal = json.loads(preview.read_text())
    parent = Path(seal['prepared']).resolve()
    inputs = {name: digest(parent/name) for name in
              ('model.mjb', 'reference.npz', 'INITIALIZATION.npz', 'BINDINGS.json')}
    for name in ('protocol.json','ASSETS.json','BACKGROUND_BINDINGS.json','RECONSTRUCTED_BACKGROUND.json'):
        if (parent/name).is_file():
            inputs[name] = digest(parent/name)
    if any(inputs[name] != seal['output_sha256'].get(str(parent/name)) for name in
           ('model.mjb', 'reference.npz', 'INITIALIZATION.npz')):
        raise ValueError('Replay preview does not bind the actual native model, reference and initialization')
    if any(digest(path) != expected for path, expected in seal['output_sha256'].items()):
        raise ValueError('Native preview changed before the independent diagnostic')
    binding = {'inputs': inputs, 'protocol': protocol, 'active_hands': list(active_hands)}
    if held_start_object_ids:
        binding['held_start_object_ids'] = sorted(set(held_start_object_ids))
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    folder = Path(output).resolve()/key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = folder/'DIAGNOSTIC_SUMMARY.json'
        if result.is_file():
            saved = json.loads(result.read_text())
            execution_path = Path(saved['execution_receipt'])
            if saved['binding'] != binding or digest(execution_path) != saved['execution_sha256']:
                raise ValueError('Cached independent replay no longer matches its bound candidate')
            return saved
        model = mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        tracked, _ = replay_binding_scope(parent)
        verify_object_contact_paths(model, tracked, active_hands)
        attempt = Path(tempfile.mkdtemp(prefix='attempt_', dir=folder))
        if held_start_object_ids:
            parent = prepare_source_held_start(parent, binding['held_start_object_ids'], attempt/'prepared')
        execution = execute(parent, protocol, attempt/'execution')
        path = attempt/'execution/EXECUTION.json'
        replay = execution.get('replay') or {}
        summary = dict(binding=binding, preview=str(preview), execution_receipt=str(path),
                       execution_sha256=digest(path), full_source_coverage=execution['full_source_coverage'],
                       independently_replayed=execution['independently_replayed'],
                       physical_valid=execution['physical_valid'], control_frames=execution['control_frames'],
                       microsteps=execution['microsteps'], failure=execution['failure'],
                       maximum_penetration_m=replay.get('maximum_penetration_m'),
                       initial_source_alignment=execution['initial_source_alignment'],
                       object_residual=execution.get('estimated_object_position_error_m'),
                       source_intent_verified=False, formal_delivery=False, model_calls=0)
        write(result, summary)
        return summary
