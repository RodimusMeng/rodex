"""Offline robot-control drafts, physically executed before seed publication.

A generated program may propose robot commands. Model, initial state, object
scope, source clock and protocol come exclusively from the immutable upstream.
A draft is NOT a ControlSeed. The unchanged ControlSeed loader is called only
after complete control execution and independent replay at original thresholds.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import shutil
import time

import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .control_schedule import ControlSchedule
from .control_seed import ControlSeed
from .upstream import load as load_upstream


@dataclass(frozen=True)
class DraftControls(ControlSchedule):
    model_path: Path
    model_sha256: str
    initial_state: np.ndarray
    controls: np.ndarray
    ticks: np.ndarray
    source_knots: np.ndarray
    execution_knots: np.ndarray
    integration_dt_s: float
    control_hold_s: float


def _inputs(upstream_input):
    source, parent = load_upstream(upstream_input)
    protocol_file = (Path(source['execution'])/'protocol.json' if isinstance(parent, ControlSeed)
                     else Path(source['protocol']))
    protocol_record = json.loads(protocol_file.read_text())
    bindings_file = Path(source['prepared'])/'BINDINGS.json'
    bindings = json.loads(bindings_file.read_text())
    assemblies = protocol_record.get('passive_assemblies')
    return source, parent, protocol_file, protocol_record['config'], bindings_file, bindings, assemblies


def _robot_actuators(model, data, bindings, assemblies):
    """Reject object or object-part actuation by body ancestry, not names."""
    import mujoco
    from .execution import assert_passive_objects
    assert_passive_objects(model, data, bindings, assemblies=assemblies)
    objects = {int(b['body_id']) if 'body_id' in b else int(model.jnt_bodyid[b['joint_id']])
               for b in bindings}
    for aid in range(model.nu):
        if model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError('Drafts accept scalar robot joint actuators only')
        joint = int(model.actuator_trnid[aid, 0])
        if model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('Drafts cannot command a free object or ball joint')
        body = int(model.jnt_bodyid[joint])
        while body:
            if body in objects:
                raise ValueError('Drafts cannot actuate an object or its articulated parts')
            body = int(model.body_parentid[body])


def create_draft(upstream_input, controls, output, *, program_evidence=None):
    """Save one full robot-control array produced by a host-bound program.

    ``controls`` is an ndarray, never a model-authored replacement scene or
    object-pose trace. Rejected drafts retain their diagnostic and wall cost.
    No clipping, source resampling, physical execution or score occurs here.
    Returns the immutable DRAFT.json path; rejected input raises after logging.
    """
    import mujoco
    from .execution import restore_integration_state
    upstream_input, output = Path(upstream_input).resolve(), Path(output).resolve()
    if upstream_input.is_relative_to(output):
        raise ValueError('Draft output cannot contain its upstream input')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = dict(schema='dex-robot-control-draft-v1', status='creating',
        upstream_input=str(upstream_input), task_success=None,
        physical_execution_verified=False, control_solution_is_ground_truth=False)
    try:
        source, parent, protocol_file, protocol, bindings_file, bindings, assemblies = _inputs(upstream_input)
        model = mujoco.MjModel.from_binary_path(str(parent.model_path))
        data = restore_integration_state(model, parent.initial_state)
        _robot_actuators(model, data, bindings, assemblies)
        if not isinstance(controls, np.ndarray) or controls.dtype.kind not in 'fi':
            raise TypeError('A numerical ndarray of robot actuator commands is required')
        commands = np.array(controls, dtype=np.float64, copy=True)
        if commands.shape != parent.controls.shape or commands.shape[1] != model.nu:
            raise ValueError('Draft must cover every original control with exactly the robot actuators')
        if not np.isfinite(commands).all():
            raise ValueError('Nonfinite draft controls')
        limited = model.actuator_ctrllimited.astype(bool)
        if (np.any(commands[:, limited] < model.actuator_ctrlrange[limited, 0]-1e-7) or
                np.any(commands[:, limited] > model.actuator_ctrlrange[limited, 1]+1e-7)):
            raise ValueError('Draft exceeds original actuator limits; no hidden clipping')
        evidence = dict(program_evidence or {})
        if any(not isinstance(p, str) or digest(p) != h for p,h in evidence.items()):
            raise ValueError('Draft program evidence changed')
        np.savez_compressed(output/'controls.npz', ctrl=commands)
        files = [upstream_input, protocol_file, bindings_file, parent.model_path,
                 output/'controls.npz']
        receipt.update(status='draft_ready', controls=str(output/'controls.npz'),
            input_sha256={str(p):digest(p) for p in files}, program_evidence=evidence,
            parent_schedule=parent.provenance(), control_frames=len(commands),
            source_duration_s=float(parent.source_knots[-1]-parent.source_knots[0]),
            execution_duration_s=parent.duration_s, speculative_microsteps=0,
            controls_changed=not np.array_equal(commands, parent.controls),
            maximum_control_delta=float(np.max(np.abs(commands-parent.controls), initial=0)),
            model_initial_state_clock_and_protocol_unchanged=True)
    except Exception as exc:
        receipt.update(status='draft_rejected', failure=dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        receipt.update(wall_time_s=time.monotonic()-started, executed_microsteps=0,
                       independent_replay_microsteps=0)
        write(output/'DRAFT.json', receipt)
    return output/'DRAFT.json'


def load_draft(draft_path):
    """Host-only binding; source time and initial state never come from a draft."""
    draft_path = Path(draft_path).resolve()
    record = json.loads(draft_path.read_text())
    if record.get('schema') != 'dex-robot-control-draft-v1' or record.get('status') != 'draft_ready':
        raise ValueError('A prepared robot-control draft is required')
    for p,h in {**record['input_sha256'], **record['program_evidence']}.items():
        if digest(p) != h:
            raise ValueError('Frozen draft input changed')
    source, parent, protocol_file, protocol, bindings_file, bindings, assemblies = _inputs(record['upstream_input'])
    if parent.provenance() != record['parent_schedule']:
        raise ValueError('Original complete control schedule changed')
    required = [record['upstream_input'], str(protocol_file), str(bindings_file),
                str(parent.model_path), record['controls']]
    if not set(required) <= set(record['input_sha256']):
        raise ValueError('Draft is missing bound numerical inputs')
    with np.load(record['controls'], allow_pickle=False) as z:
        if z.files != ['ctrl']:
            raise ValueError('Draft may contain only robot controls')
        controls = np.array(z['ctrl'], copy=True)
    if controls.shape != parent.controls.shape or not np.isfinite(controls).all():
        raise ValueError('Truncated or nonfinite robot control draft')
    controls.flags.writeable = False
    schedule = DraftControls(parent.model_path, parent.model_sha256, parent.initial_state,
        controls, parent.ticks, parent.source_knots, parent.execution_knots,
        parent.integration_dt_s, parent.control_hold_s)
    return record, schedule, protocol, bindings, assemblies


def replay_draft(draft_path, output):
    """Execute the full draft from original initial state, then replay afresh.

    CPU physical work is counted even when the candidate fails. No optimization
    candidate budget is spent here. Only a full physically admissible result
    publishes ``seed_source`` and ``seed_evidence`` for ControlSeed.load.
    """
    import mujoco
    from .archive import checkpoint
    from .execution import ControlExecutor, restore_integration_state, audit_replay
    draft_path, output = Path(draft_path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = dict(schema='dex-draft-control-replay-v1', status='initializing',
        draft=str(draft_path), input_sha256={str(draft_path):digest(draft_path)},
        seed_source=None, seed_evidence=None, task_success=None,
        physical_execution_verified=False, full_source_coverage=False,
        independently_replayed=False, executed_microsteps=0, speculative_microsteps=0,
        independent_replay_microsteps=0, independent_replay_attempted=False,
        original_model_initial_state_clock_and_protocol_retained=True)
    executor = None
    failure = None
    try:
        record, schedule, protocol, bindings, assemblies = load_draft(draft_path)
        receipt['input_sha256'].update(record['input_sha256'])
        receipt['input_sha256'].update(record['program_evidence'])
        shutil.copyfile(schedule.model_path, output/'model.mjb')
        if digest(output/'model.mjb') != schedule.model_sha256:
            raise ValueError('Model changed while preparing draft execution')
        write(output/'protocol.json', dict(config=protocol, object_bindings=bindings,
            passive_assemblies=assemblies, draft_sha256=digest(draft_path),
            source_scope=dict(kind='complete_original_source',
                start_s=float(schedule.source_knots[0]), end_s=float(schedule.source_knots[-1]),
                whole_parent=True, all_objects_preserved=True, source_reset_count=0)))
        model = mujoco.MjModel.from_binary_path(str(output/'model.mjb'))
        data = restore_integration_state(model, schedule.initial_state)
        _robot_actuators(model, data, bindings, assemblies)
        executor = ControlExecutor(model, data)
        try:
            for command, ticks in zip(schedule.controls, schedule.ticks):
                executor.apply(command, int(ticks))
        except Exception as exc:
            failure = dict(type=type(exc).__name__, message=str(exc), phase='draft_execution')
        archive = checkpoint(output/'execution.npz', model, executor, schedule.initial_state, timing=schedule)
        complete = failure is None and len(archive['ctrl']) == len(schedule.controls)
        replay = None
        if complete:
            receipt['independent_replay_attempted'] = True
            try:
                replay = audit_replay(mujoco.MjModel.from_binary_path(str(output/'model.mjb')),
                    schedule.initial_state, archive, bindings, assemblies=assemblies)
                write(output/'contact_observations.json', replay.pop('contact_observations'))
                receipt['independent_replay_microsteps'] = replay['microsteps']
                if not replay['verified']:
                    failure = dict(type='ReplayMismatch', message='Independent replay differs from archived execution',
                                   phase='independent_replay')
            except Exception as exc:
                failure = dict(type=type(exc).__name__, message=str(exc), phase='independent_replay')
                # An interrupted independent replay has unmeasured partial work;
                # never report this missing counter as zero.
                receipt['independent_replay_microsteps'] = None
        # No external change may relabel the completed execution after the
        # draft was loaded. Revalidate source/model/initialization and program
        # evidence without repeating either physical pass.
        load_draft(draft_path)
        valid = bool(complete and replay and replay['verified'] and failure is None and
            all(replay[k] <= protocol['physical_thresholds'][k] for k in
                ('maximum_penetration_m', 'maximum_joint_limit_violation')))
        report = dict(status='executed' if complete and replay and replay['verified'] and failure is None else 'execution_error',
            full_source_coverage=complete, scope_complete=complete, partial_recovery_segment=False,
            independently_replayed=bool(replay and replay['verified']), failure=failure,
            control_frames=len(archive['ctrl']), expected_control_frames=len(schedule.controls),
            executed_microsteps=executor.microsteps, speculative_microsteps=0,
            independent_replay_microsteps=receipt['independent_replay_microsteps'],
            wall_time_s=time.monotonic()-started, replay=replay, physical_valid=valid,
            windows=[], task_success=None, task_metrics_available=False,
            initialization='original_initial_state', model_sha256=digest(output/'model.mjb'),
            execution_sha256=digest(output/'execution.npz'), reference_solution_published=False,
            execution_kind='offline_draft_control_playback', original_spider_search_performed=False)
        write(output/'EXECUTION.json', report)
        receipt.update(status='seed_ready' if valid else 'physical_rejection' if complete and replay and replay['verified'] and failure is None else 'execution_error',
            full_source_coverage=complete, independently_replayed=report['independently_replayed'],
            physical_execution_verified=valid, failure=failure, replay=replay,
            control_frames=len(archive['ctrl']), expected_control_frames=len(schedule.controls),
            executed_microsteps=executor.microsteps, execution_report=str(output/'EXECUTION.json'))
        if valid:
            witness = dict(replay, full_source_coverage=True, error=None,
                control_frames=len(schedule.controls), input_sha256={
                    n:digest(output/n) for n in ('model.mjb','execution.npz','protocol.json')})
            write(output/'REPLAY_WITNESS.json', witness)
            seed = ControlSeed.load(output, output/'REPLAY_WITNESS.json')
            seed.bind(schedule.model_path, schedule.initial_state,
                schedule.integration_dt_s, schedule.control_hold_s)
            seed.require_protocol(protocol)
            if not (np.array_equal(seed.controls, schedule.controls) and
                    np.array_equal(seed.ticks, schedule.ticks) and
                    np.array_equal(seed.source_knots, schedule.source_knots) and
                    np.array_equal(seed.execution_knots, schedule.execution_knots)):
                raise ValueError('Executed seed differs from the declared full draft')
            receipt.update(seed_source=str(output), seed_evidence=str(output/'REPLAY_WITNESS.json'),
                seed_provenance=seed.provenance())
    except Exception as exc:
        receipt.update(status='execution_error', physical_execution_verified=False,
            seed_source=None, seed_evidence=None,
            failure=dict(type=type(exc).__name__, message=str(exc), phase='draft_binding_or_publication'))
        if executor is not None:
            receipt['executed_microsteps'] = executor.microsteps
    finally:
        receipt['wall_time_s'] = time.monotonic()-started
        receipt['failed_microstep_counter_unknown'] = bool(executor is not None and executor.failed_integration_state is not None)
        receipt['actual_physics_microsteps'] = (receipt['executed_microsteps']+receipt['independent_replay_microsteps']
            if receipt['independent_replay_microsteps'] is not None and not receipt['failed_microstep_counter_unknown'] else None)
        receipt['failure_cost_retained'] = True
        write(output/'DRAFT_REPLAY.json', receipt)
    return receipt
