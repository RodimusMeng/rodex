"""Full-source SPIDER optimization initialized by an executed upstream solution.

Providers prepare the frozen model and objective tensors. This module owns
control commitment; neither reference object poses nor speculative states are
installed into the authoritative execution. Final task scoring stays separate.
"""
from copy import copy
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from .control_seed import ControlSeed, digest
from .control_proposal import ControlProposal
from .contracts import validate_protocol


def optimize(config, reference, seed: ControlSeed, protocol, bindings, output,
             *, assemblies=None, world_batch_size=256, candidate_program=None, budget_check=None,
             retarget_conditioning=None):
    if not isinstance(seed, ControlSeed):
        raise TypeError('Retarget optimization requires an independently replayed ControlSeed')
    seed.require_protocol(protocol)
    return _search(config, reference, seed, protocol, bindings, output,
                   assemblies=assemblies, world_batch_size=world_batch_size,
                   candidate_program=candidate_program, budget_check=budget_check,
                   retarget_conditioning=retarget_conditioning)


def construct(config, reference, proposal: ControlProposal, protocol, bindings, output,
              *, assemblies=None, world_batch_size=256, candidate_program=None, retarget_conditioning=None):
    """First physical search from an unexecuted proposal, in RUA1 or RUA2."""
    if not isinstance(proposal, ControlProposal):
        raise TypeError('Reference construction requires an explicit unverified ControlProposal')
    return _search(config, reference, proposal, protocol, bindings, output,
                   assemblies=assemblies, world_batch_size=world_batch_size,
                   candidate_program=candidate_program,retarget_conditioning=retarget_conditioning)


def recover(config, reference, schedule, protocol, bindings, output,
            *, assemblies=None, world_batch_size=256, candidate_program=None):
    from .recovery import RecoverySchedule
    if not isinstance(schedule, RecoverySchedule):
        raise TypeError('Recovery requires a host-replayed physical failure state')
    cfg = copy(config)
    cfg.shared_initial_state = schedule.initial_state.copy()
    remaining = tuple(x[schedule.prefix_controls:] for x in reference)
    return _search(cfg, remaining, schedule, protocol, bindings, output,
        assemblies=assemblies, world_batch_size=world_batch_size, candidate_program=candidate_program)


def _search(config, reference, seed, protocol, bindings, output,
            *, assemblies=None, world_batch_size=256, candidate_program=None, budget_check=None,
            retarget_conditioning=None):
    import mujoco
    import torch
    from .archive import checkpoint
    from .execution import ControlExecutor, assert_passive_objects, audit_replay, restore_integration_state
    from .sampling_integrity import PlanningFailure
    from .spider_backend import make_planner

    validate_protocol(protocol)
    cfg = copy(config)
    seed.bind(cfg.shared_model_path, cfg.shared_initial_state,
              protocol['integration_dt_s'], protocol['control_hold_s'])
    expected = dict(num_samples=protocol['num_samples'], max_num_iterations=protocol['iterations'],
                    sim_dt=protocol['control_hold_s'])
    if any(getattr(cfg, key) != value for key, value in expected.items()):
        raise ValueError('Planner config differs from the frozen search protocol')
    if any(getattr(cfg, key) != value for key, value in protocol['weights'].items()):
        raise ValueError('Planner objective weights differ from the declared protocol')
    if cfg.contact_guidance or cfg.perturb_force or cfg.perturb_torque or cfg.terminate_resample:
        raise ValueError('Hidden object assistance or candidate resampling is forbidden')
    for field, seconds in [('horizon_steps', 'horizon_s'), ('ctrl_steps', 'commit_window_s')]:
        if getattr(cfg, field) != round(protocol[seconds]/seed.control_hold_s):
            raise ValueError('Planner horizon/commit clock differs from protocol')
    if not reference or any(len(x) < len(seed.controls)+cfg.horizon_steps+1 for x in reference):
        raise ValueError('Objective tensors must cover the full source plus planning padding')
    if any(str(x.device) != str(torch.device(cfg.device)) for x in reference):
        raise ValueError('All objective tensors must live on the planner device')
    if [b['object_id'] for b in cfg.rigid_objects] != [b['object_id'] for b in bindings]:
        raise ValueError('Planner omits or reorders object bindings')
    output = Path(output).resolve()
    project = next((path for path in Path(__file__).resolve().parents if (path/'.git').exists()),
                   Path(__file__).resolve().parents[3])
    if not output.is_relative_to(project/'outputs'):
        raise ValueError('New executions must write to this checkout/outputs')
    output.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

    shutil.copyfile(seed.model_path, output/'model.mjb')
    cfg.shared_model_path = str(output/'model.mjb')
    model = mujoco.MjModel.from_binary_path(cfg.shared_model_path)
    data = restore_integration_state(model, seed.initial_state)
    assert_passive_objects(model, data, bindings, assemblies=assemblies)
    if digest(cfg.shared_model_path) != seed.model_sha256:
        raise ValueError('Model changed while copying stage inputs')
    executed_seed = isinstance(seed, ControlSeed)
    continued_seed=hasattr(seed,'prefix_controls')
    write('UPSTREAM_SOLUTION.json' if executed_seed else 'CONTINUATION_INPUT.json' if continued_seed else 'CONTROL_PROPOSAL.json', seed.provenance())
    write('protocol.json', dict(config=protocol, object_bindings=bindings,
        passive_assemblies=assemblies, upstream=seed.provenance(),
        source_scope=dict(kind=('recovery_segment' if getattr(seed,'partial',False) else 'continuation_suffix') if hasattr(seed, 'prefix_controls') else 'complete_parent', start_s=float(seed.source_knots[0]),
            end_s=float(seed.source_knots[-1]), whole_parent=not hasattr(seed, 'prefix_controls'),
            all_objects_preserved=True, source_reset_count=0)))
    executor = ControlExecutor(model, data)
    live_conditioning=None
    if retarget_conditioning is not None:
        from .conditioning import V2LiveGrasp
        live_conditioning=V2LiveGrasp(retarget_conditioning,reference,bindings)
        write('RETARGET_CONDITIONING.json',dict(receipt=str(Path(retarget_conditioning).resolve()),
            sha256=digest(retarget_conditioning),algorithm='stock+v2_conditioning',
            v2_reference_primitive_reused=True,stock_sampling_unchanged=True,
            fixed_physics_and_object_goals=True,live_warmstart_actions=len(live_conditioning.recipe)))
    write('progress.json', dict(status='initializing', control_frames=0))
    np.random.seed(protocol['seed']); random.seed(protocol['seed'])
    torch.manual_seed(protocol['seed']); torch.cuda.manual_seed_all(protocol['seed'])
    started = time.monotonic()
    total_candidate_steps = 0
    window_budget = (protocol['num_samples'] * protocol['iterations'] * cfg.horizon_steps
                     * round(seed.control_hold_s / seed.integration_dt_s))
    windows = []
    failure = None
    try:
        planner, environment = make_planner(cfg, reference, seed.integration_dt_s,
                                            protocol['selection'], world_batch_size=world_batch_size)
        warmstart=getattr(seed,'planning_controls',None)
        if warmstart is None:warmstart=seed.window(0,cfg.horizon_steps)
        if warmstart.shape!=(cfg.horizon_steps,model.nu) or not np.isfinite(warmstart).all():
            raise ValueError('Inherited planning overlap is incompatible with the frozen horizon')
        controls = torch.as_tensor(warmstart, device=cfg.device,
                                   dtype=reference[2].dtype)
        for start in range(0, len(seed.controls), cfg.ctrl_steps):
            if budget_check is not None:
                budget_check()
            if digest(cfg.shared_model_path) != seed.model_sha256:
                raise RuntimeError('Frozen model changed during execution')
            before = time.monotonic()
            live_events=[]
            if live_conditioning is not None:
                controls,live_events=live_conditioning.apply(model,data,seed,start,controls)
            proposal = None
            if candidate_program is not None:
                from .execution import integration_state
                state = integration_state(model, data)
                proposal = candidate_program.begin_window(model, data, cfg, seed,
                    start, controls, windows[-1] if windows else None)
                if not np.array_equal(state, integration_state(model, data)):
                    raise RuntimeError('Candidate program changed authoritative physical state')
            try:
                window = tuple(x[start+1:start+cfg.horizon_steps+1] for x in reference)
                if proposal is None:
                    controls, info = planner(data, controls, window)
                else:
                    controls, info = planner(data, controls, window, proposal=proposal)
            except PlanningFailure as exc:
                total_candidate_steps += exc.speculative_microsteps
                raise
            total_candidate_steps += info['speculative_microsteps']
            if (info['speculative_microsteps'] != window_budget
                    or info['iterations'] != protocol['iterations']
                    or info['scored_candidates'] != protocol['num_samples']):
                raise RuntimeError('Planner did not evaluate the complete frozen per-window search budget')
            predicted = info.pop('predicted_qpos', None)
            if live_events:info['live_object_relative_grasp_proposals']=live_events
            count = min(cfg.ctrl_steps, len(seed.controls)-start)
            # Match the production runner's saturated actuator commitment.
            selected = controls[:count].detach().cpu().numpy().astype(np.float64, copy=True)
            limited = model.actuator_ctrllimited.astype(bool)
            selected[:, limited] = np.clip(selected[:, limited], model.actuator_ctrlrange[limited, 0], model.actuator_ctrlrange[limited, 1])
            for offset, command in enumerate(selected):
                executor.apply(command, int(seed.ticks[start+offset]))
            if predicted is not None:
                actual = np.asarray(executor.rows['qpos'][-count:])
                info['gpu_cpu_max_qpos_difference'] = float(np.max(np.abs(predicted[:count]-actual)))
            windows.append(dict(start_control_step=start, committed_controls=count,
                physics_time_s=float(data.time), source_time_s=float(seed.source_at(data.time)),
                window_wall_s=time.monotonic()-before, **info))
            checkpoint(output/'execution_checkpoint.npz', model, executor, seed.initial_state, timing=seed)
            write('progress.json', dict(status='running', control_frames=len(executor.rows['ctrl']),
                total_control_frames=len(seed.controls), window=windows[-1]))
            # Keep optimized overlap. New horizon tail comes from RUA1's
            # executed solution, not from the kinematic qpos reference.
            tail = torch.as_tensor(seed.window(start+cfg.horizon_steps, count),
                                   device=cfg.device, dtype=controls.dtype)
            controls = torch.cat((controls[count:], tail), dim=0)
    except Exception as exc:
        failure = dict(type=type(exc).__name__, message=str(exc))
    execution = checkpoint(output/'execution.npz', model, executor, seed.initial_state, timing=seed)
    complete = len(execution['ctrl']) == len(seed.controls) and failure is None
    if complete and getattr(seed,'partial',False):
        np.savez_compressed(output/'continuation_warmstart.npz',
            controls=controls.detach().cpu().numpy(),integration_state=execution['final_integration_state'])
    replay = None
    if complete:
        try:
            replay = audit_replay(mujoco.MjModel.from_binary_path(cfg.shared_model_path),
                                  seed.initial_state, execution, bindings, assemblies=assemblies)
            write('contact_observations.json', replay.pop('contact_observations'))
        except Exception as exc:
            failure = dict(type=type(exc).__name__, message=str(exc), phase='independent_replay')
    report = dict(status='executed' if complete and replay and replay['verified'] and failure is None else 'execution_error',
        full_source_coverage=bool(complete and not getattr(seed,'partial',False)),
        scope_complete=bool(complete),partial_recovery_segment=bool(getattr(seed,'partial',False)),
        independently_replayed=bool(replay and replay['verified']),
        failure=failure, control_frames=len(execution['ctrl']), expected_control_frames=len(seed.controls),
        executed_microsteps=executor.microsteps, speculative_microsteps=total_candidate_steps,
        wall_time_s=time.monotonic()-started, windows=windows, replay=replay,
        expected_speculative_microsteps_per_window=window_budget,
        expected_full_source_windows=(len(seed.controls)+cfg.ctrl_steps-1)//cfg.ctrl_steps,
        task_success=None, task_metrics_available=False,
        initialization='actual_replayed_continuation_state' if continued_seed else 'upstream_executed_controls' if executed_seed else 'unverified_control_proposal',
        overlap='retain_optimized_controls',
        tail='upstream_executed_controls_with_terminal_planning_padding' if executed_seed or continued_seed else 'proposal_with_terminal_reference_padding',
        model_sha256=digest(output/'model.mjb'), execution_sha256=digest(output/'execution.npz'),
        upstream_execution_sha256=seed.execution_sha256 if executed_seed or continued_seed else None,
        reference_solution_published=False)
    if live_conditioning is not None:
        report['retarget_conditioning']=dict(algorithm='stock+v2_conditioning',
            receipt_sha256=digest(retarget_conditioning),sampling_and_budget_unchanged=True,
            object_goals_and_initial_state_unchanged=True)
    write('EXECUTION.json', report)
    return report
