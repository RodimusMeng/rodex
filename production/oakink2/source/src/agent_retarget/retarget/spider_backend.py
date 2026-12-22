"""Pinned SPIDER sampling; integrate microsteps and commit controls separately.

Best selection is borrowed as a design from sampling_fast, but does not install
its GPU state snapshots. A normal top-level CUDA graph holds the fixed native
microsteps of one control hold, including every passive mechanism operation.
Capacity peaks are latched after each microstep and read at the hold boundary,
as in the production non-graph backend. A saturated chunk is discarded in full
and rerun with the identical candidates before any score enters selection.
Normal graphs support native allocation nodes; CUDA conditional bodies do not.
"""
import numpy as np
import os
import warp as wp


@wp.kernel
def _capacity_peaks(nacon:wp.array[int],ncollision:wp.array[int],nefc:wp.array[int],peaks:wp.array[int]):
    i=wp.tid()
    wp.atomic_max(peaks,2,nefc[i])
    if i==0:
        wp.atomic_max(peaks,0,nacon[0])
        wp.atomic_max(peaks,1,ncollision[0])


def make_planner(config, reference, integration_dt, selection='best', *, world_batch_size=256,
                 iteration_observer=None,capacity_profile='pinned'):
    from copy import copy
    import torch
    import warp as wp
    import mujoco_warp as mjw
    import spider.simulators.mjwp as sim
    from spider.optimizers.sampling import make_rollout_fn, sample_ctrls
    from agent_retarget import n_object_solver as objective
    from agent_retarget.state_bridge import sync_committed
    if selection not in ('best', 'mean'): raise ValueError('Unknown SPIDER selection')
    if capacity_profile not in ('pinned','native_default'):raise ValueError('Unknown constraint allocation profile')
    execution_backend=os.environ.get('DEX_RUA_SPECULATIVE_BACKEND','warp')
    if execution_backend not in ('warp','cpu_native'):raise ValueError('Unknown host speculative execution backend')
    if capacity_profile!='pinned':config=copy(config)
    if config.terminate_resample:raise ValueError('Candidate microbatches require the frozen no-resampling protocol')
    if world_batch_size<1:raise ValueError('Positive parallel world capacity required')
    parallel=min(int(config.num_samples),int(world_batch_size))
    while config.num_samples % parallel:parallel-=1
    env_config=copy(config);env_config.num_samples=parallel
    ratio = config.sim_dt / integration_dt
    ticks = int(round(ratio))
    if ticks < 1 or not np.isclose(ratio, ticks, atol=1e-10): raise ValueError('Control hold must be an integer number of integration steps')
    # Compute noise/horizon on the control clock, create dynamics on micro-clock.
    control_dt = config.sim_dt
    from .shared_environment import setup_env
    from agent_retarget.scene_init.warp_mechanisms import WarpMechanismRuntime
    env=None;mechanism=None;peaks=None;hold_graph=None;allocation_replays=0;resource_replay_steps=0;attempted_microsteps=0
    initial_capacity_record=None
    class CapacityExhausted(RuntimeError):
        pass
    def build():
        nonlocal env,mechanism,peaks,hold_graph,initial_capacity_record
        env_config.sim_dt=integration_dt
        env_config.nconmax_per_env=config.nconmax_per_env
        env_config.njmax_per_env=config.njmax_per_env
        try: replacement=setup_env(env_config,
            constraint_capacity_profile=capacity_profile if initial_capacity_record is None else 'pinned')
        finally: env_config.sim_dt=control_dt
        if initial_capacity_record is None:
            initial_capacity_record=dict(replacement.constraint_allocation)
            if capacity_profile!='pinned':config.njmax_per_env=int(replacement.data_wp.njmax)
        if env is None:env=replacement
        else:env.__dict__.update(replacement.__dict__)
        mechanism=WarpMechanismRuntime(env.model_cpu,env.device)
        if execution_backend=='cpu_native':return
        with wp.ScopedDevice(env.device):
            peaks=wp.zeros(3,dtype=int)
            with wp.ScopedCapture() as capture:
                for _ in range(ticks):
                    mechanism(env.data_wp)
                    mjw.step(env.model_wp,env.data_wp)
                    wp.launch(_capacity_peaks,dim=env.num_worlds,
                        inputs=[env.data_wp.nacon,env.data_wp.ncollision,env.data_wp.nefc,peaks])
        hold_graph=capture.graph
        # Warp Graph retains CUDA modules, not these pre-capture arrays. The
        # old local mechanism object could die at build() return. Keep both
        # closure and environment ownership until the graph is retired.
        env.native_control_hold_graph=hold_graph
        env.passive_mechanism_owner=mechanism
        env.native_control_hold_buffers=(peaks,)
    # Initialize, copy and consume zero-copy arrays on one explicit stream.
    # The same native control-hold graph is used for every source. No fallback
    # changes physics or the candidate population based on an outcome.
    planner_stream=torch.cuda.Stream(device=config.device)
    planner_stream.wait_stream(torch.cuda.current_stream(config.device))
    with torch.cuda.stream(planner_stream):
        with wp.ScopedStream(wp.stream_from_torch(planner_stream)):
            build()
    cpu_rollout=None
    if execution_backend=='cpu_native':
        from .native_cpu_rollout import NativeCpuRollout
        cpu_rollout=NativeCpuRollout(env_config,env,ticks,objective)
        env.native_cpu_rollout_owner=cpu_rollout
    mask = torch.as_tensor(env.model_cpu.actuator_ctrllimited.astype(bool), device=config.device)
    low = torch.as_tensor(env.model_cpu.actuator_ctrlrange[:, 0], device=config.device, dtype=torch.float32)
    high = torch.as_tensor(env.model_cpu.actuator_ctrlrange[:, 1], device=config.device, dtype=torch.float32)
    def step(cfg, world, command):
        nonlocal attempted_microsteps
        # Scoring and execution see the same saturated robot controls.
        command = torch.where(mask, command.clamp(low, high), command)
        wp.copy(world.data_wp.ctrl, wp.from_torch(command.to(torch.float32).contiguous()))
        wp.capture_launch(hold_graph)
        attempted_microsteps+=ticks
        contact_peak,pair_peak,constraint_peak=map(int,peaks.numpy())
        if max(contact_peak,pair_peak)>=world.data_wp.naconmax or constraint_peak>=world.data_wp.njmax:
            raise CapacityExhausted('Native GPU capacity reached; same candidate tensor must be replayed')
    def prediction_trace(cfg, world):
        trace=torch.cat((wp.to_torch(world.data_wp.qpos),wp.to_torch(world.data_wp.qvel),
            wp.to_torch(world.data_wp.time).reshape(-1,1)),dim=1).clone()
        saturated=(wp.to_torch(world.data_wp.nefc)>=world.data_wp.njmax)
        saturated|=(wp.to_torch(world.data_wp.nacon).max()>=world.data_wp.naconmax)
        saturated|=(wp.to_torch(world.data_wp.ncollision).max()>=world.data_wp.naconmax)
        # Capacity exhaustion invalidates the physical candidate, even if qpos is finite.
        return torch.where(saturated.reshape(-1,1),torch.full_like(trace,float('nan')),trace)
    def save_state(world):
        result=sim.save_state(world)
        wp.copy(world.data_wp_prev.eq_active,world.data_wp.eq_active)
        return result
    def load_state(world,state):
        result=sim.load_state(world,state)
        wp.copy(world.data_wp.eq_active,world.data_wp_prev.eq_active)
        return result
    def copy_sample_state(cfg,world,source,destination):
        result=sim.copy_sample_state(cfg,world,source,destination)
        active=wp.to_torch(world.data_wp.eq_active)
        active[destination]=active[source].clone()
        return result
    rollout = make_rollout_fn(step, save_state, load_state, objective.get_reward,
        objective.get_terminal_reward, objective.get_terminate, prediction_trace,
        sim.save_env_params, sim.load_env_params, copy_sample_state)
    from .sampling_integrity import PlanningFailure,valid_candidates,selection as choose
    def evaluate_candidates(data,candidates,window):
        nonlocal allocation_replays,resource_replay_steps,attempted_microsteps,hold_graph
        rewards=[];traces=[]
        for start in range(0,len(candidates),parallel):
            if cpu_rollout is not None:
                reward,forecast=cpu_rollout.evaluate(data,candidates[start:start+parallel],window)
                rewards.append(reward);traces.append(forecast['trace'])
                continue
            # Restore the complete authoritative integration inputs, not just
            # the upstream rollout's partial derived-state snapshot.
            sync_committed(env,data)
            chunk=candidates[start:start+parallel]
            while True:
                peaks.zero_()
                attempted_microsteps=0
                try:_,reward,_,forecast=rollout(env_config,env,chunk,window,{})
                except CapacityExhausted:pass
                contact_peak,pair_peak,constraint_peak=map(int,peaks.numpy())
                contact_limit=env.data_wp.naconmax;constraint_limit=env.data_wp.njmax
                if max(contact_peak,pair_peak)<contact_limit and constraint_peak<constraint_limit:break
                # No score from truncated physics is consumed, and no random
                # sample is redrawn. Growth is a resource reconnect, not repair.
                old=(int(config.nconmax_per_env),int(config.njmax_per_env))
                if max(contact_peak,pair_peak)>=contact_limit:
                    config.nconmax_per_env=max(old[0]*2,int(np.ceil(max(contact_peak,pair_peak)*1.25/parallel))+1)
                if constraint_peak>=constraint_limit:
                    config.njmax_per_env=max(old[1]*2,int(np.ceil(constraint_peak*1.25))+1)
                allocation_replays+=1
                resource_replay_steps+=parallel*attempted_microsteps
                print(dict(event='gpu_capacity_reconnect',old=old,
                    new=(config.nconmax_per_env,config.njmax_per_env),
                    peaks=(contact_peak,pair_peak,constraint_peak),same_candidates=True),flush=True)
                wp.synchronize()
                # Keep the environment identity returned to the runner. Retire
                # the old graph before releasing arrays captured by its nodes.
                graph_to_retire=env.__dict__.get('native_control_hold_graph')
                env.native_control_hold_graph=None
                hold_graph=None
                del graph_to_retire
                env.__dict__.clear()
                import gc
                gc.collect()
                build();sync_committed(env,data)
            rewards.append(reward);traces.append(forecast['trace'])
        return torch.cat(rewards),dict(trace=torch.cat(traces))
    def plan_impl(data, controls, window, proposal=None):
        sync_committed(env, data)
        total_steps = 0
        for iteration in range(config.max_num_iterations):
            sampling = dict(global_noise_scale=config.beta_traj ** iteration)
            # Draw the complete original population once. Physics microbatches
            # only bound storage; ranking/softmax still see all N candidates.
            candidates = sample_ctrls(config, controls, sampling)
            if proposal is not None:
                candidates = proposal.sample(config, controls, candidates, sampling, iteration)
            candidates = torch.where(mask, candidates.clamp(low, high), candidates)
            if iteration_observer is not None:
                iteration_observer('sampled', iteration, dict(center=controls, candidates=candidates))
            reward,forecast=evaluate_candidates(data,candidates,window)
            valid=valid_candidates(candidates,reward,forecast['trace'],clock_column=-1,hold_s=control_dt)
            if iteration_observer is not None:
                iteration_observer('scored', iteration, dict(reward=reward, valid=valid, trace=forecast['trace']))
            if proposal is not None:
                proposal.observe(reward, valid)
            total=config.num_samples*config.horizon_steps*ticks*(iteration+1)
            try:
                final_best=selection=='best' and iteration==config.max_num_iterations-1
                controls,index=choose(candidates,reward,valid,config.temperature,best=final_best)
            except PlanningFailure as exc:
                raise PlanningFailure(str(exc),speculative_microsteps=total,iterations=iteration+1) from exc
            if iteration_observer is not None:
                iteration_observer('selected', iteration, dict(controls=controls))
            info=dict(selection='best' if final_best else 'mean',reward=float(reward[valid].max().item()),
                invalid_candidate_count=int((~valid).sum().item()),valid_candidate_count=int(valid.sum().item()),
                complete_speculative_states_and_clock_checked=True,
                capacity_replays=allocation_replays,
                resource_replay_microsteps=resource_replay_steps,
                parallel_worlds=parallel,scored_candidates=int(config.num_samples),
                physics_execution=('native_mujoco_cpu_threadpool' if cpu_rollout else 'native_mujoco_warp_static_control_hold_graph'),
                speculative_backend=execution_backend,
                native_cpu_threads=cpu_rollout.threads if cpu_rollout else None,
                capacity_profile=capacity_profile,
                contact_capacity_per_world=int(config.nconmax_per_env),
                constraint_capacity_per_world=int(config.njmax_per_env))
            if final_best:
                info.update(best_index=index,reward=float(reward[index].item()),
                    predicted_qpos=forecast['trace'][index,:config.ctrl_steps,:env.model_cpu.nq].detach().cpu().numpy().copy())
            total_steps += config.num_samples * config.horizon_steps * ticks
        if proposal is not None:
            info['candidate_program'] = proposal.report()
        return controls, dict(**info, speculative_microsteps=total_steps, iterations=config.max_num_iterations)
    def plan(data,controls,window,*,proposal=None):
        caller=torch.cuda.current_stream(config.device)
        planner_stream.wait_stream(caller)
        with torch.cuda.stream(planner_stream):
            with wp.ScopedStream(wp.stream_from_torch(planner_stream)):
                result=plan_impl(data,controls,window,proposal)
        caller.wait_stream(planner_stream)
        return result
    def evaluate_frozen_candidates(data,candidates,window):
        """Read-only candidate-equivalence probe; never commits robot controls."""
        if len(candidates)!=config.num_samples:raise ValueError('Complete candidate population required')
        caller=torch.cuda.current_stream(config.device)
        planner_stream.wait_stream(caller)
        with torch.cuda.stream(planner_stream):
            with wp.ScopedStream(wp.stream_from_torch(planner_stream)):
                sync_committed(env,data)
                result=evaluate_candidates(data,candidates,window)
        caller.wait_stream(planner_stream)
        return result
    plan.evaluate_candidates=evaluate_frozen_candidates
    plan.initial_capacity_record=initial_capacity_record
    return plan, env
