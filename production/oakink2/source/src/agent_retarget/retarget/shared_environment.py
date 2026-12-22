"""SPIDER environment adapter: exact frozen model/state, no hidden warmup step."""
def constraint_capacity(model,data,configured,profile='pinned'):
    """Reuse the installed native allocator; never change physical constraints.

    The native default is an optional execution experiment. Its finite size
    table may not cover a large model; retain the original configured capacity
    in that case. Existing per-microstep saturation/replay checks still apply.
    """
    configured=int(configured)
    if profile not in ('pinned','native_default'):
        raise ValueError('Unknown constraint allocation profile')
    if configured<int(data.nefc):raise ValueError('Configured capacity cannot hold the original initial constraints')
    selected=configured;fallback=False
    if profile=='native_default':
        from mujoco_warp._src.io import _default_njmax
        try:selected=int(_default_njmax(model,data))
        except IndexError:fallback=True
        if selected<int(data.nefc):raise ValueError('Native allocator omitted initial physical constraints')
    return selected,dict(profile=profile,configured_capacity=configured,
        initial_constraints=int(data.nefc),allocated_capacity=selected,
        native_size_table_exhausted=fallback,physics_modified=False)


def setup_env(config,*,constraint_capacity_profile='pinned'):
    import mujoco,mujoco_warp as mjw,warp as wp
    from spider.simulators.mjwp import MJWPEnv
    from .execution import restore_integration_state
    model=mujoco.MjModel.from_binary_path(config.shared_model_path)
    if abs(model.opt.timestep-config.sim_dt)>1e-12:raise ValueError('Planner/executor integration mismatch')
    data=restore_integration_state(model,config.shared_initial_state)
    dev=str(config.device);wp.set_device(dev)
    with wp.ScopedDevice(dev):
        gpu_model=mjw.put_model(model)
        # Allocate for live contacts, not every topologically possible pair.
        # The planner checks EVERY microstep and repeats the identical candidate
        # tensor with larger buffers before selection if any capacity is reached.
        # nconmax/nccdmax are per world; put_data multiplies by nworld once.
        capacity=int(config.nconmax_per_env)
        constraints,allocation=constraint_capacity(model,data,config.njmax_per_env,constraint_capacity_profile)
        kwargs=dict(nworld=int(config.num_samples),nconmax=capacity,nccdmax=capacity,njmax=constraints)
        gpu_data=mjw.put_data(model,data,**kwargs);previous=mjw.put_data(model,data,**kwargs)
        from .rigid_bvh import install
        acceleration=install(model,gpu_model,gpu_data)
    environment=MJWPEnv(model_cpu=model,data_cpu=data,model_wp=gpu_model,data_wp=gpu_data,
        data_wp_prev=previous,graph=None,device=dev,num_worlds=int(config.num_samples))
    environment.collision_acceleration=acceleration
    environment.constraint_allocation=allocation
    return environment
