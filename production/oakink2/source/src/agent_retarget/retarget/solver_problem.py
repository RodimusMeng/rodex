"""Assemble the production SPIDER objective from explicit frozen inputs.

Shared by RUA1 construction and RUA2 optimization. No dataset loader, teacher
answer, success oracle, scene repair heuristic or implicit asset lookup lives
here. The host supplies source estimates and any permitted distance targets.
"""
from pathlib import Path
import json
import numpy as np

from .contracts import validate_protocol
from .control_seed import digest
from .control_proposal import ControlProposal
from .reference import resample, resample_targets, human_surface_distances
from agent_retarget.rgbd.visual_evidence import write


def _configuration(model, model_path, initial, protocol, bindings, ids, *, device, robot_type, embodiment_type):
    from spider.config import Config, compute_steps, compute_noise_schedule
    from agent_retarget.n_object_solver import bind_model
    from .execution import integration_state, assert_passive_objects
    p = protocol
    if abs(model.opt.timestep-p['integration_dt_s']) > 1e-12:
        raise ValueError('Solver cannot change prepared physics')
    cfg = Config(model_path=str(model_path), device=device,
        robot_type=robot_type, embodiment_type=embodiment_type,
        sim_dt=p['control_hold_s'], ref_dt=.01, horizon=p['horizon_s'],
        ctrl_dt=p['commit_window_s'], knot_dt=p['knot_dt_s'],
        num_samples=p['num_samples'], max_num_iterations=p['iterations'], num_dr=1, num_dyn=1,
        contact_guidance=False, perturb_force=0., perturb_torque=0., contact_rew_scale=0.,
        terminate_resample=False, use_torch_compile=False, trace_site_ids=[],
        num_trace_uniform_samples=0, num_trace_topk_samples=0,
        show_viewer=False, save_video=False, save_info=False, save_config=False,
        sanity_check_seconds=0., nconmax_per_env=1024, njmax_per_env=2000, **p['weights'])
    mapping = {b['object_id']: b for b in bindings}
    if set(ids) != set(mapping):
        raise ValueError('Objective must include every bound object')
    ordered = bind_model(cfg, model, ids, [mapping[oid] for oid in ids])
    compute_steps(cfg); compute_noise_schedule(cfg)
    cfg.env_params_list = [[{}] for _ in range(cfg.max_num_iterations)]
    assert_passive_objects(model, initial, bindings)
    cfg.shared_model_path = str(model_path)
    cfg.shared_initial_state = integration_state(model, initial)
    cfg.nconmax_per_env = max(1024, int(initial.ncon)*4+256)
    cfg.njmax_per_env = max(2000, int(initial.nefc)*4+512)
    return cfg, ordered


def prepare(parent, protocol, output, *, device, robot_type, embodiment_type,
            reference_path=None, asset_root=None, source_sample=None, object_conditioning=None,
            control_seed=None, reference_conditioning=None):
    import mujoco
    import torch
    import trimesh
    from spider.config import Config, compute_steps, compute_noise_schedule
    from agent_retarget.n_object_solver import bind_model
    from agent_retarget.scene_init.pipeline import restore
    from .execution import integration_state, assert_passive_objects
    from .objectives import GeometryObjective

    validate_protocol(protocol)
    p = dict(protocol)
    parent, output = Path(parent).resolve(), Path(output).resolve()
    conditioning=None
    if reference_conditioning is not None:
        from .conditioning import load_robot_reference
        conditioning=load_robot_reference(reference_conditioning,parent=parent)
        conditioned_path=Path(conditioning['reference_path']).resolve()
        if reference_path is not None and Path(reference_path).resolve()!=conditioned_path:
            raise ValueError('Explicit reference differs from the registered robot conditioning')
        reference_path=conditioned_path
    reference_path = Path(reference_path).resolve() if reference_path else parent / 'reference.npz'
    source = json.loads((parent / 'protocol.json').read_text())
    for filename, field in [('model.mjb', 'physical_model_sha256'),
                            ('INITIALIZATION.npz', 'initialization_sha256')]:
        if digest(parent / filename) != source[field]:
            raise ValueError('Prepared model or initialization changed')
    if reference_path == parent / 'reference.npz' and digest(reference_path) != source['reference_sha256']:
        raise ValueError('Prepared reference changed')
    with np.load(reference_path, allow_pickle=False) as z:
        raw = {k: z[k].copy() for k in z.files}
    model, data = restore(parent)
    if abs(model.opt.timestep - p['integration_dt_s']) > 1e-12:
        raise ValueError('Solver cannot change prepared physics')
    all_bindings = json.loads((parent / 'BINDINGS.json').read_text())
    ids = list(map(str, raw['object_ids']))
    if set(ids) != {b['object_id'] for b in all_bindings}:
        raise ValueError('Objective must include every prepared tracked object')
    mapping = {b['object_id']: b for b in all_bindings}
    if not np.isfinite(raw['qpos']).all() or not np.isfinite(raw['qvel']).all():
        raise ValueError('Nonfinite reference')
    cfg, bindings = _configuration(model, parent/'model.mjb', data, p, all_bindings, ids,
        device=device, robot_type=robot_type, embodiment_type=embodiment_type)
    timing = None
    if control_seed is not None:
        from .control_seed import ControlSeed
        from .timing import ReferenceTiming
        if not isinstance(control_seed, ControlSeed):
            raise TypeError('An independently replayed ControlSeed is required')
        control_seed.bind(cfg.shared_model_path, cfg.shared_initial_state,
                          p['integration_dt_s'], p['control_hold_s'])
        control_seed.require_protocol(p)
        if not np.allclose(control_seed.source_knots[[0, -1]], raw['time_s'][[0, -1]], atol=1e-7, rtol=0):
            raise ValueError('Upstream controls and target reference cover different source intervals')
        # resample operates on elapsed episode time; the seed retains absolute
        # execution time for physical restoration and committed-clock mapping.
        timing = ReferenceTiming(control_seed.source_knots,
                                 control_seed.execution_knots - control_seed.execution_knots[0])
    cfg.nconmax_per_env = max(1024, int(data.ncon) * 4 + 256)
    cfg.njmax_per_env = max(2000, int(data.nefc) * 4 + 512)
    padding = cfg.horizon_steps + cfg.ctrl_steps
    q, v, clock = resample(model, raw, bindings, p['control_hold_s'], padding, timing=timing)
    if control_seed is not None and len(clock) != len(control_seed.controls) + 1:
        raise ValueError('Target assembly does not cover every inherited control hold')
    targets = resample_targets(model, raw, bindings, clock, padding)
    points, mesh_hashes = [], {}
    for oid in ids:
        spec = source['objects'][oid]
        path = Path(spec['source_mesh'])
        if not path.is_absolute():
            if asset_root is None:
                raise ValueError('Relative asset paths require an explicit source asset root')
            path = Path(asset_root) / path
        if digest(path) != spec['source_sha256']:
            raise ValueError('Object surface mesh differs from prepared source')
        mesh = trimesh.load(path, force='mesh')
        samples, _ = trimesh.sample.sample_surface(mesh, p['surface_points'], seed=0)
        points.append(samples)
        mesh_hashes[oid] = digest(path)
    cfg.object_surface_points = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in points]
    # Positional arguments preserve the original production objective exactly.
    cfg.geometry_objective = GeometryObjective(p['surface_weight'], p['distance_weight'],
                                               p['surface_worst_topk'], p['surface_radius_m'])
    cfg.object_conditioning = dict(object_conditioning or {})
    if not set(cfg.object_conditioning) <= set(ids):
        raise ValueError('Unknown object in objective conditioning')
    if any(not np.isfinite(x) or x <= 0 for x in cfg.object_conditioning.values()):
        raise ValueError('Object objective priorities must be finite and positive')
    tips = [f'{side}_{finger}_tip' for side in ('left', 'right')
            for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')]
    cfg.tip_site_ids = [model.site(name).id for name in tips] if p['distance_weight'] else []
    distances = np.full((len(q), 10, len(bindings)), np.nan, dtype=np.float32)
    if p['distance_weight']:
        if source_sample is None:
            raise ValueError('Enabled distance objective requires explicit permitted source observations')
        distances[:len(clock)] = human_surface_distances(source_sample, clock, points)
    # Scalar robot actuators need not precede passive object coordinates.
    # Use the same explicit mapping as ControlProposal and live grasp tools.
    robot_qadr=model.jnt_qposadr[model.actuator_trnid[:,0]]
    arrays = (q, v, q[:, robot_qadr], distances, np.zeros((len(q), 10, 3)), targets)
    tensors = tuple(torch.as_tensor(x, device=device, dtype=torch.float32) for x in arrays)
    proposal = control_seed if control_seed is not None else ControlProposal.from_reference(parent, reference_path, p)
    output.mkdir(parents=True, exist_ok=False)
    names = ('qpos', 'qvel', 'control_reference', 'tip_distance_reference', 'contact_reference', 'object_poses')
    np.savez_compressed(output / 'objective.npz', **dict(zip(names, arrays)), source_time_s=clock)
    schedule_file = 'seed.npz' if control_seed is not None else 'proposal.npz'
    terminal = proposal.window(len(proposal.controls), 1)[0]
    np.savez_compressed(output / schedule_file, ctrl=proposal.controls, ticks=proposal.ticks,
        terminal_control=terminal, initial_state=proposal.initial_state,
        source_clock_knots_s=proposal.source_knots, execution_clock_knots_s=proposal.execution_knots)
    write(output / 'PROBLEM.json', dict(schema='dex-solver-problem-v1', protocol=p,
        model_sha256=digest(parent / 'model.mjb'), reference_sha256=digest(reference_path),
        initialization_sha256=digest(parent / 'INITIALIZATION.npz'), mesh_sha256=mesh_hashes,
        objective_sha256=digest(output / 'objective.npz'), schedule_sha256=digest(output / schedule_file),
        proposal=proposal.provenance(), object_conditioning=cfg.object_conditioning,
        schedule_file=schedule_file, upstream_executed_controls_used=control_seed is not None,
        execution_duration_s=proposal.duration_s,
        object_ids=ids, source_duration_s=float(clock[-1]), source_frames=len(raw['time_s']),
        objective_tensor_shapes=[list(x.shape) for x in tensors],
        robot_type=robot_type, embodiment_type=embodiment_type,
        physics_modified=False, search_budget_modified=False, solver_executed=False,
        reference_solution_published=False,
        robot_reference_conditioning=(dict(receipt=str(Path(reference_conditioning).resolve()),
            sha256=digest(reference_conditioning),algorithm=conditioning['algorithm'],
            original_reference_sha256=source['reference_sha256'],
            passive_reference_unchanged=True,source_clock_unchanged=True)
            if conditioning else None)))
    return cfg, tensors, bindings, proposal


def inherit(problem, seed, mesh_paths, bindings, output, *, device, reference_conditioning=None):
    """Reuse the executed stage's exact objectives with its actual control seed.

    The first search's unexecuted proposal is not reused as the new control
    centre. No dataset loader, perception rerun or surrogate success file is
    needed; full model/initial state/clocks/object scope remain bound.
    """
    import mujoco
    import torch
    import trimesh
    from .control_seed import ControlSeed
    from .execution import restore_integration_state
    from .objectives import GeometryObjective
    if not isinstance(seed, ControlSeed):
        raise TypeError('An actual independently replayed control seed is required')
    problem, output = Path(problem).resolve(), Path(output).resolve()
    record = json.loads((problem/'PROBLEM.json').read_text())
    p = validate_protocol(record['protocol']); seed.require_protocol(p)
    if digest(problem/'objective.npz') != record['objective_sha256']:
        raise ValueError('Published objective arrays changed')
    if digest(problem/record['schedule_file']) != record['schedule_sha256']:
        raise ValueError('Original solver schedule changed')
    if record['model_sha256'] != seed.model_sha256 or set(mesh_paths) != set(record['object_ids']):
        raise ValueError('Inherited objective belongs to another model/object scope')
    with np.load(problem/record['schedule_file'], allow_pickle=False) as archive:
        seed.bind(seed.model_path, archive['initial_state'], p['integration_dt_s'], p['control_hold_s'])
        if (not np.array_equal(archive['source_clock_knots_s'], seed.source_knots)
                or not np.array_equal(archive['execution_clock_knots_s'], seed.execution_knots)):
            raise ValueError('Inherited objective uses another complete source/execution clock')
    model = mujoco.MjModel.from_binary_path(str(seed.model_path))
    data = restore_integration_state(model, seed.initial_state)
    cfg, bindings = _configuration(model, seed.model_path, data, p, bindings, record['object_ids'],
        device=device, robot_type=record['robot_type'], embodiment_type=record['embodiment_type'])
    names = ('qpos', 'qvel', 'control_reference', 'tip_distance_reference', 'contact_reference', 'object_poses')
    with np.load(problem/'objective.npz', allow_pickle=False) as archive:
        arrays = [archive[k].copy() for k in names]
        clock = archive['source_time_s']
    if [list(a.shape) for a in arrays] != record['objective_tensor_shapes']:
        raise ValueError('Inherited objective shape changed')
    if len(clock) != len(seed.controls)+1 or not np.allclose(clock[[0,-1]], seed.source_knots[[0,-1]], atol=1e-7, rtol=0):
        raise ValueError('Inherited objective omits controls or source endpoints')
    conditioning=None
    if reference_conditioning is not None:
        from .conditioning import load_robot_reference,_robot_channels
        from .timing import ReferenceTiming
        conditioning=load_robot_reference(reference_conditioning)
        parent=Path(conditioning['parent'])
        if digest(parent/'model.mjb')!=seed.model_sha256:
            raise ValueError('Conditioning belongs to another inherited model')
        from agent_retarget.scene_init.pipeline import restore
        from .execution import integration_state
        conditioned_model,conditioned_initial=restore(parent)
        seed.bind(parent/'model.mjb',integration_state(conditioned_model,conditioned_initial),
            p['integration_dt_s'],p['control_hold_s'])
        with np.load(conditioning['reference_path'],allow_pickle=False) as archive:
            raw={k:archive[k].copy() for k in archive.files}
        timing=ReferenceTiming(seed.source_knots,seed.execution_knots-seed.execution_knots[0])
        padding=len(arrays[0])-len(clock)
        q,v,conditioned_clock=resample(model,raw,bindings,p['control_hold_s'],padding,timing=timing)
        targets=resample_targets(model,raw,bindings,conditioned_clock,padding)
        if (not np.array_equal(conditioned_clock,clock) or not np.array_equal(targets,arrays[5])):
            raise ValueError('Conditioning changed the inherited source clock or object targets')
        _,qadr,vadr=_robot_channels(model)
        # Preserve every original nonrobot target (including source-derived
        # distances/contact targets); only robot posture/velocity may change.
        arrays[0][:,qadr]=q[:,qadr]
        arrays[1][:,vadr]=v[:,vadr]
        arrays[2][:,:]=q[:,qadr]
    points = []
    for oid in record['object_ids']:
        if digest(mesh_paths[oid]) != record['mesh_sha256'][oid]:
            raise ValueError('Inherited object surface geometry changed')
        mesh = trimesh.load(mesh_paths[oid], force='mesh')
        sampled, _ = trimesh.sample.sample_surface(mesh, p['surface_points'], seed=0)
        points.append(torch.as_tensor(sampled, device=device, dtype=torch.float32))
    cfg.object_surface_points = points
    cfg.geometry_objective = GeometryObjective(p['surface_weight'], p['distance_weight'], p['surface_worst_topk'], p['surface_radius_m'])
    cfg.object_conditioning = record['object_conditioning']
    cfg.tip_site_ids = ([model.site(f'{side}_{finger}_tip').id for side in ('left','right')
                        for finger in ('thumb','index','middle','ring','pinky')] if p['distance_weight'] else [])
    tensors = tuple(torch.as_tensor(a, device=device, dtype=torch.float32) for a in arrays)
    output.mkdir(parents=True, exist_ok=False)
    if conditioning:
        np.savez_compressed(output/'objective.npz',**dict(zip(names,arrays)),source_time_s=clock)
        # A revised robot objective is a real new solver input, not an unchanged
        # edge to the old problem. Seal it so another offline repair can bind
        # the complete executed candidate without reverting to stale targets.
        # This only serializes the already verified seed passed by the caller;
        # it does not certify or create a new physical execution.
        terminal=seed.window(len(seed.controls),1)[0]
        np.savez_compressed(output/'seed.npz',ctrl=seed.controls,ticks=seed.ticks,
            terminal_control=terminal,initial_state=seed.initial_state,
            source_clock_knots_s=seed.source_knots,execution_clock_knots_s=seed.execution_knots)
        current=dict(record,reference_sha256=digest(conditioning['reference_path']),
            original_reference_sha256=conditioning['input_sha256'][str(parent/'reference.npz')],
            objective_sha256=digest(output/'objective.npz'),schedule_sha256=digest(output/'seed.npz'),
            schedule_file='seed.npz',proposal=seed.provenance(),upstream_executed_controls_used=True,
            objective_tensor_shapes=[list(a.shape) for a in arrays],
            parent_problem=str(problem),parent_problem_sha256=digest(problem/'PROBLEM.json'),
            robot_reference_conditioning=dict(receipt=str(Path(reference_conditioning).resolve()),
                sha256=digest(reference_conditioning),algorithm=conditioning['algorithm'],
                passive_reference_unchanged=True,source_clock_unchanged=True))
        write(output/'PROBLEM.json',current)
    write(output/'INHERITED_PROBLEM.json', dict(parent_problem=str(problem),parent_problem_sha256=digest(problem/'PROBLEM.json'),
        objective_sha256=record['objective_sha256'], actual_control_seed=seed.provenance(),
        original_unexecuted_proposal_used=False, all_objectives_and_clocks_preserved=conditioning is None,
        original_passive_objectives_and_clocks_preserved=True,
        robot_reference_conditioning=(dict(receipt=str(Path(reference_conditioning).resolve()),
            sha256=digest(reference_conditioning),algorithm=conditioning['algorithm'],
            conditioned_objective_sha256=digest(output/'objective.npz'),
            only_robot_posture_and_velocity_targets_changed=True) if conditioning else None)))
    return cfg, tensors, bindings, seed
