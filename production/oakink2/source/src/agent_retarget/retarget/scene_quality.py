"""Geometry and passive-initial-state checks, separate from task execution."""
import numpy as np
from .execution import ControlExecutor, assert_passive_objects, integration_state, restore_integration_state


def check_scene(model, raw, bindings, *, passive_seconds=.5, maximum_penetration_m=.02,assemblies=None,initial_state=None):
    import mujoco
    if not np.isfinite(raw['qpos']).all() or not np.isfinite(raw['qvel']).all():raise ValueError('Nonfinite reference')
    if raw['qpos'].shape[1]!=model.nq or raw['qvel'].shape[1]!=model.nv:raise ValueError('Reference dimensions mismatch')
    data=mujoco.MjData(model);data.qpos[:]=raw['qpos'][0];data.qvel[:]=raw['qvel'][0];data.ctrl[:]=raw['qpos'][0,:model.nu];mujoco.mj_forward(model,data)
    if initial_state is not None:data=restore_integration_state(model,initial_state)
    assert_passive_objects(model,data,bindings,assemblies=assemblies)
    limited=model.actuator_ctrllimited.astype(bool)
    requested=data.ctrl.copy()
    data.ctrl[limited]=np.clip(data.ctrl[limited],model.actuator_ctrlrange[limited,0],model.actuator_ctrlrange[limited,1])
    initial=integration_state(model,data);initial_penetration=max((-float(c.dist) for c in data.contact),default=0.)
    from agent_retarget.scene_init.bindings import component_poses,target_poses
    original=component_poses(model,data.qpos,bindings);targets=target_poses(model,raw,bindings)
    # This is a diagnostic with frozen robot command; it is not task control.
    executor=ControlExecutor(model,restore_integration_state(model,initial));failure=None
    try:executor.apply(data.ctrl.copy(),int(round(passive_seconds/model.opt.timestep)))
    except FloatingPointError as exc:failure=str(exc)
    final=component_poses(model,executor.data.qpos,bindings)
    drift={b['object_id']:float(np.linalg.norm(final[i,:3]-original[i,:3])) for i,b in enumerate(bindings)}
    speed={};quaternion_error={};masses={}
    for i,b in enumerate(bindings):
        oid=b['object_id']
        speed[oid]=float(np.max(np.linalg.norm(np.diff(targets[:,i,:3],axis=0)/np.diff(raw['time_s'])[:,None],axis=1)))
        quaternion_error[oid]=float(np.max(np.abs(np.linalg.norm(targets[:,i,3:],axis=1)-1)))
        masses[oid]=float(model.body_mass[b.get('body_id',int(model.jnt_bodyid[b['joint_id']]) if 'joint_id' in b else None)])
    reasons=[]
    if initial_penetration>maximum_penetration_m:reasons.append('initial_penetration_exceeds_frozen_physical_gate')
    if failure:reasons.append('numerical_failure_in_initial_probe')
    if any(v<=0 for v in masses.values()):reasons.append('invalid_object_mass')
    warnings=[]
    if any(v>.03 for v in drift.values()):warnings.append('static_command_drift_over_3cm_support_not_certified')
    return dict(can_attempt_tracking_solver=not reasons,initial_state_certified=not reasons and not warnings,
        original_reference_unchanged=True,functional_model_certified=False,blocking_reasons=reasons,
        diagnostic_warnings=warnings,initial_control_saturation_max=float(np.max(np.abs(requested-data.ctrl),initial=0)),
        initial_penetration_m=initial_penetration,passive_probe_maximum_penetration_m=executor.maximum_penetration_m,
        passive_probe_seconds=passive_seconds,passive_probe_object_drift_m=drift,passive_probe_numerical_failure=failure,
        reference_object_maximum_speed_mps=speed,reference_quaternion_norm_error=quaternion_error,object_model_mass_kg=masses,
        interpretation='Static-command drift does not prove that tracking controls cannot establish support. It prevents a support certificate, but does not block an unassisted solver attempt. Initial penetration and numerical failures remain hard gates. No goal, geometry, friction or initial object pose was changed.')
