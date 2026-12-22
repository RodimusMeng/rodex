"""Robot controls are the only input that advances an authoritative MjData."""
from dataclasses import dataclass, field
import numpy as np
from agent_retarget.evaluation import checked_step

CONTROL_RANGE_ATOL = 1e-7


def integration_state(model, data):
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def restore_integration_state(model, state):
    import mujoco
    state = np.asarray(state, dtype=float)
    if state.shape != (mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION),) or not np.isfinite(state).all():
        raise ValueError('Invalid complete integration state')
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)
    # Forward can update the warm-start fields; restore exact integration inputs.
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    return data


def assert_passive_objects(model, data, bindings, *, assemblies=None):
    import mujoco
    bodies = {int(b['body_id']) if 'body_id' in b else int(model.jnt_bodyid[b['joint_id']]) for b in bindings}
    from ..rigid_load import RigidLoadScope
    bodies = {member for root in bodies for member in RigidLoadScope(model, root).ids}
    for aid in range(model.nu):
        if model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError('Only audited scalar joint actuators are supported')
        jid = int(model.actuator_trnid[aid, 0])
        if int(model.jnt_bodyid[jid]) in bodies:
            raise ValueError('Object actuation is forbidden')
    for body in bodies:
        if model.body_mocapid[body] >= 0 or model.body_gravcomp[body] != 0 or np.any(data.xfrc_applied[body]):
            raise ValueError('Object assistance is forbidden')
    object_dofs=np.flatnonzero(np.isin(model.dof_bodyid,list(bodies)))
    if np.any(data.qfrc_applied[object_dofs]):raise ValueError('Object generalized force is forbidden')
    if assemblies is not None:
        from .assemblies import verify_active_assemblies
        verify_active_assemblies(model,data,bindings,assemblies)
    elif np.any(data.eq_active):
        from agent_retarget.scene_init.mechanisms import model_mechanisms
        records=model_mechanisms(model)
        allowed={r['prefix']+name for r in records for name in r['mechanism'].get('release_equalities',[])}
        internal_welds={}
        for r in records:
            m=r['mechanism'];p=r['prefix']
            if m.get('kind')=='detachable_connection':
                eid=model.equality(p+m['weld_equality']).id
                child_joint=model.joint(p+m['free_joints'][m['child_component_id']]).id
                internal_welds[eid]={model.body(p+m['carrier_body']).id,int(model.jnt_bodyid[child_joint])}
        for eid in np.flatnonzero(data.eq_active):
            permitted=model.eq_type[eid]==mujoco.mjtEq.mjEQ_JOINT
            if eid in internal_welds:
                permitted=model.eq_type[eid]==mujoco.mjtEq.mjEQ_WELD and {int(model.eq_obj1id[eid]),int(model.eq_obj2id[eid])}==internal_welds[eid] and 0 not in internal_welds[eid]
            if not permitted or model.equality(eid).name not in allowed:
                raise ValueError('Active equality has no registered passive mechanism audit')


@dataclass
class ControlExecutor:
    model: object
    data: object
    maximum_penetration_m: float = 0.0
    maximum_joint_limit_violation: float = 0.0
    microsteps: int = 0
    rows: dict = field(default_factory=lambda: {k: [] for k in ('ctrl', 'ticks', 'qpos', 'qvel', 'time_s')})
    observer: object = None
    pre_step: object = None

    def __post_init__(self):
        import mujoco
        self.completed_integration_state=integration_state(self.model,self.data)
        self.failed_integration_state=None
        self.failed_command=None
        self.maximum_penetration_m=max(self.maximum_penetration_m,float(np.maximum(-self.data.contact.dist,0).max(initial=0)))
        self._limited_joints=np.flatnonzero(self.model.jnt_limited & np.isin(self.model.jnt_type,[mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE]))
        self._check_joint_limits()
        if self.observer is not None:self.observer(self.data)

    def _check_joint_limits(self):
        joints=self._limited_joints
        if len(joints):
            q=self.data.qpos[self.model.jnt_qposadr[joints]]
            self.maximum_joint_limit_violation=max(self.maximum_joint_limit_violation,
                float(np.maximum(self.model.jnt_range[joints,0]-q,q-self.model.jnt_range[joints,1]).max()))

    def apply(self, command, ticks):
        import mujoco
        if self.failed_integration_state is not None:raise RuntimeError('Numerically failed execution cannot continue or reset')
        command = np.asarray(command, dtype=float)
        if command.shape != (self.model.nu,) or not np.isfinite(command).all() or type(ticks) is not int or ticks < 1:
            raise ValueError('Invalid robot control or integer hold duration')
        limited = self.model.actuator_ctrllimited.astype(bool)
        bounds = self.model.actuator_ctrlrange[limited]
        if np.any(command[limited] < bounds[:, 0] - CONTROL_RANGE_ATOL) or np.any(
                command[limited] > bounds[:, 1] + CONTROL_RANGE_ATOL):
            raise ValueError('Exported controls must already respect actuator ranges')
        self.data.ctrl[:] = command
        for _ in range(ticks):
            try:
                if self.pre_step is not None:self.pre_step(self.data)
                checked_step(self.model, self.data)
            except FloatingPointError:
                # Preserve the failing state separately. Never continue from an
                # auto-reset; the archived prefix ends at the last complete hold.
                self.failed_integration_state=integration_state(self.model,self.data)
                self.failed_command=command.copy()
                raise
            self.microsteps += 1
            self.maximum_penetration_m = max(self.maximum_penetration_m, float(np.maximum(-self.data.contact.dist,0).max(initial=0)))
            self._check_joint_limits()
            if self.observer is not None:self.observer(self.data)
        for k, value in dict(ctrl=command.copy(), ticks=ticks, qpos=self.data.qpos.copy(), qvel=self.data.qvel.copy(), time_s=float(self.data.time)).items():
            self.rows[k].append(value)
        self.completed_integration_state=integration_state(self.model,self.data)

    def arrays(self):
        result={k: np.asarray(v) for k, v in self.rows.items()}
        if self.failed_integration_state is not None:
            result.update(failed_integration_state=self.failed_integration_state,failed_command=self.failed_command,
                successful_unarchived_microsteps=np.array(self.microsteps-int(np.sum(result['ticks']))))
        return result


def audit_replay(model, initial, archive, bindings, *, assemblies=None,
                 collect_contact_observations=True, observer=None, progress=None,
                 contact_sink=None, contact_writer=None):
    """Fresh MjData; compares controls, qpos, qvel, time and complete final state."""
    data = restore_integration_state(model, initial)
    assert_passive_objects(model, data, bindings,assemblies=assemblies)
    executor = ControlExecutor(model, data, observer=observer)
    from agent_retarget.contact_observation import (contact_groups, indexed_contact_patches,
                                                      object_contact_wrenches, scopes_by_contact_geom)
    from agent_retarget.rigid_load import RigidLoadScope
    scopes = {}
    if collect_contact_observations:
        geom_groups = contact_groups(model)
        for binding in bindings:
            body = int(binding['body_id']) if 'body_id' in binding else int(model.jnt_bodyid[binding['joint_id']])
            scopes[binding['object_id']] = RigidLoadScope(model, body)
    if contact_writer is not None and (not collect_contact_observations or contact_sink is not None):
        raise ValueError('A contact writer requires endpoint observations as its sole sink')
    observations=[]
    by_geom=scopes_by_contact_geom(model,scopes) if collect_contact_observations else None
    indices={}
    errors = dict(qpos=0., qvel=0., time_s=0.)
    required = ('ctrl', 'ticks', 'qpos', 'qvel', 'time_s')
    if len({len(archive[k]) for k in required}) != 1: raise ValueError('Truncated execution archive')
    def observe_object(object_id, emit=None):
        scope=scopes[object_id]
        return object_contact_wrenches(model,data,scope.root,scope=scope,
                                     geom_groups=geom_groups,contact_sink=emit,
                                     contact_indices=indices.get(object_id, ()))

    for i, (command, ticks) in enumerate(zip(archive['ctrl'], archive['ticks'])):
        executor.apply(command, int(ticks))
        for key in errors:
            value = data.time if key == 'time_s' else getattr(data, key)
            errors[key] = max(errors[key], float(np.max(np.abs(value - archive[key][i]))))
        if collect_contact_observations:
            indices=indexed_contact_patches(data,by_geom)
        if contact_writer is not None:
            contact_writer.append_generated(scopes,observe_object)
        elif collect_contact_observations:
            row={oid: observe_object(oid) for oid in scopes}
            if contact_sink is None:
                observations.append(row)
            else:
                contact_sink(row)
        if progress is not None:
            progress(i+1, executor.microsteps, float(data.time))
    final_error = float(np.max(np.abs(integration_state(model, data) - archive['final_integration_state'])))
    return dict(verified=bool(len(archive['ctrl']) and max(*errors.values(), final_error) <= 1e-7),
                max_errors=errors, final_integration_state_error=final_error,
                microsteps=executor.microsteps, maximum_penetration_m=executor.maximum_penetration_m,
                maximum_joint_limit_violation=executor.maximum_joint_limit_violation,
                object_actuation=False, object_external_assistance=False,
                passive_internal_assemblies=assemblies or None,
                observation_sampling=('Actual contacts and wrenches at each control endpoint; all microsteps used for penetration and joint gates' if collect_contact_observations else 'Detailed endpoint contacts unavailable: logging explicitly disabled; all physics, numerical comparisons, penetration and joint gates retained'),
                contact_observations_collected=bool(collect_contact_observations),
                contact_observations=(observations if collect_contact_observations and contact_sink is None
                                      and contact_writer is None else None))
