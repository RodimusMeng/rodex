"""Native initial-state boundary synthesis, separate from video reconstruction.

The original robot state and velocity are immutable. An explicitly observed
non-contact prefix may accommodate embodiment mismatch with a C2 boundary
polynomial. No source hand/object estimate, timestamp or physical model moves.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json,shutil
import numpy as np


def command_targets(model,qpos,initial_ctrl):
    """Position SETPOINTS are not the measured/simulated joint state."""
    import mujoco
    if (np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(model.actuator_biastype!=mujoco.mjtBias.mjBIAS_AFFINE)
            or not np.allclose(model.actuator_gear[:,0],1.)
            or not np.allclose(model.actuator_gear[:,1:],0.)):
        raise ValueError('Explicit unit-gear position-actuated native model required')
    adr=model.jnt_qposadr[model.actuator_trnid[:,0]]
    targets=np.asarray(qpos)[:,adr].copy()
    limited=model.actuator_ctrllimited.astype(bool);bounds=model.actuator_ctrlrange
    targets[:,limited]=np.clip(targets[:,limited],bounds[limited,0],bounds[limited,1])
    targets[0]=initial_ctrl
    if np.any((targets[:,limited]<bounds[limited,0]-1e-8)|(targets[:,limited]>bounds[limited,1]+1e-8)):
        raise ValueError('Given initial control is outside its original actuator range')
    return targets


def reference_commands(model, reference, initial_archive):
    """Use the actual initialized controller when an older parent stores only joint poses."""
    if 'position_command_targets' in reference:
        return reference['position_command_targets']
    from agent_retarget.retarget.execution import restore_integration_state
    if not Path(initial_archive).is_file():
        raise ValueError('A qpos-only parent needs its compiled_INITIALIZATION.npz workbench input.')
    with np.load(initial_archive, allow_pickle=False) as initial:
        state = restore_integration_state(model, initial['episode_initial_state'])
    return command_targets(model, reference['qpos'], state.ctrl)


def propose(preview,end_time_s,output,*,evidence):
    import mujoco
    from agent_retarget.common import dump,digest
    from agent_retarget.retarget.execution import restore_integration_state
    root,output=Path(preview),Path(output);output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    with np.load(root/'INITIALIZATION.npz',allow_pickle=False) as z:native=restore_integration_state(model,z['episode_initial_state'])
    with np.load(root/'reference.npz',allow_pickle=False) as z:r={k:z[k].copy() for k in z.files}
    clock=r['time_s'];old=r['qpos'];end=int(np.argmin(abs(clock-end_time_s)))
    if (not evidence or not 3<=end<len(clock)-2 or abs(clock[end]-end_time_s)>1e-9
            or not np.array_equal(old[0],native.qpos) or not np.array_equal(r['qvel'][0],native.qvel)):
        raise ValueError('Exact given native start and an observed non-contact prefix endpoint on the existing clock required')
    joints=np.asarray(model.actuator_trnid[:,0],int)
    if len(set(joints))!=len(joints) or np.any(~np.isin(model.jnt_type[joints],[mujoco.mjtJoint.mjJNT_SLIDE,mujoco.mjtJoint.mjJNT_HINGE])):
        raise ValueError('One position actuator per scalar native robot joint required')
    qa=model.jnt_qposadr[joints];va=model.jnt_dofadr[joints]
    q0=old[0,qa];v0=native.qvel[va];q1=old[end,qa]
    v1=(old[end+1,qa]-old[end-1,qa])/(clock[end+1]-clock[end-1])
    a1=2*((old[end+1,qa]-old[end,qa])/(clock[end+1]-clock[end])-(old[end,qa]-old[end-1,qa])/(clock[end]-clock[end-1]))/(clock[end+1]-clock[end-1])
    T=float(clock[end]);matrix=np.array([[T**3,T**4,T**5],[3*T*T,4*T**3,5*T**4],[6*T,12*T*T,20*T**3]])
    coefficients=np.linalg.solve(matrix,np.stack([q1-q0-v0*T,v1-v0,a1]))
    q=old.copy();t=clock[:end+1,None]
    q[:end+1,qa]=q0+v0*t+t**3*coefficients[0]+t**4*coefficients[1]+t**5*coefficients[2]
    q[0]=old[0];q[end]=old[end]
    frozen=np.setdiff1d(np.arange(model.nq),qa)
    assert np.array_equal(q[:,frozen],old[:,frozen]) and np.array_equal(q[end:],old[end:])
    velocity=np.zeros((len(q),model.nv))
    for i in range(1,len(q)):mujoco.mj_differentiatePos(model,velocity[i],clock[i]-clock[i-1],q[i-1],q[i])
    velocity[0]=native.qvel
    r.update(qpos=q,qvel=velocity,position_command_targets=command_targets(model,q,native.ctrl))
    parent=output/'prepared';shutil.copytree(root,parent);atomic_npz(np.savez_compressed, parent/'reference.npz',**r)
    protocol=json.loads((parent/'protocol.json').read_text());protocol['reference_sha256']=digest(parent/'reference.npz')
    dump(parent/'protocol.json',protocol)
    result=dict(schema='dex-native-initial-boundary-v1',source_native_prepared=str(root),hand='both',
        input_sha256={str(root/n):digest(root/n) for n in ('reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json')},
        output_prepared=str(parent),end_time_s=T,source_evidence=evidence,
        boundary_conditions=dict(position0='exact original native state',velocity0='exact original native velocity',acceleration0='zero proposed target acceleration',
            endpoint='original positive-time target position with its measured local velocity and acceleration'),
        source_arrays_or_physics_changed=False,native_initial_state_changed=False,positive_time_after_boundary_unchanged=True,
        setpoint_semantics='Explicit bounded position command targets using actual actuator/joint binding. Given qpos can differ from a bounded control setpoint; original state overshoot is not a control violation.',
        accepted=False,physics_steps=0)
    dump(output/'NATIVE_INITIAL_BOUNDARY.json',result);return parent,result


def load_compiled_state(model, archive, snapshot='episode_initial_state'):
    """Load a named complete saved MuJoCo state against the paired compiled model."""
    from agent_retarget.retarget.execution import restore_integration_state
    valid = ('source_initial_state', 'settled_state', 'episode_initial_state')
    if snapshot not in valid:
        raise ValueError(f'Choose a saved full integration state from {list(valid)}')
    if isinstance(archive,np.lib.npyio.NpzFile):
        if archive.allow_pickle or snapshot not in archive.files:
            raise ValueError('Use an unpickled numerical archive containing the requested complete state.')
        return restore_integration_state(model,archive[snapshot])
    with np.load(archive, allow_pickle=False) as states:
        if snapshot not in states:
            raise ValueError(f'{snapshot} is absent from the compiled state archive. Available: {states.files}')
        return restore_integration_state(model, states[snapshot])


def equality_evidence(model, data):
    """Report only instantiated equality residuals at this state, with activation and solver row identity."""
    import mujoco
    kinds = np.asarray(data.efc_type)
    ids = np.asarray(data.efc_id)
    rows = []
    for i in range(model.neq):
        selected = np.flatnonzero((kinds == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (ids == i))
        rows.append(dict(id=i, name=model.equality(i).name, kind=mujoco.mjtEq(int(model.eq_type[i])).name,
                         model_default_active=bool(model.eq_active0[i]), state_active=bool(data.eq_active[i]),
                         solver_rows=selected.tolist(), solver_residuals=data.efc_pos[selected].tolist()))
    return rows
