"""Current-reference acquisition demand; reuse the existing contact solver.

No dynamics, smoothing, trajectory changes, GT or automatic acceptance. Targets
supply intended acceleration; recorded replay supplies realized acceleration.
Environment assumptions never become measured hand forces.
"""
import numpy as np


def local_derivative(times, values, index):
    t=np.asarray(times,float);v=np.asarray(values,float)
    if t.ndim!=1 or len(t)<2 or v.shape!=(len(t),3) or not np.isfinite(t).all() or not np.isfinite(v).all() or np.any(np.diff(t)<=0):
        raise ValueError('Finite Nx3 samples and strictly increasing full clock required')
    if not 0<=index<len(t):raise ValueError('Sample index outside current clock')
    lo=max(0,index-1);hi=min(len(t),index+2)
    # One-sided endpoints, nonuniform three-point derivative internally. No smoothing.
    derivative=np.gradient(v[lo:hi],t[lo:hi],axis=0,edge_order=1 if hi-lo==2 else 2)[index-lo]
    slopes=np.diff(v[lo:hi],axis=0)/np.diff(t[lo:hi])[:,None]
    return dict(value=derivative.tolist(),sample_indices=list(range(lo,hi)),
                times_s=t[lo:hi].tolist(),adjacent_slopes=slopes.tolist(),
                endpoint_one_sided=bool(index in (0,len(t)-1)),
                interpretation='Local derivative of supplied samples; spikes remain visible. Adjacent slopes expose discontinuity/sampling sensitivity.')


def remaining_hand_wrench(total_wrench, environment_wrench, *, authority):
    if authority not in ('planned_support_hypothesis','recorded_contact_measurement'):
        raise ValueError('Specify planned support or recorded contact authority')
    total=np.asarray(total_wrench,float);env=np.asarray(environment_wrench,float)
    if total.shape!=(6,) or env.shape!=(6,) or not np.isfinite(np.r_[total,env]).all():
        raise ValueError('Finite world force/moment about the SAME object COM required')
    return dict(required_total_wrench=total.tolist(),environment_wrench=env.tolist(),
                remaining_hand_wrench=(total-env).tolist(),environment_authority=authority,
                interpretation='Balance requirement, not proof the hand supplies it. At liftoff recalculate without supporting environment; support can coexist with a formed grasp.')


def inspect(prepared, object_id, hand, times_s, intended_actor_roles=None):
    import json
    from pathlib import Path
    import mujoco
    from agent_retarget.common import digest
    from agent_retarget.retarget.rigid_object import component
    from actuated_support import compiled_plan, json_value
    from contact_mechanism import explain
    p=Path(prepared)
    files=[p/n for n in ('model.mjb','reference.npz','INITIALIZATION.npz','BINDINGS.json')]
    hashes={str(f):digest(f)for f in files}
    model=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));data=mujoco.MjData(model)
    with np.load(p/'reference.npz')as archive:z={k:archive[k]for k in archive.files}
    time=np.asarray(z['time_s'],float)
    if len(time)<2 or not np.isfinite(time).all() or np.any(np.diff(time)<=0):raise ValueError('Full increasing native clock required')
    requested=np.asarray(times_s,float)
    if requested.ndim!=1 or not 1<=len(requested)<=12 or not np.isfinite(requested).all() or np.any(requested<time[0]) or np.any(requested>time[-1]):raise ValueError('Choose 1..12 phase times within full clock')
    body=next(x['body_id']for x in json.loads((p/'BINDINGS.json').read_text())if x['object_id']==object_id)
    indices=[int(np.argmin(abs(time-t)))for t in requested]
    needed=sorted({j for i in indices for j in range(max(0,i-1),min(len(time),i+2))})
    samples={}
    def load(i):
        data.qpos[:]=z['qpos'][i];data.qvel[:]=z['qvel'][i]
        # Never let one phase's servo target leak to the next.
        data.ctrl[:]=z['position_command_targets'][i] if 'position_command_targets'in z else 0
        mujoco.mj_forward(model,data)
    for i in needed:
        load(i);samples[i]=component(model,data,body)
    rows=[]
    for requested_time,i in zip(requested,indices):
        lo=max(0,i-1);hi=min(len(time),i+2);ix=list(range(lo,hi))
        acc=local_derivative(time[ix],[samples[j]['com_velocity_world_m_s']for j in ix],i-lo)
        alpha=local_derivative(time[ix],[samples[j]['angular_velocity_world_rad_s']for j in ix],i-lo)
        for r in (acc,alpha):
            r['sample_indices']=[ix[j]for j in r['sample_indices']]
            r['endpoint_one_sided']=bool(i in (0,len(time)-1))
        load(i)
        static=compiled_plan(model,data,body,hand)
        moving=compiled_plan(model,data,body,hand,acceleration=np.array(acc['value']),alpha=np.array(alpha['value']))
        if 'position_command_targets' not in z:
            for plan in (static,moving):
                for actuator in plan.get('actuators',[]):
                    actuator.pop('current_control',None);actuator.pop('current_servo_force',None)
        rows.append(dict(requested_time_s=float(requested_time),time_s=float(time[i]),native_index=i,
          object_acceleration=acc,object_angular_acceleration=alpha,
          quasistatic=static,intended_motion=moving,
          mechanism_explanation=explain(moving,model.opt.gravity,intended_actor_roles),
          issued_control_authority='reference position_command_targets'if'position_command_targets'in z else 'absent: zero placeholder, not an issued command',
          limitation='Object inertial demand included; hand equilibrium remains quasistatic. No predicted or measured force ramp/controller tracking is claimed.'))
    if any(digest(f)!=h for f,h in hashes.items()):raise ValueError('Input changed during acquisition calculation')
    return json_value(dict(reference_sha256=hashes[str(p/'reference.npz')],input_sha256=hashes,
        object_id=object_id,hand=hand,rows=rows,physics_executed=False,accepted=False,
        authority='Current compiled target geometry/velocity, local intended acceleration; no future GT or actual execution claims'))
