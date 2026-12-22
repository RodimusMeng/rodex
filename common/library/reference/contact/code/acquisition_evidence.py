"""Read-only acquisition planning and recorded load-transfer evidence.

Coordinates/control witnesses are current-model calculations, never a command to
apply pressure. Recorded contact wrenches are kept separate from hypothetical
contact feasibility. Nothing here accepts a grasp or modifies an episode.
"""
from pathlib import Path
import json
import numpy as np


def inspect(prepared, execution, object_id, hand, version, phases):
    """Source-named chronological events, target geometry and actual force at each sample."""
    import mujoco
    from physical_state_evidence import load, inspect as recorded_frame
    from actuated_support import compiled_plan, json_value
    from contact_mechanism import explain
    from agent_retarget.retarget.rigid_object import component
    from agent_retarget.common import digest
    if not isinstance(phases,dict) or not 1<=len(phases)<=12 or any(not isinstance(k,str) or not k.strip() for k in phases):
        raise ValueError('Provide 1..12 source-grounded named event times; no mandatory grasp family or lift phase')
    required=tuple(sorted(phases,key=lambda key:float(phases[key])))
    times=np.asarray([phases[k] for k in required],float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times)<0):
        raise ValueError('Phase times must be finite and chronologically ordered')
    p,e,m,b,ref,actual,contacts=load(prepared,execution,object_id)
    if times[0]<ref['time_s'][0]-1e-9 or times[-1]>ref['time_s'][-1]+1e-9:
        raise ValueError('Acquisition plan exceeds unchanged source clock')
    tc=ref['time_s'];ac=actual['reference_source_time_s'];rows=[]
    def state(z,i,kind):
        d=mujoco.MjData(m);d.qpos[:]=z['qpos'][i]
        if 'qvel' in z:d.qvel[:]=z['qvel'][i]
        control=z.get('ctrl' if kind=='actual' else 'position_command_targets')
        if control is not None:d.ctrl[:]=control[i]
        # Forward calculates geometry/Jacobians/servo law. Recomputed constraint
        # forces are NOT reported as observed forces; CONTACTS.json is authority.
        mujoco.mj_forward(m,d)
        return d,control is not None
    for phase,t in zip(required,times):
        i=int(np.argmin(abs(tc-t)));a=int(np.argmin(abs(ac-t)))
        target,has_commands=state(ref,i,'target');observed,actual_commands=state(actual,a,'actual')
        z=recorded_frame(p,e,object_id,hand,version,float(t))
        prediction=compiled_plan(m,target,b,hand)
        current=compiled_plan(m,observed,b,hand)
        if not has_commands:
            prediction['current_control_authority']='unavailable; default zero is not an issued control'
            for r in prediction.get('actuators',[]):
                r.pop('current_control',None);r.pop('current_servo_force',None)
        prediction['mechanism_explanation']=explain(prediction,m.opt.gravity)
        current['mechanism_explanation']=explain(current,m.opt.gravity)
        grav=np.asarray(m.opt.gravity);g=float(np.linalg.norm(grav));up=-grav/g if g else np.zeros(3);weight=component(m,observed,b)['mass_kg']*g
        hand_w=np.array(z['wrench_world_about_com_by_owner']['acting_hand'])
        env_w=np.array(z['wrench_world_about_com_by_owner']['environment'])
        per_actor={}
        for c in z['contacts_on_object']:
            if c['ownership']['owner']!='acting_hand':continue
            per_actor.setdefault(c['other_geom'],np.zeros(6));per_actor[c['other_geom']]+=c['wrench_world_com']
        row=dict(phase=phase,requested_time_s=float(t),target_time_s=float(tc[i]),actual_time_s=float(ac[a]),
                 target_contact_feasibility=prediction,actual_geometry_feasibility=current,
                 actual_recorded=z,recorded_hand_upward_force_N=float(hand_w[:3]@up),
                 recorded_environment_upward_force_N=float(env_w[:3]@up),weight_N=weight,
                 per_actor_recorded_wrench_about_COM={k:v.tolist() for k,v in per_actor.items()},
                 proposed_force_is_not_commanded=True,actual_commands_available=actual_commands)
        rows.append(row)
    # Compare complete retained actual samples, rather than only six lucky frames.
    from physical_state_evidence import owner
    selected=np.flatnonzero((ac>=times[0]-1e-9)&(ac<=times[-1]+1e-9))
    series=[];prefix='collision_hand_'+hand+'_';last_com=None;last_palm=None
    for i in selected:
        d,_=state(actual,int(i),'actual');com=component(m,d,b)['com_world_m'].copy();s=m.site(hand+'_palm').id;pr=d.site_xmat[s].reshape(3,3)
        actors={};forces={k:np.zeros(6) for k in ('acting_hand','environment','other_hand','other')}
        for c in contacts[i][object_id]['contacts']:
            who=owner(m,c['other_geom'],hand)['owner'];w=np.asarray(c['wrench_world_com']);forces[who]+=w
            if who=='acting_hand':actors.setdefault(c['other_geom'],np.zeros(6));actors[c['other_geom']]+=w
        series.append(dict(time_s=float(ac[i]),object_COM_world_m=com.tolist(),object_COM_in_palm_m=(pr.T@(com-d.site_xpos[s])).tolist(),
                           hand_upward_force_N=float(forces['acting_hand'][:3]@up),environment_upward_force_N=float(forces['environment'][:3]@up),
                           hand_moment_about_COM_Nm=forces['acting_hand'][3:].tolist(),
                           actor_wrenches={k:v.tolist()for k,v in actors.items()},weight_N=weight))
    transitions=[]
    for a,z in zip(series,series[1:]):
        if set(a['actor_wrenches'])!=set(z['actor_wrenches']):
            transitions.append(dict(time_s=z['time_s'],before=list(a['actor_wrenches']),after=list(z['actor_wrenches'])))
    return json_value(dict(reference_version=version,accepted=False,phases=rows,actual_window=series,
                           recorded_actor_transitions=transitions,input_sha256={str(f):digest(f)for f in [p/'model.mjb',p/'INITIALIZATION.npz',p/'reference.npz',e/'execution.npz',e/'CONTACTS.json']},
                           interpretation='First choose source-consistent opposing material regions and safe approach. Feasibility is conditional on these contacts actually forming. Evaluate the sequence, not pressure alone. Shared actuator constraints are quasistatic and exclude hand acceleration and environmental contact assistance. Full original-model execution and independent replay remain required.'))
