"""External loads on an entire object subtree during exact command replay.

Internal component contacts cancel; contacts on child parts count as object
contacts. A separate diagnostic copy supplies the same pre-step COM and poses.
The real integration state is never forwarded or modified for measurement.
"""
from pathlib import Path
import json,numpy as np

def inspect(prepared, execution, object_id, hand, events, output):
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.common import digest
    prepared,execution,output=map(Path,(prepared,execution,output))
    m=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    a=dict(np.load(execution/'execution.npz'));d=restore_integration_state(m,a['initial_integration_state']);snapshot=mujoco.MjData(m)
    body=next(x['body_id']for x in json.loads((prepared/'BINDINGS.json').read_text())if x['object_id']==object_id)
    subtree=[]
    for b in range(m.nbody):
        p=b
        while p and p!=body:p=int(m.body_parentid[p])
        if p==body:subtree.append(b)
    masses=m.body_mass[subtree];mass=float(masses.sum());up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    rows=[];errors=[];dt=float(m.opt.timestep)
    for i,(ctrl,ticks)in enumerate(zip(a['ctrl'],a['ticks'])):
        d.ctrl[:]=ctrl
        for k in range(int(ticks)):
            if k==int(ticks)-1:
                mujoco.mj_copyData(snapshot,m,d);mujoco.mj_forward(m,snapshot)
                com=np.sum(masses[:,None]*snapshot.xipos[subtree],axis=0)/mass
            mujoco.mj_step(m,d)
        errors.append(float(np.max(abs(d.qpos-a['qpos'][i]))))
        if errors[-1]>1e-8:raise ValueError('Saved-command replay changed: '+str(errors[-1]))
        forces={k:np.zeros(6)for k in ['acting_hand','other_hand','environment','other']};contacts=[];internal=0
        for j,c in enumerate(d.contact):
            g,h=int(c.geom1),int(c.geom2);og=int(m.geom_bodyid[g])in subtree;oh=int(m.geom_bodyid[h])in subtree
            if og and oh:internal+=1;continue
            if og==oh:continue
            actor=h if og else g;name=m.geom(actor).name or str(actor)
            sign=-1 if og else 1;f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f);R=np.array(c.frame).reshape(3,3)
            force=sign*R.T@f[:3];torque=sign*R.T@f[3:]+np.cross(c.pos-com,force)
            category='acting_hand'if name.startswith('collision_hand_'+hand+'_')else'other_hand'if name.startswith('collision_hand_')else'environment'if m.geom_bodyid[actor]==0 else'other'
            forces[category]+=np.r_[force,torque]
            contacts.append(dict(actor=name,object_geom=m.geom(g if og else h).name,category=category,normal_force_N=float(f[0]),wrench_about_whole_COM=np.r_[force,torque].tolist()))
        rows.append(dict(source_time_s=float(a['reference_source_time_s'][i]),calculation_time_s=float(snapshot.time),whole_COM_world_m=com.tolist(),external_wrenches={k:v.tolist()for k,v in forces.items()},contacts=contacts,internal_contacts_excluded=internal))
    summaries=[]
    for name,(start,end)in events.items():
        r=[x for x in rows if start-1e-8<=x['source_time_s']<=end+1e-8]
        if not r:continue
        vertical={k:[float(np.array(x['external_wrenches'][k][:3])@up)for x in r]for k in forces}
        summaries.append(dict(event=name,samples=len(r),whole_COM_height_change_m=float((np.array(r[-1]['whole_COM_world_m'])-r[0]['whole_COM_world_m'])@up),vertical_force_N={k:dict(mean=float(np.mean(v)),minimum=float(min(v)),maximum=float(max(v)))for k,v in vertical.items()}))
    result=dict(schema='dex-whole-object-external-load-replay-v1',object_id=object_id,component_body_ids=subtree,object_mass_kg=mass,weight_N=mass*float(np.linalg.norm(m.opt.gravity)),replay_controls=len(rows),replay_microsteps=int(a['ticks'].sum()),maximum_saved_replay_qpos_error=max(errors,default=0),external_contacts_on_all_components=True,internal_component_forces_excluded=True,same_pre_step_COM=True,caller_physics_or_controls_modified=False,GT_used=False,events=summaries,rows=rows,input_sha256={str(p):digest(p)for p in [prepared/'model.mjb',execution/'execution.npz']})
    output.write_text(json.dumps(result,indent=2));return {k:v for k,v in result.items()if k!='rows'}
