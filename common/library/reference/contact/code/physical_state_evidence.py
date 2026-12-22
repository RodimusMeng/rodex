"""Read-only, model-bound target/actual mechanics. Never infer force from geometry."""
from pathlib import Path
import json
import numpy as np
import mujoco

def owner(model, name, hand):
    gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
    if gid<0:return dict(owner='other',basis='geom_absent',geom=name)
    bid=int(model.geom_bodyid[gid]);chain=[];dynamic=False
    while bid:
        chain.append(bid)
        dynamic |= bool(model.body_jntnum[bid]) or int(model.body_mocapid[bid])>=0
        bid=int(model.body_parentid[bid])
    if name.startswith('collision_hand_'+hand+'_'):kind='acting_hand'
    elif name.startswith('collision_hand_'):kind='other_hand'
    elif not dynamic:kind='environment'
    else:kind='other'
    return dict(owner=kind,basis='compiled_geom_body_ancestry',geom=name,geom_id=gid,body_ancestry=chain,dynamic_ancestor=dynamic)

def load(prepared,execution,object_id):
    p=Path(prepared);e=Path(execution);m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'))
    b=next(int(x['body_id'])for x in json.loads((p/'BINDINGS.json').read_text())if x['object_id']==object_id)
    return p,e,m,b,dict(np.load(p/'reference.npz')),dict(np.load(e/'execution.npz')),json.loads((e/'CONTACTS.json').read_text())

def inspect(prepared,execution,object_id,hand,version,time_s):
    from agent_retarget.common import digest
    from agent_retarget.retarget.rigid_object import component
    p,e,m,b,ref,actual,contacts=load(prepared,execution,object_id)
    t=np.asarray(actual['reference_source_time_s']);i=int(np.argmin(abs(t-time_s)));ti=int(np.argmin(abs(ref['time_s']-t[i])))
    if len(t)!=len(contacts):raise ValueError('Contact/actual clock length differs')
    if time_s<float(ref['time_s'][0])-1e-9 or time_s>float(ref['time_s'][-1])+1e-9:raise ValueError('Time outside native episode')
    def frame(z,j):
        d=mujoco.MjData(m);d.qpos[:]=z['qpos'][j]
        if 'qvel'in z:d.qvel[:]=z['qvel'][j]
        mujoco.mj_fwdPosition(m,d);mujoco.mj_fwdVelocity(m,d)
        jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacBodyCom(m,d,jp,jr,b)
        s=m.site(hand+'_palm').id;ps=np.zeros((3,m.nv));rs=ps.copy();mujoco.mj_jacSite(m,d,ps,rs,s)
        r=d.xmat[b].reshape(3,3);ir=d.ximat[b].reshape(3,3);rigid=component(m,d,b);com=rigid['com_world_m']
        rows=[]
        for g in range(m.ngeom):
            n=m.geom(g).name or ''
            if n.startswith('collision_hand_'+hand+'_'):
                rows.append(dict(name=n,center_world_m=d.geom_xpos[g].tolist(),center_asset_m=(r.T@(d.geom_xpos[g]-d.xpos[b])).tolist(),size=m.geom_size[g].tolist(),type=int(m.geom_type[g])))
        return dict(body_origin_world_m=d.xpos[b].tolist(),body_rotation_world=r.tolist(),com_world_m=com.tolist(),com_velocity_world_m_s=rigid['com_velocity_world_m_s'].tolist(),angular_velocity_world_rad_s=rigid['angular_velocity_world_rad_s'].tolist(),inertia_world_kg_m2=rigid['inertia_world_kg_m2'].tolist(),mass_kg=rigid['mass_kg'],rigid_component_body_ids=rigid['body_ids'],mass_authority=rigid['authority'],palm_position_world_m=d.site_xpos[s].tolist(),palm_velocity_world_m_s=(ps@d.qvel).tolist(),palm_angular_velocity_world_rad_s=(rs@d.qvel).tolist(),hand_shapes=rows,velocity_available='qvel'in z,geometric_collisions=[dict(geom_a=m.geom(int(c.geom1)).name,geom_b=m.geom(int(c.geom2)).name,distance_m=float(c.dist),point_world_m=c.pos.tolist())for c in d.contact if int(m.geom_bodyid[c.geom1])in rigid['body_ids'] or int(m.geom_bodyid[c.geom2])in rigid['body_ids']])
    target=frame(ref,ti);observed=frame(actual,i);raw=contacts[i][object_id]['contacts'];rows=[];sums={x:np.zeros(6)for x in ('acting_hand','other_hand','environment','other')}
    record=contacts[i][object_id]
    if len(observed['rigid_component_body_ids'])>1 and record.get('rigid_component_body_ids')!=observed['rigid_component_body_ids']:raise ValueError('Legacy recorded contacts cover root only; fixed descendant contacts unavailable. Full corrected replay required, not inferred forces')
    for c in raw:
        own=owner(m,c['other_geom'],hand);w=np.asarray(c['wrench_world_com'],float);sums[own['owner']]+=w
        rows.append(dict(c,ownership=own,lever_from_actual_com_world_m=(np.array(c['position_world_m'])-observed['com_world_m']).tolist()))
    dt=float(t[min(i+1,len(t)-1)]-t[max(i-1,0)]);acc=None
    if dt>0:
        a=frame(actual,max(i-1,0));z=frame(actual,min(i+1,len(t)-1));acc=((np.array(z['com_velocity_world_m_s'])-a['com_velocity_world_m_s'])/dt).tolist()
    return dict(reference_version=version,requested_time_s=time_s,actual_source_time_s=float(t[i]),target_source_time_s=float(ref['time_s'][ti]),boundary_displacement_s=float(t[i]-time_s),exact_t0_available=bool(t[i]==0),target=target,actual=observed,contacts_on_object=rows,wrench_world_about_com_by_owner={k:v.tolist()for k,v in sums.items()},mass_kg=observed['mass_kg'],gravity_world_m_s2=m.opt.gravity.tolist(),estimated_com_acceleration_world_m_s2=acc,demand_m_a_minus_g_N=None if acc is None else (observed['mass_kg']*(np.array(acc)-m.opt.gravity)).tolist(),input_sha256={str(f):digest(f)for f in [p/'model.mjb',p/'BINDINGS.json',p/'reference.npz',e/'execution.npz',e/'CONTACTS.json']},scope='Recorded actual contact wrench; compiled ancestry owner; finite-difference acceleration is sampled estimate. No force from target or geometry, no hidden GT. Raw legacy group retained for audit.')
