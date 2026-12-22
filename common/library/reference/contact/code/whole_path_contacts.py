"""Whole-hand compiled contact audit before dynamics; never treats selected points as contacts."""
from pathlib import Path
import json
import numpy as np


def inspect(prepared, object_id, hand, expected_patches, window_s=None, max_step_s=.01):
    import mujoco
    from agent_retarget.common import digest
    from physical_state_evidence import owner
    p=Path(prepared)
    m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));d=mujoco.MjData(m)
    from robot_contact_activation import audit
    contact_configuration=audit(m)
    if not contact_configuration['hand_contacts_configured']:
        return dict(accepted=False,physics_executed=False,status='physical_contact_configuration_invalid',contact_configuration=contact_configuration,samples=[],scope='Disabled robot collision requires scene-owner repair, not a no-contact or clearance verdict')
    ref=dict(np.load(p/'reference.npz'));clock=np.asarray(ref['time_s'],float)
    if not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):raise ValueError('Strict finite native clock required')
    matches=[x for x in json.loads((p/'BINDINGS.json').read_text())if x['object_id']==object_id]
    if len(matches)!=1:raise ValueError('Exact unambiguous object identity required')
    body=int(matches[0]['body_id']);desc=[]
    for b in range(m.nbody):
        a=b
        while a and a!=body:a=int(m.body_parentid[a])
        if a==body:desc.append(b)
    hand_geoms={g for g in range(m.ngeom)if(m.geom(g).name or '').startswith('collision_hand_'+hand+'_')}
    if not hand_geoms:raise ValueError('Acting hand collision geoms absent')
    expected=[]
    for x in expected_patches:
        gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,x['hand_geom'])
        if gid not in hand_geoms:raise ValueError('Expected patch must name an exact current hand geom')
        point=np.asarray(x['point_object_m'],float);normal=np.asarray(x['outward_normal_object'],float)
        radius=float(x['region_radius_m'])
        if point.shape!=(3,)or normal.shape!=(3,)or not np.isfinite(np.r_[point,normal,radius]).all()or radius<=0 or np.linalg.norm(normal)<1e-9:raise ValueError('Finite region/normal/radius required')
        expected.append((gid,point,normal/np.linalg.norm(normal),radius,str(x.get('role','unspecified'))))
    if not 0<max_step_s<=.05:raise ValueError('Subsample step must be in (0,.05] seconds')
    start,end=clock[[0,-1]]if window_s is None else map(float,window_s)
    if not clock[0]<=start<=end<=clock[-1]:raise ValueError('Window outside native clock')
    samples=set(float(t)for t in clock if start<=t<=end);samples.update([float(start),float(end)])
    for a,b in zip(clock[:-1],clock[1:]):
        lo=max(float(a),start);hi=min(float(b),end)
        if hi>lo:samples.update(np.linspace(lo,hi,int(np.ceil((hi-lo)/max_step_s))+1).tolist())
    up=-np.asarray(m.opt.gravity,float);up/=max(np.linalg.norm(up),1e-12)
    rows=[];first={};transitions=[];previous=set();pair_worst={};tmp=np.zeros(m.nv)
    for t in sorted(samples):
        i=min(int(np.searchsorted(clock,t,side='right')-1),len(clock)-2);i=max(i,0)
        dt=float(clock[i+1]-clock[i]);u=float(np.clip((t-clock[i])/dt,0,1))
        q=ref['qpos'][i].copy();mujoco.mj_differentiatePos(m,tmp,dt,q,ref['qpos'][i+1]);mujoco.mj_integratePos(m,q,tmp,u*dt)
        d.qpos[:]=q;d.qvel[:]=tmp;mujoco.mj_fwdPosition(m,d);mujoco.mj_fwdVelocity(m,d)
        R=d.xmat[body].reshape(3,3);origin=d.xpos[body];contacts=[];now=set()
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if a not in hand_geoms and b not in hand_geoms:continue
            oa=int(m.geom_bodyid[a])in desc;ob=int(m.geom_bodyid[b])in desc
            if oa!=ob:
                hg=b if oa else a;og=a if oa else b
                if hg not in hand_geoms:continue
                outward=np.asarray(c.frame[:3])*(1 if oa else-1);on_object=-outward
                local=R.T@(np.asarray(c.pos)-origin);normal_local=R.T@outward
                compatible=[dict(role=role,point_error_m=float(np.linalg.norm(local-point)),normal_dot=float(normal_local@normal))for g,point,normal,radius,role in expected if g==hg and np.linalg.norm(local-point)<=radius and normal_local@normal>.6]
                category='object';label='intended_region_and_normal'if compatible else'unplanned_region_or_actor_or_normal'
                hp=np.zeros((3,m.nv));hr=hp.copy();op=hp.copy();orr=hp.copy()
                mujoco.mj_jac(m,d,hp,hr,c.pos,int(m.geom_bodyid[hg]));mujoco.mj_jac(m,d,op,orr,c.pos,int(m.geom_bodyid[og]))
                v=(hp-op)@d.qvel
                detail=dict(hand_geom=m.geom(hg).name,point_object_m=local.tolist(),outward_normal_object=normal_local.tolist(),normal_on_object_world=on_object.tolist(),normal_up_component=float(on_object@up),material_relative_velocity_world_m_s=v.tolist(),closing_speed_along_outward_m_s=float(-v@outward),region_match=label,matching_roles=compatible)
                if c.dist<=0:
                    now.add(m.geom(hg).name);first.setdefault(m.geom(hg).name,dict(time_s=t,**detail))
            else:
                other=b if a in hand_geoms else a
                category='self_or_other_hand'if other in hand_geoms or(m.geom(other).name or'').startswith('collision_hand_')else owner(m,m.geom(other).name or'',hand)['owner']
                detail={}
            pair=tuple(sorted((m.geom(a).name or str(a),m.geom(b).name or str(b))))
            row=dict(category=category,geom_pair=pair,signed_distance_m=float(c.dist),point_world_m=np.asarray(c.pos).tolist(),**detail)
            contacts.append(row)
            if pair not in pair_worst or c.dist<pair_worst[pair]['signed_distance_m']:pair_worst[pair]=dict(time_s=t,**row)
        if now!=previous:transitions.append(dict(time_s=t,before=sorted(previous),after=sorted(now)))
        previous=now;rows.append(dict(time_s=t,contacts=contacts))
    return dict(accepted=False,physics_executed=False,object_id=object_id,hand=hand,window_s=[start,end],sample_count=len(rows),max_sample_gap_s=max(np.diff(sorted(samples)),default=0),first_contact_by_actor=first,contact_transitions=transitions,worst_by_pair=list(pair_worst.values()),samples=rows,input_sha256={str(f):digest(f)for f in [p/'model.mjb',p/'reference.npz',p/'BINDINGS.json']},scope='All compiled hand segments/palm against object, other hand and environment. Samples include intermediate native configuration interpolation, not continuous collision proof. Expected point alignment does not establish actual patch identity. Normal directions/relative velocities are geometric predictions, not measured contact forces. No new tolerance or automatic acceptance.')
