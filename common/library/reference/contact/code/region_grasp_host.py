"""Generic native grasp mutation host, operating solely on version-bound lawful inputs.
Agent selects material regions, named capsule/palm patches, degrees of freedom and
phase timing. No task names, fixed target coordinates, GT or physics edits.
"""
from pathlib import Path
import json, sys, shutil, importlib.util
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def shaft_interval(value, field='contacts[].shaft_fraction'):
    import math
    expected='finite scalar in [-1,1] or ordered pair [lo,hi] within [-1,1]'
    if isinstance(value, bool): raise ValueError(field+': expected '+expected+'; actual '+repr(value))
    if isinstance(value, (int,float)): values=[float(value),float(value)]
    elif isinstance(value,(list,tuple)) and len(value)==2 and all(isinstance(v,(int,float)) and not isinstance(v,bool)for v in value): values=[float(v)for v in value]
    else: raise ValueError(field+': expected '+expected+'; actual '+repr(value))
    if not all(math.isfinite(v) and -1<=v<=1 for v in values) or values[0]>values[1]:raise ValueError(field+': expected '+expected+'; actual '+repr(value))
    return values


def apply(request_path):
    request_path=Path(request_path); r=json.loads(request_path.read_text()); out=request_path.parent
    sys.path[:0]=[r['runtime']+'/src',r['library']+'/code',r['replay_helper_directory']]
    import mujoco
    from agent_retarget.common import dump,digest
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.rua.native_initial_boundary import command_targets
    from contact_cycle import solve_dofs,staged_grasp_mapping,friction_directional_capacity
    for p,h in r['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Mutation input changed: '+p)
    from relation_contract import validate as validate_relation
    plan=json.loads(Path(r['source_plan_path']).read_text());receipt=validate_relation(r['specification'],plan);dump(out/'SOURCE_RELATION_BINDING.json',receipt)
    from mutation_binding import validate as validate_binding
    validate_binding(r['specification'],r['prepared'])
    spec=r['specification']
    if spec.get('motion_mapping','source_residual')=='staged_grasp' and not spec.get('why_reconstruct_source_motion'):
        raise ValueError('Staged trajectory reconstruction requires current source evidence and why the coarse motion is defective')
    # New operation-aware requests bind the source task and causal plan before
    # solving. Legacy frozen requests remain readable, never retroactively edited.
    if r.get('operation_task') is not None:
        from agent_retarget.rua.operation_task import digest as task_digest
        task=json.loads(Path(r['operation_task']['current']).read_text())
        if digest(r['operation_task']['current'])!=r['operation_task']['sha256'] or task_digest(task['card'])!=task['task_sha256']:
            raise ValueError('Operation task sheet changed before native mutation')
        repair=r.get('operation_revision',{})
        if repair.get('task_sha256')!=task['task_sha256'] or not repair.get('event_ids') or not repair.get('coordinated_change') or not repair.get('calculations'):
            raise ValueError('Bind a current source-grounded causal operation revision, calculations and event coverage')
        dump(out/'OPERATION_TASK_BINDING.json',dict(task_sha256=task['task_sha256'],revision=repair,accepted=False))
    if not .0005<=float(spec.get('material_position_tolerance_m',.003))<=.005 or not 1<=float(spec.get('normal_alignment_weight',3.))<=12:raise ValueError('Bounded material/contact normal optimization weights required')
    normalized=[]
    for i,c in enumerate(spec['contacts']):
        previous=c.get('shaft_fraction',[-1,1]);c['shaft_fraction']=shaft_interval(previous,'contacts['+str(i)+'].shaft_fraction');normalized.append(dict(field='contacts['+str(i)+'].shaft_fraction',submitted=previous,normalized=c['shaft_fraction'],semantics='scalar is fixed material axial position; pair is allowed axial interval'))
    dump(out/'INPUT_NORMALIZATION.json',dict(fields=normalized,scientific_intent_changed=False))
    root=Path(r['prepared']); side=spec['hand']; oid=spec['object_id']
    m=mujoco.MjModel.from_binary_path(str(root/'model.mjb'));d=mujoco.MjData(m)
    bindings=json.loads((root/'BINDINGS.json').read_text()); body=next(x['body_id'] for x in bindings if x['object_id']==oid)
    robot=hands(m)[side]; allj=robot['wrist_joints']+robot['finger_joints']; allqa=m.jnt_qposadr[allj]; allva=m.jnt_dofadr[allj]
    from agent_retarget.retarget.hand_model import inventory as hand_inventory
    profile=hand_inventory(m,side);actor_joints={a:{row['id']for row in info['joints']}for a,info in profile['actors'].items()}
    wqa=m.jnt_qposadr[robot['wrist_joints']]; fqa=m.jnt_qposadr[robot['finger_joints']]
    names={m.joint(j).name:j for j in allj}; selected=[names[n] for n in spec['allowed_joints']]
    if not selected or len(set(selected))!=len(selected):raise ValueError('Explicit unique native DOFs required')
    qa=m.jnt_qposadr[selected];selected_va=m.jnt_dofadr[selected]
    if not set(robot['wrist_joints']).issubset(selected):raise ValueError('Staged palm mapping requires all six named wrist DOFs explicitly allowed')
    selected_finger_slots=[k for k,j in enumerate(robot['finger_joints'])if j in selected]
    with np.load(root/'reference.npz') as z: ref={k:z[k].copy() for k in z.files}
    old=ref['qpos']; clock=ref['time_s']; t=float(spec['anchor_time_s']); idx=int(np.argmin(abs(clock-t))); base=old[idx].copy()
    def fwd(q):d.qpos[:]=q;mujoco.mj_fwdPosition(m,d)
    fwd(base);op=d.xpos[body].copy();orr=d.xmat[body].reshape(3,3).copy();palmr=d.site_xmat[robot['site']].reshape(3,3).copy()
    from palm_goal import resolve as resolve_palm_goal
    palmgoal=resolve_palm_goal(spec,orr,palmr)
    og=[i for i in range(m.ngeom) if m.geom_bodyid[i]==body and not(m.geom(i).name or '').endswith('_visual')]
    hg=[i for i in range(m.ngeom) if(m.geom(i).name or '').startswith('collision_hand_'+side+'_')];hi={g:i for i,g in enumerate(hg)}
    groups=m.geom_group.copy();mask=np.array([0,1,0,0,0,0],np.uint8)
    from compiled_collision_surfaces import CompiledCollisionSurfaces
    collision_surfaces=CompiledCollisionSurfaces(m,d,body)
    bounds=collision_surfaces.bounds.copy();center=bounds.mean(0);half=(bounds[1]-bounds[0])/2;scale=float(np.max(half)*2)
    og=[x['geometry_id'] for x in collision_surfaces.pieces]
    dump(out/'COLLISION_SURFACE_AUTHORITY.json',collision_surfaces.description())
    def ray(origin,direction):
        hit=collision_surfaces.ray(origin,direction)
        return hit['point'],hit['geometry_id'],hit['normal']
    targets=[]
    def set_targets(angle):
        nonlocal targets
        fwd(base);m.geom_group[:]=0;m.geom_group[og]=1;targets=[];rot=Rotation.from_rotvec([0,0,float(angle)]).as_matrix()
        try:
            for item in spec['contacts']:
                from native_actor_anatomy import resolve as resolve_actor
                gid,anatomy=resolve_actor(m,side,item);gn=m.geom(gid).name

                if gid not in hi:raise ValueError('Selected native contact actor not found')
                pt,assetg,n=ray(center+rot@(np.asarray(item['ray_origin_fraction'])*half),rot@np.asarray(item['ray_direction']))
                resolved=dict(item);resolved['geometry_id']=gid;resolved['native_body_name']=anatomy['native_body_name'];resolved['anatomical_link']=anatomy['anatomical_link'];resolved['native_joint_chain']=anatomy['joint_chain'];resolved.update(hg=gid,og=assetg,hand_geom=gn,point_object_m=pt.tolist(),outward_normal_object=n.tolist());targets.append(resolved)
        finally:m.geom_group[:]=groups
    def patch(target,goal):
        g=target['hg'];rot=d.geom_xmat[g].reshape(3,3);p=rot.T@(goal-d.geom_xpos[g]);kind=int(m.geom_type[g])
        if kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            mode=target.get('patch','side_or_cap')
            if mode in ['distal_pad','proximal_cap']:
                sign=1. if mode=='distal_pad'else-1.;ax=np.array([0.,0.,sign*m.geom_size[g,1]]);normal=p-ax;normal[2]=sign*max(sign*normal[2],1e-9)
            else:
                interval=target.get('shaft_fraction',[-1,1]);z=np.clip(p[2],interval[0]*m.geom_size[g,1],interval[1]*m.geom_size[g,1]);ax=np.array([0.,0.,z]);normal=p-ax
                if mode=='side':normal[2]=0.
            normal/=max(np.linalg.norm(normal),1e-12);local=ax+normal*m.geom_size[g,0]
        elif kind==int(mujoco.mjtGeom.mjGEOM_MESH):
            from hand_surface import mesh_surface
            if target.get('patch') in ('distal_pad','proximal_cap','side') and not target.get('hand_material_region'):raise ValueError('Mesh anatomy needs an explicit current hand_material_region; capsule end-cap labels do not identify mesh pads')
            local,normal=mesh_surface(m,g,p,target.get('hand_material_region'))
        elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):
            local=np.clip(p,-m.geom_size[g],m.geom_size[g]);normal=p-local
            if np.linalg.norm(normal)<1e-10:
                k=int(np.argmin(m.geom_size[g]-abs(p)));normal=np.eye(3)[k]*np.sign(p[k] or 1);local[k]=m.geom_size[g,k]*normal[k]
            else:normal/=np.linalg.norm(normal)
        else:raise ValueError('Patch solver supports current capsule, box and compiled convex mesh geometry; inspect actor inventory before selecting')
        return d.geom_xpos[g]+rot@local,rot@normal,local
    weights=spec.get('collision_penalty_weights',{})
    if set(weights)-{'object','environment','self'} or any(not np.isfinite(v) or not 0<v<=20 for v in weights.values()):raise ValueError('Finite positive collision-category optimizer weights required')
    def collision_penalty():
        penalties=np.zeros(len(hg));worst={'object':0.,'environment':0.,'self':0.};pairs={}
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if a not in hi and b not in hi:continue
            cat='self' if a in hi and b in hi else 'object' if int(m.geom_bodyid[a]) in collision_surfaces.body_ids or int(m.geom_bodyid[b]) in collision_surfaces.body_ids else 'environment'
            band=.002 if cat=='self' else .001
            if cat=='object':
                g=a if a in hi else b;p=orr.T@(c.pos-op);normal=orr.T@(np.asarray(c.frame).reshape(3,3)[0]*(1 if int(m.geom_bodyid[a]) in collision_surfaces.body_ids else-1))
                intended=any(x['hg']==g and np.linalg.norm(p-x['point_object_m'])<scale*.10 and normal@x['outward_normal_object']>.6 for x in targets)
                band=-float(spec['material_gap_m']) if intended and 'material_gap_m'in spec else min(float(spec.get('intended_penetration_m',.002)),.005) if intended else .001
            for g in [a,b]:
                if g in hi:penalties[hi[g]]=max(penalties[hi[g]],float(weights.get(cat,1.))*max(0.,-float(c.dist)-band))
            if float(c.dist)<worst[cat]:worst[cat]=float(c.dist);pairs[cat]=[m.geom(a).name,m.geom(b).name]
        return penalties,worst,pairs
    lo=[];up=[]
    for j in selected:
        l,h=m.jnt_range[j] if m.jnt_limited[j] else[-100.,100.];aa=np.flatnonzero(m.actuator_trnid[:,0]==j)
        if len(aa)and m.actuator_ctrllimited[aa[0]]:l=max(l,m.actuator_ctrlrange[aa[0],0]);h=min(h,m.actuator_ctrlrange[aa[0],1])
        delta=float(spec.get('max_wrist_translation_m',.2)) if j in robot['wrist_joints'][:3] else float(spec.get('max_wrist_rotation_rad',1.2)) if j in robot['wrist_joints'][3:] else None
        if delta is not None:l=max(l,base[m.jnt_qposadr[j]]-delta);h=min(h,base[m.jnt_qposadr[j]]+delta)
        if m.joint(j).name in spec.get('joint_bounds_rad',{}):
            a,b=map(float,spec['joint_bounds_rad'][m.joint(j).name]);l=max(l,a);h=min(h,b)
        if l>=h:raise ValueError('Empty native joint interval for '+m.joint(j).name)
        lo.append(l);up.append(h)
    for group in ['closed_joint_targets_rad','closed_joint_weights','joint_bounds_rad']:
        unknown=set(spec.get(group,{}))-set(spec['allowed_joints'])
        if unknown:raise ValueError(group+' names must be explicitly selected native joints: '+str(sorted(unknown)))
    closed_priors=[]
    for name,want in spec.get('closed_joint_targets_rad',{}).items():
        j=names[name];w=float(spec.get('closed_joint_weights',{}).get(name,1.));want=float(want)
        if not np.isfinite([w,want]).all()or w<=0:raise ValueError('Finite positive closed posture weights required')
        closed_priors.append((m.jnt_qposadr[j],want,w))
    def residual(q,collision):
        d.qpos[:]=q
        (mujoco.mj_fwdPosition if collision else mujoco.mj_kinematics)(m,d);res=[]
        for x in targets:
            n=np.asarray(x['outward_normal_object']);gap=float(spec.get('material_gap_m',-min(float(spec.get('intended_penetration_m',.002)),.005)));goal=np.asarray(x['point_object_m'])+n*gap
            pw,pn,_=patch(x,op+orr@goal);res.extend((orr.T@(pw-op)-goal)/float(spec.get('material_position_tolerance_m',.003)));res.append(float(spec.get('normal_alignment_weight',3.))*max(0.,float(spec.get('normal_alignment_target',.85))+(orr.T@pn)@n))
            if 'segment_axis_object'in x:
                axis=np.asarray(x['segment_axis_object'],float);axis/=max(np.linalg.norm(axis),1e-12);actual=orr.T@d.geom_xmat[x['hg']].reshape(3,3)[:,2];weight=float(x.get('axis_weight',2.));res.extend(weight*np.cross(actual,axis));res.append(weight*max(0.,-actual@axis)if x.get('axis_directed',False)else 0.)
        res.extend(float(spec.get('orientation_weight',2.))*Rotation.from_matrix(d.site_xmat[robot['site']].reshape(3,3)@palmgoal.T).as_rotvec())
        res.extend(.1*(q[fqa]-base[fqa]));res.extend(w*(q[a]-want)for a,want,w in closed_priors)
        if collision:
            res.extend(collision_penalty()[0]/.002)
            # Fixed-size per-patch native collision constraints. Approximate
            # capsule material normals do not describe the actual closest face.
            cw=float(spec.get('compiled_contact_normal_weight',0.))
            if not 0<=cw<=20:raise ValueError('Compiled-normal weight must be finite and bounded')
            if cw:
                for target in targets:
                    g=target['hg'];near=[]
                    for c in d.contact:
                        a,b=int(c.geom1),int(c.geom2)
                        if (a==g and b in og)or(b==g and a in og):
                            outward=np.asarray(c.frame[:3])*(1 if a in og else -1)
                            near.append((float(c.dist),outward))
                    if near:
                        gap,outward=min(near,key=lambda v:v[0])
                    else:
                        candidates=[]
                        for other in og:
                            points=np.zeros(6);gap=float(mujoco.mj_geomDistance(m,d,other,g,.2,points))
                            delta=points[3:]-points[:3];nrm=np.linalg.norm(delta)
                            if nrm<1e-10:delta=orr@np.asarray(target['outward_normal_object']);nrm=1.
                            candidates.append((gap,delta/nrm))
                        gap,outward=min(candidates,key=lambda v:v[0])
                    want=orr@np.asarray(target['outward_normal_object'])
                    res.extend(cw*(outward-want))
                    # Use the same explicitly requested shallow gap, not a
                    # separately invented force or penetration target.
                    desired=float(spec.get('material_gap_m',-min(float(spec.get('intended_penetration_m',.002)),.005)))
                    res.append(cw*.2*(gap-desired)/.002)

            spare=float(spec.get('minimum_nonreceiving_object_clearance_m',0.))
            if not 0<=spare<=.03:raise ValueError('Explicit bounded nonreceiving clearance required')
            if spare:
                receiving={x['actor']for x in spec['contacts']};exact_receiving={x['hg']for x in targets};clearance_scope=spec.get('nonreceiving_clearance_scope','actors')
                if clearance_scope not in ['actors','unselected_geometries']:raise ValueError('Explicit nonreceiving scope required')
                for g in hg:
                    actor=next((a for a in ['thumb','index','middle','ring','pinky','palm']if(m.geom(g).name or'').startswith('collision_hand_'+side+'_'+a+'_')),None)
                    if (g not in exact_receiving)if clearance_scope=='unselected_geometries'else(actor not in receiving):
                        gap=min(float(mujoco.mj_geomDistance(m,d,g,other,.1,None))for other in og)
                        res.append(float(spec.get('nonreceiving_clearance_weight',1.))*max(0.,spare-gap)/.002)

            clearance=float(spec.get('minimum_environment_clearance_m',0.))
            if not 0<=clearance<=.03:raise ValueError('Explicit bounded static-support clearance required')
            if clearance:
                env=[g for g in range(m.ngeom)if m.body_weldid[int(m.geom_bodyid[g])]==0 and(m.geom_contype[g]or m.geom_conaffinity[g])]
                for g in hg:
                    pairs=[other for other in env if(m.geom_contype[g]&m.geom_conaffinity[other])or(m.geom_contype[other]&m.geom_conaffinity[g])]
                    if pairs:
                        gap=min(float(mujoco.mj_geomDistance(m,d,g,other,.1,None))for other in pairs)
                        res.append(float(spec.get('environment_clearance_weight',1.))*max(0.,clearance-gap)/.002)

            required=float(spec.get('minimum_object_clearance_m',0.))
            if required>0:
                offsets=np.asarray(spec.get('aperture_sweep_offsets_object_m',[[0.,0.,0.]]),float)
                if offsets.ndim!=2 or offsets.shape[1]!=3 or not 1<=len(offsets)<=16 or not np.isfinite(offsets).all():raise ValueError('Explicit finite object-frame aperture sweep offsets required')
                if not 0<required<=.03:raise ValueError('Explicit open-hand clearance must be within30mm')
                jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacSite(m,d,jp,jr,robot['site']);trans=jp[:,m.jnt_dofadr[robot['wrist_joints'][:3]]]
                if abs(np.linalg.det(trans))<1e-8:raise ValueError('Hand translation axes do not span the proposed corridor')
                for offset in offsets:
                    probe=q.copy();probe[wqa[:3]]+=np.linalg.solve(trans,orr@offset);d.qpos[:]=probe;mujoco.mj_fwdPosition(m,d)
                    for g in hg:
                        gap=min(float(mujoco.mj_geomDistance(m,d,g,other,.1,None))for other in og)
                        res.append(float(spec.get('aperture_clearance_weight',1.))*max(0.,required-gap)/.002)
                d.qpos[:]=q;mujoco.mj_fwdPosition(m,d)

        return np.array(res)
    trials=[];best=None
    for angle in spec['region_azimuth_candidates_rad']:
        set_targets(angle);seed_maps=spec.get('posture_seed_joints_rad',[{}])
        if not isinstance(seed_maps,list)or not 1<=len(seed_maps)<=8:raise ValueError('One to eight explicit posture seeds required')
        seed_trials=[]
        for seed in seed_maps:
            if set(seed)-set(spec['allowed_joints']):raise ValueError('Posture seed uses nonselected joint')
            initial=base.copy()
            for n,v in seed.items():initial[m.jnt_qposadr[names[n]]]=float(v)
            initial[qa]=np.clip(initial[qa],lo,up)
            fit0=solve_dofs(initial,qa,lo,up,lambda q:residual(q,False),max_evaluations=180)
            fit=solve_dofs(fit0['qpos'],qa,lo,up,lambda q:residual(q,True),max_evaluations=160)
            seed_trials.append(fit)
        fit=min(seed_trials,key=lambda x:x['residual_norm']);fwd(fit['qpos']);measures=[]
        for x in targets:
            pw,pn,local=patch(x,op+orr@np.asarray(x['point_object_m']));measures.append(dict(actor=x['actor'],segment=x.get('segment'),point_object_m=(orr.T@(pw-op)).tolist(),material_error_m=float(np.linalg.norm(orr.T@(pw-op)-x['point_object_m'])),normal_opposition=float(-(orr.T@pn)@x['outward_normal_object']),material_point_local_m=local.tolist()))
        row=dict(angle_rad=float(angle),score=fit['residual_norm'],qpos=fit['qpos'].tolist(),targets=targets,measurements=measures,worst=collision_penalty()[1],evaluations=fit['evaluations'],posture_seed_scores=[x['residual_norm']for x in seed_trials],closed_joint_values={n:float(fit['qpos'][m.jnt_qposadr[names[n]]])for n in spec.get('closed_joint_targets_rad',{})});trials.append(row);dump(out/'FIT_PROGRESS.json',dict(trials=trials,accepted=False));print('trial',angle,row['score'],flush=True)
        if best is None or row['score']<best['score']:best=row
    set_targets(best['angle_rad']);anchor=np.array(best['qpos']);fwd(anchor);relp=orr.T@(d.site_xpos[robot['site']]-op);relr=orr.T@d.site_xmat[robot['site']].reshape(3,3)
    ac=[]
    for c in d.contact:
        a,b=int(c.geom1),int(c.geom2)
        if not((a in hi or b in hi)and(int(m.geom_bodyid[a]) in collision_surfaces.body_ids or int(m.geom_bodyid[b]) in collision_surfaces.body_ids)):continue
        other=b if int(m.geom_bodyid[a]) in collision_surfaces.body_ids else a
        ac.append(dict(hand_geom=m.geom(other).name,signed_distance_m=float(c.dist),point_object_m=(orr.T@(c.pos-op)).tolist(),outward_normal_object=(orr.T@(np.asarray(c.frame[:3])*(1 if int(m.geom_bodyid[a]) in collision_surfaces.body_ids else-1))).tolist()))
    dump(out/'ANCHOR_COMPILED_CONTACTS.json',dict(contacts=ac,scope='Actual compiled collision contacts at fitted anchor; geometry only, not force'))
    if r.get('anchor_only'):
        dump(out/'NUMERICAL.json',dict(chosen=best,trials=trials,physics_executed=False,GT_used=False))
        dump(out/'ANCHOR_ONLY_RESULT.json',dict(qpos=anchor.tolist(),chosen=best,model=str(root/'model.mjb'),physics_executed=False))
        return dict(anchor_only=True,chosen=best)
    raise ValueError("The contact fit returns an anchor. Use the current workbench for command export.")
