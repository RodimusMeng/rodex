"""Opt-in local material-point control construction; no session, tool or integration.

Measured qpos, target body transform, the source hand reference and the exact
parent commands are supplied by the caller. The returned deltas are hypotheses
for the caller's existing control-artifact path, not a selected control or signoff.
"""
from threading import Lock
import numpy as np
import mujoco as mj
from .contact_iteration import _method, _plain, _under
from .control_window import PositionServoTracking

_lp_lock = Lock()

def solve(model, measured, target_transform, hand_reference, parent_commands, *, body_id, patches,
          actuators, clearance_pairs=(), required_wrench_world=None, posture_weight=.01,
          max_evaluations=45, load_fraction=1., wrench_policy='exact'):
    """Local coordinates are geom-local for the hand and body-local for the tracked object."""
    m=model
    from ..retarget.hand_model import inventory
    servo=PositionServoTracking(m)
    actors={};hand_geoms=set()
    for side in ('left','right'):
        try: h=inventory(m,side)
        except ValueError: continue
        roles=h['actors'];hand_geoms.update(h['palm_surfaces']);hand_geoms.update(g['geometry_id'] for dig in roles.values() for g in dig['surfaces'])
        for a in h['wrist_coordinates']+[j for digit in roles.values() for j in digit['joints']]:
            for drive in a['actuators']: actors[drive['name']]=side
    if not actuators or len(set(actuators))!=len(actuators) or any(a not in actors for a in actuators):
        raise ValueError('Choose named actuators on the compiled hand/wrist inventory.')
    aid=np.array([m.actuator(a).id for a in actuators]); where={a:i for i,a in enumerate(servo.actuator)}
    if any(a not in where for a in aid):raise ValueError('This local solver supports scalar unit position servos.')
    si=[where[a] for a in aid]; ix=servo.qpos[si]; joint=servo.joint[si]
    if len(set(ix))!=len(ix):raise ValueError('Use one actuator per scalar coordinate.')
    if not patches or not 0<=posture_weight or not np.isfinite(posture_weight):raise ValueError('Supply contact patches and finite posture weight.')
    d=mj.MjData(m);d.qpos[:]=measured;mj.mj_forward(m,d)
    T=np.asarray(target_transform,float); R=T[:3,:3]; p=T[:3,3]
    src_R=d.xmat[body_id].reshape(3,3).copy();src_p=d.xpos[body_id].copy()
    from agent_retarget.rigid_load import RigidLoadScope
    rigid=RigidLoadScope(m,body_id)
    center=p+R@(src_R.T@(rigid.center(d)-src_p)) if rigid.mass>0 else p
    from .contact_diagnostics import nearest_material_surface, _unmet_wrench as residual_wrench
    normal_sources=[];fixed=[];pts=[];normals=[];hand_axes=[];attached=[];mus=[];caps=[];names=[];material=[];surface_evidence=[]
    for spec in patches:
        hg=m.geom(spec['hand_geom']).id; og=m.geom(spec['object_geom']).id
        if not _under(m,int(m.geom_bodyid[og]),body_id):raise ValueError('Object patch geometry belongs to a different tracked body.')
        if int(m.geom_bodyid[og])!=body_id:
            # Explicitly rigid descendants only. An articulated mechanism needs its own link target.
            k=int(m.geom_bodyid[og])
            while k!=body_id:
                if m.body_jntnum[k]:raise ValueError('Choose the tracked moving link for an articulated material patch.')
                k=int(m.body_parentid[k])
        chain=set();k=int(m.geom_bodyid[hg])
        while k:
            chain.update(range(m.body_jntadr[k],m.body_jntadr[k]+m.body_jntnum[k]));k=int(m.body_parentid[k])
        if hg not in hand_geoms:raise ValueError('Choose a compiled hand material surface for the hand side.')
        if not chain.intersection(joint):fixed.append(spec['hand_geom'])
        ray=np.zeros(6); sd=mj.mj_geomDistance(m,d,hg,og,1.,ray)
        if sd>=1. and not ('hand_local_m' in spec and 'object_local_m' in spec):
            raise ValueError('Separated geometry has no measured nearest patch within one metre; supply local points.')
        a=np.asarray(spec.get('hand_local_m',d.geom_xmat[hg].reshape(3,3).T@(ray[:3]-d.geom_xpos[hg])))
        b=np.asarray(spec.get('object_local_m',src_R.T@(ray[3:]-src_p)))
        v=spec.get('inward_normal_object'); n=None if v is None else np.asarray(v,float)
        normal_source='specified' if n is not None else 'unavailable'
        if n is None:
            contact=min((c for c in d.contact if {c.geom1,c.geom2}=={hg,og}),key=lambda c:c.dist,default=None)
            if contact is not None:
                normal_source='measured_contact'
                n=src_R.T@(np.asarray(contact.frame[:3])*(1 if contact.geom2==og else -1))
            elif 0.<sd<1. and 'object_local_m' not in spec and 'hand_local_m' not in spec:
                separation=ray[3:]-ray[:3]
                if np.linalg.norm(separation)>1e-10:
                    n=src_R.T@separation
                    normal_source='predicted_nearest_pair_inward'
        normal_sources.append(dict(source=normal_source,signed_distance_m=float(sd) if sd<1. else None))
        if n is not None and (n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-12):raise ValueError('Invalid local normal.')
        if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (a,b)):raise ValueError('Invalid local patch.')
        # A requested material point must be interpreted in its declared frame.
        # Report actual geometry rather than silently projecting or rejecting a
        # valid unusual hypothesis. Parent scene remains untouched.
        def surface_witness(geom,point):
            try:return nearest_material_surface(m,d,geom,point)
            except (OSError,ImportError,ValueError,TypeError,FloatingPointError,IndexError) as exc:
                return dict(status='surface_diagnostic_unavailable',reason=str(exc))
        hand_surface=surface_witness(hg,d.geom_xpos[hg]+d.geom_xmat[hg].reshape(3,3)@a)
        object_surface=surface_witness(og,src_p+src_R@b)
        hinfo=dict(geometry=spec['hand_geom'],status=hand_surface['status'])
        oinfo=dict(geometry=spec['object_geom'],status=object_surface['status'])
        if hand_surface['status']=='available':
            hinfo.update(off_surface_m=hand_surface['distance_m'],nearest_hand_geom_local_m=hand_surface['surface_geom_local_m'],method=hand_surface['method'])
        if object_surface['status']=='available':
            oinfo.update(off_surface_m=object_surface['distance_m'],nearest_object_body_local_m=(src_R.T@(np.asarray(object_surface['surface_world_m'])-src_p)).tolist(),
                         nearest_object_geom_local_m=object_surface['surface_geom_local_m'],method=object_surface['method'])
        surface_evidence.append(dict(hand=hinfo,object=oinfo,object_point_frame='tracked_body_local',hand_point_frame='hand_geometry_local'))
        pts.append(p+R@b); attached.append((hg,a));normals.append(None if n is None else R@(n/np.linalg.norm(n)))
        mus.append(float(spec.get('friction',max(m.geom_friction[hg,0],m.geom_friction[og,0])))); caps.append(spec.get('normal_limit_N',np.inf))
        hv=spec.get('hand_normal_local')
        if hv is not None:
            hv=np.asarray(hv,float)
            if n is None or hv.shape!=(3,) or not np.isfinite(hv).all() or np.linalg.norm(hv)<1e-10:
                raise ValueError('A local hand normal requires a counterpart and finite nonzero vector.')
            hv=hv/np.linalg.norm(hv)
        hand_axes.append(hv)
        names.append([spec['hand_geom'],spec['object_geom']])
        material.append(dict(spec,hand_local_m=a.tolist(),object_local_m=b.tolist(),
                             **({'inward_normal_object':(n/np.linalg.norm(n)).tolist()} if n is not None and 'inward_normal_object' not in spec else {})))
    pairs=[(m.geom(a).id,m.geom(b).id,float(g)) for a,b,g in clearance_pairs]
    def measure(q):
        d.qpos[:]=q;mj.mj_kinematics(m,d)
        diff=np.stack([d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@a-pt for (g,a),pt in zip(attached,pts)])
        ds=np.array([mj.mj_geomDistance(m,d,a,b,max(0.15,g+0.01),None) for a,b,g in pairs])
        return diff,ds
    if not np.isfinite(load_fraction) or load_fraction<0:raise ValueError('Use a finite nonnegative load_fraction.')
    if wrench_policy not in ('exact','force_balance_preview'):raise ValueError('Choose exact or force_balance_preview.')
    # Reuse the historical cone solver. Its forces act on the object. Balance
    # their opposite hand reactions with the selected unit position servos.
    demand=None; allocation=None; forces=None; counterexample=None; approximate=False; dofs=servo.dof[si]; kp=m.actuator_gainprm[aid,0]
    if required_wrench_world is not None and all(n is not None for n in normals):
        with _lp_lock:
            allocation=_method('contact_cycle').friction_wrench_feasibility(pts,normals,mus,center,required_wrench_world,caps)
        if allocation['discretized_model_feasible'] and load_fraction:
            forces=np.asarray(allocation['proposed_patch_forces_N'])
            demand=forces*load_fraction
        elif not allocation['discretized_model_feasible']:
            try:
                with _lp_lock:
                    counterexample=residual_wrench(pts,normals,mus,center,required_wrench_world,caps)
            except (ValueError,FloatingPointError,TypeError,RuntimeError) as exc:
                counterexample=dict(status='diagnostic_unavailable',reason=str(exc))
            if (wrench_policy=='force_balance_preview' and load_fraction and counterexample.get('force_only_feasible')
                    and 'patch_forces_N' in counterexample):
                forces=np.asarray(counterexample['patch_forces_N']);demand=forces*load_fraction;approximate=True
    def reaction():
        mj.mj_comPos(m,d)
        tau=np.zeros(len(aid))
        for (g,a),f in zip(attached,demand):
            jac=np.zeros((3,m.nv))
            mj.mj_jac(m,d,jac,None,d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@a,int(m.geom_bodyid[g]))
            tau+=jac[:,dofs].T@f
        return tau
    def residual(q):
        dif,dist=measure(q)
        facing=[.015*(d.geom_xmat[g].reshape(3,3)@axis-norm) for (g,_),axis,norm in zip(attached,hand_axes,normals) if axis is not None]
        load=[]
        if demand is not None:
            # Penalize gaps at force-bearing patches and servo headroom
            # violations in the same optimization as hand pose and clearance.
            weights=np.linalg.norm(demand,axis=1)
            tau=reaction(); u=q[ix]+tau/kp
            limited=m.actuator_forcelimited[aid].astype(bool)
            lim=m.actuator_forcerange[aid[limited]]
            load=np.r_[(dif*(weights/(1.+weights))[:,None]).ravel(),
                       u-np.clip(u,lo,hi),(tau[limited]-np.clip(tau[limited],lim[:,0],lim[:,1]))/kp[limited]]
        return np.r_[load,dif.ravel(),np.minimum(dist-[g for _,_,g in pairs],0),np.ravel(facing),posture_weight*(q[ix]-hand_reference[ix])]
    lo=np.where(m.jnt_limited[joint],m.jnt_range[joint,0],-np.inf)
    hi=np.where(m.jnt_limited[joint],m.jnt_range[joint,1],np.inf)
    lo=np.maximum(lo,np.where(m.actuator_ctrllimited[aid],m.actuator_ctrlrange[aid,0],-np.inf))
    hi=np.minimum(hi,np.where(m.actuator_ctrllimited[aid],m.actuator_ctrlrange[aid,1],np.inf))
    before,old_gap=measure(measured)
    fit=_method('contact_cycle').solve_dofs(measured,ix,lo,hi,residual,max_evaluations=max_evaluations)
    after,gap=measure(fit['qpos']); feasible=None
    command=fit['qpos'][ix].copy()
    drive=dict(status='geometry_only',load_fraction=load_fraction,normals=normal_sources)
    if demand is not None:
        tau=reaction()
        limited=m.actuator_forcelimited[aid].astype(bool)
        lim=m.actuator_forcerange[aid[limited]]
        used=tau.copy();used[limited]=np.clip(used[limited],lim[:,0],lim[:,1])
        command=np.clip(command+used/kp,lo,hi)
        drive.update(status='force_balance_preview' if approximate else 'coupled',patch_forces_N=demand,required_servo_effort=tau,
            requested_load_fraction=load_fraction,applied_load_fraction=load_fraction,
            **({'unmet_wrench_world':counterexample['residual_wrench_world'],
                'wrench_exactly_feasible':False,'scope':'Explicit owner-requested approximation; unresolved moment needs real short-window evidence.'} if approximate else {}),
            servo_preload=command-fit['qpos'][ix],unrealized_effort=tau-(command-fit['qpos'][ix])*kp,
            meaning='Local J transpose f / position gain, no gravity or velocity compensation. Verify with measured loads.')
    elif allocation is not None and not allocation['discretized_model_feasible']:
        drive.update(status='no_feasible_patch_allocation',requested_load_fraction=load_fraction,applied_load_fraction=0.,
                     meaning='No predicted allocation; this branch applies no wrench-derived preload. Changing only load_fraction will not change its control fit.')
    elif required_wrench_world is not None and allocation is None:drive.update(status='missing_normals')
    if required_wrench_world is not None and any(n is None for n in normals):
        feasible=dict(status='missing_contact_normal',meaning='Supply observed or hypothesized object-local inward normals for separated pairs.')
    elif required_wrench_world is not None:
        constraints=None
        if np.all(m.actuator_forcelimited[aid]):
            mj.mj_forward(m,d); dofs=np.asarray(servo.dof)[si]; jac=[]
            for g,a in attached:
                jacp=np.zeros((3,m.nv))
                mj.mj_jac(m,d,jacp,None,d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@a,int(m.geom_bodyid[g]))
                jac.append(jacp[:,dofs])
            constraints=dict(contact_jacobians=np.asarray(jac),actuator_moment=np.eye(len(aid)),
                    hand_bias_minus_passive=(d.qfrc_bias-d.qfrc_passive)[dofs],actuator_force_bounds=m.actuator_forcerange[aid])
        feasible=allocation
        if constraints is not None:
            with _lp_lock:
                feasible=_method('contact_cycle').friction_wrench_feasibility(pts,normals,mus,center,required_wrench_world,caps,actuator_constraints=constraints)
        feasible['included_selected_motor_force_limits']=constraints is not None
        if not allocation['discretized_model_feasible']:
            feasible['counterexample']=counterexample
            if counterexample and counterexample.get('force_only_feasible') and wrench_policy=='exact':
                feasible['owner_option']='For a justified approximate preload hypothesis, select wrench_policy=force_balance_preview and explicitly measure. Exact wrench remains infeasible; compare residual moment and actual support.'
        elif not feasible['discretized_model_feasible']:
            feasible['counterexample']=dict(status='actuator_equilibrium_unmet',force_only_feasible=True,
                scope='Specified contacts balance the requested wrench before shared motor constraints, but not under the selected actuator equilibrium. Try different actuation/contact topology; not measured.')
        feasible['assumptions']='Quasistatic, unselected hand coordinates held, no unmodeled contacts. Requested wrench is the residual to be supplied by chosen patches.'
    return _plain(dict(pairs=names,material_patches=material,material_surface_evidence=surface_evidence,
        fixed_patches=fixed,world_material_targets_m=pts,before_patch_error_m=np.linalg.norm(before,axis=1),
        predicted_patch_error_m=np.linalg.norm(after,axis=1),clearance_pairs=clearance_pairs,before_clearance_m=old_gap,
        predicted_clearance_m=gap,load_guidance=drive,actuator_delta_from_parent=dict(zip(actuators,command-parent_commands[aid])),
        wrist_and_digit_posture_targets=hand_reference[ix],solver_evaluations=fit['evaluations'],optimizer_converged=fit['numerical_converged'],
        target_wrench_at_object_com_world=required_wrench_world,static_wrench_prediction=feasible,
        physics_steps=0,scope='FK at measured neighbor poses, hand constrained toward same-clock kinematic reference. Wrench assumes specified contacts, friction and caps. Test actual tracking, surfaces, loads and release with short physics.'))


def wrist_residual_translation(model, measured_qpos, actual_pose, target_pose, *, hand_side,
                               gain=1., max_translation_m=None):
    """Map an explicit object translation residual through this hand's compiled wrist axes.

    Does not modify any digit or orientation command or imply that the grip remains stable.
    All inputs/outputs are on the caller's chosen same-clock frame.
    """
    from ..retarget.hand_model import inventory
    from scipy.spatial.transform import Rotation
    actual, target = np.asarray(actual_pose,float),np.asarray(target_pose,float)
    q=np.asarray(measured_qpos,float)
    if (actual.shape!=(7,) or target.shape!=(7,) or q.shape!=(model.nq,) or
            not all(np.isfinite(x).all() for x in (actual,target,q)) or not np.isfinite(gain)):
        raise ValueError('Provide finite same-clock poses, qpos and gain.')
    residual=target[:3]-actual[:3]
    displacement=residual*gain
    if max_translation_m is not None:
        cap=float(max_translation_m)
        if not np.isfinite(cap) or cap<0:raise ValueError('Choose a finite nonnegative translation cap.')
        length=float(np.linalg.norm(displacement))
        if length>cap:displacement*=cap/length
    inv=inventory(model,hand_side);servos=PositionServoTracking(model);joints=set(inv['wrist_joints'])
    data=mj.MjData(model);data.qpos[:]=q;mj.mj_kinematics(model,data)
    selected=[(int(a),int(j)) for a,j in zip(servos.actuator,servos.joint)
              if int(j) in joints and model.jnt_type[int(j)]==int(mj.mjtJoint.mjJNT_SLIDE)]
    if not selected:raise ValueError('This hand has no independent wrist translation servos; choose material-point fit.')
    axes=np.stack([data.xaxis[j] for _,j in selected],axis=1)
    correction=np.linalg.lstsq(axes,displacement,rcond=None)[0]
    angle=float(np.degrees((Rotation.from_quat(actual[[4,5,6,3]]).inv()*Rotation.from_quat(target[[4,5,6,3]])).magnitude()))
    return dict(actuator_delta_from_parent={model.actuator(a).name:float(v) for (a,_),v in zip(selected,correction)},
        residual_world_m=residual.tolist(),projected_translation_world_m=(axes@correction).tolist(),
        object_rotation_error_deg=angle,physics_steps=0)

def compose_anchor_edits(anchors, window_s, *, missing, end):
    """Build continuous command edits on arbitrary original-clock anchors.
    
    Each anchor has target_time_s and actuator_delta_from_parent (from solve or
    your own computation), or release=True. Explicitly choose missing='retain'
    or 'zero', and end='retain' or 'return'. This never chooses your grip, window
    or channels and does not apply the edits. The existing artifact consumer
    verifies the selected parent and actual limits.
    """
    a,b=map(float,window_s)
    if missing not in ('retain','zero') or end not in ('retain','return'):
        raise ValueError('Choose missing retain/zero and end retain/return explicitly.')
    if not np.isfinite([a,b]).all() or not a<b or not anchors:raise ValueError('Choose ordered anchors in a nonempty source-clock window.')
    times=[float(x['target_time_s']) for x in anchors]
    if not np.isfinite(times).all() or times!=sorted(set(times)) or not a<=times[0]<=times[-1]<=b:
        raise ValueError('Anchors must be strictly ordered within the selected window.')
    names=sorted({n for row in anchors for n in row.get('actuator_delta_from_parent',{})})
    edits=[]
    for name in names:
        pts={a:0.};last=0.
        for t,row in zip(times,anchors):
            d=row.get('actuator_delta_from_parent',{})
            if row.get('release'):
                if d:raise ValueError('A release anchor cannot simultaneously supply offsets.')
                last=0.
            elif name in d:last=float(d[name])
            elif missing=='zero':last=0.
            if not np.isfinite(last):raise ValueError('Nonfinite anchor offset.')
            pts[t]=last
        if b not in pts:pts[b]=last if end=='retain' else 0.
        elif end=='return' and pts[b]!=0:
            raise ValueError('The final anchor retains an offset; choose end retain or specify a later release.')
        if any(abs(v)>1e-12 for v in pts.values()):
            edits.append(dict(channel='command',name=name,delta_waypoints=[[s,v] for s,v in sorted(pts.items())]))
    return edits


def hand_actuator_names(model, side, *, digits=(), include_wrist=True):
    """Get compiled scalar unit position servos through hand anatomy, not name substrings."""
    from ..retarget.hand_model import inventory
    h=inventory(model,side);servos=PositionServoTracking(model)
    if len(set(digits))!=len(digits) or any(x not in h['actors'] for x in digits):
        raise ValueError('Choose distinct actual hand digits.')
    js=set(h['wrist_joints']) if include_wrist else set()
    for digit in digits:
        js.update(j['id'] for j in h['actors'][digit]['joints'])
    return [model.actuator(int(a)).name for a,j in zip(servos.actuator,servos.joint) if int(j) in js]


def guide_grip(model, poses, gt=None, object_id=None, *, side, window, gain, max_move_m,
               blend_s, rotation_gain=0., max_rotation_rad=0., weights=None):
    """Retain the grip; apply a bounded object GT residual at the actual wrist. No trial or ranking.
    Pass (recorded_draft_result, object_id) or (model, poses, gt, object_id). Optional weights
    (one per measured sample) select actual loaded intervals. Caller owns the contact hypothesis.
    Returns only the selected time slice for write_applied_edits. Never freezes other drives.
    """
    from scipy.spatial.transform import Rotation
    from ..retarget.hand_model import inventory
    if isinstance(model, dict):
        if gt is not None or object_id is not None or not isinstance(poses, str):
            raise ValueError('Use the recorded data and its object ID together, without overrides.')
        model, poses, gt, object_id = model['model'], model['poses'], model['gt'], poses
    if gt is None or object_id is None:
        raise ValueError('Supply recorded data and object ID or the full model, poses, GT and ID.')
    h=inventory(model,side)
    drives=hand_actuator_names(model,side)
    if len(drives)!=6:raise ValueError('Use explicit material-point drives for this hand profile.')
    ids=np.asarray([model.actuator(n).id for n in drives])
    if (ids<0).any():raise ValueError('Use named drives from the same model.')
    dofs=model.jnt_dofadr[model.actuator_trnid[ids,0]]
    if len(set(dofs))!=6:raise ValueError('Expected six independent wrist drives.')
    if not isinstance(poses,dict):
        from .probe_trace import load_arrays
        poses=load_arrays(poses,'qpos','ctrl','time_s')
    t=gt['time_s'];a=gt['objects'][object_id]
    clock=poses['reference_source_time_s' if 'reference_source_time_s' in poses else 'time_s']
    if not np.array_equal(t,clock):
        # A staged probe can expose GT for a strict subinterval of the same recording.
        start=np.searchsorted(clock,t[0]) if len(t) else len(clock)
        span=slice(start,start+len(t))
        if not len(t) or not np.array_equal(t,clock[span]):
            raise ValueError('Use the same measured samples for GT and commands.')
        poses={key:poses[key][span] for key in ('ctrl','qpos')}
        if weights is not None and np.shape(weights)==np.shape(clock):
            weights=np.asarray(weights)[span]
    w=np.ones(len(t)) if weights is None else np.asarray(weights,float)
    lo,hi=window
    if (not np.isfinite([lo,hi,gain,max_move_m,blend_s,rotation_gain,max_rotation_rad]).all()
        or min(max_move_m,max_rotation_rad)<0 or blend_s<=0 or hi<=lo
        or w.shape!=t.shape or not np.isfinite(w).all() or np.any((w<0)|(w>1))):
        raise ValueError('Choose finite wrist bounds, blend duration and weights in [0,1].')
    ix=np.flatnonzero((t>=lo-1e-9)&(t<=hi+1e-9))
    if len(ix)<3 or abs(t[ix[0]]-lo)>1e-8 or abs(t[ix[-1]]-hi)>1e-8:
        raise ValueError(
            f'Requested correction [{lo:g}, {hi:g}] s, measured coverage [{t[0]:g}, {t[-1]:g}] s. '
            'Use at least three exact samples from the measured time_s, with room for both blends. '
            'Measure the longer interval first if the correction needs it.')
    base=poses['ctrl'][ix];u=base.copy()
    fade=np.clip(np.minimum(t[ix]-lo,hi-t[ix])/blend_s,0,1);fade[[0,-1]]=0
    d=mj.MjData(model);body=h['palm_body']
    J=np.empty((3,model.nv));W=np.empty_like(J)
    kinds=model.jnt_type[model.actuator_trnid[ids,0]]
    linear=kinds==mj.mjtJoint.mjJNT_SLIDE
    if linear.sum()!=3 or (kinds==mj.mjtJoint.mjJNT_HINGE).sum()!=3:
        raise ValueError('Expected three slide and three hinge drives at the wrist.')
    def bound(x,cap):return x*min(1.,cap/max(np.linalg.norm(x),1e-15))
    for n,k in enumerate(ix):
        fraction=w[k]*fade[n]
        if not fraction:continue
        d.qpos[:]=poses['qpos'][k];mj.mj_kinematics(model,d);mj.mj_comPos(model,d)
        anchor=d.xpos[body]
        mj.mj_jac(model,d,J,W,anchor,body)
        rot=bound(np.deg2rad(a['rotation_vector_deg'][k])*rotation_gain,max_rotation_rad)
        # A Cartesian angular bound alone does not bound the individual Euler drives.
        # Damp the weak direction near gimbal lock, then enforce the caller's
        # angular radius on both the drive increment and its physical effect.
        R=W[:,dofs[~linear]]
        step=np.zeros(6)
        if np.any(rot):
            U,s,Vt=np.linalg.svd(R,full_matrices=False)
            ang=Vt.T@((s/(s*s+0.0025))*(U.T@rot))
            ang*=min(1.,max_rotation_rad/max(np.linalg.norm(ang),np.linalg.norm(R@ang),1e-15))
            step[~linear]=ang
        # Compensate only the achievable rotation around the measured material.
        move=bound(gain*a['translation_m'][k]+np.cross(R@step[~linear],anchor-a['actual_xyz_wxyz'][k,:3]),max_move_m)
        slide=np.linalg.solve(J[:,dofs[linear]],move-J[:,dofs[~linear]]@step[~linear])
        step[linear]=bound(slide,max_move_m)
        u[n,ids]+=fraction*step
    return dict(proposed=u,times=t[ix],parent_applied=base)


def guide_relative_grip(p, object_id, relative_to, *, side, window, gain, rotation_gain,
                        max_move_m, max_rotation_rad, blend_s, axis=None, weights=None):
    """Bound a loaded wrist correction in the measured receiver frame. No selection or trial.
    p is recorded_draft or a staged recorded_probe(...,relative_to=...). Axis, if
    used, is a directed local receiver axis, never an assumed world up direction.
    Return write_applied_edits kwargs on the exact, unchanged parent commands.
    """
    from scipy.spatial.transform import Rotation
    if object_id==relative_to:
        raise ValueError('Choose distinct held and supporting objects.')
    gt=p['gt']; items=gt['objects']
    if not {object_id,relative_to}.issubset(items):
        raise ValueError('Include both objects on the same source clock (probe: relative_to=...).')
    a,b=items[object_id],items[relative_to]
    def rot(poses):
        return Rotation.from_quat(poses[:,[4,5,6,3]])
    x,y=a['actual_xyz_wxyz'],b['actual_xyz_wxyz']
    g,h=a['target_xyz_wxyz'],b['target_xyz_wxyz']
    # Carry the target object together with the measured receiver. Its world
    # pose still matters, but the other hand controls that independent error.
    R=rot(y); change=R*rot(h).inv()
    delta=y[:,:3]+change.apply(g[:,:3]-h[:,:3])-x[:,:3]
    residual=change*rot(g)*rot(x).inv()
    if axis is None:
        rv=residual.as_rotvec()
    else:
        v=np.asarray(axis,float)
        if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-12:
            raise ValueError('Provide a finite, nonzero 3D axis in the receiver frame.')
        e=R.apply(v/np.linalg.norm(v))
        q=residual.as_quat()
        t=gt['time_s']; ix=(t>=window[0]-1e-9)&(t<=window[1]+1e-9)
        proj=np.sum(q[ix,:3]*e[ix],axis=1); real=q[ix,3]
        if np.any(np.hypot(proj,real)<1e-8):
            raise ValueError('Twist is undefined at an inverted axis; choose a shorter aligned interval.')
        # Unwrap only the requested interval. A previous turn is not a new error.
        twist=2*np.arctan2(proj,real)
        rv=np.zeros_like(e)
        rv[ix]=e[ix]*np.unwrap(np.arctan2(np.sin(twist),np.cos(twist)))[:,None]
    world=dict(a,translation_m=delta,rotation_vector_deg=np.rad2deg(rv))
    return guide_grip(p['model'],p['poses'],dict(gt,objects={object_id:world}),object_id,
                      side=side,window=window,gain=gain,rotation_gain=rotation_gain,
                      max_move_m=max_move_m,max_rotation_rad=max_rotation_rad,
                      blend_s=blend_s,weights=weights)



def gt_material_correction(model, q, parent, gt, k, *, actuators, stations, fraction=1., **bounds):
    """Move selected hand material points by the object GT residual at a measured sample.
    gt is object_gt(... )["objects"][oid] in world coordinates. Each station specifies
    hand_geom/local_m and optionally object_local_m for a witnessed grip point in GT coordinates.
    The latter carries the chosen object-local point forward; otherwise retain today's relative grip.
    """
    from scipy.spatial.transform import Rotation
    if gt.get('frame')!='world' or not 0<fraction<=1:
        raise ValueError('Use a world object track and correction fraction in (0,1].')
    a=gt['actual_xyz_wxyz'][k];b=gt['target_xyz_wxyz'][k]
    def rot(x):return Rotation.from_quat(x[[4,5,6,3]])
    d=mj.MjData(model);d.qpos[:]=q;mj.mj_fwdPosition(model,d)
    edits=[]
    for s in stations:
        g=model.geom(s['hand_geom']).id
        x=d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@np.asarray(s['local_m'],float)
        point=np.asarray(s['object_local_m'],float) if 'object_local_m' in s else rot(a).inv().apply(x-a[:3])
        y=b[:3]+rot(b).apply(point)
        edits.append(dict(s,target_world_m=x+fraction*(y-x)))
    return point_jacobian_correction(model,q,parent,actuators=actuators,stations=edits,**bounds)


def point_jacobian_correction(model, measured_qpos, parent_commands, *, actuators, stations,
                              damping=.001, max_slide_m=.01, max_hinge_rad=.12):
    """One weighted damped linearized step for explicitly chosen material points.

    stations=[{hand_geom, local_m, target_world_m, weight?}]. A target can be
    a source-GT material point or actual object point selected by the owner.
    Return only selected actuator offsets from the explicit parent commands;
    other hand/source tracks are untouched. No contact, force or feasibility claim.
    """
    q=np.asarray(measured_qpos,float);u=np.asarray(parent_commands,float)
    if q.shape!=(model.nq,) or u.shape!=(model.nu,) or not np.isfinite(q).all() or not np.isfinite(u).all():
        raise ValueError('Choose same-model measured qpos and parent commands.')
    if not actuators or len(set(actuators))!=len(actuators) or not stations or not np.isfinite([damping,max_slide_m,max_hinge_rad]).all() or min(damping,max_slide_m,max_hinge_rad)<0:
        raise ValueError('Choose distinct drives, stations and finite nonnegative bounds.')
    servo=PositionServoTracking(model);where={int(a):i for i,a in enumerate(servo.actuator)}
    aa=np.asarray([model.actuator(n).id for n in actuators])
    if any(int(a) not in where for a in aa):raise ValueError('Choose scalar position servos.')
    si=np.asarray([where[int(a)] for a in aa]);js=servo.joint[si];dofs=servo.dof[si]
    if len(set(dofs))!=len(dofs):raise ValueError('Choose one actuator per scalar coordinate.')
    from ..retarget.hand_model import inventory
    hands=[]
    for side in ('left','right'):
        try:h=inventory(model,side)
        except ValueError:continue
        hs=set(h['palm_surfaces'])|{s['geometry_id'] for dig in h['actors'].values() for s in dig['surfaces']}
        hj=set(h['wrist_joints'])|{j['id'] for dig in h['actors'].values() for j in dig['joints']}
        hands.append((hs,hj))
    if not any(set(map(int,js))<=hj for _,hj in hands):raise ValueError('Select drives of one compiled hand only.')
    d=mj.MjData(model);d.qpos[:]=q;mj.mj_fwdPosition(model,d);A=[];b=[];evidence=[]
    for st in stations:
        g=model.geom(st['hand_geom']).id;local=np.asarray(st['local_m'],float);goal=np.asarray(st['target_world_m'],float);w=float(st.get('weight',1.))
        if not any(g in hs and set(map(int,js))<=hj for hs,hj in hands):raise ValueError('Station does not belong to selected hand.')
        if local.shape!=(3,) or goal.shape!=(3,) or not np.isfinite(local).all() or not np.isfinite(goal).all() or not np.isfinite(w) or w<=0:raise ValueError('Choose finite material point and positive weight.')
        point=d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@local;jp=np.zeros((3,model.nv));jw=np.zeros_like(jp)
        mj.mj_jac(model,d,jp,jw,point,int(model.geom_bodyid[g]));res=goal-point
        A.append(np.sqrt(w)*jp[:,dofs]);b.append(np.sqrt(w)*res);evidence.append(dict(hand_geom=st['hand_geom'],residual_world_m=res.tolist()))
    J=np.vstack(A);r=np.concatenate(b)
    dq=np.linalg.lstsq(np.vstack([J,damping*np.eye(len(aa))]),np.r_[r,np.zeros(len(aa))],rcond=None)[0]
    caps=np.where(model.jnt_type[js]==int(mj.mjtJoint.mjJNT_SLIDE),max_slide_m,max_hinge_rad);dq=np.clip(dq,-caps,caps)
    desired=u[aa]+dq;lim=model.actuator_ctrllimited[aa].astype(bool)
    desired[lim]=np.clip(desired[lim],model.actuator_ctrlrange[aa[lim],0],model.actuator_ctrlrange[aa[lim],1])
    dq=desired-u[aa]
    return dict(actuator_delta_from_parent={name:float(x) for name,x in zip(actuators,dq)},weighted_residual_norm_m=float(np.linalg.norm(r)),linearized_residual_norm_m=float(np.linalg.norm(r-J@dq)),stations=evidence,physics_steps=0)
