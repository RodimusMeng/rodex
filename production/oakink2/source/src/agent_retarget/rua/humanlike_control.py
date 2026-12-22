"""Composable original-hand/kinematic/physical comparison and control construction.

No integration, no automatic selection, no scoring/acceptance. Call with explicit
hand, object, times and active roles. Human original joints are not robot joints.
"""
import numpy as np
import mujoco as mj
from ..retarget.hand_model import inventory

DIGITS=('thumb','index','middle','ring','pinky')
TIP_IDS=(4,8,12,16,20)

def exact_indices(clock,times):
    clock=np.asarray(clock,float); times=np.asarray(times,float)
    if clock.ndim!=1 or len(clock)<1 or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):
        raise ValueError('Invalid original clock')
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(times<clock[0]-1e-7) or np.any(times>clock[-1]+1e-7):
        raise ValueError('Select times on this exact archive clock; no extrapolation')
    hi=np.clip(np.searchsorted(clock,times),0,len(clock)-1)
    lo=np.maximum(hi-1,0)
    return np.where(np.abs(clock[lo]-times)<=np.abs(clock[hi]-times),lo,hi)

def original_hand_track(motion, geometry, object_id, side, times):
    """Released same-frame hand joints in the named released-object coordinates.

    Relative quantities cancel the world transform. No fabricated GT contacts or
    assumption about human/robot absolute link lengths; returns numeric witnesses.
    """
    if side not in ('left','right'): raise ValueError('Choose declared hand')
    if not np.array_equal(motion['frame_ids'],geometry['frame_ids']):
        raise ValueError('Original hand and object frame IDs differ')
    clock=motion['relative_time_s']; ids=list(map(str,motion['object_ids']))
    if object_id not in ids: raise ValueError('Choose a released object track')
    idx=exact_indices(clock,times)
    j=np.asarray(geometry[side+'_joints'])[idx]
    T=np.asarray(motion['object_transforms'])[idx,ids.index(object_id)]
    if j.shape!=(len(idx),21,3) or T.shape!=(len(idx),4,4) or not (np.isfinite(j).all() and np.isfinite(T).all()):
        raise ValueError('Missing or malformed original hand/object track')
    # source hand and object transformations share the original frame.
    relative=np.einsum('nji,njk->nik',T[:,:3,:3],(j-T[:,None,:3,3]).transpose(0,2,1)).transpose(0,2,1)
    return dict(source_index=idx, time_s=clock[idx], joint_object_m=relative,
        wrist_object_m=relative[:,0], tips_object_m=relative[:,TIP_IDS],
        thumb_index_separation_m=np.linalg.norm(relative[:,4]-relative[:,8],axis=1),
        digits=DIGITS)

def native_relation_track(model, qpos, times, binding, side, sample_times, *, max_distance_m=.5):
    """Same-model FK and named physical link witnesses, not force or human GT."""
    idx=exact_indices(times,sample_times)
    inv=inventory(model,side)
    body=int(model.body(binding['body_name']).id)
    if 'body_id' in binding and int(binding['body_id'])!=body: raise ValueError('Binding/model body mismatch')
    geoms=[]
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]): continue
        b=int(model.geom_bodyid[g])
        # Rigid descendants only; separately bound articulation needs explicit moving link.
        while b and b!=body and not model.body_jntnum[b]: b=int(model.body_parentid[b])
        if b==body: geoms.append(g)
    if not geoms: raise ValueError('No physical material geometry for bound body')
    P={s:[r['geometry_id'] for r in v['surfaces']] for s,v in inv['actors'].items()}
    P['palm']=inv['palm_surfaces']
    d=mj.MjData(model)
    B=np.asarray(binding.get('body_from_source_m',np.eye(4)),float)
    rows=[]
    for i,t in zip(idx,np.asarray(times)[idx]):
        d.qpos[:]=qpos[i]; mj.mj_fwdPosition(model,d)
        R=d.xmat[body].reshape(3,3);p=d.xpos[body]
        origin=p+R@B[:3,3]; A=R@B[:3,:3]
        local=lambda v:(A.T@(v-origin)).tolist()
        row=dict(time_s=float(t),palm_body_object_m=local(d.xpos[inv['palm_body']]),
                 palm_body_to_object_origin_m=float(np.linalg.norm(d.xpos[inv['palm_body']]-origin)),roles={})
        for s,gs in P.items():
            best=None
            for h in gs:
                for g in geoms:
                    ray=np.zeros(6);v=float(mj.mj_geomDistance(model,d,h,g,max_distance_m,ray))
                    # MuJoCo mesh distance can be zero without a usable witness:
                    # do not treat that as contact or override actual physics.
                    if not np.isfinite(v) or v>=max_distance_m: continue
                    if v==0 and np.linalg.norm(ray[:3]-ray[3:])<1e-10: continue
                    if best is None or v<best[0]: best=(v,h,g,ray)
            if best is None:
                row['roles'][s]={'available':False};continue
            v,h,g,ray=best
            row['roles'][s]=dict(available=True,signed_distance_m=v,hand_geom=model.geom(h).name,
                object_geom=model.geom(g).name,hand_point_object_m=local(ray[:3]),
                object_point_object_m=local(ray[3:]))
        rows.append(row)
    return rows

def guide_tracking_delta(model, guide, actual, clock, parent_commands, *, side, roles, window,
                         gain=.7, sigma_samples=3., blend_s=.25):
    """Return a candidate closed-loop *offline* correction on selected hand channels.

    Actual pose is sampled on the same original clock; no parent change in other
    channels. The caller decides hypothesis and validates with actual physical probe.
    """
    from scipy.ndimage import gaussian_filter1d
    t=np.asarray(clock,float); C=np.asarray(parent_commands,float).copy()
    if not roles or not set(roles)<=set(DIGITS+('wrist',)): raise ValueError('Choose explicit hand roles')
    if C.shape!=(len(t),model.nu):raise ValueError('Parent control clock mismatch')
    ix=exact_indices(actual['reference_source_time_s'] if 'reference_source_time_s' in actual else actual['time_s'],t)
    iq=exact_indices(guide['time_s'],t)
    inv=inventory(model,side)
    selected=[j for x in roles for j in (inv['wrist_coordinates'] if x=='wrist' else inv['actors'][x]['joints'])]
    aids=np.array([a['id'] for j in selected for a in j['actuators']],int)
    qids=model.jnt_qposadr[model.actuator_trnid[aids,0]]
    err=np.asarray(guide['qpos'])[iq[:,None],qids]-np.asarray(actual['qpos'])[ix[:,None],qids]
    if sigma_samples>0:err=gaussian_filter1d(err,float(sigma_samples),axis=0)
    lo,hi=map(float,window)
    if not lo<hi or blend_s<=0 or not 0<=gain<=2:raise ValueError('Choose finite local correction')
    w=np.clip((t-lo)/blend_s,0,1)*np.clip((hi-t)/blend_s,0,1)
    ans=C.copy(); ans[:,aids]+=gain*w[:,None]*err
    limited=model.actuator_ctrllimited[aids].astype(bool); aa=aids[limited]
    ans[:,aa]=np.clip(ans[:,aa],model.actuator_ctrlrange[aa,0],model.actuator_ctrlrange[aa,1])
    return dict(commands=ans, actuator_ids=aids,tracking_error=err)

def fit_guide_material(model, guide, clock, parent_commands, *, side, roles,
                       object_body, anchor_qpos, anchor_time_s, patches,
                       window, release_blend, route_blend_s=.6, blend_in_s=.25,
                       every=5, translation_weight=.15, rotation_weight=.008,
                       finger_weight=.005, max_evaluations=15):
    """Fit caller-selected material points along the original native object guide.

    Each patch explicitly gives hand_geom, hand_local_m, object_body_local_m
    and optional object_body_delta_m (e.g. a small normal preload). The caller
    must identify the actual loaded anatomical roles and appropriate stations.
    This function never assumes each finger follows a force target and never
    edits object coordinates, other hands, unselected joints or the parent.
    It returns candidate commands for the normal workbench->physical path.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation, Slerp
    t=np.asarray(clock,float); C=np.asarray(parent_commands,float)
    if C.shape!=(len(t),model.nu) or not np.isfinite(C).all():raise ValueError('Invalid exact parent command clock')
    if not roles or not set(roles)<=set(DIGITS+('wrist',)):raise ValueError('Choose explicit named hand roles')
    inv=inventory(model,side); b=int(model.body(object_body).id) if isinstance(object_body,str) else int(object_body)
    js=[j for k in roles for j in (inv['wrist_coordinates'] if k=='wrist' else inv['actors'][k]['joints'])]
    aa=np.array([a['id'] for j in js for a in j['actuators']],int)
    jids=model.actuator_trnid[aa,0]; qids=model.jnt_qposadr[jids]
    if len(set(qids))!=len(qids) or np.any(model.jnt_type[jids]<2):raise ValueError('One scalar actuator per selected joint required')
    guides=np.asarray(guide['qpos'])[exact_indices(guide['time_s'],t)];reference=guides[:,qids]
    q0=np.asarray(anchor_qpos,float)
    if q0.shape!=(model.nq,) or not np.isfinite(q0).all():raise ValueError('Bind actual anchor qpos')
    d=mj.MjData(model)
    def update(q):
        d.qpos[:]=q;mj.mj_kinematics(model,d)
    def obj(q):
        update(q);return d.xpos[b].copy(),d.xmat[b].reshape(3,3).copy()
    k=int(exact_indices(t,[anchor_time_s])[0]);a0,R0=obj(q0);g0,G0=obj(guides[k])
    S=Slerp([0.,1.],Rotation.from_matrix(np.stack([G0.T@R0,np.eye(3)])))
    hand_geoms={x['geometry_id'] for name in roles if name!='wrist' for x in inv['actors'][name]['surfaces']}
    if 'wrist' in roles:hand_geoms.update(inv['palm_surfaces'])
    ats=[]
    for p in patches:
        h=int(model.geom(p['hand_geom']).id)
        if h not in hand_geoms:raise ValueError('Material point must belong to a selected hand role')
        hp=np.asarray(p['hand_local_m'],float);bo=np.asarray(p['object_body_local_m'],float)+np.asarray(p.get('object_body_delta_m',[0,0,0]),float)
        if hp.shape!=(3,) or bo.shape!=(3,) or not (np.isfinite(hp).all() and np.isfinite(bo).all()):raise ValueError('Provide finite local material coordinates')
        ats.append((h,hp,bo))
    if not ats:raise ValueError('Provide at least one witnessed material patch')
    lo,hi=map(float,window);end0,end1=map(float,release_blend)
    if not (t[k]<=lo+1e-7 and lo<end0<end1<=hi and route_blend_s>0 and blend_in_s>0 and every>=1):raise ValueError('Choose a contiguous fit and release window on the source clock')
    ids=np.arange(k,np.searchsorted(t,hi),int(every))
    if len(ids)<2:raise ValueError('Need at least two fit anchors')
    lower=np.where(model.jnt_limited[jids],model.jnt_range[jids,0],-np.inf)
    upper=np.where(model.jnt_limited[jids],model.jnt_range[jids,1],np.inf)
    wrist_names={x['id'] for x in inv['wrist_coordinates']}
    weight=np.array([translation_weight if model.jnt_type[j]==mj.mjtJoint.mjJNT_SLIDE else rotation_weight if j in wrist_names else finger_weight for j in jids])
    last=q0[qids].copy();solves=[];witness=[]
    for i in ids:
        q=guides[i].copy();p,R=obj(q);r=min(1.,max(0.,(t[i]-anchor_time_s)/route_blend_s))
        p+= (a0-g0)*(1-r); R=R@S([r]).as_matrix()[0]
        desired=[p+R@bo for h,hp,bo in ats];qref=reference[i]
        def residual(v):
            q[qids]=v;update(q)
            e=[d.geom_xpos[h]+d.geom_xmat[h].reshape(3,3)@hp-target for (h,hp,bo),target in zip(ats,desired)]
            return np.r_[np.ravel(e),(v-qref)*weight,(v-last)*weight*.25]
        seed=np.maximum(np.minimum(last,upper-1e-9),lower+1e-9)
        fit=least_squares(residual,seed,bounds=(lower,upper),max_nfev=int(max_evaluations))
        err=residual(fit.x)[:len(ats)*3].reshape(-1,3)
        last=fit.x;solves.append(last.copy());witness.append(np.linalg.norm(err,axis=1))
    solves=np.asarray(solves)
    values=np.column_stack([np.interp(t,t[ids],solves[:,j]) for j in range(len(aa))])
    def ease(x,y):
        u=np.clip((t-x)/(y-x),0,1);return u*u*(3-2*u)
    w=ease(lo,lo+blend_in_s)*(1-ease(end0,end1))
    # Keep the caller's measured servo feed-forward relative to the original guide.
    target=values+(C[:,aa]-reference)
    output=C.copy();output[:,aa]=(1-w[:,None])*C[:,aa]+w[:,None]*target
    limited=model.actuator_ctrllimited[aa].astype(bool); a_lim=aa[limited]
    output[:,a_lim]=np.clip(output[:,a_lim],model.actuator_ctrlrange[a_lim,0],model.actuator_ctrlrange[a_lim,1])
    return dict(commands=output,actuator_ids=aa,anchor_times_s=t[ids],
                kinematic_patch_residual_m=np.asarray(witness),physics_steps=0)
