"""Reusable operation patterns on current source goals, sealed observations and named hand material surfaces."""
import numpy as np


def feedback(data, window_s=None, anchors=(), include_series=False):
    rows=data['observations']
    if window_s is not None:
        rows=[r for r in rows if window_s[0]-1e-9<=r['time_s']<=window_s[1]+1e-9]
    if not rows:return dict(status='no_samples',window_s=window_s)
    t=np.asarray([r['time_s'] for r in rows]);p=np.asarray([r['position_m'] for r in rows])
    groups=sorted({k for r in rows for k in r['wrenches_world_com']})
    partner=sorted({k for r in rows for k in r.get('partner_wrenches_world_com',{})})
    loads={g:np.asarray([r['wrenches_world_com'].get(g,[0.]*6) for r in rows]) for g in groups}
    def summarize(a):
        i=int(np.argmax(np.linalg.norm(a[:,:3],axis=1)))
        return dict(first=a[0].tolist(),last=a[-1].tolist(),peak_force_N=a[i,:3].tolist(),
                    peak_time_s=float(t[i]),peak_moment_Nm=float(np.max(np.linalg.norm(a[:,3:],axis=1))))
    g=np.asarray(rows[0].get('gravity_force_world_n',[0.,0.,0.]));weight=float(np.linalg.norm(g))
    up=-g/weight if weight else np.array([0.,0.,1.])
    hand=sum((a for k,a in loads.items() if k.startswith(('left_','right_'))),np.zeros((len(rows),6)))
    environment=sum((a for k,a in loads.items() if not k.startswith(('left_','right_'))),np.zeros((len(rows),6)))
    hand_up=hand[:,:3]@up;env_up=environment[:,:3]@up
    # Supply continuous traces and candidate handoff samples; neither establishes semantic success by itself.
    change=int(np.argmax(np.diff(hand_up)))+1 if len(t)>1 else 0
    unload=int(np.argmin(np.diff(hand_up)))+1 if len(t)>1 else 0
    idx={0,len(t)-1,change,unload}
    idx.update(int(np.argmin(abs(t-a))) for a in anchors)
    contacts=data.get('named_contact_peaks',{}).get(data['target'],[])
    def sample(i):
        row=rows[i];now=float(t[i])
        pairs=[{k:x[k] for k in ('hand_geom','object_geom','first_s','last_s','strongest')}
               for x in contacts if x['first_s']-1e-9<=now<=x['last_s']+1e-9]
        return dict(time_s=now,position_m=row['position_m'],quaternion_wxyz=row['quaternion_wxyz'],
                    hand_wrench_world_com=hand[i].tolist(),environment_wrench_world_com=environment[i].tolist(),
                    groups=row['wrenches_world_com'],named_partners=row.get('partner_wrenches_world_com',{}),
                    functional_joints=row.get('functional_joints',{}),candidate_material_pairs=pairs)
    return dict(status='observed',object_id=data['target'],window_s=[float(t[0]),float(t[-1])],weight_N=weight,
                sample_count=len(rows),hand_upward_range_N=[float(hand_up.min()),float(hand_up.max())],environment_upward_range_N=[float(env_up.min()),float(env_up.max())],
                **(dict(times_s=t.tolist(),hand_upward_N=hand_up.tolist(),environment_upward_N=env_up.tolist()) if include_series else {}),
                named_partners={g:summarize(np.asarray([r.get('partner_wrenches_world_com',{}).get(g,[0.]*6) for r in rows])) for g in partner},
                groups={g:summarize(a) for g,a in loads.items()},actual_net_translation_m=(p[-1]-p[0]).tolist(),
                samples=[sample(i) for i in sorted(idx)],actuator_tracking=data.get('actuator_tracking',{}),
                mechanics=data.get('compiled_mechanics',{}),scope='Continuous recorded sample forces and moments. Named partners may be constituents of grouped non-hand load, never add them twice. Material pairs list interval candidates; exact contact geometry is checked in FK.')


def source_wrench(model,body,poses,times,k,row):
    """Estimate desired wrench for a free, single rigid body from actual model mass and GT acceleration.
    Subtract the recorded non-hand contact wrench as a local hypothesis, not a dynamics guarantee.
    """
    from scipy.spatial.transform import Rotation
    import mujoco as mj
    if model.body_jntnum[body]!=1 or model.jnt_type[model.body_jntadr[body]]!=int(mj.mjtJoint.mjJNT_FREE):
        raise ValueError('Automatic free-body wrench needs a free rigid object. Use the functional joint/axis and an explicit wrench for articulated or constrained parts.')
    if any(model.body_rootid[i]==model.body_rootid[body] and i!=body and model.body_mass[i]>1e-12 for i in range(body+1,model.nbody)):
        raise ValueError('Attached child mass requires an explicit wrench for the assembled mechanism.')
    for i in range(model.neq):
        if int(model.eq_type[i]) in (int(mj.mjtEq.mjEQ_CONNECT),int(mj.mjtEq.mjEQ_WELD)) and body in (int(model.eq_obj1id[i]),int(model.eq_obj2id[i])):
            raise ValueError('Object has a possible equality constraint; specify the residual wrench explicitly.')
    if len(times)<3:raise ValueError('Source clock needs at least three samples for acceleration.')
    i=min(max(1,int(k)),len(times)-2)
    p=poses[i-1:i+2];t=times[i-1:i+2];rot=Rotation.from_quat(p[:,[4,5,6,3]])
    R=rot.as_matrix();com=p[:,:3]+np.einsum('ijk,k->ij',R,model.body_ipos[body])
    dt=np.diff(t)
    if np.any(dt<=0):raise ValueError('Nonmonotonic source clock')
    a=2*((com[2]-com[1])/dt[1]-(com[1]-com[0])/dt[0])/(dt.sum())
    omega=np.array([(rot[1]*rot[0].inv()).as_rotvec()/dt[0],(rot[2]*rot[1].inv()).as_rotvec()/dt[1]])
    alpha=2*(omega[1]-omega[0])/dt.sum();w=np.mean(omega,axis=0)
    iq=np.asarray(model.body_iquat[body]);Irot=(rot[1]*Rotation.from_quat(iq[[1,2,3,0]])).as_matrix()
    inertia=Irot@np.diag(model.body_inertia[body])@Irot.T
    from .contact_iteration import _method
    args=dict(mass=float(model.body_mass[body]),gravity=model.opt.gravity.tolist(),acceleration=a.tolist(),
              inertia_world=inertia.tolist(),omega=w.tolist(),alpha=alpha.tolist())
    desired=_method('contact_cycle').required_wrench(**args)
    environment=sum((np.asarray(v) for key,v in row['wrenches_world_com'].items()
                     if not key.startswith(('left_','right_'))),np.zeros(6))
    # Re-express measured moment about the desired COM at this source sample.
    actual_com=np.asarray(row.get('wrench_origin_world_m',row['position_m']))
    environment[3:]+=np.cross(actual_com-com[1],environment[:3])
    return dict(required_wrench_world=(desired-environment).tolist(),desired_world_com=desired.tolist(),
                source_calculation=dict(tool='compute_contact_repair',arguments=dict(operation='required_wrench',arguments=args)),
                measured_environment_at_target_com=environment.tolist(),source_acceleration_world_m_s2=a.tolist(),
                angular_acceleration_world_rad_s2=alpha.tolist(),source_sample_s=float(t[1]),
                scope='Free rigid body acceleration and inertia; measured environment assumed locally unchanged. Agent checks actual constraint, contact and following phase.')
