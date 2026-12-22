"""Source-motion numerical wrench hypothesis, not a physics result or signoff."""
import numpy as np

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
    if not isinstance(k,(int,np.integer)) or not -len(times)<=k<len(times):
        raise ValueError('Choose an actual sample index on the source clock.')
    i=int(k)%len(times)
    if not 0<i<len(times)-1:
        raise ValueError('Choose an interior sample for source acceleration and the measured row at that same time.')
    if not np.isclose(float(row.get('time_s',np.nan)),float(times[i]),atol=1e-8,rtol=0):
        raise ValueError('Bind the source acceleration and measured environment at the same source time.')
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
    if not isinstance(row.get('wrenches_world_com'),dict) or not row['wrenches_world_com']:
        raise ValueError('No recorded, named external wrench at this sample; residual is unknown, not zero.')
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
