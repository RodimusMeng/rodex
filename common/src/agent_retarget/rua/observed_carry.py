"""Observation-backed hand-relative interpolation for a witnessed carry phase.

Only an estimated object's interior trajectory is proposed. This is not a weld,
control, force, automatic grasp decision, or permission to invent an occluded
pose. Inconsistent anchor relations remain explicit diagnostic evidence.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def palm_frames(joints):
    points=np.asarray(joints,float)
    if points.ndim!=3 or points.shape[1:]!=(21,3) or not np.isfinite(points).all():
        raise ValueError('Complete finite observed/estimated 21-joint hands required')
    x=points[:,5]-points[:,17]
    y=points[:,9]-points[:,0]
    lengths=np.linalg.norm(x,axis=1)
    if np.any(lengths<1e-5):raise ValueError('Degenerate palm span')
    x=x/lengths[:,None];y=y-np.sum(y*x,axis=1)[:,None]*x
    lengths=np.linalg.norm(y,axis=1)
    if np.any(lengths<1e-5):raise ValueError('Degenerate palm longitudinal direction')
    y/=lengths[:,None]
    out=np.repeat(np.eye(4)[None],len(points),axis=0)
    out[:,:3,:3]=np.stack([x,y,np.cross(x,y)],axis=-1)
    out[:,:3,3]=points[:,[0,5,9,13,17]].mean(axis=1)
    return out


def propose(clock,object_poses,joints,anchors,*,evidence):
    """Interpolate measured relative SE3, then compose with current palm motion.

    Anchors are exact source instants whose absolute pose has independent image
    support. No plateau/stationarity assumption is inferred automatically. Both
    interval boundaries must equal the existing proposal, preventing a seam.
    """
    clock=np.asarray(clock,float);old=np.asarray(object_poses,float)
    if clock.ndim!=1 or np.any(np.diff(clock)<=0) or old.shape!=(len(clock),4,4):
        raise ValueError('Complete increasing source clock and one object track required')
    if not evidence or len(anchors)<2:raise ValueError('Witnessed carry evidence and at least two measured anchors required')
    times=np.asarray([a['time_s'] for a in anchors],float)
    poses=np.asarray([a['T_world_object'] for a in anchors],float)
    from agent_retarget.scene_init.source import source_rigid_transforms_valid
    if (times[0]<=clock[0] or times[-1]>=clock[-1] or np.any(np.diff(times)<=0)
            or not source_rigid_transforms_valid(poses)):
        raise ValueError('Explicit interior carry phase with proper observed rigid anchors required')
    indices=np.array([int(np.argmin(abs(clock-t))) for t in times])
    if np.max(abs(clock[indices]-times))>1e-9:raise ValueError('Use actual existing source timestamps; do not invent or retime frames')
    if not np.allclose(poses[[0,-1]],old[indices[[0,-1]]],atol=1e-9,rtol=0):
        raise ValueError('Phase boundaries must match the current version; extend and observe the transition rather than introduce a seam')
    frames=palm_frames(joints)
    inverse=np.repeat(np.eye(4)[None],len(indices),axis=0)
    inverse[:,:3,:3]=frames[indices,:3,:3].transpose(0,2,1)
    inverse[:,:3,3]=-np.einsum('tij,tj->ti',inverse[:,:3,:3],frames[indices,:3,3])
    relative=inverse@poses
    take=(clock>=times[0])&(clock<=times[-1]);t=clock[take]
    interpolated=np.repeat(np.eye(4)[None],len(t),axis=0)
    interpolated[:,:3,3]=np.stack([np.interp(t,times,relative[:,k,3]) for k in range(3)],axis=-1)
    interpolated[:,:3,:3]=Slerp(times,Rotation.from_matrix(relative[:,:3,:3]))(t).as_matrix()
    result=old.copy();result[take]=frames[take]@interpolated
    # Retain the original imported float32 rigid anchors, not normalized copies.
    result[indices]=poses
    assert np.array_equal(result[~take],old[~take])
    delta=np.linalg.norm(result[:,:3,3]-old[:,:3,3],axis=1)
    angles=Rotation.from_matrix(relative[:,:3,:3]@relative[0,:3,:3].T).magnitude()
    report=dict(schema='dex-observed-hand-relative-carry-v1',construction='Observed relative SE3 anchors composed with current complete palm motion',
        source_interval_s=times[[0,-1]].tolist(),anchor_times_s=times.tolist(),evidence=evidence,
        maximum_object_translation_change_m=float(delta.max()),
        observed_anchor_relative_translation_range_m=np.ptp(relative[:,:3,3],axis=0).tolist(),
        observed_anchor_relative_rotation_range_rad=float(max(angles)),
        outside_interval_and_time0_unchanged=True,clock_hands_assets_unchanged=True,
        next='Check original material-point reprojection and named Sharpa finger/part clearance over EVERY carry frame; reject if observations disagree',
        grasp_or_physics_accepted=False)
    return result,report
