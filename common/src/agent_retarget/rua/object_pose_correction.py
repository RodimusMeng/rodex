"""Full-clock residual SE(3) proposals for writable estimated object references.

These are kinematic estimates, never passive-object actuation or an acceptance
decision. Current source images/measurements and independent native checks own
the proposal's justification. Assets, source clock and hands stay unchanged.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def set_window(working, object_id, start_index, T_world_object, *, preserve_initial=True):
    """Replace one observed pose slice on its existing source clock."""
    from agent_retarget.scene_init.source import source_rigid_transforms_valid

    ids = list(map(str, working['object_ids']))
    clock = working['time_s']
    poses = np.asarray(T_world_object, dtype=float)
    if (object_id not in ids or type(start_index) is not int or start_index < 0
            or poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 1 <= len(poses) <= 256
            or start_index + len(poses) > len(clock) or not np.isfinite(poses).all()
            or not source_rigid_transforms_valid(poses)):
        raise ValueError('Supply consecutive rigid world poses for one known object and an in-range source frame window')
    column = ids.index(object_id)
    stop = start_index + len(poses)
    target = working['object_transforms'][start_index:stop, column]
    if preserve_initial and start_index == 0:
        if not np.allclose(poses[0], target[0], atol=1e-10, rtol=0):
            raise ValueError('Preserve the supplied time-zero anchor exactly; use start_index >= 1')
        poses = poses.copy()
        poses[0] = target[0]
    target[:] = poses
    return dict(reference_handle='working_reference', object_id=object_id, updated_frames=len(poses),
                source_frame_interval=[start_index, stop-1], source_time_interval_s=clock[[start_index,stop-1]].tolist(),
                complete_clock_preserved=True, outside_window_preserved=True)


def apply(working,object_id,knots):
    ids=list(map(str,working['object_ids']));clock=working['time_s']
    if object_id not in ids or not isinstance(knots,list) or not 2<=len(knots)<=128:
        raise ValueError('Use a known object and2..128 full-clock residual knots')
    times=np.asarray([k['time_s'] for k in knots],float)
    shift=np.asarray([k['translation_world_m'] for k in knots],float)
    rot=np.asarray([k['rotation_vector_world_rad'] for k in knots],float)
    if (shift.shape!=(len(times),3) or rot.shape!=shift.shape
            or not np.isfinite(times).all() or not np.isfinite(shift).all() or not np.isfinite(rot).all()
            or np.any(np.diff(times)<=0) or times[0]!=clock[0] or times[-1]!=clock[-1]
            or np.any(np.linalg.norm(rot,axis=1)>np.pi+1e-8)):
        raise ValueError('Finite increasing knots must span the exact original clock; rotations are axis-angle vectors of norm at most pi')
    column=ids.index(object_id);poses=working['object_transforms'][:,column]
    offsets=np.stack([np.interp(clock,times,shift[:,i]) for i in range(3)],axis=1)
    poses[:,:3,3]+=offsets
    if np.any(rot):
        delta=Slerp(times,Rotation.from_rotvec(rot))(clock).as_matrix()
        poses[:,:3,:3]=delta@poses[:,:3,:3]
    return dict(reference_handle='working_reference',object_id=object_id,
        updated_frames=len(clock),complete_clock_preserved=True,estimated_only=True,
        rotation_about_current_object_origin=True,physical_success=None)


def reconstruct(working,object_id,keyframes,*,preserve_initial=True):
    """Build a new object motion model from observed absolute pose anchors.

    This does not filter or add a spline to the old noisy FP output. Equal
    anchors give an exactly stationary interval. Moving intervals follow the
    agent's stated timing law; source/current-version checks remain mandatory.
    """
    ids=list(map(str,working['object_ids']));clock=np.asarray(working['time_s'])
    if object_id not in ids or not isinstance(keyframes,list) or not 2<=len(keyframes)<=128:
        raise ValueError('Use one known estimated object and2..128 observed full-clock pose anchors')
    times=np.array([k['time_s'] for k in keyframes],float)
    transforms=np.array([k['T_world_object'] for k in keyframes],float)
    laws=[k['transition_to_next'] for k in keyframes]
    from agent_retarget.scene_init.source import source_rigid_transforms_valid
    if (transforms.shape!=(len(times),4,4) or not np.isfinite(times).all()
            or not np.isfinite(transforms).all() or np.any(np.diff(times)<=0)
            or times[0]!=clock[0] or times[-1]!=clock[-1]
            or not source_rigid_transforms_valid(transforms)
            or not set(laws)<=set(['hold','linear','minimum_jerk'])):
        raise ValueError('Use rigid poses at established source import precision, explicit interval laws and the exact complete source clock')
    column=ids.index(object_id)
    initial_preserved = bool(np.allclose(transforms[0],working['object_transforms'][0,column],atol=1e-10,rtol=0))
    if preserve_initial and not initial_preserved:
        raise ValueError('Keep the supplied current time-zero anchor exactly; correct later estimates only')
    result=np.empty((len(clock),4,4))
    for i in range(len(times)-1):
        start,end=transforms[i:i+2]
        take=(clock>=times[i])&(clock<=times[i+1]);u=(clock[take]-times[i])/(times[i+1]-times[i])
        if laws[i]=='hold':
            if not np.allclose(start,end,atol=1e-10,rtol=0):raise ValueError('A witnessed hold interval requires the same two poses; no hidden jump at its end')
            result[take]=start;continue
        alpha=u if laws[i]=='linear' else u**3*(10+u*(-15+6*u))
        result[take]=np.eye(4)
        result[take,:3,3]=start[:3,3]+alpha[:,None]*(end[:3,3]-start[:3,3])
        result[take,:3,:3]=Slerp([0.,1.],Rotation.from_matrix([start[:3,:3],end[:3,:3]]))(alpha).as_matrix()
    working['object_transforms'][:,column]=result
    return dict(reference_handle='working_reference',object_id=object_id,updated_frames=len(clock),
        old_estimated_jitter_carried_forward=False,construction='Observed absolute pose anchors and explicit interval motion laws',
        complete_clock_preserved=True,initial_anchor_preserved=initial_preserved,assets_and_hands_unchanged=True,
        acceptance_requires_current_source_and_Sharpa_review=True,physical_success=None)
