"""Read current hand/object relations over a complete requested time window.

Inspired by ReKep's relational constraints, without its privileged simulator
keypoints or action solver. These are measurements, not contact certificates.
"""
import numpy as np
from agent_retarget.scene_init.source import source_times,source_rigid_transforms_valid
from .program import ToolFeedbackError


def object_relative_window(adapter,hand,object_id,start,stop):
    if hand not in adapter.active_hands:
        raise ToolFeedbackError('Select an active hand from this current reference')
    times=source_times(adapter.motion)
    if (type(start) is not int or type(stop) is not int or
            not 0<=start<stop<=len(times) or stop-start>256):
        raise ToolFeedbackError('Read one window of at most256 source frames; include adjacent boundaries across pages')
    ids=list(map(str,adapter.motion['object_ids']))
    if object_id not in ids or len(set(ids))!=len(ids):
        raise ToolFeedbackError('Select one current uniquely bound object handle')
    poses=np.asarray(adapter.motion['object_transforms'][start:stop,ids.index(object_id)],dtype=float)
    points=np.asarray(adapter.geometry[hand+'_joints'][start:stop],dtype=float)
    if poses.shape!=(stop-start,4,4) or points.shape!=(stop-start,21,3):
        raise ToolFeedbackError('Current complete hand/object axes are incompatible')
    if not source_rigid_transforms_valid(poses[:,None]):
        raise ToolFeedbackError('Object relation needs actual finite rigid SE3, not a scale fit')
    # Both channels use the bound reference-source frame. Moving them into an
    # object frame cancels any common source->world rigid transform exactly.
    local=np.einsum('tji,tkj->tki',poses[:,:3,:3],points-poses[:,None,:3,3])
    valid=np.isfinite(local).all(axis=-1)
    if len(local)>1:
        delta=np.diff(times[start:stop])
        speed=np.linalg.norm(np.diff(local,axis=0),axis=-1)/delta[:,None]
        speed_valid=valid[1:]&valid[:-1]
        speed=np.where(speed_valid,speed,np.nan)
    else:
        speed=np.empty((0,21))
    def nullable(values):
        return np.where(np.isfinite(values),values,None).tolist()
    finite_speed=speed[np.isfinite(speed)]
    return dict(schema='dex-current-reference-relations-v1',hand=hand,object_id=object_id,
        frame_indices=list(range(start,stop)),source_time_s=times[start:stop].tolist(),
        coordinates='Object-local frame of the current supplied asset; metres',
        joint_order='21 source hand landmarks: wrist0, fingers1..20; no remapping to Sharpa sites',
        hand_joints_object_m=nullable(local),valid_joint_observations=valid.tolist(),
        relative_speed_m_s=nullable(speed),
        speed_intervals_source_s=[[float(a),float(b)] for a,b in zip(times[start:stop-1],times[start+1:stop])],
        maximum_observed_relative_speed_m_s=float(finite_speed.max()) if finite_speed.size else None,
        meaning='Relative motion and current geometry only. No point here is assumed to lie on an object surface.',
        contact_proven=False,physics_executed=False,
        use='Inspect the full interval and event boundaries; combine actual surface witnesses and viewed images before defining or correcting a contact relation. Missing joints remain unknown; no GT targets or correction vectors are supplied.')
