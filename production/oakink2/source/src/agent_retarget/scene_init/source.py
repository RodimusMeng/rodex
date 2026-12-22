"""Explicit source clocks/frames shared by scene building and robot targets.

The original OakInk2 arrays retain their existing 120 Hz/Rx90 convention.
Other adapters supply an elapsed clock and one rigid world-from-source pose;
they do not impersonate an OakInk2 directory or encode time as fake frame IDs.
"""
import numpy as np


def source_rigid_transforms_valid(poses):
    """Original annotated-source import precision; no GT normalization.

    Matches the established dataset adapter's atol/rtol exactly. These are
    serialization/import checks, separate from geometry and physics bounds.
    """
    value=np.asarray(poses)
    if value.shape[-2:]!=(4,4) or not np.isfinite(value).all():return False
    rotations=value[...,:3,:3]
    return bool(np.allclose(value[...,3,:],[0,0,0,1],atol=1e-6,rtol=1e-5)
        and np.allclose(np.swapaxes(rotations,-1,-2)@rotations,np.eye(3),atol=1e-5,rtol=1e-5)
        and np.allclose(np.linalg.det(rotations),1.,atol=1e-5,rtol=1e-5))


def source_times(motion):
    if 'source_time_s' in motion:
        times=np.asarray(motion['source_time_s'],dtype=np.float64)
    else:
        frames=np.asarray(motion['frame_ids']);times=(frames-frames[0])/120.
    if times.ndim!=1 or len(times)<2 or not np.isfinite(times).all() or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError('Finite increasing elapsed source timestamps starting at zero required')
    if len(times)!=len(motion['object_transforms']):raise ValueError('Object/source clock length mismatch')
    return times


def world_from_source(motion):
    from scipy.spatial.transform import Rotation
    if 'world_from_source' in motion:pose=np.asarray(motion['world_from_source'],dtype=np.float64)
    else:
        pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('x',np.pi/2).as_matrix()
    if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):raise ValueError('Rigid source-to-world pose required')
    r=pose[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(r),1.,atol=1e-10):raise ValueError('Source-to-world rotation must be proper and metric')
    return pose


def nominal_fps(motion):
    value=float(motion['source_nominal_fps']) if 'source_nominal_fps' in motion else (120. if 'source_time_s' not in motion else 1./np.median(np.diff(source_times(motion))))
    if not np.isfinite(value) or value<=0:raise ValueError('Positive declared source rate required')
    return value


def points_to_world(motion,points):
    pose=world_from_source(motion);points=np.asarray(points)
    return points@pose[:3,:3].T+pose[:3,3]


def hand_targets(motion,geometry,side,times=None):
    """Sharpa palm convention plus five complete finger-chain tips.

    New adapters provide the actual source wrist joint and MANO root rotation;
    MANO model translation is a distinct parameter, never substituted for it.
    """
    from scipy.spatial.transform import Rotation,Slerp
    clock=source_times(motion);prefix={'left':'lh','right':'rh'}[side]
    if side+'_wrist_positions' in motion:
        wrist=np.asarray(motion[side+'_wrist_positions']);rot=np.asarray(motion[side+'_wrist_rotations'])
    else:
        wrist=np.asarray(motion[prefix+'__tsl']);rot=Rotation.from_quat(motion[prefix+'__pose_coeffs'][:,0][:,[1,2,3,0]]).as_matrix()
    joints=np.asarray(geometry[side+'_joints'])
    if wrist.shape!=(len(clock),3) or rot.shape!=(len(clock),3,3) or joints.shape!=(len(clock),21,3):raise ValueError('Hand geometry/clock/convention mismatch')
    if not all(np.isfinite(a).all() for a in (wrist,rot,joints)):raise ValueError('Missing hand frames must remain explicit input errors')
    if not np.allclose(np.swapaxes(rot,1,2)@rot,np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(rot),1,atol=1e-5):raise ValueError('Invalid source hand rotations')
    world=world_from_source(motion);basis=np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]]) if side=='right' else np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    target_rot=world[:3,:3]@rot@basis
    target_wrist=points_to_world(motion,wrist);tips=points_to_world(motion,joints[:,[4,8,12,16,20]])
    query=clock if times is None else np.asarray(times,dtype=np.float64)
    if query.ndim!=1 or not len(query) or not np.isfinite(query).all() or np.any(np.diff(query)<=0) or query[0]<0 or query[-1]>clock[-1]:raise ValueError('Target query must stay inside the complete source clock')
    p=np.stack([np.interp(query,clock,target_wrist[:,i]) for i in range(3)],axis=1)
    tip=np.stack([[np.interp(query,clock,tips[:,j,c]) for c in range(3)] for j in range(5)],axis=1).transpose(2,1,0)
    quat=Slerp(clock,Rotation.from_matrix(target_rot))(query).as_quat()[:,[3,0,1,2]]
    result={side+'_palm':np.c_[p,quat]}
    result.update({side+'_'+name+'_tip':tip[:,i] for i,name in enumerate(['thumb','index','middle','ring','pinky'])})
    return result
