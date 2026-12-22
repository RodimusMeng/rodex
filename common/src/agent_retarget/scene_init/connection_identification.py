"""Shared connection geometry identification from non-evaluation observations.

Closed-pose anchors and operation intervals must be supplied by the adapter.
No task names, dataset identities or robot outcomes enter this fit.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def medoid_pose(poses):
    poses=np.asarray(poses)
    if not len(poses):raise ValueError('A documented seated-pose observation is required')
    xyz=poses[:,:3,3];rot=Rotation.from_matrix(poses[:,:3,:3])
    distances=np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)/.01
    for i,r in enumerate(rot):distances[i]+=(r.inv()*rot).magnitude()/.1
    return poses[np.argmin(np.median(distances,axis=1))].copy()


def robust_axis(vectors,minimum):
    vectors=np.asarray(vectors);length=np.linalg.norm(vectors,axis=1);vectors=vectors[length>minimum];length=length[length>minimum]
    if len(vectors)<4:raise ValueError('Insufficient observable connection travel')
    unit=vectors/length[:,None]
    # Fixed geometric consensus, unrelated to benchmark performance.
    candidates=unit[np.linspace(0,len(unit)-1,min(len(unit),128),dtype=int)]
    score=np.sum(np.abs(unit@candidates.T)>np.cos(.12),axis=0);axis=candidates[np.argmax(score)]
    mask=np.abs(unit@axis)>np.cos(.12)
    axis=np.linalg.svd(vectors[mask],full_matrices=False)[2][0]
    return axis/np.linalg.norm(axis),dict(observations=len(vectors),axis_consensus=int(mask.sum()))


def identify_connection(closed_poses,operation_tracks,connection,*,spatial_radius_m=.05,axis_hint_parent=None):
    zero=medoid_pose(closed_poses);rel=np.concatenate(operation_tracks)
    offsets=rel[:,:3,3]-zero[:3,3]
    near=np.linalg.norm(offsets,axis=1)<spatial_radius_m
    rv=Rotation.from_matrix(rel[:,:3,:3]@zero[:3,:3].T).as_rotvec()
    if connection=='screw':axis,report=robust_axis(rv[near],.15)
    else:
        compatible=near&(np.linalg.norm(rv,axis=1)<.2)
        axis,report=robust_axis(offsets[compatible],.002)
        if axis_hint_parent is not None:
            observed=axis.copy();axis=np.asarray(axis_hint_parent,dtype=float);axis/=np.linalg.norm(axis)
            report.update(axis_source='Matched principal geometry axes of both original parts; detached hand motion does not define a physical insertion axis',
                unconstrained_motion_axis=observed.tolist(),motion_geometry_axis_angle_rad=float(np.arccos(np.clip(abs(observed@axis),0,1))))
    # Positive travel is the physical removal direction from the seated pose.
    projections=offsets[near]@axis
    if abs(np.quantile(projections,.1))>abs(np.quantile(projections,.9)):axis=-axis
    pivot=zero[:3,3].copy()
    if connection=='screw':
        theta=rv@axis;delta=Rotation.from_rotvec(theta[:,None]*axis).as_matrix()
        angular=Rotation.from_matrix(np.swapaxes(delta@zero[:3,:3],1,2)@rel[:,:3,:3]).magnitude()
        keep=near&(angular<.12)&(abs(theta)>.15)
        if keep.sum()<4:raise ValueError('No consistently excited screw axis')
        perpendicular=np.eye(3)-np.outer(axis,axis)
        A=perpendicular@(np.eye(3)[None]-delta[keep])
        y=(rel[keep,:3,3]-np.einsum('tij,j->ti',delta[keep],zero[:3,3]))@perpendicular.T
        pivot=np.linalg.lstsq(np.vstack([A.reshape(-1,3),axis[None]]),np.r_[y.reshape(-1),axis@zero[:3,3]],rcond=None)[0]
    report.update(zero_observations=len(closed_poses),operation_samples=len(rel),near_seat_samples=int(near.sum()),
                  geometry_method='Seated-pose medoid and robust shared axis; no controller outcomes',
                  axis_parent=axis.tolist(),pivot_parent_m=pivot.tolist(),zero_relative_transform=zero.tolist())
    return zero,axis,pivot,report
