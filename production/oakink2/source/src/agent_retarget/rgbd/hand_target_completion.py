"""Explicit full-clock IK targets from sparse observed hand estimates.

Interpolated targets are a construction proposal, never detector output or GT.
The original estimate file stays unchanged. Actual control execution and source
correspondence still decide whether the constructed trajectory can be published.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.spatial.transform import Rotation, Slerp


def complete(times, joints, rotations, valid, policy):
    times=np.asarray(times);valid=np.asarray(valid,dtype=bool)
    if (set(policy)!={'interpolation','outside_observed_span','reason'}
            or policy['interpolation'] not in ('linear','pchip')
            or policy['outside_observed_span']!='hold_nearest_observed'
            or not isinstance(policy['reason'],str) or not policy['reason'].strip()):
        raise ValueError('Explicit interpolation, endpoint policy and source-based reason required')
    if valid.shape!=times.shape or valid.sum()<2:
        raise ValueError('At least two unambiguous observed hand anchors required')
    anchor=times[valid];query=np.clip(times,anchor[0],anchor[-1])
    if policy['interpolation']=='linear':
        fitted=interp1d(anchor,joints[valid],axis=0)(query)
    else:
        fitted=PchipInterpolator(anchor,joints[valid],axis=0)(query)
    orient=Slerp(anchor,Rotation.from_matrix(rotations[valid]))(query).as_matrix()
    fitted[times<anchor[0]]=joints[valid][0];fitted[times>anchor[-1]]=joints[valid][-1]
    orient[times<anchor[0]]=rotations[valid][0];orient[times>anchor[-1]]=rotations[valid][-1]
    # Supplied observations are bitwise retained, not smoothed or reclassified.
    fitted[valid]=joints[valid];orient[valid]=rotations[valid]
    return fitted,orient,dict(policy=policy,observed_frame_indices=np.flatnonzero(valid).tolist(),
        constructed_frame_indices=np.flatnonzero(~valid).tolist(),
        source='Constructed IK targets; missing sensor estimates remain missing in raw inputs',
        ground_truth=False,physical_feasibility_established=False)
