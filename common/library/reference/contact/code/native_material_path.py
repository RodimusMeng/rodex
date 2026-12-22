"""Task-independent helpers extracted from actual native path repair.
No asset names, trajectories, teacher targets or acceptance thresholds are stored.
Caller supplies current geometry, phase and full native limits.
"""
import math
import numpy as np

def clearance_excursion(progress, displacement, rise_power=3, fall_power=3):
    """C2 excursion, zero at both ends; preserve a validated endpoint pose.
    Shift the peak with the powers. The caller must sweep the WHOLE hand against
    all actual supports and inspect realized contact arrival before executing.
    A geometric excursion alone is neither support nor successful grasp proof.
    """
    if rise_power < 3 or fall_power < 3:
        raise ValueError('Both powers must be >=3 for C2 endpoint preservation')
    x=np.clip(np.asarray(progress,dtype=float),0.,1.)
    peak_x=rise_power/(rise_power+fall_power)
    log_peak=rise_power*math.log(peak_x)+fall_power*math.log1p(-peak_x)
    w=np.zeros_like(x);inside=(x>0)&(x<1)
    w[inside]=np.exp(rise_power*np.log(x[inside])+fall_power*np.log1p(-x[inside])-log_peak)
    return w[...,None]*np.asarray(displacement,dtype=float)

def closest_legal_periodic(value, previous, lower, upper, period=2*math.pi):
    """Equivalent representation only; never clamp or alter physical rotation."""
    if period<=0 or lower>upper:raise ValueError('Invalid periodic bounds')
    first=math.ceil((lower-value)/period);last=math.floor((upper-value)/period)
    if first>last:raise ValueError('No legal equivalent representation')
    k=min(max(round((previous-value)/period),first),last)
    return value+k*period

def relative_material_stability(palm_position, palm_rotation, object_position, object_rotation):
    """Actual object material motion relative to palm; no target/GT comparison."""
    from scipy.spatial.transform import Rotation
    p=np.asarray(palm_position);R=np.asarray(palm_rotation);o=np.asarray(object_position);Q=np.asarray(object_rotation)
    if len(p)<2 or p.shape!=o.shape or R.shape!=Q.shape or R.shape!=(len(p),3,3):raise ValueError('Aligned current actual samples required')
    lp=np.einsum('nji,nj->ni',R,o-p);lR=np.einsum('nji,njk->nik',R,Q)
    rot=Rotation.from_matrix(lR);angle=(rot*rot[0].inv()).magnitude()
    return dict(relative_position_span_m=np.ptp(lp,axis=0).tolist(),relative_rotation_span_rad=float(np.max(angle)))
