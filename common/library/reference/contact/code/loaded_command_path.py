"""Native command-path editing and actual-motion audit; no task-specific data."""
import numpy as np
from scipy.ndimage import convolve1d

def affine_servo_shift(gain,position_bias,velocity_bias,position_shift,velocity_shift):
    """Preserve the previously issued load offset in an affine native servo.

    Assumes fixed gain and bias=b0+b1*q+b2*v on each named scalar actuator.
    Caller verifies this law/transmission in the compiled model, maps world
    motion through the current Jacobian, and checks ctrl/force/joint limits.
    Returns delta ctrl; it does not change gains or generate object forces.
    """
    g,bq,bv,dq,dv=[np.asarray(x,float)for x in(gain,position_bias,velocity_bias,position_shift,velocity_shift)]
    if g.ndim!=1 or any(x.shape!=g.shape or not np.isfinite(x).all()for x in[g,bq,bv,dq,dv])or np.any(abs(g)<1e-12):raise ValueError('Equal finite scalar-actuator vectors and nonzero gains required')
    return (-bq*dq-bv*dv)/g

def filter_command_subset(commands,actuator_indices,kernel,strength_by_sample):
    """Offline symmetric FIR on explicit native command channels, not states.

    Source/target action timing and contact formation can be sensitive even to
    small changes. Reexecute and independently replay; do not filter actual
    qpos or video and claim physical smoothness. Unselected channels stay exact.
    """
    u=np.asarray(commands,float);ix=np.asarray(actuator_indices,int);k=np.asarray(kernel,float);s=np.asarray(strength_by_sample,float)
    if u.ndim!=2 or not np.isfinite(u).all()or ix.ndim!=1 or len(ix)!=len(set(ix))or np.any(ix<0)or np.any(ix>=u.shape[1]):raise ValueError('Finite command matrix and unique valid actuator indices required')
    if k.ndim!=1 or len(k)%2!=1 or np.any(k<0)or not np.isfinite(k).all()or not np.allclose(k,k[::-1])or not np.isclose(k.sum(),1.):raise ValueError('Odd symmetric nonnegative unit-sum kernel required')
    if s.shape!=(len(u),)or not np.isfinite(s).all()or np.any(s<0)or np.any(s>1):raise ValueError('One bounded filter strength per command sample required')
    out=u.copy();out[:,ix]+=s[:,None]*(convolve1d(u[:,ix],k,axis=0,mode='nearest')-u[:,ix]);return out

def axis_motion_summary(time_s,positions,axis):
    """Measure actual coherent excursion separately from fine-scale variation."""
    t,p,a=np.asarray(time_s,float),np.asarray(positions,float),np.asarray(axis,float)
    if t.ndim!=1 or len(t)<2 or p.shape!=(len(t),3)or a.shape!=(3,)or any(not np.isfinite(x).all()for x in[t,p,a])or np.any(np.diff(t)<=0)or np.linalg.norm(a)<1e-12:raise ValueError('Increasing clock, finite Nx3 positions and nonzero axis required')
    a=a/np.linalg.norm(a);h=p@a;v=np.diff(h)/np.diff(t)
    return dict(net_displacement_m=float(h[-1]-h[0]),peak_displacement_m=float(h.max()-h[0]),negative_variation_m=float(-np.minimum(np.diff(h),0).sum()),maximum_drawdown_m=float(np.max(np.maximum.accumulate(h)-h)),axis_velocity_rms_m_s=float(np.sqrt(np.mean(v*v))),accepted=False)
