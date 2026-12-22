"""Estimate metric camera translation from predicted hand shape and RGB-D.

No trajectory/pose truth, per-case constants, temporal filter or hidden repair.
Depth at predicted landmarks is a noisy surface constraint, not joint truth.
"""
import numpy as np
from scipy.optimize import least_squares
from .rgbd_contract import lift_landmarks


def align_translation(joints,uv,depth,K,initial):
    joints=np.asarray(joints,dtype=float);uv=np.asarray(uv,dtype=float);K=np.asarray(K,dtype=float)
    lifted,quality=lift_landmarks(uv,None,depth,K)
    visible=np.isfinite(lifted).all(1)
    z=lifted[visible,2]
    fuse=visible.sum()>=4
    start=np.asarray(initial,dtype=float).copy()
    if fuse:start[2]=np.median(z-joints[visible,2])
    rays=np.linalg.solve(K,np.c_[uv,np.ones(21)].T).T
    # Translation x/y from the calibrated ray constraints, not the model's
    # assumed principal point/focal length.
    if fuse:start[:2]=np.median(rays[visible,:2]*z[:,None]-joints[visible,:2],axis=0)
    lower_z=max(.001,-float(joints[:,2].min())+.001);start[2]=max(start[2],lower_z+1e-5)
    def residual(t):
        xyz=joints+t
        projected=xyz@K.T
        pixel=projected[:,:2]/np.maximum(projected[:,2:3],1e-5)
        return np.r_[((pixel-uv)/5.).ravel(),(xyz[visible,2]-z)/.01 if fuse else []]
    fit=least_squares(residual,start,loss='soft_l1',f_scale=1.,max_nfev=100,
        bounds=([-np.inf,-np.inf,lower_z],[np.inf,np.inf,np.inf]))
    xyz=joints+fit.x;projected=xyz@K.T
    error=np.linalg.norm(projected[:,:2]/projected[:,2:3]-uv,axis=1)
    depth_error=xyz[visible,2]-z
    return fit.x,dict(state=('depth_fused' if fuse else 'monocular_only') if fit.success else 'optimizer_unconverged',depth_fused=bool(fit.success and fuse),
        depth_support_joints=int(visible.sum()),median_reprojection_px=float(np.median(error)),
        median_abs_surface_depth_residual_m=float(np.median(np.abs(depth_error))) if len(depth_error) else None,
        surface_depth_caveat='Observed depth may belong to an occluding object; residual is not pose accuracy.',
        pixel_residual_scale_px=5.,depth_residual_scale_m=.01,temporal_filter_applied=False)
