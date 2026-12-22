"""Recover metric wrist translation from WiLoR articulation and pixel landmarks.

Reuse the existing estimated MANO scale/rotation; solve only translation under
actual calibrated perspective projection. No depth prior, GT hand or contacts.
"""
import numpy as np
from scipy.optimize import least_squares

def fit_translation(joints_camera_m, uv_pixels, intrinsics):
    points=np.asarray(joints_camera_m,dtype=float);uv=np.asarray(uv_pixels,dtype=float);K=np.asarray(intrinsics,dtype=float)
    if points.shape!=(21,3) or uv.shape!=(21,2) or K.shape!=(3,3) or not np.isfinite(points).all() or not np.isfinite(uv).all():
        raise ValueError('Complete estimated hand joints and corresponding observed pixels required')
    relative=points-points[0]
    def residual(t):
        xyz=relative+t;pixel=xyz@K.T
        return (pixel[:,:2]/pixel[:,2:]-uv).ravel()
    minimum_depth=max(.001,.001-relative[:,2].min())
    initial=points[0].copy();initial[2]=max(initial[2],minimum_depth+1e-5)
    solved=least_squares(residual,initial,bounds=([-np.inf,-np.inf,minimum_depth],[np.inf,np.inf,np.inf]),loss='soft_l1',f_scale=5.,max_nfev=100)
    corrected=relative+solved.x
    if not solved.success or not np.isfinite(corrected).all():raise ValueError('Calibrated translation fit did not converge')
    before=np.linalg.norm(residual(initial).reshape(-1,2),axis=1);after=np.linalg.norm(residual(solved.x).reshape(-1,2),axis=1)
    return corrected,dict(median_reprojection_before_px=float(np.median(before)),median_reprojection_after_px=float(np.median(after)),
        translation_correction_m=(solved.x-points[0]).tolist(),articulation_and_metric_hand_size_preserved=True,
        scale_source='Original WiLoR/MANO estimated hand shape; no GT anatomy',depth_source='Calibrated perspective fit to estimated pixel landmarks; no MoGe depth prior or object contact snapping')
