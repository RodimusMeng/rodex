"""Robust calibrated landmark reconstruction, without contact or floor snapping."""
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares


def project(points,cameras):
    points=np.asarray(points,float);cameras=np.asarray(cameras,float)
    q=np.einsum('vij,kj->vki',cameras,np.c_[points,np.ones(len(points))])
    return q[:,:,:2]/q[:,:,2:3],q[:,:,2]


def triangulate(uv,intrinsics,camera_from_source,*,pixel_scale=5.):
    if np.asarray(uv).ndim!=3 or np.asarray(uv).shape[1:]!=(21,2):
        raise ValueError('Calibrated 21-landmark hand views required')
    return triangulate_points(uv,intrinsics,camera_from_source,pixel_scale=pixel_scale)


def triangulate_points(uv,intrinsics,camera_from_source,*,pixel_scale=5.):
    """Pair hypotheses, cheirality, measured residuals and robust refit.

    Five pixels reuses the frontend's reprojection residual scale. It is an
    estimator parameter, never a physical acceptance or contact tolerance.
    No object pose, hand GT, work-plane height or desired task result is used.
    """
    uv=np.asarray(uv,float);k=np.asarray(intrinsics,float);ext=np.asarray(camera_from_source,float)
    n=len(uv)
    if (uv.ndim!=3 or uv.shape[-1]!=2 or uv.shape[1]<1 or n<2 or k.shape!=(n,3,3) or ext.shape!=(n,4,4)
            or not all(np.isfinite(x).all() for x in (uv,k,ext)) or not pixel_scale>0):
        raise ValueError('At least two finite calibrated 21-landmark views required')
    if not np.allclose(ext[:,3,:],[0,0,0,1]) or not np.allclose(ext[:,:3,:3].transpose(0,2,1)@ext[:,:3,:3],np.eye(3),atol=1e-6):
        raise ValueError('Rigid metric source-to-camera calibration required')
    cameras=k@ext[:,:3];points=[];reports=[]
    for joint in range(uv.shape[1]):
        hypotheses=[]
        for a,b in combinations(range(n),2):
            mat=np.array([uv[v,joint,axis]*cameras[v,2]-cameras[v,axis] for v in (a,b) for axis in (0,1)])
            _,s,vh=np.linalg.svd(mat)
            # Coincident/parallel rays have no independent depth information.
            if s[-2]<1e-10*max(s[0],1.) or abs(vh[-1,3])<1e-12:continue
            point=vh[-1,:3]/vh[-1,3];pixels,depth=project(point[None],cameras)
            error=np.linalg.norm(pixels[:,0]-uv[:,joint],axis=1)
            inlier=(error<=3*pixel_scale)&(depth[:,0]>0)
            if inlier.sum()>=2:hypotheses.append((int(inlier.sum()),float(np.median(error[inlier])),point,inlier))
        if not hypotheses:raise ValueError('No independently triangulable positive-depth landmark: '+str(joint))
        _,_,point,inlier=max(hypotheses,key=lambda h:(h[0],-h[1]))
        def residual(x):
            pixels,depth=project(x[None],cameras[inlier])
            if (depth<=0).any():return np.full(2*int(inlier.sum()),1e6)
            return ((pixels[:,0]-uv[inlier,joint])/pixel_scale).ravel()
        fitted=least_squares(residual,point,loss='soft_l1',f_scale=1.,max_nfev=100)
        if not fitted.success:raise ValueError('Multiview reconstruction did not converge')
        pixels,depth=project(fitted.x[None],cameras)
        error=np.linalg.norm(pixels[:,0]-uv[:,joint],axis=1)
        valid=(error<=3*pixel_scale)&(depth[:,0]>0)
        if valid.sum()<2:raise ValueError('Refit lost independent visual support')
        points.append(fitted.x);reports.append(dict(joint=joint,inlier_views=np.flatnonzero(valid).tolist(),
            reprojection_error_px=error.tolist(),minimum_inlier_depth_m=float(depth[valid,0].min())))
    return np.asarray(points),dict(joints=reports,pixel_scale_px=pixel_scale,
        original_hand_GT_loaded=False,object_targets_used=False,floor_or_contact_snapping=False)
