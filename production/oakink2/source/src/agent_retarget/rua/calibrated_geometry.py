"""Measured-landmark geometry proposals, separate from depth/FP predictions.

Numerical helpers only. The source-image receipt owner must validate original
pixels/calibration before calling. These do not certify a scene, modify GT,
change scale, mutate a reference, step physics, or waive a publication gate.
"""
import numpy as np
from scipy.spatial import ConvexHull


def points(packet,ids):
    if len(set(ids))!=len(ids) or len(ids)<3:raise ValueError('Three or more distinct observed feature identities required')
    rows=[];uncertainty=[]
    for key in ids:
        item=packet['features'][key]
        if item.get('observable') is not True or len(set(item.get('inlier_camera_ids',[])))<2:
            raise ValueError('Each point needs independent visible original-camera support')
        xyz=np.asarray(item['point_calibration_source_m'],float)
        sigma=np.asarray(item['local_one_pixel_axis_std_m'],float)
        if xyz.shape!=(3,) or sigma.shape!=(3,) or not np.isfinite([xyz,sigma]).all() or np.any(sigma<0):raise ValueError('Finite metric measurements and pixel sensitivity required')
        rows.append(xyz);uncertainty.append(sigma)
    xyz=np.asarray(rows);scale=np.linalg.svd(xyz-xyz.mean(axis=0),compute_uv=False)
    if scale[1]<=1e-8*max(scale[0],1.):raise ValueError('Collinear/coincident landmarks cannot establish a plane or full orientation')
    return xyz,np.asarray(uncertainty)


def plane_proposal(packet,feature_ids,up_calibration_source):
    xyz,sigma=points(packet,feature_ids);up=np.asarray(up_calibration_source,float)
    if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-10:raise ValueError('Explicit metric-frame up direction required to choose normal sign')
    # Report uncertain labels; one-pixel sensitivity is not a confidence claim.
    weights=1/np.maximum(np.square(sigma).sum(axis=1),1e-12);weights/=weights.sum();center=weights@xyz
    _,_,basis=np.linalg.svd((xyz-center)*np.sqrt(weights[:,None]),full_matrices=False);normal=basis[-1]
    if normal@up<0:normal=-normal
    signed=(xyz-center)@normal;axis=basis[0];axis-=normal*(axis@normal);axis/=np.linalg.norm(axis);second=np.cross(normal,axis)
    uv=np.c_[(xyz-center)@axis,(xyz-center)@second];hull=ConvexHull(uv);polygon=center+uv[hull.vertices,0,None]*axis+uv[hull.vertices,1,None]*second
    return dict(origin_calibration_source_m=center.tolist(),normal_calibration_source=normal.tolist(),polygon_calibration_source_m=polygon.tolist(),maximum_landmark_plane_residual_m=float(np.abs(signed).max()),landmark_plane_residual_m=signed.tolist(),local_one_pixel_axis_std_m=sigma.tolist(),feature_ids=feature_ids,measurement='Independent multiview original-pixel triangulation',up_used_for_normal_sign_only=True,hidden_extent_inferred=False,publication_accepted=False,physics_steps=0)


def rigid_pose_proposal(packet,feature_ids,asset_points_m):
    observed,sigma=points(packet,feature_ids);local=np.asarray(asset_points_m,float)
    if local.shape!=observed.shape or not np.isfinite(local).all():raise ValueError('One immutable asset-material landmark for each observed feature required')
    rank=np.linalg.svd(local-local.mean(axis=0),compute_uv=False)
    if rank[1]<=1e-8*max(rank[0],1.):raise ValueError('Asset landmarks cannot be collinear')
    weights=1/np.maximum(np.square(sigma).sum(axis=1),1e-12);weights/=weights.sum();a=weights@local;b=weights@observed
    h=((local-a)*weights[:,None]).T@(observed-b);u,_,vh=np.linalg.svd(h);rotation=vh.T@np.diag([1.,1.,np.linalg.det(vh.T@u.T)])@u.T;translation=b-rotation@a
    predicted=local@rotation.T+translation;error=np.linalg.norm(predicted-observed,axis=1);pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=translation
    return dict(T_calibration_source_asset=pose.tolist(),landmark_residual_m=error.tolist(),maximum_landmark_residual_m=float(error.max()),weighted_rms_m=float(np.sqrt(weights@np.square(error))),feature_ids=feature_ids,asset_scale_changed=False,asset_points_changed=False,original_calibration_changed=False,source_clock_changed=False,local_one_pixel_axis_std_m=sigma.tolist(),measurement='Rigid no-scale registration of corresponding original multiview features to supplied asset material points',publication_accepted=False,physics_steps=0)
