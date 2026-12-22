"""Recover local RGB poses from registered geometry and visible instance evidence."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .fp_registration import match_image_extent, outline, projected_mesh, rotation_difference
from .fp_tracking_evidence import surface_anchors
from .visual_object import interpolate, material_correspondences


def outline_samples(mask, count=36):
    """Choose an interior edge point in each occupied angular sector."""
    y, x = np.nonzero(mask)
    pixels = np.column_stack((x, y))
    center = (pixels.min(axis=0)+pixels.max(axis=0))/2
    delta = pixels-center
    angle = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2*np.pi)
    sectors = np.floor(angle*count/(2*np.pi)).astype(int).clip(0,count-1)
    radius = np.linalg.norm(delta,axis=1)
    return {i: pixels[j[np.argmax(radius[j])]] for i in np.unique(sectors)
            if (j := np.flatnonzero(sectors == i)).size}


def template_seeds(mesh, mask, intrinsics, orientations=(), *, maximum=5):
    """Match projected template boundaries, then fit RGB/mesh correspondences.

    The same mask proposes and scores candidates. Agreement here ranks hypotheses;
    it does not certify identity, metric range or visibility in a separate image.
    """
    import cv2

    mask = np.asarray(mask,dtype=bool)
    y,x = np.nonzero(mask)
    if len(x)<64:
        raise ValueError('The visible instance mask is too small for template matching')
    lo,hi = np.array([x.min(),y.min()]),np.array([x.max(),y.max()])
    span = np.ptp(np.c_[x,y],axis=0)
    if span.min()<4 or (lo<2).any() or (hi>=np.array(mask.shape[::-1])-2).any():
        raise ValueError('Choose an unclipped instance mask with visible two-dimensional extent')
    scale = min(1., 180/max(span))
    pad = np.maximum(span//2, 12)
    origin = np.maximum(lo-pad,0)
    end = np.minimum(hi+pad+1,mask.shape[::-1])
    cropped = mask[origin[1]:end[1],origin[0]:end[0]]
    cropped = cv2.resize(cropped.astype(np.uint8),None,fx=scale,fy=scale,
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    k = np.diag([scale,scale,1.])@np.asarray(intrinsics,dtype=float)
    k[:2,2]-=origin*scale
    y,x=np.nonzero(cropped)
    lo,hi=np.array([x.min(),y.min()]),np.array([x.max(),y.max()])
    observed = outline_samples(cropped)
    vertices,faces = np.asarray(mesh.vertices),np.asarray(mesh.faces)
    center = mesh.bounds.mean(axis=0)
    span = float(np.linalg.norm(hi-lo))
    ray = np.linalg.solve(k,np.r_[(lo+hi)/2,1.])
    rotations = [*orientations,*Rotation.create_group('O').as_matrix()]
    candidates=[]
    for rotation in rotations:
        pose=np.eye(4)
        pose[:3,:3]=rotation
        pose[:3,3]=ray*max(.05,k[0,0]*np.linalg.norm(mesh.extents)/span)-rotation@center
        pose=match_image_extent(pose,vertices,k,lo,hi)
        render=outline(vertices,faces,pose,k,cropped.shape)
        if not render.any():
            continue
        template=outline_samples(render)
        common=sorted(template.keys() & observed.keys())
        if len(common)<8:
            continue
        pixels=np.array([template[i] for i in common])
        target=np.array([observed[i] for i in common],dtype=float)
        # Cast just inside the silhouette so a raster edge remains on the mesh.
        inner=pixels+(pixels.mean(axis=0)-pixels)*.035
        points=surface_anchors(mesh,pose,k,inner)
        keep=np.isfinite(points).all(axis=1)
        if keep.sum()<8:
            continue
        points,target=points[keep],target[keep]
        rotvec=cv2.Rodrigues(pose[:3,:3])[0]
        ok,rvec,tvec,inliers=cv2.solvePnPRansac(points,target,k,None,rotvec,pose[:3,3].reshape(3,1).copy(),
            True,iterationsCount=90,reprojectionError=max(1.5,.055*span),flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers)<max(6,.55*len(points)):
            continue
        indices=inliers.ravel()
        rvec,tvec=cv2.solvePnPRefineLM(points[indices],target[indices],k,None,rvec,tvec)
        result=np.eye(4)
        result[:3,:3]=cv2.Rodrigues(rvec)[0]
        result[:3,3]=tvec[:,0]
        uv,z=projected_mesh(points,result,k)
        if (z<=.01).any():
            continue
        rendered=outline(vertices,faces,result,k,cropped.shape)
        match=int((rendered&cropped).sum())
        iou=match/max(1,int((rendered|cropped).sum()))
        error=np.linalg.norm(uv[indices]-target[indices],axis=1)/span
        candidates.append(dict(T_camera_object=result.tolist(),mask_iou=iou,
            visible_recall=match/int(cropped.sum()),normalized_inlier_error=float(np.median(error)),
            correspondences=len(points),inliers=len(indices)))
    candidates.sort(key=lambda row:(-row['mask_iou'],row['normalized_inlier_error']))
    distinct=[]
    for row in candidates:
        pose=np.asarray(row['T_camera_object'])
        if any(rotation_difference(pose[:3,:3],np.asarray(old['T_camera_object'])[:3,:3])<20
               and np.linalg.norm(pose[:3,3]-np.asarray(old['T_camera_object'])[:3,3])<.12*np.linalg.norm(mesh.extents)
               for old in distinct):
            continue
        distinct.append(row)
        if len(distinct)==maximum:
            break
    return distinct


def normalized_material_error(mesh, camera, frame, pose, landmarks):
    points,pixels=material_correspondences(mesh,camera,landmarks)
    origin=pose[:3,3]
    silhouette,visible=camera.project(frame,mesh.vertices@pose[:3,:3].T+origin)
    if not visible.any():
        raise ValueError('The candidate has no visible mesh extent')
    size=float(np.linalg.norm(np.ptp(silhouette[visible],axis=0)))
    if size<4:
        raise ValueError('The projection is too small to confirm a pose')
    uv,visible=camera.project(frame,points@pose[:3,:3].T+origin)
    if not visible.all():
        raise ValueError('The material landmarks project behind the camera')
    return np.linalg.norm(uv-pixels,axis=1)/size


def fit_window(mesh, camera, keyframes, fits, *, stationary=False, support=None):
    """Jointly refine RGB observations on one original-clock node.

    Use one world pose for a visibly stationary object, or one per measured
    knot for moving material. The caller checks withheld observations separately.
    """
    observed=[material_correspondences(mesh,camera,row['landmarks']) for row in keyframes]
    return refine_window(mesh,camera,keyframes,fits,observed,stationary=stationary,support=support)


def refine_window(mesh, camera, keyframes, fits, observed, *, stationary=False, support=None,
                  translation_only=False):
    frames=[row['frame_index'] for row in keyframes]
    vertices=np.asarray(mesh.vertices)
    initial=[fits[len(fits)//2]] if stationary else fits
    length=max(.01,float(np.linalg.norm(mesh.extents)))
    if support is not None:
        normal=np.asarray(support['normal_camera'],dtype=float)
        normal/=np.linalg.norm(normal)
        plane=float(np.mean(support['vertices_camera_m'],axis=0)@normal)

    dimensions=3 if translation_only else 6

    def decode(params):
        poses=np.repeat(np.eye(4)[None],len(initial),axis=0)
        params=params.reshape((-1,dimensions))
        poses[:,:3,:3]=np.asarray(initial)[:,:3,:3]
        if not translation_only:
            poses[:,:3,:3]=Rotation.from_rotvec(params[:,:3]).as_matrix()@poses[:,:3,:3]
        poses[:,:3,3]=np.asarray(initial)[:,:3,3]+params[:,-3:]*length
        return poses

    spans=[]
    for i,frame in enumerate(frames):
        t=initial[0 if stationary else i]
        uv,valid=camera.project(frame,vertices@t[:3,:3].T+t[:3,3])
        spans.append(max(8.,np.linalg.norm(np.ptp(uv[valid],axis=0))) if valid.any() else 8.)

    def residual(params):
        poses=decode(params)
        errors=[]
        for i,(frame,(points,pixels)) in enumerate(zip(frames,observed,strict=True)):
            pose=poses[0 if stationary else i]
            uv,valid=camera.project(frame,points@pose[:3,:3].T+pose[:3,3])
            errors.extend(((uv-pixels)/spans[i]).ravel())
            errors.extend(np.where(valid,0.,2.))
        if support is not None:
            for t in poses:
                distances=np.einsum('ij,j->i',vertices,t[:3,:3].T@normal)
                errors.append((distances.min()+t[:3,3]@normal-plane)/length)
        if not stationary and len(poses)>2:
            dt=np.diff(np.asarray(camera.times)[frames])
            velocity=np.diff(poses[:,:3,3],axis=0)/dt[:,None]
            errors.extend((.025*np.median(dt)/length*np.diff(velocity,axis=0)).ravel())
        if not translation_only:
            errors.extend((.05*params.reshape((-1,6))[:,:3]).ravel())
        return np.asarray(errors)

    solved=least_squares(residual,np.zeros(dimensions*len(initial)),loss='soft_l1',f_scale=.06,max_nfev=100)
    fitted=decode(solved.x)
    first,last=frames[0],frames[-1]
    if stationary:
        return {i:fitted[0] for i in range(first,last+1)}
    knots=[dict(frame_index=i-first,transition=row['transition']) for i,row in zip(frames,keyframes,strict=True)]
    return dict(zip(range(first,last+1),interpolate(camera.times[first:last+1],knots,fitted),strict=True))
