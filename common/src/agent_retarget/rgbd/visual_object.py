"""Image-to-mesh landmark fitting for a full-clock RGB object estimate."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp


DIRECTIONS = {
    'positive_x': (1,0,0), 'negative_x': (-1,0,0),
    'positive_y': (0,1,0), 'negative_y': (0,-1,0),
    'positive_z': (0,0,1), 'negative_z': (0,0,-1),
}


def basis(mesh, view):
    """One orthographic asset-local camera for rendering and picking."""
    front=np.asarray(DIRECTIONS[view],float)
    up=np.array([0.,0.,1.]) if not front[2] else np.array([0.,1.,0.])
    right=np.cross(up,front)
    return mesh.bounds.mean(axis=0), np.stack((right,-up,front)), max(mesh.extents)*1.16


def render_asset(mesh, view, size=480):
    origin, axes, width = basis(mesh,view)
    points=(mesh.vertices-origin)@axes.T
    pixels=size*(.5+points[:,:2]/width)
    image=Image.new('RGB',(size,size),(23,31,43));draw=ImageDraw.Draw(image)
    shade=np.clip(mesh.face_normals@axes[2],0,1)
    surface_depth = points[mesh.faces, 2].mean(axis=1)
    depth_extent = np.ptp(points[:, 2])
    depth_tone = (.64 + .36 * (surface_depth - points[:, 2].min()) / depth_extent
                  if depth_extent > 1e-8 else np.ones(len(surface_depth)))
    for idx in np.argsort(surface_depth):
        if shade[idx]<=0:
            continue
        color=np.rint(np.array([141,180,211])*(.44+.56*shade[idx])*depth_tone[idx]).astype(int)
        draw.polygon([tuple(p) for p in pixels[mesh.faces[idx]]],fill=tuple(color))
    return image


def pick(mesh, view, xy):
    origin,axes,width=basis(mesh,view)
    uv=np.asarray(xy,float)
    start=origin+((uv-.5)*width)@axes[:2]+width*axes[2]
    direction=-axes[2]
    a,b,c=np.asarray(mesh.triangles).transpose(1,0,2)
    first, second = b-a, c-a
    cross = np.cross(direction,second);det=np.sum(first*cross,axis=1)
    usable=abs(det)>1e-10
    numer=np.zeros_like(det); numer[usable]=1/det[usable]
    starts=start-a
    u=np.sum(starts*cross,axis=1)*numer
    q=np.cross(starts,first)
    v=(q@direction)*numer
    dist=np.sum(second*q,axis=1)*numer
    hit=usable & (u>=0) & (v>=0) & (u+v<=1) & (dist>0)
    if not hit.any():
        raise ValueError('The chosen asset pixel does not hit a visible surface')
    return start+np.min(dist[hit])*direction


def material_correspondences(mesh, mapping, landmarks):
    points=np.asarray([pick(mesh,row['view'],row['asset_xy']) for row in landmarks])
    pixels=np.asarray([row['rgb_xy'] for row in landmarks])*mapping.size
    if len(np.unique(points.round(6),axis=0))!=len(points):
        raise ValueError('Use distinct material landmarks in the asset and source image')
    return points,pixels


def material_reprojection(mesh, mapping, index, pose, landmarks):
    points,pixels=material_correspondences(mesh,mapping,landmarks)
    uv,visible=mapping.project(index, points@pose[:3,:3].T+pose[:3,3])
    if not visible.all():
        raise ValueError(f'Material landmarks project behind the camera at frame {index}')
    return np.linalg.norm(uv-pixels,axis=1).tolist()


def clearance_over_support(points, support):
    """Return signed mesh clearance within a reviewed finite support footprint."""
    from scipy.spatial import ConvexHull, QhullError

    corners=np.asarray(support['vertices_camera_m'],dtype=float)
    normal=np.asarray(support['normal_camera'],dtype=float)
    normal=normal/np.linalg.norm(normal)
    origin=corners.mean(axis=0)
    tangent=np.eye(3)[np.argmin(np.abs(normal))]
    tangent=np.cross(normal,tangent)
    tangent/=np.linalg.norm(tangent)
    axes=np.column_stack((tangent,np.cross(normal,tangent)))
    try:
        equations=ConvexHull((corners-origin)@axes).equations
    except QhullError:
        return None
    relative=np.asarray(points)-origin
    within=np.all((relative@axes)@equations[:,:2].T+equations[:,2]<=1e-8,axis=1)
    return float((relative[within]@normal).min()) if within.any() else None


def fit_pose(mesh, mapping, index, landmarks):
    import cv2

    points,pixels=material_correspondences(mesh,mapping,landmarks)
    k = mapping.intrinsics(index) if hasattr(mapping,'intrinsics') else mapping.K
    train=np.arange(len(points))%4!=0
    fit_points=np.ascontiguousarray(points[train])
    fit_pixels=np.ascontiguousarray(pixels[train])
    if len(fit_points)<4 or np.linalg.matrix_rank(fit_points-fit_points.mean(axis=0),tol=1e-5)<2:
        raise ValueError(f'Frame {index} needs four spread fitting landmarks and independent check landmarks')
    ok,rvec,tvec=cv2.solvePnP(fit_points,fit_pixels,k,None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('Image landmarks could not constrain the asset pose')
    if len(fit_points)>=6:
        projected=cv2.projectPoints(fit_points,rvec,tvec,k,None)[0][:,0]
        if np.max(np.linalg.norm(projected-fit_pixels,axis=1))>12:
            accepted,r,t,inliers=cv2.solvePnPRansac(fit_points,fit_pixels,k,None,
                reprojectionError=8.,flags=cv2.SOLVEPNP_SQPNP)
            if accepted and inliers is not None and len(inliers)>=max(4,int(np.ceil(.75*len(fit_points)))):
                rvec,tvec=cv2.solvePnPRefineLM(fit_points[inliers[:,0]],fit_pixels[inliers[:,0]],k,None,r,t)
    rotation=cv2.Rodrigues(rvec)[0]
    camera=points@rotation.T+tvec[:,0]
    uv=camera@k.T
    residual=np.linalg.norm(uv[:,:2]/np.maximum(uv[:,2,None],1e-6)-pixels,axis=1)
    if camera[:,2].min()<.04 or max(residual[~train])>20 or np.median(residual[train])>12:
        raise ValueError(f'Image-to-mesh fit failed held-out landmarks at frame {index} (training median {np.median(residual[train]):.1f}px, held-out max {max(residual[~train]):.1f}px)')
    transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=tvec[:,0]
    return mapping.poses[index]@transform, residual.tolist()


def interpolate(clock, keyframes, poses):
    indices=[row['frame_index'] for row in keyframes]
    if indices[0]!=0 or indices[-1]!=len(clock)-1 or any(b<=a for a,b in zip(indices,indices[1:])):
        raise ValueError('Use increasing image anchors spanning the original endpoints')
    world=np.repeat(np.eye(4)[None],len(clock),axis=0)
    for k,(first,last) in enumerate(zip(indices,indices[1:])):
        law=keyframes[k]['transition']
        u=(clock[first:last+1]-clock[first])/(clock[last]-clock[first])
        if law=='minimum_jerk':
            u=u**3*(10-15*u+6*u*u)
        world[first:last+1,:3,:3]=Slerp([0,1],Rotation.from_matrix(poses[k:k+2,:3,:3]))(u).as_matrix()
        world[first:last+1,:3,3]=poses[k,:3,3]+u[:,None]*(poses[k+1,:3,3]-poses[k,:3,3])
    return world


def render_overlay(mesh,mapping,frame,pose,output):
    points=mesh.vertices@pose[:3,:3].T+pose[:3,3]
    uv,visible=mapping.project(frame,points)
    with Image.open(mapping.image(frame)) as rgb:
        image=rgb.convert('RGB')
    draw=ImageDraw.Draw(image)
    from scipy.spatial import ConvexHull
    from scipy.spatial import QhullError
    if visible.sum()>3:
        projected=uv[visible]
        try:
            path=projected[ConvexHull(projected).vertices]
        except QhullError as exc:
            raise ValueError('Degenerate projected object outline') from exc
        draw.line([tuple(row) for row in np.r_[path,path[:1]]],fill=(255,175,18),width=3)
        axes=np.r_[np.zeros((1,3)),np.eye(3)*max(mesh.extents)*.35]
        axes=axes@pose[:3,:3].T+pose[:3,3]
        p,_=mapping.project(frame,axes)
        for i,color in enumerate(((250,70,70),(50,210,100),(60,130,250)),1):
            draw.line([tuple(p[0]),tuple(p[i])],fill=color,width=3)
    image.save(output,quality=93)
