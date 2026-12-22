"""Cross-check the FP track using source RGB and the registered asset."""
import numpy as np

from .fp_registration import outline, projected_mesh


def hand_relation(mesh, pose, k, hand_frame):
    """Report source-image hand/asset separation for the Prelude projection review."""
    import cv2

    xy,z=projected_mesh(np.asarray(mesh.vertices),pose,k)
    visible=xy[z>.01]
    if len(visible)<3:
        return []
    hull=cv2.convexHull(visible.astype(np.float32))
    size=max(float(np.linalg.norm(np.ptp(visible,axis=0))),1.)
    relations=[]
    if hand_frame.get('side_assignment_valid') is False:
        return relations
    for hand in hand_frame['hands']:
        joints=np.asarray(hand.get('joints_camera_m',[]),dtype=float)
        if joints.shape!=(21,3) or not np.isfinite(joints).all() or (joints[:,2]<=.01).any():
            continue
        projected=joints@k.T
        pixels=projected[:,:2]/projected[:,2,None]
        pinch=pixels[[3,4,6,7,8]].mean(axis=0)
        palm=pixels[[0,5,9,13,17]].mean(axis=0)
        def gap(point):
            return max(0.,-cv2.pointPolygonTest(hull,tuple(map(float,point)),True))/size
        relations.append(dict(side=hand['side_estimate'],pinch_px=pinch.tolist(),palm_px=palm.tolist(),
                              pinch_outline_gap_in_object_spans=gap(pinch),
                              palm_outline_gap_in_object_spans=gap(palm)))
    return relations


def surface_anchors(mesh, pose, k, pixels):
    """Lift observed image features to the visible mesh using ray intersections."""
    triangles=np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    corner=triangles[:,0]
    edge1=triangles[:,1]-corner
    edge2=triangles[:,2]-corner
    r=pose[:3,:3]
    origin=-pose[:3,3]@r
    rays=(np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T)@r
    points=np.full((len(pixels),3),np.nan)
    displacement=origin-corner
    cross=np.cross(displacement,edge1)
    for i,ray in enumerate(rays):
        h=np.cross(ray,edge2)
        det=np.einsum('ij,ij->i',edge1,h)
        nonzero=np.abs(det)>1e-10
        inv=np.divide(1.,det,where=nonzero,out=np.zeros_like(det))
        u=inv*np.einsum('ij,ij->i',displacement,h)
        v=inv*(cross@ray)
        dist=inv*np.einsum('ij,ij->i',edge2,cross)
        hit=nonzero&(u>=0)&(v>=0)&(u+v<=1)&(dist>.01)
        if hit.any():
            points[i]=origin+ray*dist[hit].min()
    return points


def masked_depth_support(mesh, pose, k, mask, depth):
    """Check depth on sampled visible instance rays, with no estimates for hidden pixels."""
    y,x=np.nonzero(mask & np.isfinite(depth) & (depth>=.001))
    sample=np.linspace(0,len(x)-1,min(36,len(x)),dtype=int)
    pixels=np.c_[x[sample],y[sample]]
    hits=surface_anchors(mesh,pose,k,pixels)
    valid=np.isfinite(hits).all(axis=1)
    if valid.sum()<12:
        return None
    z=hits[valid]@pose[2,:3]+pose[2,3]
    differences=np.abs(z-depth[y[sample][valid],x[sample][valid]])
    return float(np.median(differences))


def track_roundtrip(gray, next_gray, pixels):
    """Keep only points that track across a frame pair and back."""
    import cv2

    followed, ok, _ = cv2.calcOpticalFlowPyrLK(gray, next_gray, pixels, None)
    if followed is None or not ok.any():
        return None, None
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(next_gray, gray, followed, None)
    good = ((ok.ravel()>0) & (back_ok.ravel()>0) & (np.linalg.norm((back-pixels)[:,0],axis=1)<1.4)
            if back is not None else np.zeros(len(ok),bool))
    return followed, good


class OutlineGuard:
    """Prefer an image-supported correction only on sufficient coherent visible features."""

    def __init__(self, estimator, pose, rgb, mask, k):
        self.mesh=estimator.mesh_ori
        self.vertices=np.asarray(self.mesh.vertices)
        self.faces=np.asarray(self.mesh.faces)
        self.pose=pose.copy()
        self.refresh(pose,rgb,mask,k)

    def refresh(self, pose, rgb, mask, k):
        import cv2
        self.gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        self.mask=mask.astype(np.uint8)
        inside=cv2.erode(self.mask,np.ones((5,5),np.uint8))
        pixels=cv2.goodFeaturesToTrack(self.gray,70,.004,5,mask=inside)
        self.pixels,self.points=np.empty((0,1,2),np.float32),np.empty((0,3))
        if pixels is not None:
            pts=surface_anchors(self.mesh,pose,k,pixels[:,0])
            valid=np.isfinite(pts).all(axis=1)
            self.pixels,self.points=pixels[valid],pts[valid]
        self.age=0

    def update(self, rgb, pose, k, *, independent_mask=None, rgb_only=False):
        import cv2
        if len(self.pixels)<7:
            return pose,dict(state='need_new_visible_seed')
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        followed,good=track_roundtrip(self.gray,gray,self.pixels)
        if followed is None:
            self.pixels=self.pixels[:0]
            return pose,dict(state='rgb_continuity_lost',reason='no_flow')
        previous=self.pixels[good,0]
        uv=followed[good,0].astype(np.float64)
        points=self.points[good]
        if len(points)<7 or np.min(np.ptp(uv,axis=0))<10:
            self.pixels=self.pixels[:0]
            return pose,dict(state='rgb_continuity_lost',reason='too_few_spread_features')
        rvec,_=cv2.Rodrigues(self.pose[:3,:3])
        ok,rvec,tvec,ids=cv2.solvePnPRansac(points,uv,k,None,rvec,
            self.pose[:3,3].reshape(3,1).copy(),True,iterationsCount=80,reprojectionError=2.5,
            confidence=.99,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or ids is None or len(ids)<7 or len(ids)/len(points)<.65:
            self.pixels=self.pixels[:0]
            return pose,dict(state='rgb_continuity_lost',reason='no_rigid_projection_consensus')
        ids=ids.ravel()
        alternate=np.eye(4)
        alternate[:3,:3]=cv2.Rodrigues(rvec)[0]
        alternate[:3,3]=tvec.ravel()
        projected,z=projected_mesh(points[ids],alternate,k)
        raw,_=projected_mesh(points[ids],pose,k)
        alt_px=float(np.median(np.linalg.norm(projected-uv[ids],axis=1)))
        raw_px=float(np.median(np.linalg.norm(raw-uv[ids],axis=1)))
        transport,inliers=cv2.estimateAffinePartial2D(previous[ids],uv[ids],method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.)
        overlap=None
        if transport is not None and inliers.mean()>=.65:
            h,w=gray.shape
            self.mask=cv2.warpAffine(self.mask,transport,(w,h),flags=cv2.INTER_NEAREST)
            projected_mask=outline(self.vertices,self.faces,alternate,k,gray.shape)
            overlap=float((projected_mask & self.mask).sum()/max(1,(projected_mask | self.mask).sum()))
        independent_overlap=None
        if independent_mask is not None:
            from .object_recovery import mask_support
            independent_overlap=mask_support(self.mesh,alternate,k,independent_mask)
        directly_supported=(independent_overlap is not None and (
            independent_overlap['mask_iou']>=.60 or (
                independent_overlap['visible_recall']>=.70 and independent_overlap['mask_iou']>=.50)))
        flow_supported=(np.min(z)>.01 and alt_px<=2. and (
            directly_supported or (overlap is not None and overlap>=.68)))
        if rgb_only and (not flow_supported or not directly_supported):
            return pose,dict(state='rgb_continuity_lost',reason='rgb_pose_unconfirmed_by_current_mask',
                             independent_mask_support=independent_overlap,rgb_candidate_error_px=alt_px)
        replace=flow_supported and (rgb_only or (raw_px>=4. and raw_px-alt_px>=2.75))
        chosen=alternate if replace else pose
        if directly_supported:
            self.mask=independent_mask.astype(np.uint8)
        # Never contaminate FP's own trajectory with a flow/PnP correction.
        # If that evidence disappears, the depth tracker remains independent.
        self.pose=alternate.copy()
        self.gray=gray
        self.pixels=uv[ids,None].astype(np.float32)
        self.points=points[ids]
        self.age+=1
        if self.age>=18 and overlap is not None and overlap>=.76 and alt_px<=1.:
            self.refresh(alternate,rgb,self.mask,k)
        return chosen,dict(state='rgb_reprojected_features_supported' if replace else 'fp_tracked',
            verified_features=int(len(ids)),fp_feature_error_px=raw_px,
            rgb_candidate_error_px=alt_px,rgb_candidate_outline_iou=overlap,
            depth_tracking_state_preserved=True,independent_mask_support=independent_overlap)
