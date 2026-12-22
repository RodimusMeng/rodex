"""Review FP's native registration hypotheses against the observed RGB mask."""
import numpy as np


def rotation_difference(a, b):
    return float(np.degrees(np.arccos(np.clip((np.sum(a*b)-1)/2, -1, 1))))


def projected_mesh(vertices, pose, k):
    p=vertices @ pose[:3,:3].T + pose[:3,3]
    q=p @ k.T
    return q[:,:2]/np.maximum(q[:,2,None],1e-6), p[:,2]


def outline(vertices, faces, pose, k, shape):
    import cv2
    xy,z=projected_mesh(vertices,pose,k)
    pixels=np.rint(np.clip(xy,-8192,8192)).astype(np.int32)
    rendered=np.zeros(shape,np.uint8)
    for tri in pixels[faces[np.all(z[faces]>.01,axis=1)]]:
        cv2.fillConvexPoly(rendered,tri,1)
    return rendered.astype(bool)


def match_image_extent(pose, vertices, k, target_low, target_high):
    """Adjust the camera translation using the known mesh size and image extent."""
    result=pose.copy()
    centre=(vertices.min(axis=0)+vertices.max(axis=0))/2
    rotated=pose[:3,:3]@centre
    pixel_centre=(target_low+target_high)/2
    desired=target_high-target_low+1
    start_z=(result[:3,3]+rotated)[2]
    if start_z<=.01:
        return result
    for _ in range(2):
        xy, z=projected_mesh(vertices,result,k)
        if z.min()<=.01:
            break
        low,high=xy.min(axis=0),xy.max(axis=0)
        factor=float(np.sqrt(np.prod(np.maximum(high-low,1)/desired)))
        dist=float(np.clip((result[:3,3]+rotated)[2]*factor,.55*start_z,1.85*start_z))
        old_anchor=projection_centre(k,result[:3,3]+rotated)
        offset=(low+high)/2-old_anchor
        direction=np.linalg.solve(k,np.r_[pixel_centre-offset,1.])
        result[:3,3]=direction*dist-rotated
    return result


def projection_centre(k, point):
    q=k@point
    return q[:2]/q[2]


def compare_hypotheses(estimator, pose, mask, k):
    """Pick a geometrically supported basin, retaining uncertainty and the FP baseline."""
    import cv2
    import torch

    y,x=np.nonzero(mask)
    original_xy=np.array([x.min(),y.min()])
    max_xy=np.array([x.max(),y.max()])
    if (len(x)<64 or np.any(original_xy<2)
        or np.any(max_xy >= np.array(mask.shape[::-1])-2)):
        return pose,dict(state='unresolved_clipped_or_small_mask')
    pad=np.maximum((max_xy-original_xy)//3,16)
    lo=np.maximum(original_xy-pad,0)
    hi=np.minimum(max_xy+pad+1,np.array(mask.shape[::-1]))
    view=mask[lo[1]:hi[1],lo[0]:hi[0]]
    scale=min(1.,160/max(view.shape))
    resized=cv2.resize(view.astype(np.uint8),None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)>0
    camera=np.diag([scale,scale,1.])@np.array(k)
    camera[:2,2]-=lo*scale
    gy,gx=np.nonzero(resized)
    low,high=np.array([gx.min(),gy.min()]),np.array([gx.max(),gy.max()])
    vertices=np.asarray(estimator.mesh_ori.vertices)
    faces=np.asarray(estimator.mesh_ori.faces)
    transform=estimator.get_tf_to_centered_mesh()
    refined=(estimator.poses@transform).detach().cpu().numpy()
    raw_rank=[]
    evaluated=[]
    for index, candidate in enumerate(refined):
        for adjusted, sample in ((False,candidate),(True,match_image_extent(candidate,vertices,camera,low,high))):
            predicted=outline(vertices,faces,sample,camera,resized.shape)
            intersection=int((predicted & resized).sum())
            # Full-size union prevents a candidate from hiding its excess area beyond the cropped viewport.
            px,z=projected_mesh(vertices,sample,camera)
            truncated=bool(z.min()<=.01 or (px.min(axis=0)<0).any() or
                           (px.max(axis=0)>=np.array(resized.shape[::-1])).any())
            overlap=float(intersection/max(1,int((predicted | resized).sum())))
            if truncated:
                overlap*=.7
            row=dict(fp_rank=index,uses_image_extent=adjusted,mask_iou=overlap,T_camera_object=sample.tolist())
            evaluated.append(row)
            if not adjusted:
                raw_rank.append(row)
    base=raw_rank[0]
    evaluated.sort(key=lambda h:(-h['mask_iou'],h['fp_rank'],h['uses_image_extent']))
    best=evaluated[0]
    other=next((h for h in evaluated[1:] if rotation_difference(
        np.asarray(h['T_camera_object'])[:3,:3],np.asarray(best['T_camera_object'])[:3,:3])>=35.),None)
    margin=best['mask_iou']-(other['mask_iou'] if other else 0.)
    within=.035
    changed=best['mask_iou']>=.62 and best['mask_iou']-base['mask_iou']>=.07 and margin>=within
    state=('image_supported_seed' if changed else 'unresolved_orientation' if margin<within or best['mask_iou']<.62
           else 'fp_seed_retained')
    selected=best if changed else base
    if changed:
        matrix=torch.as_tensor(selected['T_camera_object'], dtype=transform.dtype,device=transform.device)
        estimator.pose_last=matrix@torch.linalg.inv(transform)
    # Keep several basins for independent material/support review. A near-copy
    # with resized image extent must not crowd out a different orientation.
    alternatives=[]
    for candidate in [base,best,*evaluated]:
        p=np.asarray(candidate['T_camera_object'])
        if any(rotation_difference(p[:3,:3],q[:3,:3])<20
               and np.linalg.norm(p[:3,3]-q[:3,3])<.15*np.linalg.norm(estimator.mesh_ori.extents)
               for q in (np.asarray(row['T_camera_object']) for row in alternatives)):
            continue
        alternatives.append(candidate)
        if len(alternatives)==6:
            break
    diagnostics=dict(state=state,native_hypotheses=len(refined),initial_fp=base,selected=selected,
        best_image=best,best_distinct_orientation=other,distinct_orientation_gap=float(margin),
        window_hypotheses=alternatives)
    return np.asarray(selected['T_camera_object']),diagnostics


def render_seed_review(output, estimator, rgb, mask, k, review):
    import cv2
    from PIL import Image, ImageDraw, ImageOps

    winner='selected' if review.get('selected')==review.get('best_image') else 'best_image'
    records=[(label,review.get(key)) for key,label in (
        ('initial_fp','FP seed'),(winner,'Best image candidate'),('best_distinct_orientation','Other orientation'))]
    y,x=np.nonzero(mask)
    y0,y1=max(0,y.min()-32),y.max()+33
    x0,x1=max(0,x.min()-32),x.max()+33
    area=np.s_[y0:y1,x0:x1]
    panels=[('RGB / observed mask',rgb,mask)]
    mesh=estimator.mesh_ori
    for label,row in records:
        if row is not None:
            rendered=outline(np.asarray(mesh.vertices),np.asarray(mesh.faces),
                             np.asarray(row['T_camera_object']),k,mask.shape)
            panels.append((f'{label} | IoU {row["mask_iou"]:.2f}',rgb,rendered))
    canvas=Image.new('RGB',(300*len(panels),328),'#152332')
    draw=ImageDraw.Draw(canvas)
    for j,(label,pixels,silhouette) in enumerate(panels):
        img=pixels.copy()
        edges,_=cv2.findContours(silhouette.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img,edges,-1,(255,207,63),2)
        inset=ImageOps.contain(Image.fromarray(img[area]),(300,300))
        canvas.paste(inset,(j*300+(300-inset.width)//2,24))
        draw.text((j*300+8,7),label,fill='white')
    canvas.save(output)
