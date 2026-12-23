"""Fit metric visible-face/edge factors before any occluded completion.

Agent polygons are image observations. Plane pose comes from registered metric
depth. No task trajectory, simulator outcome or desired support height is used.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from .rgbd_contract import intrinsics_at
import argparse,hashlib,json,sys
import numpy as np
from PIL import Image,ImageDraw

from .rgbd_contract import load_manifest,read_frame

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def region_depth_points(manifest, record, region):
    """All valid original pixels in an observed polygon, before fit subsampling."""
    index=region['frame_index'];polygon=np.asarray(region['polygon'],dtype=float)
    if type(index) is not int or not 0<=index<len(record['frames']):
        raise ValueError('Region outside source clock')
    if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3
        or not np.isfinite(polygon).all() or np.any((polygon<0)|(polygon>1))):
        raise ValueError('Polygon must use finite normalized source pixels')
    w,h=record['camera']['width'],record['camera']['height']
    _,depth=read_frame(manifest,record,index)
    mask=Image.new('1',(w,h))
    ImageDraw.Draw(mask).polygon([tuple(p*[w,h]) for p in polygon],fill=1)
    py,px=np.nonzero(np.asarray(mask)&np.isfinite(depth)&(depth>0))
    rays=np.linalg.solve(intrinsics_at(record,index),
                         np.stack([px,py,np.ones(len(px))])).T
    return rays*depth[py,px,None]


def fit_plane(points,threshold=.008,trials=512):
    rng=np.random.default_rng(0)
    sample=points if len(points)<=5000 else points[rng.choice(len(points),5000,False)]
    tri=np.asarray([rng.choice(len(sample),3,False) for _ in range(trials)])
    a,b,c=sample[tri[:,0]],sample[tri[:,1]],sample[tri[:,2]]
    n=np.cross(b-a,c-a);length=np.linalg.norm(n,axis=1);valid=length>1e-9
    n=n[valid]/length[valid,None];a=a[valid];d=-(n*a).sum(1)
    scores=(abs(sample@n.T+d)<threshold).sum(0);best=scores.argmax()
    normal=n[best];offset=d[best]
    for _ in range(3):
        mask=abs(points@normal+offset)<threshold
        inlier=points[mask];center=inlier.mean(0)
        _,singular,axes=np.linalg.svd(inlier-center,full_matrices=False)
        normal=axes[-1];offset=-float(normal@center)
    if normal@center>0:normal=-normal;offset=-offset
    residual=abs(points@normal+offset);mask=residual<threshold
    return dict(normal=normal,offset=offset,mask=mask,points=points[mask],
        inlier_fraction=float(mask.mean()),p95_fit_error_m=float(np.quantile(residual[mask],.95)),
        singular_values=singular)

def fit(manifest,observation,output):
    manifest,observation,output=map(Path,[manifest,observation,output]);m=load_manifest(manifest)
    rec=json.loads(observation.read_text())
    if rec['source_manifest_sha256']!=sha(manifest):raise ValueError('Support evidence/source mismatch')
    if output.exists():raise FileExistsError('Geometry factors are immutable')
    output.mkdir(parents=True)
    w,h=m['camera']['width'],m['camera']['height']
    yy,xx=np.mgrid[:h:4,:w:4]
    rows=[]
    for support in rec['decision']['supports']:
        points=[];frame_planes=[]
        for face in support['visible_faces']:
            if face['face_role']!='front' or face['certainty']!='visible':continue
            index=face['frame_index'];rgb,depth=read_frame(manifest,m,index)
            K=intrinsics_at(m,index);rays=np.linalg.solve(K,np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)]))
            image=Image.new('1',(w,h));ImageDraw.Draw(image).polygon([tuple(np.asarray(p)*[w,h]) for p in face['visible_polygon']],fill=1)
            mask=np.asarray(image)[::4,::4]>0;z=depth[::4,::4]
            mask&=np.isfinite(z)&(z>.1)&(z<2)
            xyz=(rays.T*z.ravel()[:,None]).reshape(*xx.shape,3)[mask]
            if len(xyz)<60:continue
            plane=fit_plane(xyz)
            frame_planes.append(dict(frame_index=index,inlier_fraction=plane['inlier_fraction'],
                normal_camera=plane['normal'].tolist(),offset_m=plane['offset'],p95_fit_error_m=plane['p95_fit_error_m']))
            points.append(xyz)
        if not points:
            rows.append(dict(support_id=support['support_id'],state='no_visible_metric_face',physical_admission=False));continue
        plane=fit_plane(np.concatenate(points));n=plane['normal'];d=plane['offset']
        edge_rows=[];edge_points=[]
        for edge in support['top_edge_segments']:
            if edge['certainty']!='visible':continue
            K=intrinsics_at(m,edge['frame_index'])
            uv=np.asarray(edge['endpoints'])*[w,h]
            uv=np.linspace(uv[0],uv[1],16)
            ray=np.linalg.solve(K,np.c_[uv,np.ones(len(uv))].T).T
            denom=ray@n
            if np.any(abs(denom)<1e-6):continue
            xyz=ray*(-d/denom)[:,None]
            if np.any(xyz[:,2]<=0):continue
            edge_points.append(xyz)
            edge_rows.append(dict(frame_index=edge['frame_index'],endpoints_camera_m=xyz[[0,-1]].tolist(),
                construction='Visible RGB top/front boundary rays intersect measured front plane; no object pose'))
        if not edge_points:
            rows.append(dict(support_id=support['support_id'],state='no_visible_top_boundary',physical_admission=False));continue
        edge=np.concatenate(edge_points);center=np.median(edge,axis=0)
        _,_,axes=np.linalg.svd(edge-center,full_matrices=False);axis=axes[0]
        axis-=n*(axis@n);axis/=np.linalg.norm(axis)
        if axis[0]<0:axis=-axis
        structural_up=np.cross(n,axis);structural_up/=np.linalg.norm(structural_up)
        if structural_up@[0,-1,0]<0:structural_up=-structural_up
        height=float(np.median(edge@structural_up));edge_residual=abs(edge@structural_up-height)
        inliers=plane['points'];horizontal=inliers@axis;vertical=inliers@structural_up
        row=dict(support_id=support['support_id'],state='metric_face_and_boundary_estimated',
            primitive_hypothesis=support['primitive_hypothesis'],front_plane=dict(normal_camera=n.tolist(),offset_m=d,
                inlier_fraction=plane['inlier_fraction'],p95_fit_error_m=plane['p95_fit_error_m'],points=len(inliers)),
            per_frame_planes=frame_planes,top_boundary=edge_rows,
            horizontal_axis_camera=axis.tolist(),structural_up_camera=structural_up.tolist(),
            structural_up_authority='Cuboid front-face/top-edge orthogonality hypothesis; independent gravity comparison still required',
            top_height_along_structural_up_m=height,top_edge_p95_height_error_m=float(np.quantile(edge_residual,.95)),
            measured_front_width_m=float(np.ptp(horizontal)),observed_front_height_lower_bound_m=float(np.ptp(vertical)),
            measured_front_horizontal_range_m=[float(horizontal.min()),float(horizontal.max())],
            observed_front_vertical_range_m=[float(vertical.min()),float(vertical.max())],
            hidden_depth_extent_m=None,hidden_depth_established=False,physical_admission=False,
            object_trajectory_used=False,simulation_outcome_used=False)
        rows.append(row)
        # Overlay measurements on an actual supplied, unoccluded source frame.
        index=frame_planes[-1]['frame_index'];rgb,_=read_frame(manifest,m,index)
        K=intrinsics_at(m,index)
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        for e in edge_rows:
            xyz=np.asarray(e['endpoints_camera_m']);uv=xyz@K.T;uv=uv[:,:2]/uv[:,2,None]
            draw.line([tuple(x) for x in uv],fill=(255,190,0),width=2)
        xyz=np.array([center,center+.08*structural_up]);uv=xyz@K.T;uv=uv[:,:2]/uv[:,2,None]
        draw.line([tuple(x) for x in uv],fill=(30,255,100),width=3)
        image.save(output/(support['support_id']+'_EDGE_REVIEW.jpg'))
        atomic_npz(np.savez_compressed, output/(support['support_id']+'_OBSERVED_POINTS.npz'),front_points_camera_m=inliers,edge_points_camera_m=edge)
    result=dict(schema='dex-metric-support-factors-v1',source_manifest_sha256=sha(manifest),support_observation_sha256=sha(observation),
        rows=rows,settings=dict(pixel_stride=4,plane_distance_m=.008,ransac_trials=512),
        input_kind='Measured RGB/Depth and explicit visual face/boundary observations',
        dataset_GT_loaded=False,object_poses_used=False,physical_parameters_changed=False,physical_admission=False)
    (output/'SUPPORT_FACTORS.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','observation','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();fit(a.manifest,a.observation,a.output)
