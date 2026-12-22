"""Generate a same-frame anchor for the registered mesh from SAM3D geometry."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

from .rgbd_contract import intrinsics_at, load_manifest, read_frame, read_rgb, relative_file
from .visual_evidence import digest, write


def align_geometry(mesh, target, camera, mask):
    """Estimate rigid placement of the existing asset, using SAM3D only as a witness."""
    import trimesh
    from scipy.spatial import cKDTree

    from .fp_registration import match_image_extent, rotation_difference
    from .object_recovery import mask_support

    points,_ = trimesh.sample.sample_surface(mesh,1200,seed=0)
    center = points.mean(axis=0)
    points -= center
    target = np.asarray(target,dtype=float)
    target = target[np.isfinite(target).all(axis=1) & (target[:,2]>.02)]
    if len(target)<100:
        raise ValueError('SAM3D geometry has insufficient positive camera depth')
    target = target[np.linspace(0,len(target)-1,min(2200,len(target)),dtype=int)]
    target_center = target.mean(axis=0)
    target_radius = np.quantile(np.linalg.norm(target-target_center,axis=1),.9)
    source_radius = np.quantile(np.linalg.norm(points,axis=1),.9)
    if min(target_radius,source_radius)<1e-5:
        raise ValueError('Degenerate SAM3D or registered asset geometry')
    # SAM3D reconstruction has its own inferred size. Normalize shape only.
    # Registered asset scale stays fixed. Calibrated RGB determines the pose's
    # translation extent, which is independently verified on the source mask.
    target = (target-target_center)*(source_radius/target_radius)
    neighbours = cKDTree(target)
    rotations = [np.eye(3)[:, axes] * signs
                 for axes in itertools.permutations(range(3))
                 for signs in itertools.product((-1,1),repeat=3)
                 if np.linalg.det(np.eye(3)[:, axes] * signs)>0]
    y,x = np.nonzero(mask)
    low, high = np.array([x.min(),y.min()]),np.array([x.max(),y.max()])
    ranked = []
    for rotation in rotations:
        translation = np.zeros(3)
        for _ in range(12):
            moved = points@rotation.T+translation
            distance,index = neighbours.query(moved)
            keep = distance<=np.quantile(distance,.80)
            source, goal = points[keep],target[index[keep]]
            a,b = source.mean(axis=0),goal.mean(axis=0)
            u,_,vh = np.linalg.svd((goal-b).T@(source-a))
            parity = np.sign(np.linalg.det(u@vh))
            rotation = (u@np.diag([1,1,parity]))@vh
            translation = b-rotation@a
        moved = points@rotation.T+translation
        shape_error = (np.median(neighbours.query(moved)[0])+
                       np.median(cKDTree(moved).query(target)[0]))/(2*source_radius)
        pose = np.eye(4)
        pose[:3,:3] = rotation
        pose[:3,3] = target_center+translation-rotation@center
        pose = match_image_extent(pose,np.asarray(mesh.vertices),camera,low,high)
        metrics = mask_support(mesh,pose,camera,mask)
        ranked.append((metrics['mask_iou']-.45*shape_error,pose,shape_error,metrics))
    ranked.sort(key=lambda row:row[0],reverse=True)
    score,pose,error,metrics = ranked[0]
    rival = next((row for row in ranked[1:] if rotation_difference(pose[:3,:3],row[1][:3,:3])>32),None)
    margin = score-rival[0] if rival is not None else score
    supported = (metrics['visible_recall']>=.72 and metrics['mask_iou']>=.55
                 and error<=.22 and margin>=.035)
    return dict(state='supported' if supported else 'insufficient_sam3d_pose_evidence',
                T_camera_object=pose.tolist(),shape_error_relative=error,
                distinct_orientation_margin=margin,**metrics)


def run(source,config,manifest_path,mask_path,asset_index,frame,output,use_depth):
    import torch
    import trimesh
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from .segmentation import load_binary_mask

    if not os.environ.get('DEX_RGBD_GPU_LEASE'):
        raise ValueError('SAM3D fallback requires the existing perception GPU lease')
    sys.path.insert(0,str(source))
    os.environ['LIDRA_SKIP_INIT']='true'
    manifest=load_manifest(manifest_path)
    asset=manifest['object_assets'][asset_index]
    mesh_path=relative_file(manifest_path.parent,asset['mesh'])
    camera=intrinsics_at(manifest,frame)
    width,height=(manifest['camera'][key] for key in ('width','height'))
    mask=load_binary_mask(mask_path,width,height)
    rgb=read_rgb(manifest_path,manifest,frame)
    # The supplied trusted host config and its checkpoint directory are
    # content-bound by the caller, like every other installed provider.
    settings=OmegaConf.load(config)
    settings.compile_model=False
    settings.workspace_dir=str(config.parent)
    if settings.get('_target_')!='sam3d_objects.pipeline.inference_pipeline_pointmap.InferencePipelinePointMap':
        raise ValueError('Bind the installed SAM3D Objects pointmap pipeline')
    model=instantiate(settings)
    pointmap=None
    flip=np.array([-1.,-1.,1.])
    if use_depth:
        _,depth=read_frame(manifest_path,manifest,frame)
        yy,xx=np.indices(depth.shape)
        rays=np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(camera).T
        pointmap=torch.from_numpy((rays*depth[...,None]*flip).astype(np.float32))
    with torch.inference_mode():
        estimation=model.run(np.dstack((rgb,mask.astype(np.uint8)*255)),None,0,
                             stage1_only=True,pointmap=pointmap)
        from sam3d_objects.utils.visualization import SceneVisualizer
        camera_points=SceneVisualizer.object_pointcloud(points_local=estimation['voxel'][None],
            quat_l2c=estimation['rotation'],trans_l2c=estimation['translation'],
            scale_l2c=estimation['scale']).points_list()[0].detach().cpu().numpy()*flip
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    pose=align_geometry(mesh,camera_points,camera,mask)
    write(output,dict(pose,method='sam3d_geometry_alignment',frame_index=frame,
                      input_manifest_sha256=digest(manifest_path),object_id=asset['object_id'],
                      mask_sha256=digest(mask_path),mesh_sha256=digest(mesh_path),
                      used_registered_depth=use_depth))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','config','manifest','mask','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--asset-index',type=int,required=True)
    p.add_argument('--frame',type=int,required=True)
    p.add_argument('--use-depth',action='store_true')
    a=p.parse_args()
    run(a.source,a.config,a.manifest,a.mask,a.asset_index,a.frame,a.output,a.use_depth)
