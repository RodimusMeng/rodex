"""Camera-only multiview hand estimates for RGB/assets/calibration tasks.

Unlike a mixed source adapter, this imports no motion/scene/initial-state NPZ.
Missing detections stay missing; the existing explicit target-construction
stage owns interpolation and the agent must review its uncertain intervals.
"""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import dump,digest
from .hand_triangulation import triangulate
from .reference_hand_edits import EDGES


def measured_hand(hits,side):
    if len(hits)<2:raise ValueError('fewer_than_two_unambiguous_views')
    points,report=triangulate([h['uv_pixels'] for v,h in hits],
        [v['intrinsics'] for v,h in hits],[v['camera_from_source'] for v,h in hits])
    errors=np.asarray([j['reprojection_error_px'] for j in report['joints']])
    best=int(np.argmin(np.median(errors,axis=0)));view,hand=hits[best]
    local=np.asarray(hand['local_joints_camera_m']);root=np.asarray(hand['mano_root_camera'])
    a=np.array([np.linalg.norm(local[j]-local[i]) for i,j in EDGES])
    b=np.array([np.linalg.norm(points[j]-points[i]) for i,j in EDGES])
    if np.any(a<1e-6) or np.any(b/a<.5) or np.any(b/a>1.5):
        raise ValueError('triangulation_anatomy_inconsistent_with_same_frame_metric_hand_estimates')
    if side=='left':
        mirror=np.diag([-1.,1.,1.]);root=mirror@root@mirror
    ext=np.asarray(view['camera_from_source']);world_local=local@ext[:3,:3]
    palm=[0,5,9,13,17];x=world_local[palm]-world_local[palm].mean(0);y=points[palm]-points[palm].mean(0)
    u,_,vt=np.linalg.svd(x.T@y);delta=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
    orientation=delta@ext[:3,:3].T@root
    return points,orientation,report


def export(observations,manifest,output,*,active_hands=('left','right')):
    from agent_retarget.rgbd.observations import load
    observations,manifest,output=map(Path,(observations,manifest,output))
    data=load(manifest);binding_path=observations/'INPUT_BINDING.json';binding=json.loads(binding_path.read_text())
    progress=json.loads((observations/'PROGRESS.json').read_text())
    if not progress['complete'] or binding['source_id']!=data['sequence_id']:
        raise ValueError('Complete camera-only estimates from this video required')
    files=sorted(observations.glob('frame_*/LANDMARKS.json'))
    if len(files)!=len(data['frames']):raise ValueError('Multiview/selected video frame inventory mismatch')
    T=np.linalg.inv(np.asarray(data['camera']['T_world_camera']))
    frames=[];measurements=[];hashes={str(manifest):digest(manifest),str(binding_path):digest(binding_path)}
    for i,path in enumerate(files):
        raw=json.loads(path.read_text());hashes[str(path)]=digest(path)
        if raw['source_binding_sha256']!=digest(binding_path) or raw['source_time_s']!=data['frames'][i]['source_time_s']:
            raise ValueError('Cached landmarks do not match original source time/calibration')
        hands=[];reports={}
        for view in raw['views']:
            if digest(view['image'])!=view['image_sha256']:raise ValueError('Multiview RGB changed')
        for side in active_hands:
            hits=[]
            for view in raw['views']:
                matches=[h for h in view['hands'] if h['side']==side]
                if len(matches)==1:hits.append((view,matches[0]))
            try:
                points,rotation,report=measured_hand(hits,side)
                camera_points=points@T[:3,:3].T+T[:3,3];camera_rotation=T[:3,:3]@rotation
                if side=='left':
                    mirror=np.diag([-1.,1.,1.]);camera_rotation=mirror@camera_rotation@mirror
                hands.append(dict(side_estimate=side,wrist_valid=True,joints_camera_m=camera_points.tolist(),
                    mano_parameters=dict(global_orient=camera_rotation.tolist()),
                    quality=dict(state='calibrated_multiview',image_measurement_available=True)))
                reports[side]=dict(valid=True,triangulation=report)
            except ValueError as exc:reports[side]=dict(valid=False,reason=str(exc))
        frames.append(dict(source_time_s=raw['source_time_s'],hands=hands))
        measurements.append(dict(frame_index=i,source_time_s=raw['source_time_s'],hands=reports))
    output.mkdir(parents=True,exist_ok=False)
    value=dict(source='estimated',sequence_id=data['sequence_id'],frames=frames,
        input_manifest_sha256=digest(manifest),camera=data['camera'],mano_or_mocap_truth_loaded=False,
        object_truth_loaded=False,method='Calibrated multiview WiLoR image landmarks; anatomy consistency before interpolation',
        metric_depth_used=False,depth_independent_multiview=True,
        missing_hand_policy='Retained absent; explicit complete-target construction and event review required',
        reference_authority=dict(origin='attributed_estimate',source_read_only=False))
    dump(output/'ESTIMATED_HAND_REFERENCE.json',value)
    dump(output/'MULTIVIEW_MEASUREMENTS.json',dict(frames=measurements,input_sha256=hashes,
        input_scope='RGB landmarks, calibration and image clock only; no original motion/scene/initial-state arrays',
        output_sha256=digest(output/'ESTIMATED_HAND_REFERENCE.json'),stage_complete=False))
    return output/'ESTIMATED_HAND_REFERENCE.json'
