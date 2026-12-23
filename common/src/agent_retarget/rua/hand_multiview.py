"""Reusable calibrated RGB hand reconstruction with resumable frame evidence."""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation,Slerp
from agent_retarget.common import dump,digest
from agent_retarget.retarget.source_observations import export_calibrated_views,_camera_inputs
from agent_retarget.retarget.oakink2_observations import load as load_camera
from agent_retarget.scene_init.source import source_times
from .hand_triangulation import triangulate


def observe(source,estimator,output,indices=None):
    """All available calibrated views; successful inference is never repeated."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    binding=_camera_inputs(source).get('calibrated_observation_source.json')
    if not binding:raise ValueError('Bind original simultaneous cameras before multiview hand inference')
    _,_,camera=load_camera(binding)
    indices=list(range(len(camera['source_time_s']))) if indices is None else indices
    fixed=dict(binding_sha256=digest(binding),estimator=estimator.provenance,
        source_id=source.original_source_id,source_frames=len(camera['source_time_s']))
    receipt=output/'INPUT_BINDING.json'
    if receipt.exists() and json.loads(receipt.read_text())!=fixed:
        raise ValueError('Cannot reuse different camera bytes or hand estimator')
    dump(receipt,fixed)
    for i in indices:
        folder=output/f'frame_{i:06d}';target=folder/'LANDMARKS.json'
        if target.exists():
            prior=json.loads(target.read_text())
            if (prior['source_binding_sha256']!=digest(receipt) or prior['source_frame_index']!=i
                    or prior['source_time_s']!=float(camera['source_time_s'][i])):
                raise ValueError('Cached landmark frame belongs to different original observations')
            for row in prior['views']:
                if digest(row['image'])!=row['image_sha256']:raise ValueError('Cached original observation changed')
            continue
        folder.mkdir(exist_ok=True)
        views=folder/'views/VIEWS.json'
        if not views.exists():views=export_calibrated_views(source,folder/'views',i)
        packet=json.loads(views.read_text());rows=[]
        for row in packet['views']:
            with Image.open(row['image']) as image:rgb=np.asarray(image.convert('RGB'))
            if digest(row['image'])!=row['image_sha256']:raise ValueError('Original pixels changed before inference')
            rows.append(dict(row,hands=estimator.predict(rgb)))
        dump(target,dict(source_frame_index=i,source_time_s=float(camera['source_time_s'][i]),
            views=rows,source_binding_sha256=digest(receipt),original_hand_GT_loaded=False))
        dump(output/'PROGRESS.json',dict(last_frame_index=i,total_frames=len(camera['source_time_s']),
            cached_frames=len(list(output.glob('frame_*/LANDMARKS.json'))),complete=False))
    complete=all((output/f'frame_{i:06d}/LANDMARKS.json').is_file() for i in range(len(camera['source_time_s'])))
    dump(output/'PROGRESS.json',dict(total_frames=len(camera['source_time_s']),
        cached_frames=len(list(output.glob('frame_*/LANDMARKS.json'))),complete=complete))
    return output


def reconstruct(source,observations,output):
    """Full clock estimate from measured image landmarks, retaining all failures."""
    observations,output=Path(observations),Path(output);output.mkdir(parents=True,exist_ok=False)
    progress=json.loads((observations/'PROGRESS.json').read_text())
    if not progress['complete']:raise ValueError('Full-source multiview perception is not complete')
    binding=json.loads((observations/'INPUT_BINDING.json').read_text())
    if binding['source_id']!=source.original_source_id:raise ValueError('Multiview landmarks belong to another source')
    frame_files=sorted(observations.glob('frame_*/LANDMARKS.json'))
    if len(frame_files)!=progress['total_frames']:raise ValueError('Multiview frame inventory differs from its full source')
    rows=[];files=[observations/'INPUT_BINDING.json']
    for file in frame_files:
        frame=json.loads(file.read_text());files.append(file);result={}
        if frame['source_binding_sha256']!=digest(observations/'INPUT_BINDING.json'):
            raise ValueError('Multiview frame input binding changed')
        for side in source.active_hands:
            hits=[]
            for view in frame['views']:
                hands=[h for h in view['hands'] if h['side']==side]
                # Multiple same-side detections remain ambiguous, not secretly
                # selected by nearness to an object or the old GT trajectory.
                if len(hands)==1:hits.append((view,hands[0]))
            if len(hits)<2:
                result[side]=dict(valid=False,reason='fewer_than_two_unambiguous_views');continue
            try:
                points,report=triangulate([h['uv_pixels'] for v,h in hits],
                    [v['intrinsics'] for v,h in hits],[v['camera_from_source'] for v,h in hits])
                errors=np.asarray([j['reprojection_error_px'] for j in report['joints']])
                best=int(np.argmin(np.median(errors,axis=0)));view,hand=hits[best]
                local=np.asarray(hand['local_joints_camera_m']);root=np.asarray(hand['mano_root_camera'])
                if side=='left':
                    mirror=np.diag([-1.,1.,1.]);root=mirror@root@mirror
                ext=np.asarray(view['camera_from_source']);world_local=local@ext[:3,:3]
                # Align the MANO root through its observed palm geometry, rather
                # than substituting an anatomical frame for the MANO convention.
                palm=[0,5,9,13,17];a=world_local[palm]-world_local[palm].mean(0)
                b=points[palm]-points[palm].mean(0);u,_,vh=np.linalg.svd(a.T@b)
                delta=vh.T@np.diag([1.,1.,np.linalg.det(vh.T@u.T)])@u.T
                orientation=delta@ext[:3,:3].T@root
                result[side]=dict(valid=True,joints_source_m=points.tolist(),mano_root_source=orientation.tolist(),
                    root_orientation_view=view['view_id'],views=[v['view_id'] for v,h in hits],triangulation=report)
            except ValueError as exc:result[side]=dict(valid=False,reason=str(exc))
        rows.append(dict(source_time_s=frame['source_time_s'],source_frame_index=frame['source_frame_index'],hands=result))
    dump(output/'TRIANGULATED_FRAMES.json',dict(frames=rows,original_hand_GT_loaded=False))
    query=source_times(source.motion);motion={k:v.copy() for k,v in source.motion.items()}
    geometry={k:v.copy() for k,v in source.geometry.items()};coverage={}
    clock=np.array([row['source_time_s'] for row in rows])
    for side in source.active_hands:
        valid=np.array([row['hands'][side]['valid'] for row in rows])
        if valid.sum()<2:raise ValueError('Insufficient full-clock multiview anchors for '+side)
        stamps=clock[valid];anchors=np.asarray([row['hands'][side]['joints_source_m'] for row in rows if row['hands'][side]['valid']])
        roots=np.asarray([row['hands'][side]['mano_root_source'] for row in rows if row['hands'][side]['valid']])
        clipped=np.clip(query,stamps[0],stamps[-1])
        joints=np.stack([np.interp(clipped,stamps,anchors[:,j,c]) for j in range(21) for c in range(3)],axis=-1).reshape(-1,21,3)
        geometry[side+'_joints']=joints;motion[side+'_wrist_positions']=joints[:,0]
        motion[side+'_wrist_rotations']=Slerp(stamps,Rotation.from_matrix(roots))(clipped).as_matrix()
        coverage[side]=dict(observed_frames=int(valid.sum()),total_image_frames=len(rows),
            missing_frame_indices=np.flatnonzero(~valid).tolist(),observed_time_span_s=stamps[[0,-1]].tolist(),
            largest_unobserved_interval_s=float(np.diff(stamps).max()),
            endpoint_held_motion_frames=int(np.count_nonzero(clipped!=query)),
            policy='Linear joints/SLERP MANO roots; nearest hold only outside observed span; gaps require event review',
            contact_validated=False)
    # The allowlisted original object/clock/frame fields are bitwise unchanged.
    from agent_retarget.retarget.hand_ablation import OBJECT_FIELDS
    for field in OBJECT_FIELDS:
        if field in source.motion and not np.array_equal(motion[field],source.motion[field]):
            raise ValueError('Multiview hand reconstruction altered objects or source clock')
    atomic_npz(np.savez_compressed, output/'MOTION.npz',**motion);atomic_npz(np.savez_compressed, output/'GEOMETRY.npz',**geometry)
    report=dict(schema='dex-multiview-estimated-hands-v1',source_id=source.original_source_id,coverage=coverage,
        input_sha256={str(p.resolve()):digest(p) for p in files},
        output_sha256={str((output/n).resolve()):digest(output/n) for n in ('MOTION.npz','GEOMETRY.npz','TRIANGULATED_FRAMES.json')},
        original_hand_GT_loaded=False,object_reference_unchanged=True,
        floor_or_contact_snapping=False,reference_ready=False,
        required_next_step='Full trajectory/spatial diagnostics, event-specific calibrated observations and Sharpa kinematic preview review before publication')
    dump(output/'RECONSTRUCTION.json',report)
    return report
