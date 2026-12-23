"""Convert estimated camera references to the existing explicit-source API.

Simulation world is estimated from a visible support plane. It is not a real
robot extrinsic calibration. The source playback clock stays declared rather
than being relabelled as a verified sensor clock. No evaluation labels enter.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import argparse
import json
import numpy as np
from .rgbd_contract import load_manifest,read_frame,rigid_transform,InputError
from .object_frontend import digest


def estimated_boundary_clock(times, interval):
    """Cover capture-edge gaps without shifting or fabricating observations."""
    times=np.asarray(times,dtype=float)
    if times.ndim!=1 or len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise InputError('Increasing complete observation clock required')
    lo,hi=map(float,interval)
    if lo!=0 or not np.isfinite([lo,hi]).all() or hi<times[-1] or lo>times[0]:
        raise InputError('Invalid declared source interval')
    period=float(np.median(np.diff(times)))
    if times[0]-lo>period+1e-9 or hi-times[-1]>period+1e-9:
        raise InputError('Missing source coverage exceeds a capture-edge interval')
    indices=list(range(len(times)));clock=list(times)
    if times[0]>lo:indices.insert(0,0);clock.insert(0,lo)
    if times[-1]<hi:indices.append(len(times)-1);clock.append(hi)
    return np.asarray(clock),np.asarray(indices),dict(
        policy='hold_nearest_estimate_only_at_capture_edges',
        observed_interval_s=[float(times[0]),float(times[-1])],source_interval_s=[lo,hi],
        added_estimated_reference_knots=len(clock)-len(times),original_observations_modified=False,
        source_nominal_fps=1/period)


def convert(manifest_path,hand_path,object_path,output,observation_path=None,scene_path=None,*,
            seeds_path=None,masks_path=None,active_hands=None,robot_template=None,diagnostic=False,
            metric_manifest=None,physical_assets=None,hand_completion=None,object_completion=()):
    metric_manifest=Path(metric_manifest or manifest_path).resolve()
    m=load_manifest(metric_manifest)
    if metric_manifest!=Path(manifest_path).resolve():
        from .monocular_geometry import assert_same_rgb
        assert_same_rgb(manifest_path,metric_manifest)
    if observation_path is None:raise InputError('Evidence-indexed acting-hand observation is required; no default side')
    observation=json.loads(Path(observation_path).read_text())
    rua=observation.get('stage')=='reference.observation'
    from .object_tracks import SCHEMA, load as load_objects
    collection=json.loads(Path(object_path).read_text()).get('schema')==SCHEMA
    object_bindings={}
    if rua:
        if observation.get('status')!='stage_complete' or (not collection and (not seeds_path or not masks_path)):
            raise InputError('Completed RUA observation and attributed segmentation required')
        if not collection:
            seeds=json.loads(Path(seeds_path).read_text())
            if seeds['observation_session_sha256']!=digest(observation_path):raise InputError('Segmentation belongs to another RUA observation')
            from .segmentation import observed_mask
            if len(seeds['objects'])!=1:raise InputError('Combine independently tracked objects before scene preparation')
            mask_binding=observed_mask(manifest_path,seeds_path,masks_path,seeds['objects'][0]['handle'])
        sides=active_hands
        if sides is None:raise InputError('RUA must explicitly resolve hand roles from evidence; no default side')
        semantics=observation['value']
    else:
        automatic_path=Path(manifest_path).parent/'AUTOMATIC_INPUTS.json'
        if not automatic_path.exists():raise InputError('Automatic initial target segmentation provenance is required')
        automatic=json.loads(automatic_path.read_text())
        if not observation['admitted'] or automatic['observation_sha256']!=digest(observation_path):
            raise InputError('Observation and automatically segmented inputs differ')
        sides=observation['observation']['active_hands'];semantics=observation['observation']
    if not sides or len(sides)!=len(set(sides)) or not set(sides)<=set(['left','right']):raise InputError('Invalid observed acting hands')
    hand=json.loads(Path(hand_path).read_text());objects=json.loads(Path(object_path).read_text())
    if hand.get('source')!='estimated' or hand.get('mano_or_mocap_truth_loaded') is not False or hand.get('object_truth_loaded') is not False:
        raise InputError('Hand reference does not certify estimated-only generation')
    if objects.get('source')!='estimated' or objects.get('ground_truth_motion_loaded') is not False:
        raise InputError('Object reference does not certify estimated-only generation')
    if collection:
        if not rua or objects['observation_sha256']!=digest(observation_path):
            raise InputError('Object collection and RUA observation differ')
        objects,object_bindings=load_objects(object_path,metric_manifest)
    else:
        mask_provenance=objects.get('initial_mask_provenance',{})
        valid_mask=(mask_provenance==mask_binding['mask_provenance'] if rua else mask_provenance.get('observation_sha256')==digest(observation_path))
        if mask_provenance.get('manual_box_used') is not False or not valid_mask:
            raise InputError('Object poses must originate from the automatic ROI branch, not a manual seed')
        if {'relative_depth_revision','bounded_window_revision','automatic_seed_recovery'} & objects.keys():
            objects,object_bindings=load_objects(object_path,metric_manifest)
    times=np.array([f['source_time_s'] for f in m['frames']])
    for data in [hand,objects]:
        if len(data['frames'])!=len(times) or not np.allclose([f['source_time_s'] for f in data['frames']],times,rtol=0,atol=1e-9):raise InputError('Full sensor/estimate clocks differ')
    ids=[a['object_id'] for a in m['object_assets']]
    if not ids:raise InputError('Declare the complete object set')
    poses=[];joints={side:[] for side in sides};rotations={side:[] for side in sides};valid={side:[] for side in sides}
    for h,o in zip(hand['frames'],objects['frames']):
        observed={item['object_id']:item for item in o['object_estimates']}
        if len(observed)!=len(o['object_estimates']) or set(observed)-set(ids):
            raise InputError('Unknown or duplicate object estimate on the source clock')
        if set(observed)!=set(ids) and not object_completion:
            raise InputError('Missing object estimate; supply a witnessed low-confidence occlusion window')
        for side in sides:
            selected=[x for x in h['hands'] if x['side_estimate']==side]
            usable=len(selected)==1 and selected[0]['wrist_valid'] and selected[0]['quality']['state']!='optimizer_unconverged'
            valid[side].append(usable)
            if not usable:
                if hand_completion is None:
                    raise InputError(f'Missing/ambiguous {side} hand at source {h["source_time_s"]}; explicitly construct targets or revise observations, never delete source frames')
                joints[side].append(np.full((21,3),np.nan));rotations[side].append(np.full((3,3),np.nan))
                continue
            item=selected[0];joints[side].append(item['joints_camera_m'])
            rotation=np.asarray(item['mano_parameters']['global_orient']).reshape(3,3)
            # WiLoR mirrors right-MANO geometry for left detections; conjugate
            # the rotation so the target remains a proper anatomical rotation.
            if side=='left':
                mirror=np.diag([-1.,1.,1.]);rotation=mirror@rotation@mirror
            rotations[side].append(rotation)
        poses.append([rigid_transform(observed[oid]['T_camera_object']) if oid in observed
                      else np.full((4,4),np.nan) for oid in ids])
    joints={side:np.asarray(value) for side,value in joints.items()};poses=np.asarray(poses)
    if scene_path is None:raise InputError('Sensor-derived support scene is required; no trajectory-generated support fallback')
    scene=json.loads(Path(scene_path).read_text())
    camera_track=scene.get('camera_trajectory')
    if camera_track:
        from .moving_camera import relative_camera_poses, to_first_camera

        relative=relative_camera_poses(camera_track,manifest_path,m['frames'])
        poses=relative[:,None] @ poses
        for side in sides:
            joints[side]=to_first_camera(joints[side],relative)
            rotations[side]=relative[:,:3,:3] @ np.asarray(rotations[side])
    if object_completion:
        from .object_target_completion import complete as complete_objects
        poses=complete_objects(times,poses,ids,object_completion)
    completed={}
    if hand_completion is not None:
        from .hand_target_completion import complete
        for side in sides:
            joints[side],rotations[side],completed[side]=complete(times,joints[side],np.asarray(rotations[side]),valid[side],hand_completion)
    times,edge_indices,edge_completion=estimated_boundary_clock(times,m.get('source_interval_s',[0,float(times[-1])]))
    poses=poses[edge_indices]
    for side in sides:
        joints[side]=joints[side][edge_indices]
        rotations[side]=np.asarray(rotations[side])[edge_indices]
    allowed=('proposed','inconsistent') if diagnostic else ('proposed',)
    if scene.get('state') not in allowed or not scene.get('supports'):raise InputError('Observed support geometry is unresolved')
    if rua:
        from .scene_geometry import validate_scene
        validate_scene(scene_path,require_consistent=not diagnostic)
    if scene['input_sha256'].get(str(metric_manifest))!=digest(metric_manifest):raise InputError('Observed scene geometry input differs')
    world=rigid_transform(scene['T_world_camera_estimated'])
    method=('Finite supports fitted from calibrated sparse RGB tracks' if scene.get('schema')=='dex-rgb-support-scene-v1'
            else 'Bounded support surfaces fitted from attributed full-source depth')
    alignment=dict(method=method,
        observed_scene=str(Path(scene_path).resolve()),observed_scene_sha256=digest(scene_path),
        real_robot_extrinsics_established=False,camera_stationary_assumption=camera_track is None)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    motion=dict(source_time_s=times,source_nominal_fps=edge_completion['source_nominal_fps'],
        object_ids=np.asarray(ids),object_transforms=poses,world_from_source=world,
        **{side+'_wrist_positions':joints[side][:,0] for side in sides},
        **{side+'_wrist_rotations':np.asarray(rotations[side]) for side in sides})
    atomic_npz(np.savez_compressed, output/'MOTION.npz',**motion)
    atomic_npz(np.savez_compressed, output/'GEOMETRY.npz',**{side+'_joints':joints[side] for side in sides})
    if completed:(output/'HAND_TARGET_COMPLETION.json').write_text(json.dumps(completed,indent=2))
    (output/'ESTIMATED_CLOCK_COMPLETION.json').write_text(json.dumps(edge_completion,indent=2))
    context=dict(dataset='Estimated sensor RGB-D',source_id=m['sequence_id'],objects={oid:dict(instance_root_id=oid) for oid in ids},
        active_hands=sides,official_semantics=False,label_provenance='Agent observation hypotheses from attributed RGB/Depth; no official action/stage/contact labels',
        observation_intervals=semantics['intervals'],observation_sha256=digest(observation_path),
        task_instruction='Reproduce the complete observed hand-object manipulation using the estimated reference',
        inactive_hand='Robot-only parked posture, not a fabricated human reference')
    (output/'CONTEXT.json').write_text(json.dumps(context,indent=2))
    (output/'WORLD_ALIGNMENT.json').write_text(json.dumps(dict(alignment,T_world_camera=world.tolist()),indent=2))
    receipt=dict(schema_version='dex-estimated-motion-v1',sequence_id=m['sequence_id'],frames=len(times),
        active_hands=sides,clock=m.get('clock_provenance',dict(kind='supplied_frame_timestamps',metric_time_verified=False)),playback_policy='Declared source clock, full selected horizon; timestamp authority retained',
        observation=str(Path(observation_path).resolve()),observation_sha256=digest(observation_path),
        manual_box_used=False,default_hand_used=False,
        observed_scene=str(Path(scene_path).resolve()),observed_scene_sha256=digest(scene_path),
        source_manifest=str(Path(manifest_path).resolve()),hand_reference=str(Path(hand_path).resolve()),object_reference=str(Path(object_path).resolve()),
        input_sha256={str(Path(p).resolve()):digest(p) for p in [manifest_path,metric_manifest,hand_path,object_path,scene_path]},
        metric_manifest=str(metric_manifest),
        object_assets={a['object_id']:str((metric_manifest.parent/a['mesh']).resolve()) for a in m['object_assets']},
        estimated_only=True,evaluation_truth_loaded=False,main_runtime_modified=False,diagnostic_candidate=diagnostic,
        estimated_clock_completion=edge_completion,
        wrist_mapping='Existing Sharpa MANO-root-to-palm basis; joint-0 wrist translation',
        world_alignment='Estimated from attributed depth, not real robot calibration',retargeting_performed=False)
    if object_completion:
        receipt['provisional_object_windows']=list(object_completion)
    field_authority={}
    for name,path in (('human_reference',hand_path),('object_reference',object_path)):
        raw=json.loads(Path(path).read_text())
        declared=raw.get('reference_authority')
        if declared is None:declared=dict(origin='attributed_estimate',source_read_only=False)
        field_authority[name]=dict(declared,source=str(Path(path).resolve()),sha256=digest(path))
    if field_authority:receipt['reference_authority']=dict(fields=field_authority)
    if robot_template:
        robot_template=Path(robot_template).resolve()
        receipt.update(robot_template=str(robot_template),robot_template_sha256=digest(robot_template))
    if physical_assets:
        library=json.loads(Path(physical_assets).read_text())
        if set(library)!=set(ids):raise InputError('Native physical assets must match the complete declared object set')
        for oid,record in library.items():
            if record.get('visual_mesh_sha256')!=digest(receipt['object_assets'][oid]):
                raise InputError('Perception mesh differs from registered native asset')
            for path,signature in record['input_sha256'].items():
                if digest(path)!=signature:raise InputError('Registered native physical dependency changed')
                receipt['input_sha256'][path]=signature
        receipt['physical_assets']=library
        receipt['input_sha256'][str(Path(physical_assets).resolve())]=digest(physical_assets)
    for p in [observation_path,seeds_path,masks_path,robot_template]:
        if p:receipt['input_sha256'][str(Path(p).resolve())]=digest(p)
    receipt['input_sha256'].update(object_bindings)
    if camera_track:
        receipt['camera_trajectory']=camera_track
        for path,signature in ((camera_track['path'],camera_track['sha256']),
                               (camera_track['receipt'],camera_track['receipt_sha256'])):
            receipt['input_sha256'][str(Path(path).resolve())]=signature
    if completed:receipt['hand_target_completion']=completed
    (output/'BUNDLE.json').write_text(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--hands',required=True,type=Path);p.add_argument('--objects',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--observation',required=True,type=Path);p.add_argument('--scene',required=True,type=Path);a=p.parse_args()
    print(json.dumps(convert(a.manifest,a.hands,a.objects,a.output,a.observation,a.scene),indent=2))
