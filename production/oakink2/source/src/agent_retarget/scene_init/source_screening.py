"""Pinned preprocessing and initialization gates for any explicit source bundle."""
from pathlib import Path
import json,hashlib,numpy as np
from .assets import sha
from .pipeline import MeshPool,transform_source
from .source import points_to_world,hand_targets,nominal_fps
from .screening import filter_config
from .third_party.flash import clips,filters


def preprocessing_times(source_times,fps):
    """Pinned nominal grid, allowing only endpoint floating-point roundoff.

    No pad, retiming, skipped internal interval, or tail stretch. The original
    exact endpoint remains a separate control/evaluation reference channel.
    """
    if not np.isfinite(fps) or fps<=0:raise ValueError('Finite positive preprocessing rate required')
    count=int(np.floor(float(source_times[-1])*fps+1e-6))+1
    clock=np.arange(count,dtype=np.float64)/fps
    clock[-1]=min(clock[-1],source_times[-1])
    if len(clock)<2 or np.any(np.diff(clock)<=0):raise ValueError('Source too short for preprocessing view')
    return clock


def interpolate_points(points,source,query):
    values=np.asarray(points);flat=values.reshape(len(source),-1)
    sampled=np.stack([np.interp(query,source,flat[:,j]) for j in range(flat.shape[1])],axis=1)
    return sampled.reshape((len(query),)+values.shape[1:])


def inspect_prepared_source(motion,geometry,mesh_paths,scene,*,source_identity,input_hashes,canonical_fps=None):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation,Slerp
    if canonical_fps is not None and canonical_fps!=60:raise ValueError('This frozen common preprocessing profile is 60Hz')
    scene=Path(scene);times,poses=transform_source(motion);ids=list(map(str,motion['object_ids']))
    clock=times if canonical_fps is None else preprocessing_times(times,canonical_fps)
    rate=nominal_fps(motion) if canonical_fps is None else float(canonical_fps)
    if canonical_fps is not None:
        sampled=np.broadcast_to(np.eye(4),(len(clock),len(ids),4,4)).copy()
        sampled[:,:,:3,3]=interpolate_points(poses[:,:,:3,3],times,clock)
        for i in range(len(ids)):sampled[:,i,:3,:3]=Slerp(times,Rotation.from_matrix(poses[:,i,:3,:3]))(clock).as_matrix()
        poses=sampled
    required=['model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json','ASSETS.json','SUPPORTS.json','CANONICAL_SOURCE.npz']
    missing=[n for n in required if not (scene/n).is_file()]
    if missing:raise ValueError('Prepared source artifacts absent: '+str(missing))
    from .background import preprocessing_context, preprocessing_support_disks
    scene_ids, scene_poses, scene_meshes, background_assumptions, background_hashes = preprocessing_context(
        scene, ids, poses, mesh_paths)
    slots=[f'component_{i}' for i in range(len(scene_ids))]
    clip={'scene_object_slots':slots,'support_disks':preprocessing_support_disks(scene)}
    pool=MeshPool(scene_meshes)
    for i,(slot,oid) in enumerate(zip(slots,scene_ids)):
        pool.get(oid)['tree']=cKDTree(pool.get(oid)['verts'])
        clip[f'obj_{slot}_id']=oid;clip[f'obj_{slot}_pose']=scene_poses[:,i]
    for side in ['left','right']:
        joints=points_to_world(motion,geometry[side+'_joints']);named={}
        if canonical_fps is not None:joints=interpolate_points(joints,times,clock)
        for finger,base in zip(clips.FINGERS,[1,5,9,13,17]):
            for offset,part in enumerate(('proximal','intermediate','distal','tip')):named[finger+'_'+part]=joints[:,base+offset]
        clip['mano_'+side+'_joints']=np.stack([named[n] for n in clips.MANO_JOINT_NAMES],axis=1)
        clip['mano_'+side+'_wrist_pos']=hand_targets(motion,geometry,side,times=clock)[side+'_palm'][:,:3]
    features=filters.features(clip,pool,filter_config(),rate);reasons=filters.reject_reasons(features,filter_config())
    init=json.loads((scene/'INITIALIZATION.json').read_text())
    if init['maximum_penetration_m']>.02:reasons.append('initial_penetration_over_existing_2cm_physical_gate')
    if not init['paired_nonintervention_identical']:reasons.append('initialization_replay_mismatch')
    return dict(qualification_scope='Legacy combined input screening, not geometry fidelity acceptance',
        reference_diagnostics=dict(source_features={k:float(v) if np.isfinite(v) else None for k,v in features.items()},reasons=filters.reject_reasons(features,filter_config())),
        robot_initialization_diagnostics=dict(maximum_penetration_m=init['maximum_penetration_m'],existing_physical_gate_m=.02,paired_nonintervention_identical=init['paired_nonintervention_identical']),
        geometry_acceptance_independent_of_reference_and_robot_initialization=True,
        source_identity=source_identity,status='excluded_input' if reasons else 'eligible',eligible=not reasons,reasons=reasons,
        preprocessing_scene_objects=scene_ids,tracked_source_objects=ids,
        estimated_background_context=background_assumptions,**background_hashes,
        source_features={k:float(v) if np.isfinite(v) else None for k,v in features.items()},
        provider='Pinned Flash full-scene preprocessing, common explicit source interface',provider_commit='7919f8ae0fce5d88d634f8137e9dfe9a40da22fb',
        thresholds='Unchanged pinned upstream filters; existing 2cm physical penetration gate',source_nominal_fps=nominal_fps(motion),
        preprocessing_fps=rate,preprocessing_profile='native_rate_diagnostic_v1' if canonical_fps is None else 'fixed_cohort_60hz_v1',
        source_clock_policy='Original elapsed timestamps retained; diagnostic features use native nominal rate' if canonical_fps is None else 'All sources use one 60Hz preprocessing grid; point interpolation and rotation Slerp on exact source timestamps, no padding/retiming. Source/control/evaluation endpoints remain unchanged.',
        source_frames=len(times),source_last_timestamp_s=float(times[-1]),preprocessing_frames=len(clock),preprocessing_last_timestamp_s=float(clock[-1]),
        preprocessing_clock_sha256=hashlib.sha256(clock.astype('<f8').tobytes()).hexdigest(),
        effective_windows_s=dict(edge_frames=5/rate,offdisk_frames=5/rate,wrist_smooth=3/rate),
        input_hashes=input_hashes,source_meshes_sha256={oid:sha(p) for oid,p in mesh_paths.items()},
        physical_model_sha256=sha(scene/'model.mjb'),initial_state_sha256=sha(scene/'INITIALIZATION.npz'),bindings_sha256=sha(scene/'BINDINGS.json'),assets_sha256=sha(scene/'ASSETS.json'),supports_sha256=sha(scene/'SUPPORTS.json'),
        task_results_consulted=False,functional_success=None,coverage_denominator_retained=True)


def reference_features(motion,geometry,mesh_paths,scene,active_hands):
    """Pinned human/object temporal checks, separate from robot initialization.

    Reuse the existing Flash feature implementation and its frozen thresholds.
    This is reference evidence; it never certifies or selects scene geometry.
    """
    from scipy.spatial import cKDTree
    from .background import preprocessing_context, preprocessing_support_disks
    times,poses=transform_source(motion);ids=list(map(str,motion['object_ids']))
    scene_ids,scene_poses,scene_meshes,assumptions,_=preprocessing_context(scene,ids,poses,mesh_paths)
    slots=[f'component_{i}' for i in range(len(scene_ids))]
    clip=dict(scene_object_slots=slots,support_disks=preprocessing_support_disks(scene))
    pool=MeshPool(scene_meshes)
    for oid in scene_ids:pool.get(oid)['tree']=cKDTree(pool.get(oid)['verts'])
    for i,(slot,oid) in enumerate(zip(slots,scene_ids)):
        clip[f'obj_{slot}_id']=oid;clip[f'obj_{slot}_pose']=scene_poses[:,i]
    for side in active_hands:
        joints=points_to_world(motion,geometry[side+'_joints']);named={}
        for finger,base in zip(clips.FINGERS,[1,5,9,13,17]):
            for offset,part in enumerate(('proximal','intermediate','distal','tip')):named[finger+'_'+part]=joints[:,base+offset]
        clip['mano_'+side+'_joints']=np.stack([named[n] for n in clips.MANO_JOINT_NAMES],axis=1)
        clip['mano_'+side+'_wrist_pos']=hand_targets(motion,geometry,side,times=times)[side+'_palm'][:,:3]
    features=filters.features(clip,pool,filter_config(),nominal_fps(motion))
    return dict(provider_commit='7919f8ae0fce5d88d634f8137e9dfe9a40da22fb',
        source_features={k:float(v) if np.isfinite(v) else None for k,v in features.items()},
        reasons=[reason for reason in filters.reject_reasons(features,filter_config()) if reason!='too_short'],
        preprocessing_only_reasons=[reason for reason in filters.reject_reasons(features,filter_config()) if reason=='too_short'],
        thresholds='Pinned Flash contact/support/temporal diagnostics; the cohort minimum-duration rule is recorded only, never a kinematic trust gate',
        estimated_background_context=assumptions,scope='Human/object reference timing, support/contact and smoothness diagnostics; not geometry acceptance or robot dynamics')
