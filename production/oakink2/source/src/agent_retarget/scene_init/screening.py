"""Outcome-independent input admission using pinned Flash preprocessing rules.

Source geometry/support tests are separate from initialization numerical gates.
The 5 mm/5 degree development diagnostic is deliberately not an admission rule.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from .assets import sha
from .pipeline import MeshPool, transform_source
from .third_party.flash import clips, filters


def filter_config():
    return NS(contact=.015, edge_frames=5,
        obj_offdisk_untouched=NS(frames=5, max_height=.15),
        wrist_acc_spike=NS(max_acc=60., smooth=3),
        obj_below_desk=NS(min_z=-.05), too_short=NS(min_sec=2.5),
        first_unsupported=NS(base_band=.01, slack=.005))


def inspect_initialization(dataset_root, source, scene, *, source_feature_cache=None):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.suitability import inspect_source
    root=Path(dataset_root);scene=Path(scene);folder=root/'sequences'/source
    integrity=inspect_source(root,source)
    required=['model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json','ASSETS.json','SUPPORTS.json','CANONICAL_SOURCE.npz']
    missing=[n for n in required if not (scene/n).is_file()]
    if not integrity['eligible'] or missing:
        return dict(source_sequence=source,status='excluded_input',eligible=False,
            reasons=integrity['reasons']+['missing_scene:'+n for n in missing],task_results_consulted=False)
    with np.load(folder/'motion.npz',allow_pickle=False) as z:motion={k:z[k] for k in z.files}
    with np.load(folder/'hand_geometry.npz',allow_pickle=False) as z:geometry={k:z[k] for k in z.files}
    times,poses=transform_source(motion);ids=list(map(str,motion['object_ids']))
    paths={}
    for oid in ids:
        p=root/'release_objects/object_repair/object_repair/align_ds'/oid/'model.obj'
        if not p.is_file():
            candidates=list(p.parent.glob('*.obj'))+list(p.parent.glob('*.ply'))
            if len(candidates)!=1:raise ValueError('Missing or ambiguous source mesh')
            p=candidates[0]
        paths[oid]=p
    from .background import preprocessing_context
    scene_ids, scene_poses, scene_meshes, background_assumptions, background_hashes = preprocessing_context(
        scene, ids, poses, paths)
    input_hashes=dict(source_motion_sha256=sha(folder/'motion.npz'),
        human_geometry_sha256=sha(folder/'hand_geometry.npz'),
        source_context_sha256=sha(folder/'release_task_context.json'),
        supports_sha256=sha(scene/'SUPPORTS.json'),source_meshes_sha256={oid:sha(p) for oid,p in paths.items()})
    input_hashes.update(background_hashes)
    provider='7919f8ae0fce5d88d634f8137e9dfe9a40da22fb'
    threshold_description='Unchanged pinned upstream filters; existing 2cm physical penetration gate'
    cache_evidence=None
    if source_feature_cache is not None:
        cache_path=Path(source_feature_cache);cached=json.loads(cache_path.read_text())
        if (cached.get('source_sequence')!=source or cached.get('provider_commit')!=provider or
                cached.get('thresholds')!=threshold_description or
                any(cached.get(k)!=v for k,v in input_hashes.items())):
            raise ValueError('Source-feature cache inputs or pinned filter definition differ')
        features=dict(cached['source_features'])
        # JSON null encodes the upstream +infinity sentinel for absent desk
        # height observations, rather than a missing physical test result.
        for k in ('obj_z_first','obj_z_last'):
            if features[k] is None:features[k]=float('inf')
        if features['frames']!=len(times):raise ValueError('Source-feature cache frame count differs')
        cache_evidence=dict(record=str(cache_path.resolve()),record_sha256=sha(cache_path),
            all_source_input_hashes_verified=True,physical_initialization_checks_reused=False,
            cached_outcome_or_eligibility_reused=False)
    else:
        pool=MeshPool(scene_meshes)
        for oid in scene_ids:pool.get(oid)['tree']=cKDTree(pool.get(oid)['verts'])
        slots=[f'component_{i}' for i in range(len(scene_ids))]
        clip={'scene_object_slots':slots,'support_disks':np.asarray(json.loads((scene/'SUPPORTS.json').read_text())['disks'])}
        for i,(slot,oid) in enumerate(zip(slots,scene_ids)):
            clip[f'obj_{slot}_id']=oid;clip[f'obj_{slot}_pose']=scene_poses[:,i]
        world=Rotation.from_euler('x',np.pi/2)
        for side,prefix in [('left','lh'),('right','rh')]:
            joints=geometry[side+'_joints'];named={}
            for finger,base in zip(clips.FINGERS,[1,5,9,13,17]):
                for offset,part in enumerate(('proximal','intermediate','distal','tip')):named[finger+'_'+part]=joints[:,base+offset]
            values=np.stack([named[n] for n in clips.MANO_JOINT_NAMES],axis=1)
            clip['mano_'+side+'_joints']=world.apply(values.reshape(-1,3)).reshape(values.shape)
            clip['mano_'+side+'_wrist_pos']=world.apply(motion[prefix+'__tsl'])
        features=filters.features(clip,pool,filter_config(),120.)
    reasons=filters.reject_reasons(features,filter_config())
    init=json.loads((scene/'INITIALIZATION.json').read_text())
    if init['maximum_penetration_m']>.02:reasons.append('initial_penetration_over_existing_2cm_physical_gate')
    if not init['paired_nonintervention_identical']:reasons.append('initialization_replay_mismatch')
    features={k:(float(v) if np.isfinite(v) else None) for k,v in features.items()}
    record=dict(qualification_scope='Legacy combined input screening, not geometry fidelity acceptance',
        reference_diagnostics=dict(source_features=features,reasons=filters.reject_reasons(features,filter_config())),
        robot_initialization_diagnostics=dict(maximum_penetration_m=init['maximum_penetration_m'],existing_physical_gate_m=.02,paired_nonintervention_identical=init['paired_nonintervention_identical']),
        geometry_acceptance_independent_of_reference_and_robot_initialization=True,
        source_sequence=source,status='excluded_input' if reasons else 'eligible',eligible=not reasons,
        reasons=reasons,source_features=features,task_results_consulted=False,
        preprocessing_scene_objects=scene_ids,tracked_source_objects=ids,
        estimated_background_context=background_assumptions,
        provider='FlashDexRetarget full-scene preprocessing',provider_commit=provider,
        thresholds=threshold_description,source_feature_cache=cache_evidence,
        small_pose_offset_policy='No per-object 5mm/5degree rejection; settling offsets archived, source goals unchanged',
        **input_hashes,
        physical_model_sha256=sha(scene/'model.mjb'),initial_state_sha256=sha(scene/'INITIALIZATION.npz'),
        bindings_sha256=sha(scene/'BINDINGS.json'),assets_sha256=sha(scene/'ASSETS.json'),
        functional_success=None,coverage_denominator_retained=True)
    return record
