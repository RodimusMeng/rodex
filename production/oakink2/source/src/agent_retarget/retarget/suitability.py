"""Outcome-independent OakInk2 input completeness for dexterous retargeting.

Official toolkit convention: one full source identity, contiguous mocap frames,
both MANO streams, all tracked object transforms, program and repaired meshes.
RGB is not required for 3D retargeting; missing RGB must not be called a video of
the human. Physics/model support is a separate eligibility question.
"""
import json
from pathlib import Path
import numpy as np


def inspect_source(dataset_root, source):
    root=Path(dataset_root);folder=root/'sequences'/source;reasons=[]
    required=('motion.npz','hand_geometry.npz','release_task_context.json','AUDIT.json','HAND_GEOMETRY_AUDIT.json')
    missing=[name for name in required if not (folder/name).is_file()]
    if missing:return dict(eligible=False,reasons=['missing:'+name for name in missing],source_sequence=source)
    context=json.loads((folder/'release_task_context.json').read_text())
    if context['source_sequence']!=source:reasons.append('official_context_source_identity_mismatch')
    if not context.get('official_dependency_dag_valid',False):reasons.append('official_dependency_graph_invalid')
    if context.get('unrecognized_dependency_omissions'):reasons.append('unrecognized_missing_official_operations')
    if context.get('program_segments_without_extension'):reasons.append('official_program_missing_interaction_intervals')
    with np.load(folder/'motion.npz',allow_pickle=False) as motion:
        frames=motion['frame_ids'];ids=list(map(str,motion['object_ids']));transforms=motion['object_transforms']
        if len(frames)<2 or np.any(np.diff(frames)!=1):reasons.append('incomplete_original_mocap_clock')
        if transforms.shape!=(len(frames),len(ids),4,4) or not np.isfinite(transforms).all():reasons.append('missing_or_invalid_object_poses')
        if len(set(ids))!=len(ids):reasons.append('duplicate_object_identity')
        for prefix in ('lh','rh'):
            for field in ('__tsl','__pose_coeffs'):
                key=prefix+field
                if key not in motion or len(motion[key])!=len(frames) or not np.isfinite(motion[key]).all():reasons.append('missing_or_invalid_'+key)
    with np.load(folder/'hand_geometry.npz',allow_pickle=False) as geometry:
        for side in ('left','right'):
            name=side+'_joints'
            if name not in geometry or geometry[name].shape!=(len(frames),21,3) or not np.isfinite(geometry[name]).all():reasons.append('missing_or_invalid_'+side+'_hand_geometry')
    for oid in ids:
        mesh_folder=root/'release_objects/object_repair/object_repair/align_ds'/oid
        primary=mesh_folder/'model.obj'
        candidates=list(mesh_folder.glob('*.obj'))+list(mesh_folder.glob('*.ply'))
        if not primary.is_file() and len(candidates)!=1:reasons.append('missing_or_ambiguous_repaired_mesh:'+oid)
    for segment in context['segments']:
        annotation=segment['annotation']
        for side,suffix in [('left','lh'),('right','rh')]:
            operated=annotation.get('obj_list_'+suffix) or []
            interval=segment['hand_intervals_half_open'].get(side)
            if operated and (interval is None or len(interval)!=2 or interval[0]>=interval[1]):reasons.append('missing_official_hand_interval:'+segment['segment_id']+':'+side)
            if set(operated)-set(ids):reasons.append('operated_objects_without_geometry_or_tracking:'+segment['segment_id']+':'+side)
            if interval is not None and (interval[0]<frames[0] or interval[1]>frames[-1]+1):reasons.append('official_interaction_outside_captured_clock:'+segment['segment_id']+':'+side)
    return dict(eligible=not reasons,reasons=sorted(set(reasons)),source_sequence=source,frames=len(frames),objects=len(ids),
                official_reference='https://github.com/oakink/OakInk2',
                convention='Stable source identity, contiguous original mocap frames, both hand streams, all official operated objects and intervals; no fabricated missing inputs',
                physics_or_functional_success_certified=False,human_rgb_required_for_3d_retarget=False)
