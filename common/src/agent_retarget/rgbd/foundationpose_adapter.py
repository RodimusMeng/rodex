"""Sensor-only FoundationPose adapter, called by an independently leased worker.

The CUDA estimator is injected: this module does not install environments,
allocate GPUs, import the main runtime, or launch a new job. It is prepared,
not claimed to have been executed in this research batch.
"""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import hashlib
import json
import copy
import numpy as np
from .rgbd_contract import load_manifest,relative_file,read_frame,read_rgb,rigid_transform,InputError
from .segmentation import load_binary_mask


def preflight_observed_seed(source_path, metric_path, metric, observation, seed_path, mask_path, handle, asset,
                            *, allow_rgb=False,rgb_preferred=False):
    """Validate the exact launch inputs before reserving a GPU or exporting a sequence."""
    import re
    from .segmentation import observed_mask

    # Prelude registers generated assets by the original object_N identity when
    # called with that handle. Supplied geometry IDs may use another namespace.
    bound = (asset['source'] == 'reconstructed' and Path(asset['mesh']).parts[0] == 'prelude_assets'
             and re.fullmatch(r'object_[0-9]+', asset['object_id']) is not None)
    if bound and asset['object_id'] != handle:
        raise InputError(f'FoundationPose mask {handle} is bound to a different instance than geometry for {asset["object_id"]}')
    mesh = relative_file(Path(metric_path).parent, asset['mesh'])
    if not mesh.stat().st_size:
        raise InputError('FoundationPose selected geometry file is empty')
    seed = observed_mask(source_path, seed_path, mask_path, handle)
    index = seed['seed_index']
    if [f['source_time_s'] for f in metric['frames']] != [f['source_time_s'] for f in observation['frames']]:
        raise InputError('FoundationPose metric input and source have different frame clocks')
    provenance = seed['mask_provenance']
    frame = metric['frames'][index]
    rgb_path = relative_file(Path(metric_path).parent, frame['rgb'])
    if hashlib.sha256(rgb_path.read_bytes()).hexdigest() != provenance['input_rgb_sha256']:
        raise InputError('FoundationPose seed mask belongs to a different RGB frame')
    camera = metric['camera']
    mask = load_binary_mask(seed['mask_root']/seed['initial_mask'], camera['width'], camera['height'])
    depth_pixels=None
    if not rgb_preferred:
        _, depth = read_frame(metric_path, metric, index)
        depth_pixels = int(np.count_nonzero(mask & np.isfinite(depth) & (depth >= .001)))
    if depth_pixels == 0 and not allow_rgb:
        raise InputError('FoundationPose seed has no valid registered depth inside the mask; inspect the depth or choose another source seed')
    return dict(seed_frame_index=index, mask_pixels=int(mask.sum()), valid_depth_pixels=depth_pixels,
                mask_sha256=provenance['mask_sha256'],
                asset_binding='registered_instance' if bound else 'requires_visual_confirmation')


def estimate_sequence(estimator,manifest_path,object_id,initial_mask,mask_provenance,checkpoint_sha256,output,on_frame=None,*,seed_index=0,mask_root=None,initial_pose_camera=None,initial_pose_provenance=None,compare_seed=False,short_window=False,operation=None,hands=None,recovery=None,tracking_view=None):
    from .object_recovery import mask_support, rgb_window_state

    manifest_path=Path(manifest_path)
    input_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest=load_manifest(manifest_path);root=manifest_path.parent
    assets=[a for a in manifest['object_assets'] if a['object_id']==object_id]
    if len(assets)!=1:raise InputError('One declared metric object asset required')
    given=initial_pose_camera is not None
    if given:
        if (seed_index!=0 or initial_pose_provenance is None or initial_pose_provenance.get('object_id')!=object_id
                or initial_pose_provenance.get('source_time_s')!=0. or initial_pose_provenance.get('initial_GT_only') is not True
                or initial_pose_provenance.get('post_initial_GT_loaded') is not False):
            raise InputError('Given initialization requires its bound time-zero pose and the first observed frame')
        initial_pose_camera=rigid_transform(initial_pose_camera)
    elif mask_provenance.get('source') not in ['estimated','manual_seed']:
        raise InputError('GT masks are outside this estimated-input experiment')
    if type(seed_index) is not int or not 0<=seed_index<len(manifest['frames']):
        raise InputError('Seed must address a frame on the complete source clock')
    expected_rgb=hashlib.sha256(relative_file(root,manifest['frames'][seed_index]['rgb']).read_bytes()).hexdigest()
    if not given and mask_provenance.get('input_rgb_sha256')!=expected_rgb:
        raise InputError('Initial mask belongs to another source frame')
    mask=None
    if not given:
        mask_path=relative_file(Path(mask_root) if mask_root else root,initial_mask)
        if mask_provenance.get('mask_sha256') and hashlib.sha256(mask_path.read_bytes()).hexdigest()!=mask_provenance['mask_sha256']:
            raise InputError('Seed mask bytes changed')
        mask=load_binary_mask(mask_path,manifest['camera']['width'],manifest['camera']['height'])
    recovered_anchor=(recovery or {}).get('anchor')
    rgb_only=(recovery or {}).get('rgb_only',False)
    skip_depth=(recovery or {}).get('skip_depth',False)
    masks=(recovery or {}).get('masks',{})
    if tracking_view is not None:
        if mask is not None:
            mask=tracking_view.from_original_mask(seed_index,mask)
        masks={i:tracking_view.from_original_mask(i,value) for i,value in masks.items()}

    def camera_matrix(frame_index):
        return tracking_view.K if tracking_view is not None else intrinsics_at(manifest,frame_index)

    def image_at(frame_index):
        if tracking_view is None:
            return read_rgb(manifest_path,manifest,frame_index)
        from PIL import Image

        with Image.open(tracking_view.image(frame_index)) as image:
            return np.asarray(image.convert('RGB'))

    def read_at(frame_index):
        if rgb_only or skip_depth:
            return image_at(frame_index),None
        rgb,depth=read_frame(manifest_path,manifest,frame_index)
        if tracking_view is not None:
            return image_at(frame_index),tracking_view.from_original_depth(frame_index,depth)
        return rgb,depth
    if rgb_only and recovered_anchor is None:
        raise InputError('RGB tracking requires a supported image or geometry anchor')
    first,last=(recovery or {}).get('interval',(0,len(manifest['frames'])-1))
    if not 0<=first<=seed_index<=last<len(manifest['frames']):
        raise InputError('Recovery seed must lie inside its bounded work interval')
    rows=[None]*len(manifest['frames']);initialized=False;tracker_failed=False;seed_state=None
    seed_review=None
    guard=None
    seed_rgb=None
    short_window = short_window and not given
    if operation and not operation['frame_range'][0]<=seed_index<=operation['frame_range'][1]:
        raise InputError('Tracking seed is outside its bound semantic node')
    if hands and [f['source_time_s'] for f in hands['frames']]!=[f['source_time_s'] for f in manifest['frames']]:
        raise InputError('Hand reference and object tracking must use the same source clock')
    directions={-1:dict(failed=False),1:dict(failed=False)}
    # FoundationPose track_one consumes only pose_last, in the centered-mesh
    # frame. Retain that state, not register()'s returned original-mesh pose.
    # Register once, follow time forward, then restore and follow backward.
    # Both branches retain the original iterations and every source timestamp.
    forward=list(range(seed_index+1,last+1))
    backward=list(range(seed_index-1,first-1,-1))
    nearby=forward[:2]+backward[:2]
    order=[seed_index]+(nearby+forward[2:]+backward[2:] if short_window else forward+backward)
    processed=[]
    initial_iou=None
    seed_pose=None
    for i in order:
        frame=manifest['frames'][i]
        side=int(np.sign(i-seed_index))
        branch=directions.get(side)
        if short_window and side:
            tracker_failed=not initialized or branch['failed']
            if tracker_failed:
                rows[i]=dict(source_time_s=frame['source_time_s'],object_estimates=[],
                    diagnostics=dict(state='needs_new_seed_or_rgb_repair',failed_at=branch.get('failed_at')))
                continue
            estimator.pose_last=branch.get('pose_last',copy.deepcopy(seed_state))
            guard=branch.get('guard')
            if guard is None:
                from .fp_tracking_evidence import OutlineGuard
                guard=OutlineGuard(estimator,seed_pose,seed_rgb,mask,camera_matrix(seed_index))
                branch['guard']=guard
        elif i==seed_index-1 and initialized:
            estimator.pose_last=copy.deepcopy(seed_state)
            tracker_failed=False
            if guard is not None:
                from .fp_tracking_evidence import OutlineGuard
                guard=OutlineGuard(estimator,np.asarray(rows[seed_index]['object_estimates'][0]['T_camera_object']),
                                   seed_rgb,mask,camera_matrix(seed_index))
        rgb,depth=read_at(i)
        poses=[];diagnostics={}
        if not tracker_failed:
            try:
                if i==seed_index:
                    if recovered_anchor is not None:
                        pose=rigid_transform(recovered_anchor['T_camera_object'])
                        if not rgb_only:
                            import torch
                            centered=estimator.get_tf_to_centered_mesh()
                            estimator.pose_last=torch.as_tensor(pose,dtype=centered.dtype,device=centered.device)@torch.linalg.inv(centered)
                    elif given:
                        import torch
                        centered=estimator.get_tf_to_centered_mesh()
                        # Official track_one expects the centered-mesh pose;
                        # its returned raw-asset pose is pose_last @ centered.
                        estimator.pose_last=torch.as_tensor(initial_pose_camera,dtype=centered.dtype,device=centered.device)@torch.linalg.inv(centered)
                        pose=estimator.track_one(K=camera_matrix(i),rgb=rgb,depth=depth,iteration=5)
                    else:
                        estimator.pose_last=None
                        if skip_depth:
                            raise InputError('This source node was routed to RGB because its registered depth is unreliable')
                        if not (mask & np.isfinite(depth) & (depth>=.001)).any():
                            raise InputError('Registered depth absent inside seed mask')
                        pose=estimator.register(K=camera_matrix(i),rgb=rgb,depth=depth,ob_mask=mask,iteration=5)
                    # Upstream returns identity rotation + guessed translation
                    # with too few valid depth pixels. That is not a successful
                    # scored registration; pose_last remains None on this path.
                    initialized=rgb_only or getattr(estimator,'pose_last',None) is not None
                    if not initialized:raise InputError('Upstream registration used its unscored fallback')
                    if compare_seed and not given and recovered_anchor is None and (short_window or frame['depth_source']=='estimated'):
                        from .fp_registration import compare_hypotheses,render_seed_review
                        k=camera_matrix(i)
                        pose,seed_review=compare_hypotheses(estimator,pose,mask,k)
                        if output is not None:
                            image=Path(output).with_name('FP_SEED_REVIEW.jpg')
                            render_seed_review(image,estimator,rgb,mask,k,seed_review)
                            seed_review.update(image=image.name,image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
                        if seed_review['state']=='image_supported_seed' and not short_window:
                            from .fp_tracking_evidence import OutlineGuard
                            seed_rgb=rgb
                            guard=OutlineGuard(estimator,pose,rgb,mask,k)
                    seed_state=None if rgb_only else copy.deepcopy(estimator.pose_last)
                    if short_window:
                        from .fp_registration import outline
                        seed_rgb,seed_pose=rgb,pose
                        predicted=outline(np.asarray(estimator.mesh_ori.vertices),np.asarray(estimator.mesh_ori.faces),
                                          pose,camera_matrix(i),mask.shape)
                        initial_iou=float((predicted & mask).sum()/max(1,(predicted | mask).sum()))
                        if initial_iou<.55:
                            diagnostics=dict(seed_mask_iou=initial_iou,rejected_pose_camera=pose.tolist())
                            raise InputError('Seed projection does not align with its observed mask')
                else:
                    pose=guard.pose.copy() if rgb_only else estimator.track_one(
                        rgb=rgb,depth=depth,K=camera_matrix(i),iteration=2)
                tracking_review=None
                if i!=seed_index and guard is not None:
                    if rgb_only or i in masks:
                        pose,tracking_review=guard.update(rgb,pose,camera_matrix(i),
                            independent_mask=masks.get(i),rgb_only=rgb_only)
                    else:
                        pose,tracking_review=guard.update(rgb,pose,camera_matrix(i))
                pose=rigid_transform(pose)
                poses=[dict(object_id=object_id,T_camera_object=pose.tolist(),source='estimated',
                    checkpoint_sha256=checkpoint_sha256,mask_source='not_used_given_initial_pose' if given else mask_provenance['source'])]
                image_supported=(tracking_review or {}).get('state')=='rgb_reprojected_features_supported'
                authority='rgb_surface_flow' if rgb_only or image_supported else 'foundationpose'
                if i==seed_index and recovered_anchor is not None:
                    authority=recovered_anchor['method']
                poses[0]['estimate_authority']=authority
                diagnostics=dict(source=authority,
                    tracking_direction='seed' if i==seed_index else ('forward' if i>seed_index else 'backward'),
                    visibility='not independently established',tracking_confidence='not calibrated or inferred from registration score')
                if tracking_review is not None:
                    diagnostics['rgb_tracking_review']=tracking_review
                if short_window and hands:
                    from .fp_tracking_evidence import hand_relation
                    diagnostics['hand_object_image_relation']=hand_relation(
                        estimator.mesh_ori,pose,camera_matrix(i),hands['frames'][i])
                if short_window and branch is not None:
                    branch['pose_last']=copy.deepcopy(estimator.pose_last)
                    state=rgb_window_state(tracking_review)
                    if i in masks:
                        visibility=mask_support(estimator.mesh_ori,pose,camera_matrix(i),masks[i])
                        diagnostics['independent_mask_support']=visibility
                        if visibility['visible_recall']<.55 or visibility['mask_iou']<.35:
                            state='pose_conflicts_with_rgb'
                        elif (state=='insufficient_rgb_evidence' and not rgb_only
                              and visibility['visible_recall']>=.72 and visibility['mask_iou']>=.62):
                            from .fp_registration import rotation_difference
                            from .fp_tracking_evidence import masked_depth_support

                            previous=branch.get('supported_pose',seed_pose)
                            scale=float(np.linalg.norm(estimator.mesh_ori.extents))
                            error=masked_depth_support(estimator.mesh_ori,pose,camera_matrix(i),masks[i],depth)
                            diagnostics['visible_depth_residual_m']=error
                            if (error is not None and error<=max(.012,.10*scale)
                                    and rotation_difference(pose[:3,:3],previous[:3,:3])<=16
                                    and np.linalg.norm(pose[:3,3]-previous[:3,3])<=max(.02,.22*scale)):
                                state='supported'
                                diagnostics['support_authority']='independent_mask_depth_and_neighbouring_pose'
                                guard.refresh(pose,rgb,masks[i],camera_matrix(i))
                    if state!='supported':
                        diagnostics.update(state=state,rejected_pose_camera=pose.tolist())
                        poses=[]
                        branch.update(failed=True,failed_at=i)
                    else:
                        branch['supported_pose']=pose
            except Exception as error:
                if i==seed_index:initialized=False;seed_state=None
                tracker_failed=True;diagnostics.update(state=('seed_registration_rejected' if i==seed_index else 'provider_frame_error'),
                    error=type(error).__name__+': '+str(error),
                    remaining_sequence_state='unavailable until a separately specified re-registration policy is evaluated')
                if short_window and branch is not None:
                    branch.update(failed=True,failed_at=i)
        else:
            diagnostics=dict(error='Previous registration/tracking failure in this direction; no pose fabricated')
        rows[i]=dict(source_time_s=frame['source_time_s'],object_estimates=poses,diagnostics=diagnostics)
        processed.append(i)
        if on_frame is not None and not short_window and seed_index==0:on_frame(i,rgb,rows[i])
    if on_frame is not None and (short_window or seed_index!=0):
        # Video consumers still receive the full source in chronological order.
        for i,row in enumerate(rows):
            if not short_window or i in processed:
                on_frame(i,image_at(i),row)
    rows=[row if row is not None else dict(source_time_s=frame['source_time_s'],object_estimates=[],
            diagnostics=dict(state='outside_recovery_window')) for row,frame in zip(rows,manifest['frames'],strict=True)]
    result=dict(schema_version='dex-object-estimates-v1',source='estimated',object_ids=[object_id],frames=rows,
        input_manifest_sha256=input_manifest_sha256,
        initial_mask_provenance=mask_provenance,initial_registration_success=initialized,
        seed_frame_index=seed_index,processing_order=order,
        registration_iterations=0 if given else 5,initial_refinement_iterations=5 if given else None,tracking_iterations=2,
        supplied_initial_pose_provenance=initial_pose_provenance,initial_GT_supplied=given,post_initial_GT_loaded=False,
        seed_orientation_review=seed_review,
        pose_estimates=len([r for r in rows if r['object_estimates']]),
        ground_truth_motion_loaded=False,task_success_inferred=False)
    if short_window:
        result['short_window_preflight']=dict(seed_mask_iou=initial_iou,window_frames=sorted([seed_index,*nearby]),
            checked_frames=processed, phase_id=operation['phase_id'] if operation else None,
            task_card_sha256=operation['task_card_sha256'] if operation else None,
            semantic_review_frames=operation['evidence_frames'] if operation else [],
            first_failed_frame=dict(backward=directions[-1].get('failed_at'),forward=directions[1].get('failed_at')),
            full_track_supported=all(bool(row['object_estimates']) for row in rows),
            frame_checks=[dict(frame=i,has_pose=bool(rows[i]['object_estimates']),**{
                k:v for k,v in rows[i]['diagnostics'].items() if k in
                ('state','rgb_tracking_review','hand_object_image_relation','error')})
                for i in sorted([seed_index,*nearby])])
    if output is not None:
        Path(output).write_text(json.dumps(result,indent=2))
    return result
