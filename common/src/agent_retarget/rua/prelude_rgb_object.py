"""Broker image-grounded object pose proposals without another depth registration."""
from pathlib import Path

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.rgbd import visual_object
from agent_retarget.rgbd.rgbd_contract import intrinsics_at, load_manifest, relative_file

from .observe import obj
from .prelude import OBJECT, POINT, TEXT, _bind, _read
from .program import Tool, ToolFeedbackError


def review_inside_spans(fit_indices, trusted_indices, check_indices):
    """One independent source frame per interpolated span with interior frames."""
    anchors=sorted(set(fit_indices)|set(trusted_indices))
    return [(a,b) for a,b in zip(anchors,anchors[1:])
            if b-a>1 and not any(a<i<b for i in check_indices)]


def fp_seed_feedback(report):
    """Keep complete measurements on disk and send the agent the actionable comparisons."""
    result={k:v for k,v in report.items() if k!='comparisons'}
    result['comparisons']=[]
    for i, row in enumerate(report['comparisons']):
        item={k:row[k] for k in ('seed_frame','fp_rank','mask_iou','uses_image_extent')}
        for mode in ('original','translation_only','rigid'):
            review=row[mode]
            measurements=review['independent']
            ranges=[r['object_camera_z_m'] for r in measurements]
            clearances=[r['support_clearance_m'] for r in measurements if r['support_clearance_m'] is not None]
            item[mode]=dict(independent_max_in_observed_spans=review['independent_max_in_observed_spans'],
                range_m=[min(ranges),max(ranges)],support_gap_m=[min(clearances),max(clearances)] if clearances else None,
                support_conflict_count=len(review['support_conflicts']))
        if i==report.get('selected_candidate'):
            item['rigid_held_out_frames']=row['rigid']['independent']
        result['comparisons'].append(item)
    return result


class MetricViews:
    """Optical-frame view of a calibrated RGB stream without reading depth."""
    def __init__(self, manifest, source=None, camera_trajectory=None):
        self.receipt=manifest
        self.data=load_manifest(manifest)
        camera=self.data['camera']
        self.size=np.array([camera['width'],camera['height']])
        self.times=np.array([row['source_time_s'] for row in self.data['frames']])
        self.poses=np.broadcast_to(np.eye(4),(len(self.times),4,4))
        if camera_trajectory:
            from agent_retarget.rgbd.moving_camera import relative_camera_poses
            self.poses=relative_camera_poses(camera_trajectory,source,self.data['frames'])

    def intrinsics(self, frame):
        return intrinsics_at(self.data,frame)

    def image(self, frame):
        return relative_file(self.receipt.parent,self.data['frames'][frame]['rgb'])

    def project(self, frame, vertices):
        optical=np.linalg.inv(self.poses[frame])
        vertices=vertices@optical[:3,:3].T+optical[:3,3]
        uv=vertices@self.intrinsics(frame).T
        return uv[:,:2]/np.maximum(uv[:,2:],1e-6),vertices[:,2]>.01


def tools(state,mapping=None):
    views=list(visual_object.DIRECTIONS)
    camera_trajectory=state.perception.plan.get('camera_trajectory') if mapping is None else None
    can_interpolate=mapping is not None or bool(camera_trajectory)

    def camera_views():
        return mapping if mapping is not None else MetricViews(
            state.perception.metric_manifest(),state.manifest,camera_trajectory)

    def rgb_handle(camera,index):
        grid = digest(camera.receipt)[:12]
        if mapping is not None:
            return f'rgb_pose_rectified_{grid}_{index:06d}'
        return f'rgb_pose_source_{grid}_{index:06d}'

    def inspect_frames(indices,reason):
        camera=camera_views()
        rows=[]
        for index in indices:
            path=camera.image(index)
            row=dict(image_handle=rgb_handle(camera,index),image_sha256=digest(path),
                frame_index=index,source_time_s=float(camera.times[index]),kind='prelude_rgb_object_source')
            state._publish_image(path,row)
            rows.append(row)
        return dict(images=rows,reason=reason)

    def asset_mesh(asset_handle):
        import trimesh
        metric=state.perception.metric_manifest()
        assets=load_manifest(metric)['object_assets']
        rows={f'asset_{i:03d}':item for i,item in enumerate(assets)}
        if asset_handle not in rows:
            raise ToolFeedbackError('Choose an asset from the current perception inventory')
        row=rows[asset_handle]
        path=relative_file(metric.parent,row['mesh'])
        return row['object_id'],path,trimesh.load(path,force='mesh',process=False)

    def inspect(asset_handle, directions, reason):
        oid,path,mesh=asset_mesh(asset_handle)
        key=state._record('rgb_object_asset',dict(mesh=_bind(path),directions=directions,reason=reason))
        folder=state.root/'rgb_assets'
        folder.mkdir(exist_ok=True)
        images=[]
        for direction in directions:
            image=folder/f'{key}_{direction}.png'
            if not image.is_file():
                visual_object.render_asset(mesh,direction).save(image)
            handle=f'rgb_mesh_{digest(path)[:16]}_{direction}'
            row=dict(image_handle=handle,image_sha256=digest(image),kind='prelude_rgb_asset_coordinates',
                     object_id=oid,direction=direction)
            state._publish_image(image,row)
            images.append(row)
        return dict(images=images, object_id=oid, coordinate_instruction='Image-normalized x,y in the provided asset view. Select a visible material point.')

    def bound_track(parent_handle,asset_handle):
        oid,path,mesh=asset_mesh(asset_handle)
        perception=state.perception
        source=perception._resolve(perception.objects,parent_handle)
        required={'objects','object_receipt','seeds','masks','metric_manifest'}
        if not required<=source.keys():
            raise ToolFeedbackError('Choose the individual attributed object track with its observed seed and mask')
        previous=_read(source['objects'])
        if previous['object_ids']!=[oid]:
            raise ToolFeedbackError('The selected asset and parent object are different identities')
        metric=perception.metric_manifest()
        from agent_retarget.rgbd.object_tracks import compatible_manifest

        if not compatible_manifest(source['metric_manifest'], metric, [oid]):
            raise ToolFeedbackError(f'The retained {oid} track uses changed RGB, depth, calibration, clock or mesh. '
                                    'Use a current object track or recover that dependency before fitting.')
        return oid,path,mesh,source,previous,metric

    def reject_window(parent_handle,asset_handle,first_frame,last_frame,review_handle,reason):
        from agent_retarget.rgbd.object_tracks import exclude_pose_window
        from .image_delivery import verify_received_images

        oid,_,_,paths,parent,metric=bound_track(parent_handle,asset_handle)
        request=state.root/f'pose_review_{review_handle}.json'
        images=state.root/'estimate_reviews'/review_handle/'IMAGES.json'
        if not request.is_file() or not images.is_file():
            raise ToolFeedbackError('Use inspect_prelude_estimates and receive its projection for the disputed poses')
        check=_read(request)
        if (check['objects']!=_bind(paths['objects']) or check['metric']!=_bind(metric)
                or check.get('visual_map')!=state.perception.plan.get('rgb_support_map')):
            raise ToolFeedbackError('Use the current object track and its calibrated projection grid for rejection')
        witnesses=[]
        for row in _read(images):
            frame=row['frame_index']
            handle=f'pose_{review_handle}_{frame}'
            if not first_frame<=frame<=last_frame or not parent['frames'][frame]['object_estimates']:
                continue
            proof=state.receipt_proofs.get(handle)
            if proof and any(image['image_handle']==handle and image['image_sha256']==row['sha256']
                             for image in verify_received_images(Path(proof['path']))):
                witnesses.append(dict(frame_index=frame,image_handle=handle,receipt=proof,
                                      image=_bind(images.parent/row['path'])))
        if not witnesses or not reason.strip():
            raise ToolFeedbackError('Cite a received projection inside the window and explain the visible contradiction')
        try:
            candidate=exclude_pose_window(parent,first_frame,last_frame)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        record=dict(parent=_bind(paths['objects']),projection=_bind(request),images=_bind(images),
                    first_frame=first_frame,last_frame=last_frame,witnesses=witnesses,reason=reason)
        key=state._record('rejected_pose_window',record)
        folder=state.root/'rgb_object_tracks'/key
        folder.mkdir(parents=True,exist_ok=True)
        dump(folder/'OBJECTS.json',dict(candidate,rejected_pose_window=record))
        dump(folder/'RECEIPT.json',dict(input_manifest_sha256=digest(paths['metric_manifest']),
                                      method='exclude_contradicted_object_pose_window'))
        handle=f'rgbpose_{key}'
        state.perception.objects[handle]=state.perception._seal(dict(
            paths,objects=folder/'OBJECTS.json',object_receipt=folder/'RECEIPT.json'))
        state.perception._save()
        return dict(object_handle=handle,object_id=oid,unresolved=[first_frame,last_frame],
                    witnesses=[row['frame_index'] for row in witnesses])

    def support_measurements(camera, mesh, track, indices):
        selection=state.root/'CURRENT_SCENE.json'
        if not selection.is_file():
            return []
        scene_binding=_read(selection)['scene']
        scene=state.scene_path()
        if _bind(scene)!=scene_binding:
            return []
        data=_read(scene)
        if (data.get('camera_trajectory') or {}).get('receipt_sha256')!=digest(camera.receipt):
            return []
        rows=[]
        for frame in indices:
            for estimate in track['frames'][frame]['object_estimates']:
                world=camera.poses[frame]@np.asarray(estimate['T_camera_object'])
                points=mesh.vertices@world[:3,:3].T+world[:3,3]
                for surface in data['supports']:
                    offset=visual_object.clearance_over_support(points,surface)
                    if offset is not None:
                        rows.append(dict(frame_index=frame, support_id=surface['component_id'],
                                         lowest_mesh_point_signed_m=offset))
        return rows

    def prepare(parent_handle,asset_handle,phase_id,first_frame,last_frame,directions,reason):
        _,mesh_path,_,source,previous,metric=bound_track(parent_handle,asset_handle)
        perception=state.perception
        operation=perception.source_operation
        if not operation or first_frame>last_frame:
            raise ToolFeedbackError('Choose a reviewed operation node and a valid source interval')
        node=operation.tracking_context(first_frame,phase_id)
        perception._operation_request(phase_id,'tracking',frames=[last_frame])
        camera=camera_views()
        anchors=sorted({first_frame,last_frame})
        previews=sorted(i for i in node.get('evidence_frames',[]) if first_frame<i<last_frame)
        if len(previews)>3:
            previews=[previews[0],previews[len(previews)//2],previews[-1]]
        elif not previews and last_frame-first_frame>1:
            previews=[(first_frame+last_frame)//2]
        context=[i for i in (first_frame-1,last_frame+1) if 0<=i<len(camera.times)]
        request=dict(parent_handle=parent_handle,parent=_bind(source['objects']),asset_handle=asset_handle,
                     asset=_bind(mesh_path),metric=_bind(metric),image_grid=_bind(camera.receipt),
                     camera_trajectory=camera_trajectory,phase_id=phase_id,range=[first_frame,last_frame],
                     task_card_sha256=node['task_card_sha256'])
        key=state._record('rgb_object_window',request)
        point_fields=dict(view='One returned view direction',asset_xy='Normalized [x,y] in that asset view',
                          rgb_xy='Normalized [x,y] in the matching rectified source frame')
        tracked=[i for i in range(first_frame,last_frame+1) if previous['frames'][i]['object_estimates']]
        return dict(window_id=key,phase_id=phase_id,frame_range=[first_frame,last_frame],
                    source=inspect_frames(sorted(set(anchors+previews+context)),reason)['images'],
                    asset=inspect(asset_handle,directions,reason)['images'],
                    anchor_candidates=anchors,held_out_candidates=previews,neighbour_frames=context,
                    tracked_already=tracked,
                    has_camera_map=can_interpolate,operation=node,
                    fitting_arguments=dict(parent_handle=parent_handle,asset_handle=asset_handle,phase_id=phase_id,window_id=key,
                        keyframes=dict(item_fields=['frame_index','landmarks','transition'],landmarks_per_frame=[6,16],
                                       transition_options=['linear','minimum_jerk']),
                        review_landmarks=dict(item_fields=['frame_index','landmarks'],landmarks_per_frame=[2,8]),
                        revise_frames='List only existing poses explicitly selected for replacement. With a camera map, include contradicted interior poses that the new fitted span should replace.',
                        landmark_fields=point_fields,review_indices=previews or anchors),
                    fp_seed_review_arguments=dict(fp_seed_handles='One to three retained track_object handles on this asset/grid.',
                        feature_id='Use the same ID and exact asset pick for the same surface feature in each frame.',
                        keyframes='Use at least two frames. Fewer or nearly collinear material points can diagnose a conflict but cannot establish the full direction.',
                        support_reason='Explain from the RGB why the object is on this finite surface throughout the fit. Omit the constraint during lift, free motion or ambiguous support.'),
                    instruction=('Choose visible material correspondences on either side of the event. '
                        'Inspect the intermediate direction before fitting. With a camera map, supply fresh '
                        'review_landmarks on any interpolated span. If they disagree, promote the frame to '
                        'a fit anchor and choose another independent frame for review.'))

    def propose_templates(parent_handle,asset_handle,mask_handle,window_id,identity_evidence):
        from agent_retarget.rgbd.rgb_pose_refinement import template_seeds
        from agent_retarget.rgbd.segmentation import load_binary_mask, observed_mask

        camera=camera_views()
        oid,asset,mesh,source,previous,metric=bound_track(parent_handle,asset_handle)
        prep=state.root/f'rgb_object_window_{window_id}.json'
        if not prep.is_file():
            raise ToolFeedbackError('Prepare the bounded RGB object window first')
        window=_read(prep)
        if (window['parent']!=_bind(source['objects']) or window['asset']!=_bind(asset)
                or window['image_grid']!=_bind(camera.receipt) or window['metric']!=_bind(metric)):
            raise ToolFeedbackError('The prepared window belongs to another object, version or camera')
        masks=state.perception._resolve(state.perception.masks,mask_handle)
        identity=previous['initial_mask_provenance']['object_handle']
        seed=observed_mask(state.manifest,masks['seeds'],masks['masks'],identity)
        frame=seed['seed_index']
        if (not window['range'][0]<=frame<=window['range'][1] or not identity_evidence.strip()
                or rgb_handle(camera,frame) not in state.received_handles
                or f'{mask_handle}_overlay' not in state.received_handles):
            raise ToolFeedbackError('Receive the calibrated RGB and current mask overlay for a seed in the prepared window, '
                                    'then cite the distinguishing material features')
        source_camera=state.perception.data['camera']
        mask_path=seed['mask_root']/seed['initial_mask']
        mask=load_binary_mask(mask_path,source_camera['width'],source_camera['height'])
        if mapping is not None:
            mask=camera.from_original_mask(frame,mask)
        k=camera.intrinsics(frame) if hasattr(camera,'intrinsics') else camera.K
        key=state._record('rgb_template_seed',dict(window=_bind(prep),mesh=_bind(asset),raw_mask=_bind(mask_path),
            frame_index=frame,source_rgb=_bind(camera.image(frame)),identity=identity,identity_evidence=identity_evidence))
        folder=state.root/'rgb_object_tracks'/key
        report=folder/'TEMPLATE_SEEDS.json'
        if report.is_file():
            result=_read(report)
        else:
            hypotheses=template_seeds(mesh,mask,k,maximum=3)
            folder.mkdir(parents=True,exist_ok=True)
            result=dict(window_id=window_id,object_id=oid,frame_index=frame,candidates=hypotheses,images=[])
            for i,pose in enumerate(hypotheses):
                path=folder/f'template_{i}.jpg'
                visual_object.render_overlay(mesh,camera,frame,camera.poses[frame]@np.asarray(pose['T_camera_object']),path)
                result['images'].append(dict(path=path.name,sha256=digest(path)))
            dump(report,result)
        rows=[]
        for i,item in enumerate(result['images']):
            image=folder/item['path']
            if digest(image)!=item['sha256']:
                raise ToolFeedbackError('Retained template projection changed')
            row=dict(image_handle=f'rgb_template_{key}_{i}',image_sha256=item['sha256'],frame_index=frame,
                     source_time_s=float(camera.times[frame]),kind='rgb_object_template_hypothesis')
            state._publish_image(image,row)
            rows.append(row)
        return dict(template_handle=key,frame_index=frame,object_id=oid,images=rows,
                    candidates=[{k:v for k,v in row.items() if k!='T_camera_object'} for row in result['candidates']],
                    authority='proposals; require independent material and scene checks')

    def estimate(parent_handle,asset_handle,keyframes,review_indices,reason,phase_id=None,
                 window_id=None,review_landmarks=None,revise_frames=None,joint_mode=None,
                 support_id=None,identity_evidence=None,template_handle=None,fp_seed_handles=None,
                 support_reason=None):
        from agent_retarget.rgbd.rgb_pose_refinement import fit_window, normalized_material_error

        camera=camera_views()
        oid,path,mesh,source,previous,metric=bound_track(parent_handle,asset_handle)
        perception=state.perception
        checks=review_landmarks or []
        indices=[row['frame_index'] for row in keyframes]
        check_indices=[row['frame_index'] for row in checks]
        revisions=set(revise_frames or [])
        if indices!=sorted(set(indices)):
            raise ToolFeedbackError('Use increasing distinct source frame IDs')
        first,last=indices[0],indices[-1]
        allowed_revisions=set(range(first,last+1)) if can_interpolate else set(indices)
        if revisions and (not window_id or not revisions<=allowed_revisions):
            raise ToolFeedbackError('Bind the revision window and name only replacement frames between its fitted anchors. Without a camera map, fit each replacement frame directly.')
        if len(check_indices)!=len(set(check_indices)) or set(indices)&set(check_indices):
            raise ToolFeedbackError('Use separate source frames for fitting and independent review')
        if window_id:
            request=state.root/f'rgb_object_window_{window_id}.json'
            if not request.is_file():
                raise ToolFeedbackError('Choose a window returned by prepare_rgb_object_window')
            packet=_read(request)
            if (packet['parent']!=_bind(source['objects']) or packet['asset']!=_bind(path)
                    or packet['asset_handle']!=asset_handle or packet['camera_trajectory']!=camera_trajectory
                    or packet['metric']!=_bind(metric) or packet['image_grid']!=_bind(camera.receipt)
                    or packet['phase_id']!=phase_id):
                raise ToolFeedbackError('The window belongs to another parent, asset, camera or operation node')
            if any(not packet['range'][0]<=i<=packet['range'][1] for i in indices+check_indices):
                raise ToolFeedbackError('Choose fitting and review points inside the prepared window')
        all_frames=set(indices)|set(review_indices)|set(check_indices)
        if any(not 0<=i<len(camera.times) for i in all_frames):
            raise ToolFeedbackError('Choose valid source-clock frames')
        if phase_id is not None:
            perception._operation_request(phase_id,'tracking',frames=indices+check_indices)
        missing_frames = [i for i in sorted(all_frames) if rgb_handle(camera,i) not in state.received_handles]
        view_names = {row['view'] for group in [*keyframes,*checks] for row in group['landmarks']}
        asset_prefix = f'rgb_mesh_{digest(path)[:16]}_'
        missing_views = [view for view in sorted(view_names) if asset_prefix+view not in state.received_handles]
        if missing_frames or missing_views:
            recovery = []
            if missing_frames:
                expected = ', '.join(rgb_handle(camera,i) for i in missing_frames)
                recovery.append(f'Publish missing RGB with inspect_object_pose_frames for source indices {missing_frames} '
                                f'(up to 8 per call). Expected handles: {expected}.')
            if missing_views:
                recovery.append(f'Publish missing mesh views with inspect_rgb_pose_asset for {asset_handle}, '
                                f'directions {missing_views} (up to 6 per call).')
            raise ToolFeedbackError(' '.join(recovery) + ' Use request_stage_images only for already catalogued handles. '
                                    'Receive and inspect the exact images before retrying the fit.')
        review_indices=sorted(set(review_indices)|set(check_indices)|revisions)
        bounded=phase_id is not None or not can_interpolate
        trusted={i:previous['frames'][i]['object_estimates'][0] for i in range(first,last+1)
                 if bounded and i not in revisions and previous['frames'][i]['object_estimates']}
        support=None
        if joint_mode:
            if not (can_interpolate and window_id and len(indices)>=2 and checks and identity_evidence
                    and identity_evidence.strip()) or trusted:
                raise ToolFeedbackError('Joint fitting needs a calibrated, prepared local window, disjoint fit and review RGB, '
                                        'the distinguishing instance evidence and no unrevised poses inside it')
            if support_id:
                selection=_read(state.root/'CURRENT_SCENE.json') if (state.root/'CURRENT_SCENE.json').is_file() else None
                if selection is None:
                    raise ToolFeedbackError('Select a validated scene before applying a support constraint')
                from .prelude_delivery import read

                scene=read(selection['scene'])
                if (scene.get('camera_trajectory') or {}).get('receipt_sha256')!=digest(camera.receipt):
                    raise ToolFeedbackError('The selected support and object fit need the same calibrated world coordinates')
                support=next((s for s in scene['supports'] if s['component_id']==support_id),None)
                if support is None:
                    raise ToolFeedbackError('Choose a finite support component from the selected scene')
        elif support_id or identity_evidence:
            raise ToolFeedbackError('Set joint_mode when supplying joint fit evidence or a support constraint')
        template=None
        if template_handle:
            ledger=state.root/'rgb_object_tracks'/template_handle/'TEMPLATE_SEEDS.json'
            if not joint_mode or not ledger.is_file():
                raise ToolFeedbackError('Use a current template proposal with joint_mode')
            template=_read(ledger)
            if (template['window_id']!=window_id or template['object_id']!=oid
                    or template['frame_index'] not in indices or not template['candidates']
                    or not all(f'rgb_template_{template_handle}_{i}' in state.received_handles
                               for i in range(len(template['candidates'])))):
                raise ToolFeedbackError('Receive the proposed views and use their source frame as a joint-fit landmark frame')
        fp_seeds=[]
        fp_bindings=[]
        if fp_seed_handles:
            from agent_retarget.rgbd.fp_seed_window import registration_candidates

            if not joint_mode or template_handle or not (mapping is not None and phase_id):
                raise ToolFeedbackError('Review retained FP hypotheses in a joint window with the same calibrated RGB grid.')
            if support_id and not (support_reason and support_reason.strip()):
                raise ToolFeedbackError('Use received RGB to explain why this support applies throughout the named window.')
            features={}
            frame_features=[]
            for group in [*keyframes,*checks]:
                ids=set()
                for point in group['landmarks']:
                    name=point.get('feature_id')
                    coordinate=(point['view'],tuple(point['asset_xy']))
                    if not name or name in ids or features.setdefault(name,coordinate)!=coordinate:
                        raise ToolFeedbackError('Use distinct feature_id values in each frame and the identical asset pick for each repeated feature.')
                    ids.add(name)
                frame_features.append(ids)
            shared=set.union(*frame_features[:len(keyframes)]) & set.union(*frame_features[len(keyframes):])
            if len(shared)<2 or not any(len(a&b)>=2 for a in frame_features[:len(keyframes)]
                                        for b in frame_features[:len(keyframes)] if a is not b):
                raise ToolFeedbackError('Track at least two of the same observable surfaces across fitting frames and into independent review.')
            for handle in fp_seed_handles:
                _,_,_,inputs,seed_track,_=bound_track(handle,asset_handle)
                receipt=_read(inputs['object_receipt'])
                seed_frame=seed_track.get('seed_frame_index')
                hypotheses=registration_candidates(seed_track)
                if (receipt.get('tracking_camera')!=_bind(camera.receipt) or
                    receipt.get('mesh_sha256')!=digest(path) or seed_frame is None or
                    not first<=seed_frame<=last or not hypotheses or
                    f'{handle}_seed_review' not in state.received_handles):
                    raise ToolFeedbackError('Use actual received FP seed-review images from this grid, mesh and interval. '
                                            'A legacy or mismatched grid cannot seed this fit.')
                fp_bindings.append(dict(track=_bind(inputs['objects']),receipt=_bind(inputs['object_receipt'])))
                # Carry the original FP seed and silhouette alternatives, then other diverse basins.
                fp_seeds.append([dict(row,seed_frame=seed_frame) for row in hypotheses])
        elif any(len(group['landmarks'])<6 for group in keyframes):
            raise ToolFeedbackError('Use six or more surface picks for independent per-frame PnP fitting.')
        shadowed=sorted(set(indices)&trusted.keys())
        if shadowed:
            raise ToolFeedbackError(f'New fitting landmarks conflict with retained parent poses at {shadowed}. '
                                    'Include the contradicted frames in revise_frames or choose new fit anchors.')
        if phase_id is not None and can_interpolate:
            missing=review_inside_spans(indices,trusted,check_indices)
            if missing:
                raise ToolFeedbackError(f'Provide independent review_landmarks inside each interpolated span {missing}')
        settings=dict(joint_mode=joint_mode,identity_evidence=identity_evidence,support_id=support_id,
                      scene=selection['scene'] if support is not None else None,
                      templates=_bind(ledger) if template is not None else None) if joint_mode else {}
        if fp_seeds:
            settings.update(fp_seed_inputs=fp_bindings,support_reason=support_reason)
        key=state._record('rgb_object_pose',dict(parent=_bind(source['objects']),atlas=_bind(camera.receipt),
            mesh=_bind(path),keyframes=keyframes,review_indices=review_indices,reason=reason,phase_id=phase_id,
            independent_checks=checks,window_id=window_id,camera_trajectory=camera_trajectory,
            revise_frames=sorted(revisions),**settings))
        folder=state.root/'rgb_object_tracks'/key
        if (folder/'FP_SEED_WINDOW_UNRESOLVED.json').is_file():
            retained=_read(folder/'FP_SEED_WINDOW_UNRESOLVED.json')
            return dict(retained,fp_seed_review=fp_seed_feedback(retained['fp_seed_review']))
        if not (folder/'RESULT.json').is_file():
            try:
                fp_review=None
                if fp_seeds:
                    from agent_retarget.rgbd.fp_seed_window import review_seed_window

                    observed=[visual_object.material_correspondences(mesh,camera,row['landmarks']) for row in keyframes]
                    independent=[(row['frame_index'],*visual_object.material_correspondences(
                        mesh,camera,row['landmarks'])) for row in checks]
                    alternatives=[rows[i] for i in range(max(map(len,fp_seeds))) for rows in fp_seeds if i<len(rows)][:9]
                    track,fp_review=review_seed_window(mesh,camera,keyframes,observed,independent,alternatives,
                                                      stationary=joint_mode=='stationary',support=support)
                    if fp_review['state']!='material_supported':
                        folder.mkdir(parents=True,exist_ok=True)
                        result=dict(fp_seed_review=fp_review,object_handle=None,revised_frames=[],
                            fp_seed_review_id=key,
                            next_step='Inspect the conflicting frame/feature or add a visible off-axis surface. '
                                      'Check the support phase, footprint and mesh scale if range and size disagree.')
                        dump(folder/'FP_SEED_WINDOW_UNRESOLVED.json',result)
                        return dict(result,fp_seed_review=fp_seed_feedback(result['fp_seed_review']))
                    anchor_errors=[row['material_error_px'] for row in
                                   fp_review['comparisons'][fp_review['selected_candidate']]['rigid']['fit']]
                else:
                    fits=[visual_object.fit_pose(mesh,camera,k['frame_index'],k['landmarks']) for k in keyframes]
                    fitted=dict(zip(indices,(pose for pose,_ in fits),strict=True))
                    anchor_errors=[residual for _,residual in fits]
                if joint_mode and not fp_seeds:
                    initial=[pose for pose,_ in fits]
                    starts=[initial]
                    if template:
                        i=indices.index(template['frame_index'])
                        for row in template['candidates']:
                            pose=camera.poses[indices[i]]@np.asarray(row['T_camera_object'])
                            starts.append([pose]*len(initial) if joint_mode=='stationary' else [*initial[:i],pose,*initial[i+1:]])
                    trials=[fit_window(mesh,camera,keyframes,start,stationary=joint_mode=='stationary',support=support)
                            for start in starts]
                    def fit_error(proposal):
                        return np.mean([np.median(normalized_material_error(mesh,camera,k['frame_index'],
                            proposal[k['frame_index']],k['landmarks'])) for k in keyframes])
                    if support is not None:
                        extent=float(np.linalg.norm(mesh.extents))

                        def support_conflict(proposal):
                            for i,t in proposal.items():
                                z=visual_object.clearance_over_support(mesh.vertices@t[:3,:3].T+t[:3,3],support)
                                if z is None or abs(z)>.2*extent:
                                    return i
                            return None

                        conflicting=[(proposal,support_conflict(proposal)) for proposal in trials]
                        trials=[proposal for proposal,frame in conflicting if frame is None]
                        if not trials:
                            raise ValueError(f'Frame {conflicting[0][1]} conflicts with the declared coarse support. '
                                             'Check the phase, footprint, calibration or mesh scale.')
                    track=min(trials,key=fit_error)
                elif not fp_seeds and (not can_interpolate or first==last):
                    track=fitted
                elif not fp_seeds:
                    laws={row['frame_index']:row['transition'] for row in keyframes}
                    fitted.update({i:camera.poses[i]@np.asarray(row['T_camera_object']) for i,row in trusted.items()})
                    anchors=sorted(fitted)
                    bounds=[dict(frame_index=i-first,transition=laws.get(i,'linear')) for i in anchors]
                    trajectory=visual_object.interpolate(camera.times[first:last+1],bounds,
                                                         np.asarray([fitted[i] for i in anchors]))
                    track=dict(zip(range(first,last+1),trajectory,strict=True))
                held_out=[]
                for evidence in checks:
                    index=evidence['frame_index']
                    if index not in track:
                        raise ValueError(f'Frame {index} has no candidate to review. Supply a calibrated camera map or fit that frame directly')
                    residual=visual_object.material_reprojection(mesh,camera,index,track[index],evidence['landmarks'])
                    normalized=normalized_material_error(mesh,camera,index,track[index],evidence['landmarks']) if joint_mode else None
                    if max(residual)>20 or (normalized is not None and max(normalized)>.15):
                        raise ValueError(f'Frame {index} independent material check failed ({max(residual):.1f}px). '
                                         'Recheck correspondence and direction, then add a new fit anchor or shorten the interval')
                    held_out.append(dict(frame_index=index,residual_px=residual,**(
                        dict(residual_in_projected_object_spans=normalized.tolist()) if normalized is not None else {})))
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            frames=list(previous['frames'])
            for index,pose in track.items():
                if index in trusted:
                    continue
                optical=np.linalg.inv(camera.poses[index])@pose
                authority='rgb_material_landmarks' if index in indices else 'rgb_material_anchors_interpolation'
                frames[index]=dict(source_time_s=float(camera.times[index]),object_estimates=[dict(
                    object_id=oid,T_camera_object=optical.tolist(),estimate_authority=authority)])
            diagnostics=dict(anchor_residual_px=anchor_errors,world_camera_map=_bind(camera.receipt),
                parent=_bind(source['objects']),asset=_bind(path),metric=_bind(metric),keyframes=keyframes,reason=reason,
                depth_array_used_for_poses=False,independent_checks=held_out,
                added_frames=sorted(i for i in track if not previous['frames'][i]['object_estimates']),
                revised_frames=sorted(i for i in track if i not in trusted and previous['frames'][i]['object_estimates']),
                overlays=[],**settings)
            if fp_review is not None:
                diagnostics['fp_seed_review']=fp_review
            folder.mkdir(parents=True)
            for i in review_indices:
                if not frames[i]['object_estimates']:
                    continue
                img=folder/f'pose_{i:06d}.jpg'
                world=camera.poses[i]@np.asarray(frames[i]['object_estimates'][0]['T_camera_object'])
                visual_object.render_overlay(mesh,camera,i,world,img)
                diagnostics['overlays'].append(dict(path=img.name,frame_index=i,sha256=digest(img)))
            candidate={k:previous[k] for k in ('source','object_ids','ground_truth_motion_loaded',
                        'initial_mask_provenance','seed_frame_index')}
            candidate['input_manifest_sha256']=digest(metric)
            required_reviews=set(previous.get('repair_review_frames',[]))|set(check_indices)|revisions
            if bounded:
                required_reviews.update(i for i in (first-1,first,last,last+1) if 0<=i<len(frames))
            dump(folder/'OBJECTS.json',dict(candidate,frames=frames, source_type='rgb_landmark_pose_proposal',
                repair_review_frames=sorted(required_reviews),
                rgb_material_pose_request=_bind(state.root/f'rgb_object_pose_{key}.json')))
            dump(folder/'RECEIPT.json',dict(input_manifest_sha256=digest(metric),method='calibrated_rgb_material_landmarks',
                 original_identity_seed_preserved=True,ground_truth_motion_loaded=False))
            dump(folder/'RESULT.json',diagnostics)
        result=_read(folder/'RESULT.json')
        handle=f'rgbpose_{key}'
        perception.objects[handle]=perception._seal(dict(objects=folder/'OBJECTS.json',object_receipt=folder/'RECEIPT.json',
            metric_manifest=metric,seeds=source['seeds'],masks=source['masks']))
        images=[]
        for image in result['overlays']:
            i=image['frame_index']
            if digest(folder/image['path'])!=image['sha256']:
                raise ToolFeedbackError('Retained RGB pose overlay changed')
            row=dict(image_handle=f'{handle}_review_{i}', image_sha256=image['sha256'],
                     frame_index=i,source_time_s=float(camera.times[i]),kind='rgb_object_pose_overlay')
            state._publish_image(folder/image['path'],row)
            images.append(row)
        perception._save()
        support=support_measurements(camera,mesh,_read(folder/'OBJECTS.json'),review_indices)
        return dict(object_handle=handle,images=images,anchor_reprojection_px=result['anchor_residual_px'],
            independent_checks=result.get('independent_checks',[]),added_frames=result.get('added_frames',[]),
            revised_frames=result.get('revised_frames',[]),
            support_geometry=support,
            **(dict(fp_seed_review=fp_seed_feedback(result['fp_seed_review']),fp_seed_review_id=key)
                if 'fp_seed_review' in result else {}),
            frames=len(camera.times),estimated_only=True,native_dynamics_verified=False)

    correspondence=obj(dict(view=dict(enum=views),asset_xy=POINT,rgb_xy=POINT))
    correspondence['properties']['feature_id']=dict(type=['string','null'],minLength=1)
    frame=dict(type='integer',minimum=0,maximum=len(state.perception.data['frames'])-1)
    keyframe=obj(dict(frame_index=frame,
        landmarks=dict(type='array',minItems=2,maxItems=16,items=correspondence),transition=dict(enum=['linear','minimum_jerk'])))
    fit_schema=obj(dict(parent_handle=TEXT,asset_handle=TEXT,keyframes=dict(type='array',minItems=1,maxItems=20,items=keyframe),
        review_indices=dict(type='array',minItems=1,maxItems=10,uniqueItems=True,items=frame),reason=TEXT,
        phase_id=dict(type=['string','null']),window_id=dict(type=['string','null'],pattern='^[0-9a-f]{64}$'),
        revise_frames=dict(type=['array','null'],maxItems=20,uniqueItems=True,items=frame),
        review_landmarks=dict(type=['array','null'],maxItems=16,items=obj(dict(frame_index=frame,
            landmarks=dict(type='array',minItems=2,maxItems=8,items=correspondence))))))
    fit_schema['required']=[k for k in fit_schema['required'] if k not in ('phase_id','window_id','review_landmarks','revise_frames')]
    fit_schema['properties'].update(joint_mode=dict(enum=['stationary','moving',None]),
                                    support_id=dict(type=['string','null']),identity_evidence=dict(type=['string','null']),
                                    template_handle=dict(type=['string','null'],pattern='^[0-9a-f]{64}$'),
                                    fp_seed_handles=dict(type=['array','null'],minItems=1,maxItems=3,uniqueItems=True,items=TEXT),
                                    support_reason=dict(type=['string','null']))
    directions=dict(type='array',minItems=1,maxItems=6,uniqueItems=True,items=dict(enum=views))
    return [Tool('prepare_rgb_object_window','After a tracking gap or pose conflict, use the reviewed phase ID to request before, after and independent middle RGB frames together with current mesh views. Use the returned window ID to fit; receive images first.',
        prepare,obj(dict(parent_handle=TEXT,asset_handle=TEXT,phase_id=TEXT,first_frame=frame,last_frame=frame,directions=directions,reason=TEXT)),OBJECT),
        Tool('exclude_disputed_object_poses','If a received projection shows wrong identity or pose, remove only its contradicted source interval from the selected object candidate before fitting again. Use the new handle; visible failures need refitting and genuinely occluded frames may use witnessed provisional completion.',
        reject_window,obj(dict(parent_handle=TEXT,asset_handle=TEXT,first_frame=frame,last_frame=frame,
                               review_handle=dict(type='string',pattern='^[0-9a-f]{64}$'),reason=TEXT)),OBJECT),
        Tool('propose_rgb_template_anchors','After FP registration fails, match current mesh templates to the freshly reviewed instance mask. Returns multiple RGB PnP-RANSAC hypotheses on the calibrated grid. Receive and examine the projections before use.',
        propose_templates,obj(dict(parent_handle=TEXT,asset_handle=TEXT,mask_handle=TEXT,
            window_id=dict(type='string',pattern='^[0-9a-f]{64}$'),identity_evidence=TEXT)),OBJECT),
        Tool('inspect_object_pose_frames','Request the calibrated source RGB of specific frames on the same original clock. Use its received pixel grid for material landmarks.',inspect_frames,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame),reason=TEXT)),OBJECT),
        Tool('inspect_rgb_pose_asset','Request exact asset-local material point views for a current mesh. Identify the same observable physical landmarks in its source images.',
        inspect,obj(dict(asset_handle=TEXT,directions=dict(type='array',minItems=1,maxItems=6,uniqueItems=True,items=dict(enum=views)),reason=TEXT)),OBJECT),
        Tool('fit_rgb_object_trajectory','Fit named material landmarks from received asset and RGB. After a short-window FP conflict, use fp_seed_handles and joint_mode to test retained FP hypotheses against the same visible features across frames. Check fixed-rotation translation versus rigid fit, finite support and independent frames. Only use support_id with a source-based support_reason for the whole window. Review current projections and seams before handoff.',
        estimate,fit_schema,OBJECT)]
