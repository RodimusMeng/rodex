"""Observation-backed correction tools for estimated hands in a mixed source.

Original object arrays, scene and source clock are immutable. This is a bounded
reference-construction step of the existing RUA1, not a dynamics controller.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from agent_retarget.common import dump,digest, copy_frozen_model_artifact
from agent_retarget.rgbd.observation_tools import ObservationTools
from .program import Tool,ToolFeedbackError
from .observe import obj
from .session import run


def copy_construction_evidence(source, target):
    """Retain evidence links, including unused optional native scene entries.

    A provided scene can intentionally lack INITIAL_ROBOT_FIT.json because no
    new initial fit was run. Keep links intact. A stale directory entry for this
    absent optional file is skipped only in a supplied-initialization scene;
    required inputs remain bound and checked by their original consumers.
    """
    import shutil
    import os
    def optional_initial_fit(directory, names):
        d=Path(directory)
        if ('INITIAL_ROBOT_FIT.json' in names
                and (d/'GIVEN_INITIALIZATION_BINDING.json').is_file()
                and not os.path.lexists(d/'INITIAL_ROBOT_FIT.json')):
            return {'INITIAL_ROBOT_FIT.json'}
        return set()
    shutil.copytree(source, target, symlinks=True, ignore=optional_initial_fit, copy_function=copy_frozen_model_artifact)


def refine(plan, adapter, parent, output, *, projection_repair=False, prior_session=None,experience=None,development=False,construction_carry=None,owner_handoff=None,
           retained_preview_extension=None, receipt_repair_package=None, allow_estimate_revision=False, mounted_target=None):
    from agent_retarget.retarget.stage_source import bind_provided
    from .reference_development import inspect_reference_input
    from .session import continuous_refinement
    output=Path(output);resuming=output.exists();output.mkdir(parents=True,exist_ok=resuming)
    if receipt_repair_package is not None:
        from .image_delivery import verify_received_images

        session = output / 'session'
        status = json.loads((session / 'SESSION.json').read_text())
        first = session / 'round_000'
        if (not resuming or retained_preview_extension or construction_carry or not owner_handoff
                or status['status'] != 'infrastructure_or_transport_error' or status['rounds']
                or status.get('error') != 'ToolFeedbackError: Received checkpoint image is not the exact registered evidence'
                or (first / 'program').exists()):
            raise ToolFeedbackError('Receipt repair requires an interrupted first request with no executed program')
        verify_received_images(first / 'model/RECEIVED_IMAGES.json')
    program_wall_s = plan.get('solver',{}).get('program_wall_s',7200)
    carry=None
    depth_evidence=None
    depth_path=plan.get('estimated_multiview_rgbd') or adapter.record.get('estimated_multiview_rgbd')
    if depth_path:
        from .multiview_depth_evidence import DepthEvidence
        path=Path(depth_path)
        authority=plan['input_sha256'] if plan.get('estimated_multiview_rgbd') else adapter.record['input_sha256']
        if authority.get(str(path))!=digest(path):raise ValueError('Bind the current estimated RGB-D version')
        depth_evidence=DepthEvidence(path,output/'estimated_rgbd')
    if retained_preview_extension and (not resuming or not plan.get('reference_event_grounding')):
        raise ToolFeedbackError('Exact preview restoration requires its retained grounded construction workspace')
    if construction_carry is not None:
        if resuming and not retained_preview_extension:raise ToolFeedbackError('A construction continuation needs one new workspace')
        import shutil
        carry=json.loads(Path(construction_carry).read_text())
        for path,signature in carry['input_sha256'].items():
            if digest(path)!=signature:raise ToolFeedbackError('Original construction state changed')
        prior_session=Path(carry['prior_session'])
        prior_state=json.loads((prior_session/'SESSION.json').read_text())
        old_policy=json.loads((prior_session/'SESSION_POLICY.json').read_text())
        from .hand_allocation import allocation
        if carry.get('development_epoch'):
            from .reference_development_epoch import allocation as epoch_allocation
            budget=epoch_allocation(carry['development_epoch'],prior_session)
        elif carry.get('allocation_pool'):
            from .reference_budget_pool import allocation as pool_allocation
            budget=pool_allocation(carry['allocation_pool'],prior_session)
        else:
            extra=carry.get('authorized_additional_rounds',0)
            budget=allocation(prior_session,extra_rounds=extra,
                              extend_if_needed=continuous_refinement('reference') and not retained_preview_extension)
            if budget.get('automatic_additional_rounds'):
                carry['authorized_additional_rounds']=extra+budget['automatic_additional_rounds']
        carry=dict(carry,**{k:v for k,v in budget.items() if k!='input_sha256'},
            input_sha256={**carry['input_sha256'],**budget['input_sha256']})
        if carry['remaining_rounds']<1:raise ToolFeedbackError('Original construction model budget exhausted')
        if not retained_preview_extension:
            copy_construction_evidence(prior_session.parent/'observations',output/'observations')
            copy_construction_evidence(prior_session.parent/'checkpoints',output/'checkpoints')
            if (prior_session.parent/'original_detail').is_dir():
                copy_construction_evidence(prior_session.parent/'original_detail',output/'original_detail')
            if (prior_session.parent/'instance_assignments').is_dir():
                copy_construction_evidence(prior_session.parent/'instance_assignments',output/'instance_assignments')
            dump(output/'CONSTRUCTION_CARRY.json',carry)
    from .reference_estimate import mutable_estimates, corrected_poses
    # Keep the immutable, unmounted scene as the base for derived motion bundles.
    # Native preview and downstream IK use the exact verified K hand mount.
    original_scene = getattr(adapter, 'scene', None)
    def mount_target(item):
        if mounted_target is not None:
            item.scene = mounted_target
            item.admission = dict(item.admission,scene_model_scope='objects_and_mounted_target_hand',
                                  target_hand_proposal_owner='kinematics')
    mount_target(adapter)
    baseline=adapter;current={'adapter':adapter,'parent':parent,'revision':0}
    if retained_preview_extension:
        from agent_retarget.retarget.stage_source import load

        retained=json.loads((output/'RETAINED_HAND_STATE.json').read_text())
        restored=load(retained['bundle'])
        if (digest(restored.motion_path)!=retained['motion_sha256']
                or digest(restored.geometry_path)!=retained['geometry_sha256']
                or restored.original_source_id!=adapter.original_source_id
                or digest(restored.scene/'model.mjb')!=digest(adapter.scene/'model.mjb')):
            raise ToolFeedbackError('Retained hand revision differs from its sealed source or model')
        for field in ('source_time_s','object_ids','object_transforms','world_from_source'):
            if not np.array_equal(restored.motion[field],adapter.motion[field]):
                raise ToolFeedbackError('Retained hand revision changed a passive source channel')
        version = 0 if restored.manifest == adapter.manifest else int(restored.manifest.parent.name.rsplit('_',1)[1])
        current.update(adapter=restored,parent=Path(retained['prepared']),
                       revision=version)
    from .evidence_bridge import EvidenceBridge
    incoming_owner=EvidenceBridge(output/'incoming_owner_evidence')
    if owner_handoff:
        if (owner_handoff['current_reference']['motion_sha256']!=digest(adapter.motion_path)
                or owner_handoff['current_reference']['geometry_sha256']!=digest(adapter.geometry_path)):
            raise ToolFeedbackError('Owner correction handoff belongs to another current reference')
        for measurement in owner_handoff['measurements']:
            if digest(measurement['path'])!=measurement['sha256']:raise ToolFeedbackError('Owner feature measurements changed')
        if owner_handoff.get('evidence_packet'):incoming_owner.adopt(owner_handoff['evidence_packet'])
        dump(output/'OWNER_HANDOFF.json',owner_handoff)
    grounding=bool(plan.get('reference_event_grounding'))
    if grounding and resuming and not retained_preview_extension and receipt_repair_package is None:raise ToolFeedbackError('Resume a grounded reference using its explicit checkpoint/session restoration, not legacy hand-stage restoration')
    checkpoints=None
    clearance_handoff = None
    original_views=None
    if plan.get('calibrated_observation_binding'):
        from .calibrated_video import CalibratedVideo
        original_views=CalibratedVideo(plan['calibrated_observation_binding'],output/'original_detail',max_queries=plan.get('reference_original_queries',8),
                                      resume=(output/'original_detail').is_dir())
        if not original_views.records():
            from agent_retarget.retarget.oakink2_observations import inventory as camera_inventory
            cameras=camera_inventory(plan['calibrated_observation_binding'])
            original_views.inspect(sorted(set([0,cameras['frames']//2,cameras['frames']-1])),
                'All available original calibrated cameras before trajectory judgement; choose further contact views and independent raw crops from these actual images.')
    observed_events=[]
    if plan.get('interaction_inventory'):
        inventory_path=Path(plan['interaction_inventory'])
        if plan.get('input_sha256',{}).get(str(inventory_path))!=digest(inventory_path):
            raise ToolFeedbackError('Source-observed event inventory must be bound to this reference plan')
        observed_events=json.loads(inventory_path.read_text())['events']
    if grounding:
        from .reference_checkpoints import Checkpoints, version
        inherited = False
        focus = plan.get('reference_clearance_handoff')
        if focus:
            handoff_path = Path(focus['path'])
            if digest(handoff_path) != focus['sha256']:
                raise ToolFeedbackError('The sealed initial clearance evidence changed')
            clearance_handoff = json.loads(handoff_path.read_text())
            checkpoint = clearance_handoff['checkpoints']
            if (digest(checkpoint['path']) != checkpoint['sha256']
                    or clearance_handoff['source_motion_sha256'] != digest(baseline.motion_path)
                    or clearance_handoff['source_geometry_sha256'] != digest(baseline.geometry_path)):
                raise ToolFeedbackError('Checkpoint reuse requires the matching source and candidate')
        if clearance_handoff and not resuming and carry is None:
            saved = json.loads(Path(checkpoint['path']).read_text())
            current_version = version(baseline)
            saved['events'] = {name: row for name, row in saved['events'].items()
                               if row['reference_version'] == current_version}
            saved['images'] = {name: row for name, row in saved['images'].items()
                               if row['reference_version'] == current_version}
            saved['witnessed_image_handles'] = []
            checkpoint_root = output / 'checkpoints'
            checkpoint_root.mkdir()
            dump(checkpoint_root / 'CHECKPOINTS.json', saved)
            preview = Path(clearance_handoff['preview']['path'])
            if digest(preview) != clearance_handoff['preview']['sha256']:
                raise ToolFeedbackError('The sealed native preview changed')
            (checkpoint_root / preview.parent.name).symlink_to(preview.parent, target_is_directory=True)
            inherited = True
        checkpoint_root = output / 'checkpoints'
        if receipt_repair_package is not None and not (checkpoint_root / 'CHECKPOINTS.json').exists():
            # The first reply can fail before any checkpoint was saved.
            checkpoint_root.rmdir()
        checkpoints=Checkpoints(current,checkpoint_root,maximum_queries=plan.get('reference_event_queries',16),
                                resume=inherited or carry is not None or retained_preview_extension is not None
                                or (receipt_repair_package is not None and checkpoint_root.exists()),
                                observed_events=observed_events)
    base_desc=json.loads(adapter.manifest.read_text())
    given_initial=None
    if base_desc.get('given_initial_state'):
        from .initial_conditions import load as load_initial
        given_initial=load_initial(base_desc['given_initial_state'],source_id=baseline.original_source_id)
    semantic_path=Path(plan['observation'])
    if plan.get('input_sha256',{}).get(str(semantic_path)) not in (None,digest(semantic_path)):
        raise ToolFeedbackError('Current source observation changed')
    semantic=json.loads(semantic_path.read_text())
    if semantic.get('status')!='stage_complete':raise ToolFeedbackError('A completed current source observation is required')
    object_handles={}
    if base_desc.get('estimated_only') is True:
        objects_path=Path(base_desc['object_reference'])
        if base_desc['input_sha256'].get(str(objects_path))!=digest(objects_path):
            raise ToolFeedbackError('Estimated object identity mapping changed')
        object_data=json.loads(objects_path.read_text())
        # This receipt supplies observed IDs/provenance only. Kinematics and
        # current poses come from the adapter's sealed MOTION/GEOMETRY arrays.
        object_handles=object_data.get('object_handles',{})
        if object_data.get('source')!='estimated' or object_data.get('ground_truth_motion_loaded') is not False:
            raise ToolFeedbackError('Estimated bundle must retain an attributed estimated-only object reference')
        base_desc['reference_authority']=json.loads(json.dumps(base_desc.get('reference_authority',{})))
        fields=base_desc['reference_authority'].setdefault('fields',{})
        fields.setdefault('object_reference',dict(origin='attributed_estimate',source_read_only=False,
            source=str(objects_path),sha256=digest(objects_path)))
    clock=adapter.sample()['source_time_s'];duration=adapter.duration
    source=ObservationTools(plan['manifest'],output/'observations',prompt=plan['prompt'],max_queries=4,max_frames=24,
        resume=resuming or carry is not None,extend_for_new_queries=continuous_refinement('reference'))
    initial=(json.loads((output/'BASELINE_INSPECTION.json').read_text()) if retained_preview_extension
             else inspect_reference_input(adapter,parent,output/'BASELINE_INSPECTION.json'))
    # Attach a uniform full-source view before any modification is proposed.
    if not resuming and carry is None:source.inspect_frames(sorted(set(np.linspace(0,source.context()['frame_count']-1,6).astype(int).tolist())),
        'Whole demonstration, endpoints and intermediate interactions before estimated-hand correction')
    def check():
        path=output/f"inspection_{current['revision']:02d}.json"
        value=inspect_reference_input(current['adapter'],current['parent'],path)
        return {k:v for k,v in value.items() if k!='input_sha256'}
    def inspect_hands(indices):
        from .reference_coordinates import source_window
        return dict(source_window(current['adapter'],indices),inspection=check())
    projected={}
    def projection_estimate():
        if projected:return projected
        from .hand_projection import fit_translation
        from agent_retarget.retarget.hand_ablation import estimate_hands
        raw=json.loads(Path(base_desc['visual_hand_source']).read_text());reports=[]
        for frame in raw['frames']:
            for hand in frame['hands']:
                if not hand['wrist_valid']:continue
                points,report=fit_translation(hand['joints_camera_m'],hand['uv_pixels'],raw['camera']['intrinsics'])
                hand['joints_camera_m']=points.tolist();reports.append(report)
        path=output/'CALIBRATED_PROJECTION_HANDS.json'
        raw['translation_refinement']=dict(method='Fixed-articulation calibrated robust perspective translation',
            original_visual_estimates=base_desc['visual_hand_source'],object_GT_or_contact_used=False,
            median_before_px=float(np.median([r['median_reprojection_before_px'] for r in reports])),
            median_after_px=float(np.median([r['median_reprojection_after_px'] for r in reports])))
        dump(path,raw)
        m,g,c=estimate_hands(path,clock,raw['camera']['T_world_camera'],baseline.active_hands)
        projected.update(motion=m,geometry=g,path=path,report=raw['translation_refinement'])
        return projected
    def construct(sigma_s, median_window_s, offsets, reason, _projection=False, _multiview=False,
                  _edited=None, visual_correction=None):
        from .reference_hand_edits import committed_hand_changes

        if not 0<=sigma_s<=.15 or not 0<=median_window_s<=.15 or not reason.strip():
            raise ToolFeedbackError('Use bounded source-time regularization with an observation-backed reason')
        n=max([current['revision']]+[int(p.name.split('_')[-1]) for p in output.glob('revision_*') if p.is_dir()])+1;folder=output/f'revision_{n:02d}';folder.mkdir()
        parent_source=current['adapter']
        original_root=getattr(baseline,'original_guidance_root',None)
        if grounding and original_root and not (Path(original_root)/'ORIGINAL.json').is_file():
            from .reference_preview import prepare
            from .reference_checkpoints import version
            prepare(baseline,checkpoints.output/('preview_'+version(baseline)[:16]))
        motion={k:v.copy() for k,v in parent_source.motion.items()}
        geometry={k:v.copy() for k,v in parent_source.geometry.items()}
        if _edited is not None:
            motion={k:v.copy() for k,v in _edited['motion'].items()};geometry={k:v.copy() for k,v in _edited['geometry'].items()}
        multiview=None
        if _multiview:
            folder_input=Path(plan['multiview_hand_reconstruction']);multiview=json.loads((folder_input/'RECONSTRUCTION.json').read_text())
            if (multiview.get('original_hand_GT_loaded') is not False or multiview.get('object_reference_unchanged') is not True
                    or multiview.get('floor_or_contact_snapping') is not False or multiview.get('source_id')!=baseline.original_source_id):
                raise ToolFeedbackError('Use attributed calibrated multiview estimates without contact snapping')
            for path,sha in {**multiview['input_sha256'],**multiview['output_sha256']}.items():
                if digest(path)!=sha:raise ToolFeedbackError('Multiview reconstruction evidence changed')
            with np.load(folder_input/'MOTION.npz',allow_pickle=False) as z:
                for side in baseline.active_hands:
                    for suffix in ('_wrist_positions','_wrist_rotations'):motion[side+suffix]=z[side+suffix].copy()
            with np.load(folder_input/'GEOMETRY.npz',allow_pickle=False) as z:
                for side in baseline.active_hands:geometry[side+'_joints']=z[side+'_joints'].copy()
        if _projection:
            projection=projection_estimate();motion.update({k:v.copy() for k,v in projection['motion'].items()});geometry.update({k:v.copy() for k,v in projection['geometry'].items()})
        dt=float(np.median(np.diff(clock)));deltas={}
        for side in baseline.active_hands:
            raw=geometry[side+'_joints'][:,0].copy();smooth=raw.copy()
            if median_window_s>0:
                width=max(1,round(median_window_s/dt));width+=1-width%2
                smooth=median_filter(smooth,size=(width,1),mode='nearest')
            if sigma_s>0:smooth=gaussian_filter1d(smooth,sigma_s/dt,axis=0,mode='nearest')
            delta=smooth-raw
            for row in offsets:
                if row['hand']!=side:continue
                times=np.asarray(row['source_times_s'],dtype=float);values=np.asarray(row['translations_source_m'],dtype=float)
                if (times.ndim!=1 or len(times)<2 or np.any(np.diff(times)<=0) or times[0]!=0 or abs(times[-1]-duration)>1e-8
                    or values.shape!=(len(times),3) or not np.isfinite(values).all() or np.max(np.linalg.norm(values,axis=1))>.15):
                    raise ToolFeedbackError('Full-clock bounded source-coordinate translation anchors required; never move objects')
                delta+=np.stack([np.interp(clock,times,values[:,j]) for j in range(3)],axis=1)
            geometry[side+'_joints']+=delta[:,None,:];motion[side+'_wrist_positions']+=delta
            deltas[side]=dict(max_m=float(np.linalg.norm(delta,axis=1).max()),rms_m=float(np.sqrt(np.mean(delta**2))))
        visual_proof = None
        if not np.array_equal(motion['object_transforms'], parent_source.motion['object_transforms']):
            raise ToolFeedbackError('A hand edit changed the current object track')
        if visual_correction is not None:
            if not local_visual:
                raise ToolFeedbackError('The original object track is immutable.')
            changes = visual_correction['residuals']
            revised_poses = corrected_poses(motion, base_desc, changes)
            estimate_note.request('estimated_object_pose', sorted({r['object_id'] for r in changes}),
                                  visual_correction['image_handles'], reason)
            estimate_note.output = folder/'ESTIMATE_EVIDENCE.json'
            ok, message = estimate_note.verify(image_delivery.accepted_evidence())
            if not ok:
                raise ToolFeedbackError(message)
            visual_proof = dict(receipt=str(estimate_note.output), sha256=digest(estimate_note.output),
                                residuals=changes)
            motion['object_transforms'] = revised_poses
        for field in ('object_ids','frame_ids','source_time_s','source_nominal_fps','world_from_source'):
            if field in baseline.motion and not np.array_equal(motion[field],baseline.motion[field]):
                raise ToolFeedbackError('Original object or clock channel changed')
        if base_desc.get('given_initial_state'):
            from .initial_conditions import load as load_initial,constrain
            initial=load_initial(base_desc['given_initial_state'],source_id=baseline.original_source_id)
            constrain(motion,geometry,initial,base_desc['observation_source_from_reference_source'],baseline.active_hands)
        committed_changes = committed_hand_changes(parent_source, motion, geometry)
        atomic_npz(np.savez_compressed, folder/'MOTION.npz',**motion);atomic_npz(np.savez_compressed, folder/'GEOMETRY.npz',**geometry)
        report=dict(reason=reason,gaussian_sigma_s=sigma_s,median_window_s=median_window_s,source_coordinate_offsets=offsets,
            changes=deltas,actual_parent_changes=committed_changes,raw_estimates_retained=str(baseline.manifest),
            actual_parent_bundle=str(parent_source.manifest),
            actual_parent_bundle_sha256=digest(parent_source.manifest),
            actual_parent_motion_sha256=digest(parent_source.motion_path),
            actual_parent_geometry_sha256=digest(parent_source.geometry_path),
            objects_and_clock_unchanged=np.array_equal(motion['object_transforms'],parent_source.motion['object_transforms']),
            **({'visual_correction':visual_proof} if visual_proof else {}),
            original_hand_GT_loaded=given_initial is not None,initial_hand_GT_only=given_initial is not None,
            post_initial_hand_GT_loaded=False,physics_or_evaluation_changed=False,estimated_not_GT=given_initial is None,
            program_edits=_edited['edits'] if _edited else None,
            multiview_reconstruction=dict(path=str(folder_input/'RECONSTRUCTION.json'),sha256=digest(folder_input/'RECONSTRUCTION.json'),coverage=multiview['coverage']) if _multiview else None,
            calibrated_projection_refit=projected['report'] if _projection else None)
        if checkpoints is not None and not parent_source.record.get('native_target_proposal'):
            from .reference_checkpoints import version
            from .reference_preview import read_prepared

            receipt = checkpoints.output/('preview_'+version(parent_source)[:16])/'PREVIEW.json'
            if receipt.is_file():
                read_prepared(parent_source, receipt)
                report['parent_native_preview'] = dict(path=str(receipt), sha256=digest(receipt))
        dump(folder/'CORRECTION.json',report)
        r=dict(base_desc,motion=str(folder/'MOTION.npz'),geometry=str(folder/'GEOMETRY.npz'))
        # A human-hand edit invalidates a target proposal bound to the former
        # arrays. Preserve its files/history, but do not silently consume it.
        r.pop('native_target_proposal',None)
        r['input_sha256']=dict(base_desc['input_sha256'])
        if local_visual:
            r['input_sha256'].update(parent_source.record['input_sha256'])
            r['input_sha256'][str(parent_source.manifest)] = digest(parent_source.manifest)
        if visual_proof:
            r['input_sha256'][visual_proof['receipt']] = visual_proof['sha256']
        if _projection:r['input_sha256'][str(projected['path'])]=digest(projected['path'])
        if _multiview:
            for path in [folder_input/n for n in ('RECONSTRUCTION.json','MOTION.npz','GEOMETRY.npz')]:
                r['input_sha256'][str(path)]=digest(path)
        for name in ('MOTION.npz','GEOMETRY.npz','CORRECTION.json'):r['input_sha256'][str(folder/name)]=digest(folder/name)
        r['reference_authority']=json.loads(json.dumps(base_desc.get('reference_authority',dict(fields={
            'human_reference':dict(origin='attributed_estimate',source_read_only=False),
            'object_reference':dict(origin='attributed_estimate',source_read_only=False)}))))
        r['reference_authority']['fields']['human_reference'].update(correction=str(folder/'CORRECTION.json'),correction_sha256=digest(folder/'CORRECTION.json'))
        r['reference_authority']['fields']['object_reference'].update(source=str(folder/'MOTION.npz'),sha256=digest(folder/'MOTION.npz'))
        if base_desc.get('estimated_only') is True:
            import shutil
            from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
            shutil.copyfile(baseline.context_path,folder/'CONTEXT.json')
            for key in ('motion','geometry'):r.pop(key,None)
            r['input_sha256'][str(folder/'CONTEXT.json')]=digest(folder/'CONTEXT.json')
            dump(folder/'BUNDLE.json',r)
            shutil.copytree(original_scene,folder/'scene',copy_function=copy_frozen_model_artifact)
            # Robot compatibility proposals belong to the previous hand input.
            # Reuse the unchanged geometry, not its stale target-hand fit.
            for name in ('ROBOT_REFERENCE.npz','ROBOT_REFERENCE.json','INITIAL_ROBOT_FIT.json'):
                (folder/'scene'/name).unlink(missing_ok=True)
            binding_path=folder/'scene/OBSERVED_SCENE_BINDING.json'
            binding=json.loads(binding_path.read_text());binding['source_bundle_sha256']=digest(folder/'BUNDLE.json')
            dump(binding_path,binding)
            revised=EstimatedSimSource(folder)
            revised.original_guidance_root=getattr(baseline,'original_guidance_root',None)
        else:
            dump(folder/'SOURCE_DESCRIPTOR.json',r)
            revised=bind_provided(dict(hand_ablation_preparation=str(folder/'SOURCE_DESCRIPTOR.json'),active_hands=baseline.active_hands),folder/'source',plan['manifest'])
        mount_target(revised)
        prepared=revised.prepare_parent(folder/'prepared')
        current.update(adapter=revised,parent=prepared,revision=n)
        return dict(revision=n,construction=report,inspection=check())
    offset_schema=obj(dict(hand=dict(enum=baseline.active_hands),source_times_s=dict(type='array',minItems=2,items=dict(type='number')),
        translations_source_m=dict(type='array',minItems=2,items=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')))))
    tools=[Tool('inspect_frames','Inspect original full-source RGB and any depth; attached next round.',source.inspect_frames,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=6,items=dict(type='integer')),reason=dict(type='string'))),dict(type='object')),
        Tool('inspect_hands','Read actual source-coordinate estimated joints and original object transforms at requested full-clock indices.',inspect_hands,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=8,items=dict(type='integer')))),dict(type='object')),
        Tool('construct_estimated_hands','Regularize estimated wrist translation with median/Gaussian source-time filters; translate all hand joints together without changing articulation. Optional full-clock source-coordinate residual anchors need original-image/calibration evidence. Always starts from raw visual hand estimates; no GT hand or object changes. Returns unchanged common audit.',lambda sigma_s,median_window_s,offsets,reason:construct(sigma_s,median_window_s,offsets,reason),
        obj(dict(sigma_s=dict(type='number',minimum=0,maximum=.15),median_window_s=dict(type='number',minimum=0,maximum=.15),
            offsets=dict(type='array',items=offset_schema),reason=dict(type='string',minLength=1))),dict(type='object'))]
    from .reference_relations import object_relative_window
    from .reference_coordinates import object_continuity
    continuity_args=obj(dict(interval_s=dict(type=['array','null'],items=dict(type='number'),minItems=2,maxItems=2)))
    continuity_args['required']=[]
    tools.append(Tool('inspect_reference_object_continuity','Locate the largest adjacent object translation and rotation changes with original frame numbers. When a native wrist jumps despite a smooth source wrist, compare this object motion and raw RGB before editing the hand.',
        lambda interval_s=None:object_continuity(current['adapter'],interval_s),continuity_args,dict(type='object')))
    tools.append(Tool('inspect_object_relative_hand',
        'Read all21 current human hand landmarks in the selected asset-local frame over a full window, plus interval-relative speeds. Use this to inspect sustained co-motion, approach/release and boundary discontinuities, not only event endpoints. Does not infer contact from an object origin, load GT, execute physics or alter arrays.',
        lambda hand,object_id,start,stop:object_relative_window(current['adapter'],hand,object_id,start,stop),
        obj(dict(hand=dict(enum=baseline.active_hands),object_id=dict(type='string'),start=dict(type='integer',minimum=0),stop=dict(type='integer',minimum=1))),dict(type='object')))
    if original_views:tools.extend([original_views.tool(),*original_views.extra_tools()])
    if plan.get('multiview_hand_observations'):
        from .multiview_hand_window import reconstruct as reconstruct_window
        tools.append(Tool('reconstruct_multiview_hand_window','Recompute selected original image instants from the already completed full WiLoR landmarks in two to four chosen measured cameras. Returns all21 joint anchors and root orientation in the CURRENT reference-source frame, with image residuals, ambiguity and missing records. Select views from observed visibility; no neural rerun, GT, snapping or automatic commit.',
            lambda indices,hand,camera_ids:reconstruct_window(current['adapter'],plan['multiview_hand_observations'],indices,hand,camera_ids),
            obj(dict(indices=dict(type='array',minItems=1,maxItems=8,items=dict(type='integer',minimum=0)),hand=dict(enum=baseline.active_hands),
                camera_ids=dict(type='array',minItems=2,maxItems=4,items=dict(type='string')))),dict(type='object')))
    from .reference_estimate import EstimateEvidence
    def current_image_paths(handles):
        return [(checkpoints.image_paths([h]) if h.startswith('reference_event_') else
            depth_evidence.paths([h]) if h.startswith('estimated_rgbd_') and depth_evidence else
            incoming_owner.paths([h]) if h.startswith('owner_evidence_') else
            original_views.paths([h]) if h.startswith('calibrated_video_') else source.broker_images([h]))[0] for h in handles]
    def checkpoint_images(seen):
        return [row for row in seen if row['image_handle'] not in incoming_owner.rows]

    def current_images_received(seen):
        incoming_owner.mark_received(seen)
        if checkpoints:checkpoints.mark_received(checkpoint_images(seen))
        if original_views:
            for row in seen:
                if row['image_handle'].startswith('owner_evidence_') and row.get('kind','').startswith('original_calibrated_') and row.get('calibration_binding_sha256'):
                    original_views.import_received(row,incoming_owner.paths([row['image_handle']])[0])
            original_views.mark_received(seen)
    def witnessed_model_receipts():
        for session in (session_output, prior_session):
            if session is not None:
                yield from sorted(Path(session).glob('round_*/model/RECEIVED_IMAGES.json'),reverse=True)
    estimate_note=EstimateEvidence(current,output/'ESTIMATE_EVIDENCE.json',estimated_objects=base_desc.get('estimated_only') is True,
        image_paths=current_image_paths,witness_receipts=witnessed_model_receipts)

    image_delivery = None
    def bind_estimate_images(delivery):
        nonlocal image_delivery
        image_delivery = delivery
        estimate_note.image_paths = delivery.paths

    local_visual = mounted_target is not None and mutable_estimates(base_desc)
    if local_visual:
        # Keep the same operation and the original required arguments. A visual
        # residual is optional and never advertised for measured objects.
        xyz = dict(type='array', items=dict(type='number'), minItems=3, maxItems=3)
        edit = obj(dict(object_id=dict(type='string'), motion_row=dict(type='integer',minimum=1),
                        translation_m=xyz, rotation_vector_rad=xyz))
        index = next(i for i,t in enumerate(tools) if t.name=='construct_estimated_hands')
        previous = tools[index]
        previous.arguments['properties']['visual_correction'] = obj(dict(
            image_handles=dict(type='array',items=dict(type='string'),minItems=1),
            residuals=dict(type='array',items=edit,minItems=1)))
        def apply(sigma_s, median_window_s, offsets, reason, visual_correction=None):
            return construct(sigma_s, median_window_s, offsets, reason, visual_correction=visual_correction)
        tools[index] = Tool(previous.name,
            'Update the current hand estimate. To correct an observed object tracking error, include '
            'visual_correction with received original frames and calibrated source-frame residuals at '
            'zero-based motion rows. Use zero smoothing and empty offsets to retain the hand exactly. '
            'Keep the initial state and all measured tracks fixed. Corrections remain estimates.',
            apply, previous.arguments, previous.returns)

    states = ['working', 'ready']
    if allow_estimate_revision:
        tools.append(estimate_note.tool())
        states.append('estimate_correction')
    contract_fields=dict(state=dict(enum=states),reason=dict(type='string',minLength=1))
    if checkpoints:
        tools.append(Tool('record_reference_observation',
            'Record what received images establish about the named pose, contact or original intent. '
            'Cite the visible cue and choose pass, revise or uncertain. Give the next action; for a '
            'supplementary view state what remains unknown and what camera change would resolve it. '
            'May be batched with the next observation or edit. This finding does not certify the event.',
            checkpoints.record_observation,obj(dict(event_id=dict(type='string'),
                image_handles=dict(type='array',minItems=1,items=dict(type='string')),
                verdict=dict(enum=['pass','revise','uncertain']),
                observed_relation=dict(type='string',minLength=1),
                next_action=dict(type='string',minLength=1))),dict(type='object')))
        tools.append(Tool('declare_reference_contact_objective',
            'AFTER a current coarse scene and full-clock hand/object trajectory have been built and inspected, state a falsifiable hypothesis for a remaining suspect interaction: which fingers/palm controls or supports which object patch, support mode, necessary evidence, and what refutes it. Refine progressively, not at raw-video entry. This directs targeted camera/data queries; it is not verification or a force claim.',
            checkpoints.declare_contact_objective,obj(dict(event_id=dict(type='string'),
                support_mode=dict(enum=['hand_held','environment_supported','transfer','free_motion']),
                expected_contacts=dict(type='array',items=obj(dict(hand=dict(enum=baseline.active_hands),object_id=dict(type='string'),
                    actor=dict(enum=['thumb','index','middle','ring','pinky','palm']),object_part=dict(type='string'),
                    role=dict(enum=['oppose','support','stabilize','guide','release','uninvolved'])))),
                question=dict(type='string'),falsified_if=dict(type='string'),reason_from_source=dict(type='string'),
                evidence_needed=dict(type='array',minItems=1,items=dict(enum=['original_multiview','named_patch_geometry','material_point_velocity','penetration','support_geometry','native_reobservation'])))),dict(type='object')))
        tools.append(Tool('inspect_reference_contact_motion',
            'Read actual native complete-motion data for all five separate fingers plus palm against an observed object phase: signed penetration/separation, support geometry, actor changes and fixed-material relative velocities including object angular motion. Cached by current revision. This is numerical evidence to compare with raw images, never grasp acceptance.',
            checkpoints.inspect_contact_motion,obj(dict(event_id=dict(type='string'),hand=dict(enum=baseline.active_hands),object_id=dict(type='string'))),dict(type='object')))
        tools.append(Tool('inspect_reference_contact_views',
            'Obtain a current-version target-hand contact image to resolve a specific remaining visibility gap. Record the previous view reading and why this angle, scale or time can settle the gap. Names come from the observed event contact pairs. Change azimuth, elevation or scale as needed; the real image attaches on the next model request.',
            checkpoints.inspect_contact_views,obj(dict(event_id=dict(type='string'),time_s=dict(type='number'),
                distance_scale=dict(type='number',minimum=.5,maximum=2),
                azimuths=dict(type='array',minItems=1,maxItems=12,items=dict(type='number')),
                elevations=dict(type='array',minItems=1,maxItems=4,items=dict(type='number',minimum=-80,maximum=80)))),dict(type='object')))
        tools.append(Tool('reference_checkpoint_inventory',
            'Read the actual current interaction plan, missing/stale observations, witnessed images, target-hand flags and remaining observation budget. Use before repeating history searches or redefining a valid plan. This neither observes new frames nor accepts a reference.',
            checkpoints.inventory,obj({}),dict(type='object')))
        event_schema=obj(dict(event_id=dict(type='string'),phase=dict(enum=['initial','approach','contact','motion','handoff','release','final']),
            source_event_ids=dict(type='array',items=dict(type='string')),
            object_ids=dict(type='array',items=dict(type='string')),hands=dict(type='array',minItems=1,items=dict(enum=baseline.active_hands)),
            contact_pairs=dict(type='array',items=obj(dict(hand=dict(enum=baseline.active_hands),object_id=dict(type='string'),
                hand_geometries=dict(type='array',minItems=1,items=dict(type='string')),
                object_region=obj(dict(description=dict(type='string',minLength=1),point_object_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),
                    radius_m=dict(type='number',exclusiveMinimum=0))),
                expectation=dict(enum=['touch_at_event','hold_through_event'])))),
            times_s=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),reason=dict(type='string',minLength=1)))
        event_schema['properties']['contact_pairs']['items']['properties']['anatomy_adaptation'] = dict(
            type='string', minLength=1, description='If the native hand uses a different segment, explain how the observed material relation is preserved.')
        event_schema['properties']['contact_pairs']['items']['properties']['surface_adaptations'] = dict(
            type='array', description='Map an observed original surface to the exact current geometry that substitutes for it.',
            items=obj(dict(source_frame=dict(type='integer',minimum=0), source_actor=dict(type='string'),
                           source_link=dict(type='string'), native_geometry=dict(type='string'),
                           reason=dict(type='string',minLength=1))))
        tools.append(Tool('define_reference_interactions',
            'From actual source observations, define the task-relevant objects, both hand roles and all interaction windows. Include initial/contact/final and observed transport, release, support or handoff events; do not invent absent phases. This inventory determines the complete checkpoint coverage, not fixed object categories or task IDs.',
            checkpoints.define,obj(dict(object_roles=dict(type='array',items=obj(dict(object_id=dict(type='string'),role=dict(enum=['interaction','uninvolved']),reason=dict(type='string',minLength=1)))),
                interactions=dict(type='array',minItems=3,items=event_schema))),dict(type='object')))
        contract_fields['findings']=dict(type='array',items=obj(dict(event_id=dict(type='string'),
            verdict=dict(enum=['pass','revise','uncertain']),reason=dict(type='string',minLength=1))))
        tools.append(Tool('inspect_reference_event',
            'Pass times_s=null to reuse the registered source times. Native elevation_above_horizon_deg is positive above the target, negative below it. Compare calibrated source views, estimated hand overlays and three native kinematic views before/during/after a named interaction. State the exact question, pass condition and corrective action. Receive new images in a later model request before judging.',
            checkpoints.inspect,obj(dict(event_id=dict(type='string'),
                times_s=dict(anyOf=[dict(type='null'),dict(type='array',minItems=3,maxItems=3,
                                                         items=dict(type='number'))]),
                contact_focus=dict(anyOf=[dict(type='null'),obj(dict(hand=dict(enum=baseline.active_hands),object_id=dict(type='string'),
                    part_description=dict(type='string',minLength=1),point_object_m=dict(type='array',minItems=3,maxItems=3,items=dict(type='number')),
                    radius_m=dict(type='number',minimum=.005,maximum=.5)))]),
                viewpoints=dict(anyOf=[dict(type='null'),dict(type='array',minItems=1,maxItems=4,items=obj(dict(
                    azimuth_deg=dict(type='number'),elevation_above_horizon_deg=dict(type='number',minimum=-85,maximum=85))))]),
                question=dict(type='string',minLength=1),pass_if=dict(type='string',minLength=1),on_fail=dict(type='string',minLength=1))),dict(type='object')))
        tools.append(Tool('recheck_reference_event',
            'Render and measure the current reference using your retained event question, source times, contact focus and views. Use only when the previous observation recipe still suits the question. Receive and judge the current images. Use inspect_reference_event or the adaptive view tool when you need new angles or a different question.',
            checkpoints.recheck,obj(dict(event_id=dict(type='string'))),dict(type='object')))
    if plan.get('multiview_hand_reconstruction'):
        tools.append(Tool('construct_multiview_hands',
            'Use the full-source calibrated multi-camera WiLoR reconstruction of all 21 hand joints and MANO roots. Reuses actual image landmarks, robust triangulation and explicit gap records; never original hand GT, floor shifting or object contact snapping. Optional temporal regularization then the same full reference checks apply.',
            lambda sigma_s,median_window_s,reason:construct(sigma_s,median_window_s,[],reason,_multiview=True),
            obj(dict(sigma_s=dict(type='number',minimum=0,maximum=.15),median_window_s=dict(type='number',minimum=0,maximum=.15),reason=dict(type='string',minLength=1))),dict(type='object')))
    contract=obj(contract_fields)
    if prior_session:
        prior_state=json.loads((Path(prior_session)/'SESSION.json').read_text())
        def previous_reference_history(round_index, offset, limit):
            rows=prior_state['rounds']
            if not 0<=round_index<len(rows) or offset<0 or not 1<=limit<=12000:raise ToolFeedbackError('Invalid bounded history query')
            text=json.dumps(rows[round_index],ensure_ascii=False)
            return dict(value=text[offset:offset+limit],next_offset=offset+limit if offset+limit<len(text) else None)
        tools.append(Tool('read_previous_reference_history','Read original stage answers and real tool feedback by bounded JSON text pages; never rerun original programs.',previous_reference_history,
            obj(dict(round_index=dict(type='integer',minimum=0),offset=dict(type='integer',minimum=0),limit=dict(type='integer',minimum=1,maximum=12000))),dict(type='object')))
    if projection_repair:
        tools.append(Tool('construct_projected_hands',
            'Refit only estimated wrist translation to the existing WiLoR image landmarks with the actual camera intrinsics and fixed metric hand shape/articulation. Robust perspective least squares removes the unreliable MoGe translation prior, without GT hands, object targets or contact snapping. Then apply the chosen bounded temporal filter. Inspect actual reprojection and unchanged reference diagnostics.',
            lambda sigma_s,median_window_s,reason:construct(sigma_s,median_window_s,[],reason,_projection=True),
            obj(dict(sigma_s=dict(type='number',minimum=0,maximum=.15),median_window_s=dict(type='number',minimum=0,maximum=.15),reason=dict(type='string',minLength=1))),dict(type='object')))
    restored_feedback=None
    if grounding:
        from .reference_hand_edits import HandEdits
        editor=HandEdits(current,lambda state,reason:construct(0.,0.,[],reason,_edited=state))
        tools.extend(editor.tools())
        if checkpoints:
            from .native_contact_repair import tools as native_contact_tools
            tools.extend(native_contact_tools(current,editor,checkpoints,output))
    entries=[]
    if experience:
        from .experience import retrieve,procedure_tool
        entries=retrieve(experience,'reference',output,development=development)
        procedure=procedure_tool(entries,dict(duration_s=duration,source_frames=len(clock),active_hands=baseline.active_hands),
            tools,output/'experience_calls',wall_s=program_wall_s)
        if procedure:tools.append(procedure)
    if resuming and not retained_preview_extension and receipt_repair_package is None:
        # Reexecute only the first failed constructor with its exact original
        # model arguments after fixing the host field lookup. Completed tools
        # and substantive model answers are never repeated.
        for trace in sorted((output/'session').glob('round_*/program/TOOL_TRACE.json')):
            calls=json.loads(trace.read_text())
            failed=next((c for c in calls if c['name']=='construct_estimated_hands' and c['feedback'].get('ok') is False),None)
            if failed:
                restored_feedback=construct(*failed['args'],**failed['kwargs'])
                dump(output/'FAILED_TOOL_REEXECUTION.json',dict(original_tool_trace=str(trace),original_sha256=digest(trace),
                    exact_arguments=failed['kwargs'],actual_new_feedback=restored_feedback,
                    completed_tools_replayed=False,original_answers_redrawn=False))
                break

    if depth_evidence:tools.extend(depth_evidence.tools())

    def accept(value,seen):
        if allow_estimate_revision and value['state']=='estimate_correction':return estimate_note.verify(seen)
        checkpoint_decision=checkpoints.assess(value['findings'],checkpoint_images(seen)) if checkpoints else (True,'')
        if value['state']!='ready':
            clearance = checkpoints.current_clearance() if checkpoints else None
            peak = (clearance or {}).get('palm_acceleration', {})
            continuity = ''
            if peak.get('acceleration_mps2', 0)>60:
                continuity = (
                    f" {peak['hand']} palm peak {peak['acceleration_mps2']:.1f} m/s² at "
                    f"{peak['source_time_s']:.3f}s. Use inspect_native_motion for the same-clock source wrist. "
                    "Keep peaks supported by the original RGB motion and timing. "
                    "If the native motion diverges, use inspect_reference_object_continuity before changing the hand. "
                    "The peak can guide that diagnosis but does not prevent handoff."
                )
            if clearance and clearance.get('first'):
                first = clearance['first']
                left, right = first['pair']
                return False, (
                    f"Current full-clock clearance first fails at {first['start_time_s']:.3f}–"
                    f"{first['end_time_s']:.3f}s for {left} against {right} "
                    f"({first['minimum_signed_distance_m'] * 1000:.1f} mm signed gap, "
                    f"{clearance['invalid_frame_count']} invalid frames overall). "
                    "Use the current raw views and actual collision witnesses to identify the responsible "
                    "scene, object, or hand layer. Make one material change, then check this interval and "
                    "the source interaction together. Retain completed observations and check later failures after this one."
                    + continuity
                )
            return False,'Inspect actual feedback before revising the responsible estimate.' + continuity
        report=check()
        if not report['reference_trusted']:return False,'Same frozen reference diagnostics still require correction: '+str(report['reasons'])
        if not checkpoint_decision[0]:return checkpoint_decision
        if checkpoints and operation:
            events = checkpoints.plan['interactions']
            required=[phase['id'] for phase in operation.phases.values() if phase.get('acceptance_checks')]
            if required:
                try:
                    operation_tasks['book'].require_source_reads(required)
                except ValueError as error:
                    return False,str(error)
            source_clock = np.asarray(operation.clock)
            reviewed_frames = {int(np.argmin(abs(source_clock-time))) for event in events.values()
                               for time in event['times_s']}
            if missing := sorted(set(terminal)-reviewed_frames):
                return False, f'Inspect the final source phase at frames {missing} on the current target-hand version.'
            from .source_hand_state import index_measured_contacts, key_contact_requirements, missing_kinematic_contacts
            from .native_instance_identity import contact_instances, retained_assignments, tracking_binding
            from .image_delivery import verify_received_images

            grasp_phases = [phase for phase in operation.phases.values()
                            if phase.get('grasp_relationships') or phase.get('key_hand_states')]
            actual_ids = set(map(str, current['adapter'].sample()['object_ids'])) if grasp_phases else set()
            bindings_root = output/'instance_assignments'
            using_bindings = bool(grasp_phases) and bindings_root.is_dir()
            seen_frames = set()
            receipts = iter(witnessed_model_receipts())
            tracking_sha = None
            if using_bindings:
                model_sha = digest(Path(operation_current()['prepared'])/'model.mjb')
                original_by_sha = {row['image_sha256']:row for row in source.image_records()}
                if base_desc.get('estimated_only') is True:
                    tracking_sha = tracking_binding(current['adapter'].manifest)
            detail = []
            hand_diagnostics = []
            for phase in grasp_phases:
                rows = retained_assignments(bindings_root, operation.binding['sha256'], model_sha,
                                            phase['id'], tracking_sha) if using_bindings else []
                frames = {frame for row in rows for frame in row['evidence_frames']}
                if not frames <= seen_frames:
                    for path in receipts:
                        for image in verify_received_images(path):
                            original = original_by_sha.get(image.get('image_sha256'))
                            if original:
                                seen_frames.update(original['frame_indices'] if 'frame_indices' in original
                                                   else [original['frame_index']])
                        if frames <= seen_frames:
                            break
                try:
                    for need in key_contact_requirements(phase):
                        targets = contact_instances(need['entity_id'], need['hand'], actual_ids, rows, seen_frames)
                        detail.append(dict(need,instance_ids=sorted(targets)))
                    lo,hi=source_clock[[phase['start'],phase['end']]]
                    for grasp in phase.get('grasp_relationships',()):
                        if not any(part['contact']['authority']=='observed' for part in grasp['surfaces']):
                            continue
                        targets = contact_instances(grasp['entity_id'], grasp['hand'], actual_ids, rows, seen_frames)
                        checked = {pair['object_id'] for event in events.values() if lo<=event['times_s'][1]<=hi
                                   for pair in event.get('contact_pairs',()) if pair['hand']==grasp['hand']}
                        if missing_targets := sorted(targets-checked):
                            hand_diagnostics.append(dict(phase=phase['id'], hand=grasp['hand'],
                                source_entity=grasp['entity_id'], unobserved_instances=missing_targets))
                except ValueError as error:
                    return False, f'{phase["id"]}: {error}'
            if detail:
                import mujoco
                from agent_retarget.retarget.operation_contacts import geometry_roles

                path = Path(operation_current()['prepared']) / 'model.mjb'
                model = mujoco.MjModel.from_binary_path(str(path))
                geoms = {row['geom']: row for row in geometry_roles(model, []).values()}
                events_by_frame = {}
                for name, event in events.items():
                    evidence = json.loads(Path(checkpoints.events[name]['evidence']).read_text())
                    index_measured_contacts(events_by_frame, event, evidence)
                if missing := missing_kinematic_contacts(detail, events_by_frame, geoms):
                    hand_diagnostics.append(dict(unmatched_source_anatomy=missing))
            if grasp_phases:
                dump(output/'KINEMATIC_GRIP_DIAGNOSTICS.json', dict(observations=hand_diagnostics,
                    purpose='Qualitative hand evidence for interpreting the object action.'))
            observations = operation_tasks['contact_observations']
            batches = {}
            for name,event in events.items():
                if not event.get('contact_pairs'):
                    continue
                current_batches = list(observations.batches(name, interval=event['times_s'][::2]))
                selected = next((batch for batch in current_batches if batch['batch_ready_for_reasoning']),None)
                if selected is None:
                    missing = {batch['objective_id']:dict(counts=batch['missing_by_scale_group'],
                               opposite=batch.get('missing_opposite_views',[])) for batch in current_batches}
                    return False, f'Checkpoint {name} needs a same-version three-groups-of-five contact batch. Missing by objective and scale: {missing}. Assess received views and refill only missing groups.'
                batches[name] = selected
            if batches:
                dump(output/'KINEMATIC_CONTACT_OBSERVATIONS.json',batches)
        return True,'Complete estimated hand reference checked; original objects/model/clock preserved. Native dynamics performs physical execution and independent replay.'
    continuation={}
    session_output=output/'session'
    if resuming and not retained_preview_extension and receipt_repair_package is None:
        prior=output/'session';state=json.loads((prior/'SESSION.json').read_text())
        if state['status']!='infrastructure_or_transport_error':
            raise ToolFeedbackError('Only a terminated transport failure can resume the retained hand-reference stage')
        from .session import implementation_files,implementation_identity
        original_package=Path(__import__('os').environ['DEX_HAND_ORIGINAL_PACKAGE'])
        old=implementation_files(original_package);new=implementation_files()
        restore=output/'STATE_RESTORATION.json'
        dump(restore,dict(completed_tools_replayed=False,original_answers_redrawn=False,
            input_sha256={str(p):digest(p) for p in [baseline.manifest,baseline.motion_path,baseline.geometry_path]},
            reason='Failed partial construction outputs retained; no successful revision was delivered. Source images and all model answers restored.'))
        authorization=output/'ENGINEERING_CONTINUATION.json'
        dump(authorization,dict(kind='host_engineering_continuation',prior_session=str(prior),prior_session_sha256=digest(prior/'SESSION.json'),
            original_package=str(original_package),new_package_source_sha256=implementation_identity(),
            allowed_changed_files=sorted(k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)),
            scientific_input_sha256={str(baseline.manifest):digest(baseline.manifest)},
            state_restoration=dict(path=str(restore),sha256=digest(restore))))
        continuation=dict(continuation_from=prior,continuation_evidence=authorization)
        session_output=output/'session_continued'
    from .reference_acceptance import agent_contract,STANDARD
    from .reference_interruption import run_retaining
    if carry:
        from .hand_allocation import request_guard
        continuation.update(before_model_call=request_guard(carry,session_output),
            max_transport_retries=carry['remaining_transport_allowance'],
            role_transport_allowance=carry['remaining_transport_allowance'])
    if retained_preview_extension:
        transport=json.loads((session_output/'TRANSPORT_POLICY.json').read_text())
        continuation.update(resume=True,
            resume_source_package=retained_preview_extension['original_package'],
            resume_extra_rounds=retained_preview_extension['additional_rounds'],
            resume_reference_preview=True,
            resume_after_tool_runtime_repair=retained_preview_extension.get('worker_repaired',False),
            before_model_call=None,
            max_transport_retries=transport['maximum_extra_requests_per_logical_round'],
            role_transport_allowance=transport.get('role_extra_limit',0))
    if receipt_repair_package is not None:
        transport = json.loads((session_output / 'TRANSPORT_POLICY.json').read_text())
        continuation.update(resume=True, resume_source_package=receipt_repair_package,
                            max_transport_retries=transport['maximum_extra_requests_per_logical_round'],
                            role_transport_allowance=transport.get('role_extra_limit', 0))
    from .operation_task import make_session_hooks

    def current_native_preview(source):
        from .reference_checkpoints import version

        return checkpoints.output / ('preview_' + version(source)[:16])

    def prepare_operation_preview():
        from .reference_preview import prepare

        source = current['adapter']
        preview = current_native_preview(source)
        if (preview / 'PREVIEW.json').is_file():
            return False
        prepare(source, preview)
        return True

    def operation_current():
        from agent_retarget.scene_init.source import world_from_source

        source=current['adapter'];parent=Path(current['parent'])
        if checkpoints is not None:
            report=current_native_preview(source)/'PREVIEW.json'
            if report.is_file(): parent=Path(json.loads(report.read_text())['prepared'])
        interactions=checkpoints.plan['interactions'] if checkpoints is not None and checkpoints.plan else {}
        reference_version = version(source) if checkpoints is not None else digest(source.motion_path)+':'+digest(source.geometry_path)
        return dict(reference_version=reference_version,prepared=str(parent),
                    world_from_source=world_from_source(source.motion).tolist(),
                    checkpoint_source_events={name:row['source_event_ids'] for name,row in interactions.items()
                                              if row.get('source_event_ids')})
    operation=None
    terminal=()
    source_context={}
    initialization = json.loads((Path(parent)/'INITIALIZATION.json').read_text())
    if initialization.get('parked_hands_are_not_action_targets') or initialization.get('object_motion'):
        tracked = set(map(str, adapter.motion['object_ids']))
        source_context['pre_dynamics_initialization'] = dict(
            settling_s=initialization.get('settling_s'),
            tracked_motion={identity: measurements for identity, measurements
                            in initialization.get('object_motion', {}).items() if identity in tracked},
            next='Compare this displacement with the actual first source images before editing joints. '
                 'When the video begins with the item already in the hand, declare the supported initial relation '
                 'and use diagnose_current_reference to compare the witnessed source-held start. '
                 'Check initial seating instead for items supported by the environment.')
    if plan.get('previous_execution_evidence'):
        source_context['previous_execution_evidence'] = plan['previous_execution_evidence']
    if clearance_handoff:
        source_context['initial_clearance_handoff'] = clearance_handoff['summary']
        source_context['clearance_priority'] = (
            'Use the initial clearance handoff to find the earliest blocking interval. '
            'Check the original RGB placement and acting-hand relation at that interval. '
            'Fix hand clearance on the current reference. Correct estimates only where the original observations permit. '
            'Use the latest full-clock clearance and preserve source coordination. '
            'The normal checkpoint, image, and end-to-end gates determine delivery.'
        )
    if asset := plan.get('asset_registration_followup'):
        path = Path(asset['path'])
        if (digest(path) != asset['sha256'] or asset != baseline.record.get('estimated_asset_rebind')):
            raise ToolFeedbackError('Use the measured asset registration for this reference')
        candidate = json.loads(path.read_text())
        same_motion = candidate['changed_motion']['sha256'] == digest(baseline.motion_path)
        source_context['estimated_asset_followup'] = dict(
            object_id=candidate['object_id'], geometry_source=candidate['reviewed_hypothesis'],
            estimated_support_clearance_m=candidate['fitted_s02_clearance_m'] if same_motion else None,
            pose_bound_measurement_current=same_motion,
            current_pose_check=('Recompute clearance and compare the edited pose with current RGB evidence.'
                                if not same_motion else None),
            review_priority=candidate['remaining_review'], physical_acceptance=False)
    fixed_assembly=adapter.record.get('prelude_scene_assembly')
    if fixed_assembly:
        from .native_motion_evidence import inventory

        scene_inventory=inventory(adapter)
        source_context['fixed_scene_entities']=scene_inventory['fixed_scene_entities']
        source_context['passive_scene_entities']=scene_inventory['passive_scene_entities']
    if plan.get('source_task_card'):
        from .prelude_semantic_handoff import SourceOperation
        from .terminal_evidence import terminal_frames

        operation=SourceOperation(plan['source_task_card'],plan['manifest'])
        terminal=terminal_frames(operation.overview()['phases'],len(operation.clock))
        source_context.update(source_operation=operation.overview(),required_terminal_frames=list(terminal),source_operation_use=(
            'Read each applicable node before choosing source posture, approach, and contact checks. '
            'Bind each checkpoint to its source node. Read the anatomical grasp relationships for every acting '
            'or maintaining hand. Compare matching source, palm direction and actual finger material surfaces. '
            'Include the final-phase anchors in your checkpoint times. '
            'For checkpoints naming contact pairs, request and assess the three-scale contact images using the checkpoint event ID. '
            'Keep the original timeline.'))
    operation_tasks=make_session_hooks(plan['manifest'],source.context(),output/'operation_task',source.image_records,
        current_provider=operation_current,source_adapter=lambda: current['adapter'],upstream=semantic.get('operation_task'),reviewed_operation=operation,
        prepare_current=prepare_operation_preview if checkpoints is not None else None,
        mutation_tools={'construct_estimated_hands','construct_multiview_hands','construct_projected_hands',
                        'commit_hand_revision','refine_observed_native_hold','refine_native_observed_mapping',
                        'repair_native_initial_boundary','preserve_previous_native_hand','refine_native_wrist_continuity'})
    if operation:
        tools.extend(operation.tools(('kinematics',),inspect=source.inspect_frames,
                                     on_read=operation_tasks['book'].record_source_read))
    if operation and checkpoints is not None:
        def diagnose_current_reference(reference_version, phase_ids, held_start_object_ids=(), replay_checks=()):
            from .reference_checkpoints import version, witnessed_source_holds
            from .reference_preview import prepare
            from agent_retarget.retarget.reference_execution import diagnose_preview
            from .contact_iteration import inspect_execution

            operation_tasks['book'].require_source_reads(phase_ids)
            adapter = current['adapter']
            if reference_version != version(adapter):
                raise ToolFeedbackError('Use the current reference version from reference_checkpoint_inventory')
            if held_start_object_ids:
                if adapter.record.get('given_original_initialization') or adapter.record.get('given_initial_state'):
                    raise ToolFeedbackError('The supplied source initialization is immutable')
                witnessed_source_holds(checkpoints.plan, checkpoints.events, checkpoints.witnessed,
                    reference_version, allowed_phases=phase_ids, requested_objects=held_start_object_ids)
            folder = checkpoints.output/('preview_'+reference_version[:16])
            selected = {row['id']: row for row in operation.overview()['phases'] if row['id'] in phase_ids}
            tracked = set(map(str, adapter.motion['object_ids']))
            if any(check['phase_id'] not in selected or check['side'] not in adapter.active_hands
                   or check['object_id'] not in tracked for check in replay_checks):
                raise ToolFeedbackError('Use an explicitly read phase, tracked object and active hand for a replay check.')
            prepared = prepare(adapter, folder)
            result = diagnose_preview(folder/'PREVIEW.json', plan['protocol'],
                                      output/'direct_native_diagnostics', active_hands=adapter.active_hands,
                                      held_start_object_ids=held_start_object_ids)
            measured = []
            if replay_checks and result['independently_replayed'] and result['full_source_coverage']:
                execution = Path(result['execution_receipt']).parent
                effective_prepared = execution.parent/'prepared' if held_start_object_ids else prepared
                state = dict(prepared=str(effective_prepared), execution=str(execution))
                for check in replay_checks:
                    interval = selected[check['phase_id']]['time_s']
                    try:
                        reading = inspect_execution(state, check['object_id'], check['side'], interval,
                            compare_hand_object_geometry=check.get('compare_hand_object_geometry', False))
                    except ValueError as exc:
                        raise ToolFeedbackError(str(exc)) from exc
                    measured.append(dict(check, source_interval_s=interval, samples=reading['samples'],
                        palm_tracking_peak=reading['palm_tracking_peak'], measurements=reading['measurements'],
                        minimum_geometry_gaps=reading.get('minimum_geometry_gaps'),
                        same_time_geometry_gaps=reading.get('same_time_geometry_gaps')))
            return dict(reference_version=reference_version, phase_ids=phase_ids,
                        measured_replay_checks=measured,
                        **{key:value for key,value in result.items()
                           if key not in ('binding','preview','execution_receipt')})

        diagnostic_arguments = obj(dict(reference_version=dict(type='string'),
            phase_ids=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string')),
            held_start_object_ids=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string')),
            replay_checks=dict(type='array',minItems=1,maxItems=6,uniqueItems=True,items=dict(type='object',
                properties=dict(phase_id=dict(type='string'),object_id=dict(type='string'),
                                side=dict(enum=['left','right']),compare_hand_object_geometry=dict(type='boolean')),
                required=['phase_id','object_id','side'], additionalProperties=False))))
        diagnostic_arguments['required'].remove('held_start_object_ids')
        diagnostic_arguments['required'].remove('replay_checks')
        tools.append(Tool('diagnose_current_reference',
            'Run one independent physical diagnostic for the current native preview and zero extra model calls. '
            'First read the source overview and the phase IDs you intend to diagnose. A numerical kinematic '
            'flag such as peak acceleration does not bar diagnostic execution. Physical and source-task '
            'acceptance remain separate. For a witnessed initially hand-held object only, held_start_object_ids '
            'tests the archived source first pose and velocity before parked-hand settling. Matching physical '
            'inputs reuse the prior result. Optional replay_checks [{phase_id,object_id,side}] returns actual '
            'contact samples, work-surface and hand support, lift, and wrist tracking on the selected source phases. '
            'For a rigid free object, set compare_hand_object_geometry to compare actual and reference gaps, '
            'including reference hand against the actual object, to localize a missed acquisition.',
            diagnose_current_reference,diagnostic_arguments,dict(type='object')))
    if original_views:
        source_review_hint = 'Use inspect_original_detail for a chosen measured camera and raw crop.'
    elif operation:
        source_review_hint = ('Use inspect_source_operation_frames with the affected phase and source frame indices '
                              'to see independent original RGB.')
    else:
        source_review_hint = 'Use inspect_frames for independent original images.'
    if checkpoints is not None:
        source_review_hint += ' Use inspect_reference_event for current native detail.'
    if operation and checkpoints is not None:
        from .native_instance_identity import instance_tool
        tools.append(instance_tool(operation, lambda: operation_current()['prepared'],
                                   lambda: current['adapter'].manifest if base_desc.get('estimated_only') is True else None,
                                   bindings_root=output/'instance_assignments'))

    from .case_workbench import compiled_inputs
    def case_inputs():
        if checkpoints is not None:
            prepare_operation_preview()
        values=compiled_inputs(current['adapter'],prepared=operation_current()['prepared'])
        if checkpoints is not None:
            values['fk_preview.json'] = current_native_preview(current['adapter'])/'PREVIEW.json'
            values['fk_checkpoints.json'] = checkpoints.output/'CHECKPOINTS.json'
        if operation:
            values['task_card.json']=operation.binding['path']
        return values

    def refinement_recovery():
        state = operation_current()
        live = dict(reference_version=state['reference_version'], revision=current['revision'])
        if checkpoints is not None:
            live['checkpoint_work'] = checkpoints.pending_work(state['reference_version'])
        if current['revision'] == 0 and (alignment := initial.get('initial_source_alignment')):
            rows = sorted(alignment.get('objects', []), key=lambda row: row['position_error_m'], reverse=True)
            live['initial_alignment'] = [
                {k: row[k] for k in ('object_id','source_time_s','position_error_m','rotation_error_rad')
                 if k in row} for row in rows[:3]]
        return live

    session_result=run_retaining(run,operation_tasks=operation_tasks,current=current,work=output,stage='reference',context=dict(source.context(),input_condition=getattr(adapter,'input_condition','estimated_RGBD'),
        engineering_acceptance=agent_contract(),source_observed_events=observed_events,**source_context,
        engineering_last_mile_context=plan.get('engineering_last_mile_context'),
        given_initial_state=given_initial,
        given_native_environment_policy=('Supplied original static geometry may contain collision/support proxies. Visual silhouette mismatch alone does not require replacing this read-only environment. Check actual functional support, part contact, clearance and the unchanged physical/kinematic criteria; report genuine impossibility without claiming success. Correct observed later hand/object estimates rather than demanding photographic identity of given supports.' if base_desc.get('given_original_initialization') else None),
        initial_state_policy='When given, source t=0 hand/object geometry is an immutable input anchor; later trajectories are estimates and must be reconstructed/reviewed against RGB. The selected robot hand is an embodiment-specific fit, not an identical human-hand configuration.',
        owner_correction_handoff=({k:v for k,v in owner_handoff.items() if k!='evidence_packet'} if owner_handoff else None),
        original_object_reference_read_only=base_desc.get('estimated_only') is not True,hand_estimates_not_GT=given_initial is None,
        given_initial_hand_GT=given_initial is not None,hand_motion_after_initial_estimated=True,initial_diagnostic=initial,
        full_source_motion_frames=len(clock),duration_s=duration,active_hands=baseline.active_hands,
        object_ids=list(map(str,baseline.sample()['object_ids'])),
        semantic_observation=semantic['value'],object_to_visual_handle=object_handles,
        construction_continuation=(dict(original_rounds=len(prior_state['rounds']),remaining_rounds=carry['remaining_rounds'],
            current_reference_includes_restored_staged_edits=True,old_answers_and_costs_retained=True,
            instruction='Inspect this current reference. Read previous reference history procedurally; do not reconstruct the same completed edits. All old-version event judgements must be repeated on the current version.') if carry else None),
        reusable_procedures=[{k:e[k] for k in ('name','conditions','explanation','dependencies')} for e in entries],
        hand_repair_capabilities='Write code using read_hand_window/write_hand_window/commit_hand_revision. Compute from current geometry; preserve anatomy, smooth full-clock boundaries and retain object/clock. Native palm rotations follow edited palm orientation. Re-measure and inspect the new revision; mutation is not acceptance.' if grounding else None,
        reference_event_grounding=dict(required=grounding,
            method='Inspect initial state, approach, acquisition, sustained hand-object motion, release/support and withdrawal; name events from observed video. Each question binds original multi-camera before/during/after frames, current target-hand kinematic preview, measured distances, pass_if and on_fail. Resolve uncertain or failed checkpoints, revise only estimates, then re-inspect the new version. A tool returning is not a visual judgement.',
            multiview_reconstruction_available=bool(plan.get('multiview_hand_reconstruction'))),
        projection_repair=dict(available=projection_repair,prior_session=str(prior_session) if prior_session else None,prior_rounds=len(prior_state['rounds']) if prior_session else 0,prior_last_explanations=[r.get('explanation','') for r in prior_state['rounds'][-3:]] if prior_session else [],reason='MoGe fused wrist translation has large reprojection/depth residuals. Reuse calibrated perspective geometry and original WiLoR articulation; compare actual residuals. New bounded reference repair, not exact transport replay.') if projection_repair else None,
        public_observation=semantic['value'],coordinate_convention='Bound reference source coordinates in metres; inspect_hands/read_hand_window use this convention, which may be the measured primary camera frame. All source/robot/camera transforms are explicit.',
        **(dict(execution_continuation=dict(reason='Host reference-authority field lookup fixed. Failed constructor replayed with exact original model arguments; object/physics/thresholds unchanged.',actual_feedback=restored_feedback)) if resuming and not retained_preview_extension and receipt_repair_package is None else {})),
        tools=tools,output_schema=contract,instructions='Construct and review the complete motion reference and its target-hand preview for native dynamics. Read attached whole-source observations, then define the interaction inventory. Use full multiview reconstruction when available; inspect its coverage and uncertain endpoints. Inspect named events with original camera views, actual pixel close-ups, native target-hand views and metric distances. A gap requires diagnosis and actual current-input repair code, not a ready claim or repeated unchanged audit. Use window tools to repair wrist AND articulation where warranted; existing smoothing/projection tools are alternatives, not mandatory simplifications. Correct current visual hand estimates here. ' + ('Bind visual estimate errors to received images with note_estimate_correction. Use estimate_correction to retain the same candidate. ' if allow_estimate_revision else '') + 'Keep reliable object tracks fixed. Asset geometry, measured calibration and source clock remain immutable. Follow engineering_acceptance; link every source_observed_events entry with source_event_ids. Name explicit contact_pairs, including hold_through_event for observed sustained carry. ' + source_review_hint + ' Preserve meaningful contact/motion and full duration. Read or reuse compatible procedures and adapt their inputs locally. After edits re-inspect every planned event on the current reference. Returned images are seen only next round; return working. Findings must explain observed before/during/after contact relations, supporting/idle hands, and initial/final pose. Include all required findings when ready. No physical execution or dynamic success claim.',
        output=session_output,accept=accept,
        on_images_received=current_images_received,
        image_records=lambda:source.image_records()+(checkpoints.image_records() if checkpoints else [])+(original_views.records() if original_views else [])+incoming_owner.records()+(depth_evidence.records() if depth_evidence else []),
        image_paths=current_image_paths,
        bind_image_delivery=bind_estimate_images,case_inputs=case_inputs,recovery_state=refinement_recovery,
        max_rounds=carry['remaining_rounds'] if carry else plan.get('max_rounds',16),program_wall_s=program_wall_s,**continuation)
    if allow_estimate_revision and (session_result.get('value') or {}).get('state')=='estimate_correction':
        session_result['status']='estimate_correction';dump(session_output/'SESSION.json',session_result)
        dump(output/'RETAINED_HAND_STATE.json',dict(bundle=str(current['adapter'].manifest),
            prepared=str(current['parent']),motion_sha256=digest(current['adapter'].motion_path),
            geometry_sha256=digest(current['adapter'].geometry_path),accepted=False))
        from .reference_estimate import EstimateCorrection
        raise EstimateCorrection(estimate_note.pending,current['adapter'],current['parent'],output)
    if not check()['reference_trusted']:raise ToolFeedbackError('Estimated hand construction budget exhausted; all original evidence retained')
    if grounding:
        if session_result.get('status')!='stage_complete':
            raise ToolFeedbackError('Current reference still requires witnessed event/kinematic review; no handoff was produced')
        evidence=[p for p in checkpoints.output.rglob('*') if p.is_file()]
        evidence += [p for p in session_output.rglob('*') if p.is_file() and p.suffix in ('.json','.py')]
        dump(output/'REFERENCE_GROUNDING.json',dict(schema='dex-reference-event-grounding-v1',
            acceptance_standard=STANDARD,
            reference_motion_sha256=digest(current['adapter'].motion_path),
            reference_geometry_sha256=digest(current['adapter'].geometry_path),
            checkpoint_path=str(checkpoints.output/'CHECKPOINTS.json'),checkpoint_sha256=digest(checkpoints.output/'CHECKPOINTS.json'),
            session_path=str(session_output/'SESSION.json'),session_sha256=digest(session_output/'SESSION.json'),
            input_sha256={str(p.resolve()):digest(p) for p in evidence},
            stage_complete=True,physics_steps=0,ground_truth_hand_loaded=given_initial is not None,
            initial_GT_only=given_initial is not None,given_initial_state_sha256=base_desc.get('given_initial_state_sha256'),post_initial_hand_GT_loaded=False))
        # Hand over the exact target-hand kinematics that were just inspected, rather
        # than discarding them and asking the dynamics stage to repeat the same initial IK.
        from .reference_checkpoints import version
        preview=checkpoints.output/('preview_'+version(current['adapter'])[:16])/'PREVIEW.json'
        receipt=json.loads(preview.read_text())
        for path,sha in receipt['output_sha256'].items():
            if digest(path)!=sha:raise ToolFeedbackError('Reviewed target-hand preview changed before handoff')
        current['parent']=Path(receipt['prepared'])
    return current['adapter'],current['parent']
