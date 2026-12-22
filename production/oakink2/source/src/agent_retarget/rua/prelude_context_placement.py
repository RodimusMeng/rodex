"""Seat task-relevant untracked Generation assets on the current finite support."""
from pathlib import Path

import numpy as np
from PIL import Image

from agent_retarget.common import digest, dump
from .prelude import _bind, _read, _verified
from .prelude_scene_scope import scope_by_id
from .program import Tool, ToolFeedbackError
from .observe import obj


def tools(state, mapping):
    """Reuse Generation, calibrated source receipts and the native scene registry."""
    if not (state.generation and state.source_operation):
        return []
    scope = scope_by_id(state.source_operation.card)
    eligible = {key: row for key, row in scope.items()
                if row['relevance'] in ('passive_dynamic', 'fixed_physical')}
    if not eligible:
        return []

    def propose(candidate, entity, support, local_up_axis, observations, note):
        import trimesh
        from scipy.spatial import ConvexHull
        from agent_retarget.rgbd.scene_geometry import validate_scene
        from agent_retarget.scene_init.multiview_registration import RegistrationSettings, register_mesh, silhouette
        from .prelude_usdcraft import export_rigid_collisions

        if entity not in eligible:
            raise ToolFeedbackError('Choose a passive or fixed entity from the reviewed scene work order')
        generation = state.root/'generated_assets'/candidate/'GENERATION.json'
        if not generation.is_file() or f'asset_{candidate}_preview' not in state.received_handles:
            raise ToolFeedbackError('Receive the current compiled asset preview first')
        result = _read(generation)
        brief = _read(_verified(result['brief']))
        requirement = (brief.get('operation_requirements') or {}).get('entity') or {}
        if requirement.get('id') != entity:
            raise ToolFeedbackError('Use the compiled Generation candidate for this exact scene entity')
        if not note.strip():
            raise ToolFeedbackError('Describe why these views show the same seated instance')
        current = state.scene_path()
        geometry = validate_scene(current)
        if geometry.get('camera_trajectory') != mapping.camera_binding():
            raise ToolFeedbackError('The current support and observations need the same calibrated RGB grid')
        row = next((row for row in geometry['supports'] if row['component_id']==support), None)
        if row is None:
            raise ToolFeedbackError('Choose an actual component from the current finite support')
        fitted = [r for r in observations if r['use']=='fit']
        held_out = [r for r in observations if r['use']=='holdout']
        frames = {r['frame_index'] for r in observations}
        if len(frames)!=len(observations) or len(fitted)<3 or len(held_out)<2:
            raise ToolFeedbackError('Use three complete calibrated silhouettes and two different holdout views')
        handles = [f'rectified_rgb_{i:06d}' for i in sorted(frames)]
        if not set(handles) <= state.receipt_proofs.keys():
            raise ToolFeedbackError('Receive all chosen rectified views before drawing the silhouettes')
        source = [_bind(mapping.image(i)) for i in sorted(frames)]
        scene = _bind(current)
        geometry_epoch = dict(scene=scene, generation=_bind(generation), source=source,
                              entity=entity, support=support, local_up_axis=local_up_axis, observations=observations)
        key = state._record('context_placement',geometry_epoch)
        folder = state.root/'context_placements'/key
        report = folder/'PLACEMENT.json'
        if not report.is_file():
            if folder.exists():
                raise ToolFeedbackError('The earlier placement stopped before publication. Inspect or change its inputs.')
            folder.mkdir(parents=True)
            mesh_path = _verified(result['model_files']['mesh'])
            mesh = trimesh.load(mesh_path,force='mesh',process=False)
            world = np.asarray(geometry['T_world_camera_estimated'])
            camera = np.linalg.inv(world @ mapping.poses)
            normal = world[:3,:3] @ np.asarray(row['normal_camera'])
            polygon = np.asarray(row['vertices_camera_m']) @ world[:3,:3].T + world[:3,3]
            plane = dict(normal_world=normal.tolist(),offset_world_m=float(polygon[0]@normal),
                         provenance=scene,contact_required=True)
            axis = np.eye(3)['xyz'.index(local_up_axis[-1])] * (1 if local_up_axis[0]=='+' else -1)
            orientation = dict(direction_local=axis.tolist(),direction_world=normal.tolist(),
                               minimum_cosine=1.,provenance=note)
            def view(obs):
                i = obs['frame_index']
                mask = mapping.mask(i, obs['outline'])
                if not 32<=mask.sum()<mask.size/2:
                    raise ToolFeedbackError('Draw a complete target silhouette using normalized rectified pixels')
                return dict(view_id=f'F{i}',mask=mask,intrinsics=mapping.K,camera_from_world=camera[i])
            settings = RegistrationSettings(mask_roi=True)
            fit = register_mesh(mesh, [view(r) for r in fitted], settings,
                                support_plane=plane, orientation_constraint=orientation)
            pose = np.asarray(fit['initial_transform_world'])
            vertices = mesh.vertices @ pose[:3,:3].T + pose[:3,3]
            contact = vertices @ normal - plane['offset_world_m']
            axes = np.linalg.svd(normal[None])[2][1:]
            boundary = ConvexHull(polygon @ axes.T).equations
            base = vertices[contact <= contact.min()+.003] @ axes.T
            seated = (abs(float(contact.min()))<.003 and len(base)>=3
                      and (base @ boundary[:,:2].T + boundary[:,2] <= .001).all())
            checks, overlays = [], []
            for obs in held_out:
                i = obs['frame_index']
                measurement = view(obs)
                actual = measurement['mask']
                predicted = silhouette(mesh.vertices,mesh.faces,pose,measurement,exact=True)
                score = float((actual&predicted).sum()/max(1,(actual|predicted).sum()))
                with Image.open(mapping.image(i)) as raw:
                    color = np.asarray(raw.convert('RGB')).copy()
                color[actual] = .6*color[actual]+.4*np.array([65,202,85])
                color[predicted] = .6*color[predicted]+.4*np.array([95,166,245])
                path = folder/f'F{i:06d}.jpg'
                Image.fromarray(color).save(path,quality=94)
                handle = f'context_{key[:16]}_{i}'
                overlays.append(dict(image=_bind(path),record=dict(image_handle=handle, image_sha256=digest(path),
                    frame_index=i, source_time_s=float(mapping.times[i]), kind='prelude_context_holdout')))
                checks.append(dict(frame_index=i,silhouette_iou=score))
            scores = [r['silhouette_iou'] for r in checks]
            passed = (fit['registration_accepted'] and seated and min(scores)>=settings.minimum_view_iou
                      and np.mean(scores)>=settings.minimum_mean_iou)
            pieces = None
            collision_issue = None
            if passed:
                try:
                    pieces = _bind(export_rigid_collisions(_verified(result['model_files']['compiled']),
                                                          mesh_path,folder/'collision'))
                except ValueError as exc:
                    collision_issue = str(exc)
            dump(report,dict(candidate=key,entity_id=entity,scene=scene,mesh=_bind(mesh_path),
                generation=_bind(generation),role=eligible[entity]['relevance'],
                initial_transform_world=fit['initial_transform_world'],numerical_placement_pass=bool(passed),
                finite_support_component=support, sample_base_on_work_surface=bool(seated),
                fit=fit['multi_view_silhouette_iou'],holdout=checks,overlays=overlays,
                source_images=source,fit_receipts={h:state.receipt_proofs[h] for h in handles},
                collision_proof=pieces,collision_issue=collision_issue,reason=note))
        value = _read(report)
        for row in value['overlays']:
            state._publish_image(_verified(row['image']),row['record'])
        return {key:value[key] for key in ('candidate','entity_id','numerical_placement_pass','fit',
                                           'holdout','overlays','collision_issue')}

    def select(candidate, reason):
        from .image_delivery import verify_received_images
        from agent_retarget.scene_init.background import load_prelude_assembly

        folder = state.root/'context_placements'/candidate
        path = folder/'PLACEMENT.json'
        if not path.is_file():
            raise ToolFeedbackError('Choose a completed scene placement')
        record = _read(path)
        scene = _bind(state.scene_path())
        if record['scene']!=scene or not record['numerical_placement_pass']:
            raise ToolFeedbackError('Select a valid placement on the current scene version')
        if not record['collision_proof']:
            raise ToolFeedbackError('Revise the compiled collision geometry before scene assembly: '
                                    + record['collision_issue'])
        proofs = []
        for row in record['overlays']:
            expected = row['record']
            receipt = state.receipt_proofs.get(expected['image_handle'])
            if receipt is None or expected not in verify_received_images(_verified(receipt)):
                raise ToolFeedbackError('Receive the independent source reprojection views before selection')
            proofs.append(dict(receipt=receipt,**row))
        if not reason.strip():
            raise ToolFeedbackError('Summarize how the independent contours support this placement')
        collision = _read(_verified(record['collision_proof']))
        fixed = record['role']=='fixed_physical'
        selection_data = dict(candidate=candidate,placement=_bind(path),source=state.source,
                              scene=scene,views=proofs,reason=reason,scope='prelude_source_scene_placement')
        selection_key = state._record('context_selection',selection_data)
        selection = state.root/f'context_selection_{selection_key}.json'
        fixture = dict(object_id=record['entity_id'],mesh_path=record['mesh']['path'],
            mesh_sha256=record['mesh']['sha256'],geometry_scale=1.,initial_transform_world=record['initial_transform_world'],
            scene_geometry_role='registered_fixed_fixture' if fixed else 'registered_passive_prop',
            environment_stationary=fixed,placement_scene=scene,placement_review=_bind(path),
            placement_selection=_bind(selection),registration_accepted=True,collision_paths=collision['collision_paths'],
            collision_sha256={p:collision['input_sha256'][p] for p in collision['collision_paths']},
            evidence=reason,parameter_status='Current compiled rigid geometry seated from attributed multiview RGB.')
        from agent_retarget.scene_init.native_appearance import rigid_appearance
        if appearance := rigid_appearance(collision['native_urdf']):
            fixture['native_appearance']=appearance
        base = state.scene_assembly()
        existing = load_prelude_assembly(base,state.manifest,scene['path']) if base else []
        entries = {row['object_id']:row for row in existing}
        entries[fixture['object_id']] = fixture
        assembly = dict(schema='dex-reviewed-prelude-scene-assembly-v1',scene=scene,source=state.source,
                        fixtures=[entries[k] for k in sorted(entries)])
        key = state._record('selected_context_assembly',assembly)
        target = state.root/f'selected_context_assembly_{key}.json'
        dump(state.root/'CURRENT_CONTEXT_ASSEMBLY.json',_bind(target))
        return dict(entity=fixture['object_id'],assembly_sha256=digest(target),source_pose_track_required=False)

    points = dict(type='array',minItems=5,maxItems=60,items=dict(type='array',minItems=2,maxItems=2,
                   items=dict(type='number',minimum=0,maximum=1)))
    view = obj(dict(frame_index=dict(type='integer',minimum=0),use=dict(enum=['fit','holdout']),outline=points))
    handle = dict(type='string',pattern='^[a-f0-9]{64}$')
    text = dict(type='string',minLength=1)
    return [
        Tool('fit_prelude_context_asset',
             'Seat a reviewed, compiled rigid passive asset or fixed fixture on the current working surface. '
             'Use distinct original-clock rectified silhouettes with separate holdout views. Includes actual collision export.',
             propose,obj(dict(candidate=handle,entity=dict(enum=sorted(eligible)),support=text,
                             local_up_axis=dict(enum=['+x','-x','+y','-y','+z','-z']),
                             observations=dict(type='array',minItems=5,maxItems=8,items=view),note=text)),dict(type='object')),
        Tool('use_prelude_context_asset',
             'Adopt a fitted untracked scene asset after receiving its independent reprojected source views. '
             'The object goes into scene assembly and never becomes a FoundationPose or motion target.',
             select,obj(dict(candidate=handle,reason=text)),dict(type='object')),
    ]
