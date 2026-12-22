"""Register a simple stationary bearing block from source measurements."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

from .prelude_delivery import bind, dump, read
from .prelude_scene_scope import scope_by_id, simple_support
from .prelude_semantic_handoff import SourceOperation
from .program import ToolFeedbackError
from .scene_support_planes import installed_support_faces

ROLE = 'calibrated_bearing_box'


def register(work, entity_id, loaded_object_ids, source_images, base_geom,
             top_centre_world_m, footprint_xy_m, reason, supersede_inferred_geom=None):
    """Use a bound source card and a metric face chosen by the case owner."""
    work.verify()
    scene = Path(work.source.scene)
    operation = SourceOperation(work.plan['source_task_card'], work.plan['manifest'])
    card = operation.card
    if (entity_id in work.source.meshes or not simple_support(card, entity_id)
            or scope_by_id(card).get(entity_id, {}).get('relevance') != 'fixed_physical'):
        raise ToolFeedbackError('The measured box is for a fixed, bearing-only source member. '
                                'Use the released asset or USDCraft for other geometry.')
    relations = [row for row in card['scene_setup']['relations'] if row['kind'] == 'support'
                 and entity_id in (row['subject'], row['reference'])
                 and row['requirement']['authority'] in ('observed', 'inferred')]
    counterparts = {row[key] for row in relations for key in ('subject', 'reference')} - {entity_id}
    if not loaded_object_ids or set(loaded_object_ids) - counterparts:
        raise ToolFeedbackError(f'Cite the loaded objects in the source support relations. Available: {sorted(counterparts)}.')
    original = {row['image_handle']: row for row in work.records()
                if row.get('kind') in (None, 'original_calibrated_scene_view')}
    seen = work.seen() | work.received_originals(original)
    if not source_images or set(source_images) - (seen & original.keys()):
        raise ToolFeedbackError('Use original RGB already received in this case. Cite the view used for the bearing height and extent.')
    images = []
    for handle, path in zip(source_images, work.image_paths(source_images), strict=True):
        ref = bind(path)
        sample = original[handle]
        if ref['sha256'] != sample['image_sha256']:
            raise ValueError('Source support image changed')
        images.append(dict(image=ref, frame=sample['frame_index'], handle=handle))

    model = mj.MjModel.from_binary_path(str(scene/'model.mjb'))
    g = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, base_geom)
    if g < 0:
        raise ToolFeedbackError('Choose a named horizontal plane or box in the current compiled scene.')
    body = model.body(int(model.geom_bodyid[g])).name
    faces = installed_support_faces(scene, [body])['faces']
    base = next((face for face in faces if face['geom'] == base_geom and face['world_welded']
                 and face['kind'] in ('plane', 'box_face') and face['angle_to_up_rad'] < 1e-5), None)
    if base is None or not np.allclose(base['normal_world'], [0, 0, 1], rtol=0, atol=1e-5):
        raise ToolFeedbackError('Use an installed horizontal base in the registered Z-up world.')
    top, xy = np.asarray(top_centre_world_m, dtype=float), np.asarray(footprint_xy_m, dtype=float)
    if top.shape != (3,) or xy.shape != (2,) or not np.isfinite(np.r_[top, xy]).all() or np.any(xy <= 0):
        raise ToolFeedbackError('Supply a finite top centre and a positive needed XY coverage in metres.')
    height = float(top[2] - base['point_world_m'][2])
    if height <= 0:
        raise ToolFeedbackError('The measured top is at or below the base. Reuse a matching coplanar surface.')
    if supersede_inferred_geom is not None:
        geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, supersede_inferred_geom)
        if (geom < 0 or not supersede_inferred_geom.startswith('support_inferred_')
                or model.geom_bodyid[geom] != 0 or model.geom_type[geom] != mj.mjtGeom.mjGEOM_CYLINDER):
            raise ToolFeedbackError('Only a named installed inferred support disk can be superseded by this local measurement.')

    scene_inputs = {name: bind(scene/name) for name in ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json')}
    if entity_id in {row['object_id'] for row in read(scene_inputs['BINDINGS.json'])}:
        raise ToolFeedbackError('This support already has an installed member. Check that member before proposing a separate block.')
    geometry = dict(top_centre_world_m=top.tolist(), footprint_xy_m=xy.tolist(),
                    base_geom=base_geom, base_height_m=base['point_world_m'][2], height_m=height,
                    supersede_inferred_geom=supersede_inferred_geom)
    identity = dict(card=operation.binding, entity=entity_id, loaded=sorted(loaded_object_ids),
                    scene=scene_inputs, geometry=geometry, source_images=images)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    handle = 'bearing_'+signature
    folder = work.root/handle
    path = folder/'REGISTRATION.json'
    if handle not in work.registrations:
        folder.mkdir(exist_ok=True)
        evidence = folder/'BEARING_INPUTS.json'
        dump(evidence, dict(identity, reason=reason, modelled_dimensions='Working height and minimal XY coverage, estimated from source.'))
        box = folder/'box.obj'
        trimesh.creation.box(extents=[*xy, height]).export(box)
        pose = np.eye(4)
        pose[:3, 3] = top - [0, 0, height/2]
        member = dict(card=operation.binding, entity_id=entity_id)
        record = dict(object_id=entity_id, asset_id=handle, registration_accepted=True,
                      geometry_scale=1., mesh_path=str(box), mesh_sha256=bind(box)['sha256'],
                      collision_paths=[str(box)], scene_geometry_role=ROLE, environment_stationary=True,
                      initial_transform_world=pose.tolist(),
                      evidence=dict(calibrated_bearing_box=bind(evidence), construction_member=member),
                      parameter_status='Calibrated bearing height, estimated hidden block thickness and minimal required coverage')
        dump(path, dict(selected=0, objects=[record]))
        found = next((key for key, value in work.entities.items() if value.get('card_entity') == entity_id
                      and value.get('source_task_card') == operation.binding), None)
        if found is None:
            found = 'entity_support_'+signature
            name = next(item['name'] for item in card['entities'] if item['id'] == entity_id)
            work.entities[found] = dict(entity=name, card_entity=entity_id, source_task_card=operation.binding,
                                        role='fixed_physical', status='missing')
        work.registrations[handle] = dict(bind(path), entity_handle=found, calibrated_bearing_box=True)
        work.save()
    return dict(registration_handle=handle, geometry=geometry, geometry_prepared=False,
                next_tool='prepare_completed_scene', scope='Estimated stationary support; verify actual load, lift and clearance after compilation.')


def verified_record(record, source_scene):
    """Recheck the registration identity before the ordinary scene installation."""
    evidence = read(record['evidence']['calibrated_bearing_box'])
    current = {name: bind(Path(source_scene)/name) for name in evidence['scene']}
    if evidence['scene'] != current:
        raise ValueError('Measured support belongs to another model or reset')
    for observed in evidence['source_images']:
        if bind(observed['image']['path']) != observed['image']:
            raise ValueError('Measured support source evidence changed')
    return evidence['geometry']['supersede_inferred_geom']
