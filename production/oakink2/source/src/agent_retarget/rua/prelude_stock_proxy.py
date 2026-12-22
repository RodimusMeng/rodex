"""Bind independently movable stock proxies to a witnessed donor and its actual reset."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .prelude_delivery import bind, dump, read
from .program import ToolFeedbackError


def stock_origin(requirements, *, relation_id=None):
    """Read the explicitly named source containment relation or use an existing proxy default."""
    if not requirements:
        return None
    entity = requirements['entity']['id']
    if relation_id is not None:
        candidates = [row for row in requirements['scene_context']['relations']
                      if row['id'] == relation_id and row['kind'] == 'containment' and row['subject'] == entity]
        return candidates[0] if len(candidates) == 1 else None
    if requirements['entity']['disposition'] != 'proxy':
        return None
    member = requirements.get('scene_member') or {}
    if member.get('mode') not in ('moving_body', 'passive_body'):
        return None
    geometry = ' '.join(member.get('geometry', ())).lower().split()
    if not set(geometry) & {'bulk', 'granular', 'granules', 'particles', 'population', 'loose'}:
        return None
    candidates = [row for row in requirements['scene_context']['relations']
                  if row['kind'] == 'containment' and row['subject'] == entity
                  and row['requirement']['authority'] == 'observed'
                  and 0 in row['requirement']['frames']]
    return candidates[0] if len(candidates) == 1 else None


def prepare_rows(scene, root, operation, object_id, donor_id, size_m, centres_donor_local_m, source_frames,
                 density_kg_m3, color_rgb, reason, *, origin_relation_id=None):
    """Use the unchanged source reset to place a shared prototype of movable stock."""
    import mujoco
    import trimesh

    from .native_initial_boundary import load_compiled_state
    from .prelude_semantic_handoff import asset_requirements

    requirements=asset_requirements(operation.card,object_id)
    origin = stock_origin(requirements, relation_id=origin_relation_id)
    if not reason.strip() or not source_frames or any(type(f)!=int or not 0<=f<len(operation.clock) for f in source_frames):
        raise ToolFeedbackError('Cite the source evidence and reason for the actual initial load estimate.')
    if origin is not None:
        if origin['reference']!=donor_id:
            raise ToolFeedbackError('The declared origin relation identifies a different donor; use the appropriate relation.')
        authority=origin['requirement']['authority'];relation=origin['id']
    else:
        if origin_relation_id is not None:
            raise ToolFeedbackError('That source containment relation does not identify the loose material origin.')
        # Older/weak cards often specify only the terminal receiving vessel.
        # The original scene owner already witnessed the cited frames. Keep
        # its explicit initial donor hypothesis as inferred evidence without
        # inventing or altering the source card or declaring task success.
        member=(requirements or {}).get('scene_member') or {}
        geometry=' '.join(member.get('geometry',())).lower().split()
        if not requirements or member.get('mode') not in ('moving_body','passive_body') or not set(geometry)&{'bulk','granular','granules','particles','population','loose'}:
            raise ToolFeedbackError('Use a source-established independently movable bulk material entity.')
        authority='inferred';relation=None
    size = np.asarray(size_m, dtype=float)
    centres = np.asarray(centres_donor_local_m, dtype=float)
    color = np.asarray(color_rgb, dtype=float)
    if (size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0)
            or centres.ndim != 2 or centres.shape[1:] != (3,) or len(centres) < 2
            or not np.isfinite(centres).all() or np.unique(centres, axis=0).shape != centres.shape
            or color.shape != (3,) or not np.isfinite(color).all()
            or np.any(color < 0) or np.any(color > 1)
            or not np.isfinite(density_kg_m3) or density_kg_m3 <= 0):
        raise ToolFeedbackError('Use positive metric box dimensions and density, distinct finite centres, and RGB in [0,1].')
    scene = Path(scene)
    model_ref = bind(scene/'model.mjb')
    reset_ref = bind(scene/'INITIALIZATION.npz')
    bindings_ref = bind(scene/'BINDINGS.json')
    bindings = {row['object_id']: row for row in read(bindings_ref)}
    if donor_id not in bindings or object_id in bindings:
        raise ToolFeedbackError('Install onto the currently bound donor; an existing payload needs a scoped revision.')
    model = mujoco.MjModel.from_binary_path(model_ref['path'])
    data = load_compiled_state(model, reset_ref['path'], 'source_initial_state')
    mujoco.mj_forward(model, data)
    donor = model.body(bindings[donor_id]['body_name'])
    centres_world = centres @ data.xmat[donor.id].reshape(3, 3).T + data.xpos[donor.id]
    payload = dict(source_card=operation.binding, object_id=object_id, donor_id=donor_id,
                   origin_relation=relation, origin_authority=authority,
                   source_frames=sorted(set(source_frames)), reason=reason,
                   parent_model=model_ref, parent_reset=reset_ref, parent_bindings=bindings_ref,
                   box_size_m=size.tolist(), centres_donor_local_m=centres.tolist(),
                   density_kg_m3=density_kg_m3, color_rgb=color.tolist(),
                   scope='Population proxy with estimated dimensions, placement and material; no original per-piece GT.')
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(root)/('source_stock_'+key)
    receipt = folder/'REGISTRATION.json'
    if receipt.is_file():
        return bind(receipt)
    folder.mkdir(parents=True, exist_ok=True)
    mesh = folder/'stock_box.obj'
    xml = folder/'stock_box.xml'
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='stock')
    body.add_geom(name='visual', type=mujoco.mjtGeom.mjGEOM_BOX, size=size/2,
                  contype=0, conaffinity=0, group=0, rgba=[*color, 1.], mass=0.)
    body.add_geom(name='collision', type=mujoco.mjtGeom.mjGEOM_BOX, size=size/2,
                  contype=1, conaffinity=3, group=3, condim=4, friction=[.8,.002,0.],
                  density=density_kg_m3, rgba=[*color, 1.])
    xml.write_text(spec.to_xml())
    mesh.write_text(trimesh.exchange.obj.export_obj(trimesh.creation.box(extents=size)))
    geometry = bind(mesh)
    native = dict(**bind(xml), root_link='stock', links=['stock'], joints=[], floating_coordinates={},
                  visuals=1, colliders=1, textures=0, input_sha256={geometry['path']:geometry['sha256']})
    request = folder/'STOCK.json'
    dump(request, payload)
    witness = bind(request)
    rows = []
    for i, centre in enumerate(centres_world):
        name = object_id if not i else f'{object_id}-stock-{i:02d}'
        if name in bindings:
            raise ToolFeedbackError(f'Stock placement would duplicate existing object {name}.')
        pose = np.eye(4)
        pose[:3, :3] = data.xmat[donor.id].reshape(3, 3)
        pose[:3, 3] = centre
        identity = dict(card=operation.binding, entity_id=object_id)
        rows.append(dict(object_id=name, geometry_scale=1., registration_accepted=True,
                         initial_transform_world=pose.tolist(), mesh_path=geometry['path'],
                         mesh_sha256=geometry['sha256'], collision_paths=[native['path']],
                         collision_sha256={native['path']:native['sha256']}, usdcraft_native=native,
                         native_placement_source=identity,
                         evidence=dict(construction_member=identity, population=witness),
                         parameter_status=payload['scope']))
    dump(receipt, dict(schema='dex-prelude-stock-registration-v1', selected=0, objects=rows,
                       population=witness, installed_function_verified=False))
    return bind(receipt)



def require_stock_parent(population, scene):
    """Allow equivalent locations and binding order for this exact donor state."""
    scene = Path(scene)
    for field, name in [('parent_model', 'model.mjb'), ('parent_reset', 'INITIALIZATION.npz')]:
        if bind(scene/name)['sha256'] != population[field]['sha256']:
            raise ToolFeedbackError('Loose-stock placement must belong to the current donor model and reset.')
    old = read(population['parent_bindings'])
    new = read(bind(scene/'BINDINGS.json'))
    old_by_id = {row['object_id']: row for row in old}
    new_by_id = {row['object_id']: row for row in new}
    donor=population['donor_id']
    if len(old_by_id)!=len(old) or len(new_by_id)!=len(new) or donor not in old_by_id or donor not in new_by_id:
        raise ToolFeedbackError('Loose-stock placement must identify the same unique installed donor.')
    # The prepared tracked-object view may omit separate background binding
    # metadata. The full installed scene has identical model/reset bytes.
    # Compare the exact physical donor row, not unrelated catalogue coverage.
    a,b=old_by_id[donor],new_by_id[donor]
    if a.get('body_name')!=b.get('body_name') or a.get('body_id')!=b.get('body_id'):
        raise ToolFeedbackError('Loose-stock placement must use the same installed donor body.')
