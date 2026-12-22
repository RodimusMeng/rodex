"""Read the normal compiled reset once and report evidence by named component."""

from collections import defaultdict

import numpy as np

from .dexagent.scene import collidable_geoms, contact_pairs, subtree


def contact_witnesses(model, data, bindings):
    """Record installed shape contacts and upward load against each owned tree."""
    import mujoco

    body_to_object = {int(row['body_id']): row['object_id'] for row in bindings}
    trees = {name: subtree(model, body) for body, name in body_to_object.items()}
    owned = defaultdict(set)
    for name, bodies in trees.items():
        for body in bodies:
            owned[body].add(name)
    result = {name: dict(contacts={}, upward_load_n=0., collision_geom_count=len(collidable_geoms(model, tree)))
              for name, tree in trees.items()}
    gravity = np.asarray(model.opt.gravity)
    magnitude = np.linalg.norm(gravity)
    up = -gravity / magnitude if magnitude else np.array([0., 0., 1.])
    forces = np.zeros(6)
    pairs = contact_pairs(model, data)
    external = {}
    for i, (body_a, body_b, distance) in enumerate(pairs):
        contact = data.contact[i]
        geom_a, geom_b = int(contact.geom1), int(contact.geom2)
        if min(geom_a, geom_b) < 0:
            continue
        a, b = map(int, model.geom_bodyid[[geom_a, geom_b]])
        only_a = owned[a] - owned[b]
        only_b = owned[b] - owned[a]
        if not (only_a or only_b):
            continue
        names = (model.geom(geom_a).name, model.geom(geom_b).name)
        if distance < 0:
            prior = external.get((a, b))
            if prior is None or distance < prior['signed_distance_m']:
                external[a, b] = dict(bodies=[body_a, body_b], geometries=list(names), signed_distance_m=distance)
        load = 0.
        if contact.efc_address >= 0:
            mujoco.mj_contactForce(model, data, i, forces)
            load = float(up @ (np.asarray(contact.frame).reshape(3, 3).T @ forces[:3]))
        for object_ids, other, geom, sign in ((only_a, body_b, names[1], -1), (only_b, body_a, names[0], 1)):
            for object_id in object_ids:
                item = result[object_id]
                item['upward_load_n'] += max(0., sign * load)
                key = (other, geom)
                pair = item['contacts'].get(key)
                if pair is None or distance < pair['signed_distance_m']:
                    item['contacts'][key] = dict(body=other, geometry=geom, signed_distance_m=distance)
    for row in result.values():
        row['contacts'] = sorted(row['contacts'].values(), key=lambda item: item['signed_distance_m'])[:8]
    return dict(objects=result, penetration_witnesses=sorted(
        external.values(), key=lambda item: item['signed_distance_m'])[:12])


def material_bindings(model, bindings):
    """Compiled geom → material → RGB texture → vertex UV, for display assets only."""
    import mujoco

    out = {}
    for binding in bindings:
        geoms = {}
        for geom in np.flatnonzero(model.geom_bodyid == binding['body_id']):
            if model.geom_contype[geom] or model.geom_conaffinity[geom] or model.geom_rgba[geom, 3] <= 0:
                continue
            material = int(model.geom_matid[geom])
            texture = int(model.mat_texid[material, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]) if material >= 0 else -1
            mesh = int(model.geom_dataid[geom]) if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH else -1
            uv_count = int(model.mesh_texcoordnum[mesh]) if mesh >= 0 else None
            requires_uv = texture >= 0 and mesh >= 0 and model.tex_type[texture] == mujoco.mjtTexture.mjTEXTURE_2D
            geoms[model.geom(int(geom)).name] = dict(
                material=model.material(material).name if material >= 0 else None,
                texture=model.texture(texture).name if texture >= 0 else None,
                uv_count=uv_count, uv_present=bool(uv_count) if requires_uv else None)
        out[binding['object_id']] = geoms
    return out
