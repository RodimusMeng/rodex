"""Recompile an existing scene with new hand templates and an unchanged passive scene."""
from agent_retarget.storage_pressure import atomic_npz
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.scene_init.pipeline import restore
from .execution import assert_passive_objects, integration_state
from .hand_model import inventory, verify_object_contact_paths
from .robot_binding import hands


def _read(path):
    return json.loads(path.read_text())


def _hand_bodies(model):
    result = {}
    for side, hand in hands(model).items():
        body = hand['palm_body']
        while model.body_parentid[body]:
            body = int(model.body_parentid[body])
        branches = {body}
        for child in range(body + 1, model.nbody):
            if model.body_parentid[child] in branches:
                branches.add(child)
        result[side] = (model.body(body).name, branches)
    return result


def _attach_hand(spec, side, template, *, native_contacts=False):
    import mujoco as mj

    hand = mj.MjSpec.from_file(str(template))
    if native_contacts:
        from .physics_scene import activate_template_hand_contacts
        activate_template_hand_contacts(hand)
        for index,geom in enumerate(hand.geoms):
            if not geom.name:
                geom.name = f'{side}_mounted_geom_{index}'
    vendor = hand.compile()
    if set(hands(vendor)) != {side}:
        raise ValueError(f'{template.name} must contain exactly the {side} floating hand')
    # Left/right vendor models share material names. Keep native joint,
    # actuator, geometry and sensor names for all anatomical and control tools.
    materials = {material.name: f'{side}_mounted_{material.name}' for material in hand.materials}
    for material in hand.materials:
        material.name = materials[material.name]
    meshes = {}
    if native_contacts:
        meshes = {mesh.name: f'{side}_mounted_{mesh.name}' for mesh in hand.meshes}
        named_textures = {texture.name:f'{side}_mounted_{texture.name}' for texture in hand.textures
                          if texture.name}
        for texture in list(hand.textures):
            if texture.name in named_textures:
                texture.name = named_textures[texture.name]
            elif texture.type == mj.mjtTexture.mjTEXTURE_SKYBOX:
                hand.delete(texture)
        for material in hand.materials:
            for layer,name in enumerate(material.textures):
                if name in named_textures:
                    material.textures[layer] = named_textures[name]
        for mesh in hand.meshes:
            mesh.name = meshes[mesh.name]
            if mesh.file:
                mesh.file = str((template.parent / hand.meshdir / mesh.file).resolve(strict=True))
    for geom in hand.geoms:
        if geom.material in materials:
            geom.material = materials[geom.material]
        if geom.meshname in meshes:
            geom.meshname = meshes[geom.meshname]
    spec.attach(hand, prefix='', suffix='', frame=spec.worldbody.add_frame(name=f'{side}_hand_mount'))
    return vendor


def _match(before, after, category, old_ids, new_ids):
    old_names = [getattr(before, category)(i).name for i in old_ids]
    new_names = [getattr(after, category)(i).name for i in new_ids]
    if old_names != new_names:
        raise ValueError(f'The replacement changed the passive {category} identities')


def _match_order(before, after, category, old_ids, new_ids):
    old_names = [getattr(before, category)(i).name for i in old_ids]
    new_names = [getattr(after, category)(i).name for i in new_ids]
    if old_names == new_names:
        return new_ids
    if (not all(old_names) or len(set(old_names)) != len(old_names)
            or len(set(new_names)) != len(new_names) or set(old_names) != set(new_names)):
        raise ValueError(f'The replacement changed the passive {category} identities')
    new_by_name = dict(zip(new_names,new_ids))
    return [new_by_name[name] for name in old_names]


def restore_named_physics_spec(spec, original):
    """Restore existing scene data that MJCF serialization rounds during hand composition."""
    import mujoco

    # Restore the signed inertial values before compiling the XML representation.
    for body in spec.bodies:
        if not body.name or body.name == 'world':
            continue
        index = original.body(body.name).id
        if original.body_mass[index] > 0:
            body.mass = float(original.body_mass[index])
            body.ipos = original.body_ipos[index].copy()
            body.iquat = original.body_iquat[index].copy()
            body.inertia = original.body_inertia[index].copy()
            body.fullinertia = np.full(6,np.nan)
            body.explicitinertial = True
    for joint in spec.joints:
        index = original.joint(joint.name).id
        limits = original.jnt_range[index].copy()
        if spec.compiler.degree and joint.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_BALL):
            limits = np.rad2deg(limits)
        joint.range = limits
        # A named scalar joint can lose digits on MuJoCo's six-significant-
        # digit MJCF export. Accept precisely that text projection, never a
        # nearby arbitrary value. The merged model still passes the unmodified
        # compiled-to-compiled field and body checks below.
        if (joint.type in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
                and original.jnt_type[index] == joint.type and joint.name):
            loss = float(original.dof_frictionloss[original.jnt_dofadr[index]])
            if np.isfinite(loss) and float(joint.frictionloss) == float(format(loss, '.6g')):
                joint.frictionloss = loss


def _restore_serialized_fields(before, after, left, right, fields):
    for key in fields:
        expected = getattr(before, key)[left]
        values = getattr(after, key)
        if not np.allclose(expected, values[right], atol=1e-6, rtol=1e-6):
            raise ValueError(f'{key} disagrees with the retained compiled scene or hand template')
        values[right] = expected


def _match_mesh(old, model, i, j):
    import mujoco as mj

    if old.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
        return
    a, b = int(old.geom_dataid[i]), int(model.geom_dataid[j])
    for field in ('vert', 'face'):
        def rows(plant, mesh):
            start = getattr(plant, f'mesh_{field}adr')[mesh]
            size = getattr(plant, f'mesh_{field}num')[mesh]
            return getattr(plant, f'mesh_{field}')[start:start + size]
        if not np.array_equal(rows(old, a), rows(model, b)):
            raise ValueError(f'Mesh changed for {old.geom(i).name}')


def _preserve_scene(old, model, previous, mounted):
    old_robot = set().union(*(branches for _, branches in previous.values()))
    new_robot = set().union(*(branches for _, branches in mounted.values()))
    old_bodies = [i for i in range(old.nbody) if i not in old_robot]
    new_bodies = [i for i in range(model.nbody) if i not in new_robot]
    old_geoms = [i for i in range(old.ngeom) if old.geom_bodyid[i] not in old_robot]
    new_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] not in new_robot]
    new_bodies = _match_order(old, model, 'body', old_bodies, new_bodies)
    new_geoms = _match_order(old, model, 'geom', old_geoms, new_geoms)
    body_map = dict(zip(old_bodies, new_bodies))
    if any(model.geom_bodyid[j] != body_map[old.geom_bodyid[i]] for i, j in zip(old_geoms, new_geoms)):
        raise ValueError('The replacement changed a passive geom owner')
    _restore_serialized_fields(old, model, old_bodies, new_bodies, (
        'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'body_mass', 'body_inertia', 'body_gravcomp'))
    _restore_serialized_fields(old, model, old_geoms, new_geoms, (
        'geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_rgba', 'geom_contype',
        'geom_conaffinity', 'geom_group', 'geom_condim', 'geom_priority', 'geom_friction',
        'geom_solmix', 'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap'))
    for i, j in zip(old_geoms, new_geoms):
        _match_mesh(old, model, i, j)
    original_joints = [i for i in range(old.njnt) if old.jnt_bodyid[i] not in old_robot]
    current_joints = [i for i in range(model.njnt) if model.jnt_bodyid[i] not in new_robot]
    current_joints = _match_order(old, model, 'joint', original_joints, current_joints)
    _restore_serialized_fields(old, model, original_joints, current_joints, (
        'jnt_type', 'jnt_pos', 'jnt_axis', 'jnt_range', 'jnt_limited'))
    return original_joints, current_joints, new_geoms


def _native_slots(model, joints, name):
    addresses = list(getattr(model, f'jnt_{name}adr')) + [getattr(model, 'nq' if name == 'qpos' else 'nv')]
    return [index for j in joints for index in range(addresses[j], addresses[j + 1])]


def _rebind(model, bindings):
    result = []
    for original in bindings:
        row = dict(original, body_id=model.body(original['body_name']).id)
        if row.get('joint_name'):
            joint = model.joint(row['joint_name']).id
            row.update(joint_id=joint, qpos_address=int(model.jnt_qposadr[joint]),
                       dof_address=int(model.jnt_dofadr[joint]))
        result.append(row)
    return result


def _verify_hand(model, vendor, side):
    for category, vendor_ids, specs in (
        ('body', range(1, vendor.nbody), ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_gravcomp')),
        ('geom', range(vendor.ngeom), ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_contype',
                                       'geom_conaffinity', 'geom_friction', 'geom_condim', 'geom_solref')),
        ('joint', range(vendor.njnt), ('jnt_type', 'jnt_range', 'jnt_limited', 'jnt_axis',
                                      'jnt_actfrcrange', 'jnt_actfrclimited')),
        ('actuator', range(vendor.nu), ('actuator_gainprm', 'actuator_biasprm', 'actuator_gear',
                                 'actuator_ctrlrange', 'actuator_ctrllimited', 'actuator_forcerange',
                                 'actuator_forcelimited', 'actuator_trntype', 'actuator_dyntype'))):
        names = [getattr(vendor, category)(i).name for i in vendor_ids]
        ids = [getattr(model, category)(name).id for name in names]
        _restore_serialized_fields(vendor, model, list(vendor_ids), ids, specs)
        if category == 'geom':
            for i, j in zip(vendor_ids, ids):
                _match_mesh(vendor, model, i, j)
    hand = inventory(model, side)
    return dict(family=hand['family'], mount_coordinates=len(hand['wrist_joints']),
                finger_joints=sum(len(actor['joints']) for actor in hand['actors'].values()),
                palm_site=f'{side}_palm')


def _verify_source_model(parent, model_hash, execution, review):
    membership = _read(parent/'SCENE_MEMBERSHIP.json')
    if membership.get('model_sha256') == model_hash:
        return 'current_compiled_membership'
    if execution is None or review is None:
        raise ValueError('Source membership is stale. Supply the exact accepted execution and source review.')
    execution, review = Path(execution).resolve(), Path(review).resolve()
    replay = _read(execution/'EXECUTION.json')
    acceptance = _read(review)
    receipts = acceptance.get('input_sha256', {})
    if (not replay.get('full_source_coverage') or not replay.get('independently_replayed')
            or not replay.get('physical_valid') or replay.get('failure') or acceptance.get('outcome') != 'preserved'):
        raise ValueError('Use a full independently replayed and source-reviewed accepted scene.')
    for path, expected in ((parent/'model.mjb', model_hash),
                           (execution/'model.mjb', model_hash),
                           (execution/'execution.npz', replay['input_sha256']['execution.npz'])):
        if receipts.get(str(path)) != expected or digest(path) != expected:
            raise ValueError(f'The accepted replay and review do not bind {path.name}.')
    return 'exact_accepted_archive'



INITIAL_STATES = ('source_initial_state', 'settled_state', 'episode_initial_state')


def _preserve_initializations(parent, old, model, old_q, new_q, old_v, new_v, new_geoms):
    import mujoco as mj
    from .execution import restore_integration_state

    old_bodies = [model.body(old.body(i).name).id for i in range(old.nbody)]
    if any(model.body_parentid[j] != old_bodies[old.body_parentid[i]] for i,j in enumerate(old_bodies)):
        raise ValueError('Target hand attachment changed passive body ancestry')
    for field in ('eq_type', 'eq_objtype', 'eq_obj1id', 'eq_obj2id', 'eq_active0'):
        if not np.array_equal(getattr(old,field), getattr(model,field)):
            raise ValueError('Target hand attachment changed passive equality definitions')
    _restore_serialized_fields(old, model, list(range(old.neq)), list(range(model.neq)),
                               ('eq_data', 'eq_solref', 'eq_solimp'))
    if (old.nuserdata != model.nuserdata or old.nmocap != model.nmocap
            or not np.array_equal(old.body_mocapid,model.body_mocapid[old_bodies])):
        raise ValueError('Target hand attachment changed passive integration channels')
    states = {}
    with np.load(parent/'INITIALIZATION.npz',allow_pickle=False) as inputs:
        for name in INITIAL_STATES:
            before = restore_integration_state(old, inputs[name])
            current = mj.MjData(model)
            for key in ('time','eq_active','mocap_pos','mocap_quat','userdata','plugin_state'):
                if key == 'time':
                    current.time = before.time
                else:
                    getattr(current,key)[:] = getattr(before,key)
            current.qpos[new_q] = before.qpos[old_q]
            current.qvel[new_v] = before.qvel[old_v]
            current.qacc_warmstart[new_v] = before.qacc_warmstart[old_v]
            current.qfrc_applied[new_v] = before.qfrc_applied[old_v]
            current.xfrc_applied[old_bodies] = before.xfrc_applied
            current.ctrl[:] = current.qpos[model.jnt_qposadr[model.actuator_trnid[:,0]]]
            state = integration_state(model,current)
            observed = restore_integration_state(model,state)
            for field, index in (('xpos',old_bodies),('xmat',old_bodies),
                                ('geom_xpos',new_geoms),('geom_xmat',new_geoms)):
                if not np.array_equal(getattr(before,field),getattr(observed,field)[index]):
                    raise ValueError('Target hand attachment changed the original passive world pose')
            states[name] = state
    return states


def prepare(parent, templates, output, *, execution=None, review=None, geometry_only=False):
    """Publish a new physical base with a source-clock target and no old robot commands."""
    import mujoco as mj
    from agent_retarget.scene_init.background import compiled_body_bindings, write_compiled_membership

    parent, output = Path(parent).resolve(), Path(output).resolve()
    templates = {side: Path(path).resolve() for side, path in templates.items()}
    if output.exists():
        raise FileExistsError(output)
    if not templates or templates.keys() - {'left','right'}:
        raise ValueError('Provide at least one explicitly sided replacement hand')
    model_hash = digest(parent/'model.mjb')
    source_authority = _verify_source_model(parent, model_hash, execution, review)
    old, original = restore(parent)
    if geometry_only:
        if old.nu or any(mj.mj_name2id(old, mj.mjtObj.mjOBJ_SITE, side+'_palm') >= 0 for side in ('left','right')):
            raise ValueError('The Prelude geometry input must contain no target hands or actuators')
        previous = {}
    else:
        previous = _hand_bodies(old)
    spec = mj.MjSpec.from_file(str(parent/'scene.xml'))
    for body, _ in previous.values():
        spec.delete(spec.body(body))
    if geometry_only:
        restore_named_physics_spec(spec,old)
    spec.copy_during_attach = True
    vendors = {side: _attach_hand(spec, side, path,native_contacts=geometry_only)
               for side, path in templates.items()}
    model = spec.compile()
    mounted = _hand_bodies(model)
    old_joints, new_joints, geoms = _preserve_scene(old, model, previous, mounted)
    hand_receipts = {side: _verify_hand(model, vendor, side) for side, vendor in vendors.items()}
    for key in ('timestep', 'gravity', 'wind', 'density', 'viscosity', 'integrator', 'solver',
                'cone', 'iterations', 'ls_iterations', 'tolerance', 'disableflags', 'enableflags'):
        value = getattr(old.opt, key)
        if np.ndim(value):
            getattr(model.opt, key)[:] = value
        else:
            setattr(model.opt, key, value)

    source_pos, qpos = [_native_slots(m, joints, 'qpos') for m, joints in ((old,old_joints),(model,new_joints))]
    source_vel, qvel = [_native_slots(m, joints, 'dof') for m, joints in ((old,old_joints),(model,new_joints))]
    _restore_serialized_fields(old, model, source_vel, qvel, ('dof_damping', 'dof_armature', 'dof_frictionloss'))
    model.qpos0[qpos] = old.qpos0[source_pos]
    model.qpos_spring[qpos] = old.qpos_spring[source_pos]
    mj.mj_setConst(model, mj.MjData(model))
    data = mj.MjData(model)
    data.time = original.time
    data.qpos[qpos] = original.qpos[source_pos]
    data.qvel[qvel] = original.qvel[source_vel]
    _match(old, model, 'equality', range(old.neq), range(model.neq))
    data.eq_active[:] = original.eq_active
    data.ctrl[:] = data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    mj.mj_forward(model, data)
    if geometry_only:
        states = _preserve_initializations(parent, old, model, source_pos, qpos, source_vel, qvel, geoms)
    else:
        states = dict(episode_initial_state=integration_state(model, data))
    bindings = _rebind(model, _read(parent/'BINDINGS.json'))
    background = _rebind(model, _read(parent/'BACKGROUND_BINDINGS.json')) if (parent/'BACKGROUND_BINDINGS.json').is_file() else []
    compiled_body_bindings(model, bindings + background)
    assert_passive_objects(model, data, bindings + background)
    contacts = verify_object_contact_paths(model, bindings + background, sorted(templates))
    if geometry_only:
        from agent_retarget.rua.native_instance_identity import compiled_scene_membership
        object_ids = compiled_scene_membership(parent)['tracked_object_ids']
    else:
        with np.load(parent/'reference.npz', allow_pickle=False) as reference:
            source = {key: reference[key] for key in ('time_s','object_ids','object_poses')}
            source.update(passive_qpos=reference['qpos'][:,source_pos], passive_qvel=reference['qvel'][:,source_vel],
                          passive_qpos_addresses=qpos, passive_qvel_addresses=qvel)
        object_ids = source['object_ids'].tolist()

    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.mounted-hands-') as temp:
        target = Path(temp)/'prepared'
        target.mkdir()
        for name in ('SUPPORTS.json', 'RECONSTRUCTED_BACKGROUND.json', 'ASSETS.json', 'ASSET_CAPABILITIES.json',
                     'COLLISION_PROVIDER.json', 'INPUT_ADMISSION.json', 'source_scope.json', 'stages.json',
                     'CANONICAL_SOURCE.npz', 'ARENA_GROUND.json'):
            if (parent/name).is_file():
                shutil.copyfile(parent/name, target/name)
        (target/'scene.xml').write_text(spec.to_xml())
        mj.mj_saveModel(model, str(target/'model.mjb'))
        model_sha = digest(target/'model.mjb')
        registered = _read(target/'RECONSTRUCTED_BACKGROUND.json')['objects'] if (target/'RECONSTRUCTED_BACKGROUND.json').is_file() else []
        write_compiled_membership(target, model, bindings + background, registered,
                                  object_ids, _read(target/'SUPPORTS.json'))
        if (parent/'OBSERVED_SCENE_BINDING.json').is_file():
            dump(target/'OBSERVED_SCENE_BINDING.json', dict(_read(parent/'OBSERVED_SCENE_BINDING.json'),
                                                           model_sha256=model_sha))
        dump(target/'BINDINGS.json', bindings)
        if background:
            dump(target/'BACKGROUND_BINDINGS.json', background)
        atomic_npz(np.savez, target/'INITIALIZATION.npz', **states)
        dump(target/'INITIALIZATION.json', dict(kind='new_hand_unfitted', passive_positions_and_velocities_preserved=True,
                                                original_hand_state_reused=False, contact_warmstart_reinitialized=True,
                                                simulation_steps=0))
        if not geometry_only:
            atomic_npz(np.savez, target/'OBJECT_REFERENCE.npz', **source)
        protocol_path = parent/'protocol.json'
        protocol = _read(protocol_path) if not geometry_only or protocol_path.is_file() else {}
        if geometry_only:
            admission = _read(target/'INPUT_ADMISSION.json')
            dump(target/'INPUT_ADMISSION.json',dict(admission,scene_model_scope='objects_and_mounted_target_hand',
                physical_model_sha256=model_sha,initial_state_sha256=digest(target/'INITIALIZATION.npz'),
                accepted_object_model_sha256=model_hash))
        for key in ('reference_sha256','robot_reference_selection_sha256','bound_native_target_proposal_sha256',
                    'target_hand_adaptation','target_hand_proposal_owner'):
            protocol.pop(key, None)
        protocol.update(robot={side: row['family'] for side, row in hand_receipts.items()},
                        scene_sha256=digest(target/'scene.xml'), model_sha256=model_sha, physical_model_sha256=model_sha,
                        initialization_sha256=digest(target/'INITIALIZATION.npz'))
        dump(target/'protocol.json', protocol)
        provenance = (dict(source_scene_sha256=digest(parent/'scene.xml'),
                           source_initialization_sha256=digest(parent/'INITIALIZATION.npz'),
                           retained_initialization_states=sorted(states), physics_steps=0)
                      if geometry_only else
                      dict(source_reference_sha256=digest(parent/'reference.npz'),
                           object_reference_sha256=digest(target/'OBJECT_REFERENCE.npz')))
        dump(target/'EMBODIMENT_SWITCH.json', dict(source_model_sha256=model_hash, source_authority=source_authority,
             model_sha256=model_sha, template_sha256={side:digest(path) for side,path in templates.items()},
             mounted_hands=hand_receipts, collision_paths=contacts, retained_passive_geometries=len(geoms),
             new_hand_reference_ready=False, **provenance))
        target.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--left', type=Path)
    parser.add_argument('--right', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--accepted-execution', type=Path)
    parser.add_argument('--source-review', type=Path)
    args = parser.parse_args()
    prepare(args.parent, {side:getattr(args, side) for side in ('left','right') if getattr(args, side)},
            args.output, execution=args.accepted_execution, review=args.source_review)
