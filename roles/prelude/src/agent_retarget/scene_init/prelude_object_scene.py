"""Rebase existing reconstructed scenes to a robot-free Prelude model."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from agent_retarget.common import dump, verified_digest as digest


def remove_target_hands(parent, output):
    """Retain the authored objects and their source initial state, then settle without hands."""
    import mujoco

    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.hand_scene_swap import (
        _hand_bodies, _match, _native_slots, _preserve_scene, _rebind, _restore_serialized_fields, restore_named_physics_spec,
    )
    from .background import write_compiled_membership
    from .pipeline import Settings, initialize

    parent, output = Path(parent).resolve(strict=True), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    model_path = parent/'model.mjb'
    reset_path = parent/'INITIALIZATION.npz'
    admission = json.loads((parent/'INPUT_ADMISSION.json').read_bytes())
    if (admission.get('physical_model_sha256') != digest(model_path)
            or admission.get('initial_state_sha256') != digest(reset_path)):
        raise ValueError('Cannot migrate a changed scene binary or initial state')
    original = mujoco.MjModel.from_binary_path(str(model_path))
    previous_hands = _hand_bodies(original)
    spec = mujoco.MjSpec.from_file(str(parent/'scene.xml'))
    source_xml_meshes = {g.meshname for g in spec.geoms if g.meshname}
    for root, _ in previous_hands.values():
        spec.delete(spec.body(root))
    restore_named_physics_spec(spec,original)
    remaining_meshes = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in remaining_meshes and (mesh.name in source_xml_meshes or mesh.name.startswith(('left_','right_'))):
            spec.delete(mesh)
    model = spec.compile()
    if model.nu or any(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,side+'_palm') >= 0
                       for side in ('left','right')):
        raise ValueError('Removing target hands did not produce an object-only scene')
    old_joints, joints, geoms = _preserve_scene(original, model, previous_hands, {})
    _match(original, model, 'equality', range(original.neq), range(model.neq))
    old_q, q = (_native_slots(m, j, 'qpos') for m,j in ((original,old_joints),(model,joints)))
    old_v, v = (_native_slots(m, j, 'dof') for m,j in ((original,old_joints),(model,joints)))
    _restore_serialized_fields(original, model, old_v, v, ('dof_damping','dof_armature','dof_frictionloss','dof_solref','dof_solimp'))
    model.qpos0[q] = original.qpos0[old_q]
    model.qpos_spring[q] = original.qpos_spring[old_q]
    with np.load(reset_path, allow_pickle=False) as archive:
        old_reset = restore_integration_state(original,archive['source_initial_state'])
    config = json.loads((parent/'INITIALIZATION.json').read_bytes())
    settings = Settings(timestep_s=float(original.opt.timestep),
                        settling_s=config['settling_s'], verification_s=config['verification_s'])
    positions = model.qpos0.copy()
    velocities = np.zeros(model.nv)
    positions[q] = old_reset.qpos[old_q]
    velocities[v] = old_reset.qvel[old_v]
    mujoco.mj_setConst(model,mujoco.MjData(model))

    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix='.object-scene-') as scratch:
        scene = Path(scratch)/'scene'
        scene.mkdir()
        for name in ('ASSETS.json','ASSET_INVENTORY.json','ASSET_CAPABILITIES.json','SUPPORTS.json',
                     'CANONICAL_SOURCE.npz','RECONSTRUCTED_BACKGROUND.json','COLLISION_PROVIDER.json',
                     'ARENA_GROUND.json','SUPPORT_REVISION.json'):
            if (parent/name).is_file():
                shutil.copyfile(parent/name,scene/name)
        bindings = _rebind(model,json.loads((parent/'BINDINGS.json').read_bytes()))
        separate_path = parent/'BACKGROUND_BINDINGS.json'
        separate = _rebind(model,json.loads(separate_path.read_bytes())) if separate_path.is_file() else []
        dump(scene/'BINDINGS.json',bindings)
        if separate:
            dump(scene/'BACKGROUND_BINDINGS.json',separate)
        (scene/'scene.xml').write_text(spec.to_xml())
        mujoco.mj_saveModel(model,str(scene/'model.mjb'))
        registered_file = scene/'RECONSTRUCTED_BACKGROUND.json'
        registered = json.loads(registered_file.read_bytes())['objects'] if registered_file.is_file() else []
        tracked = [row['object_id'] for row in bindings if row.get('reference_scope') == 'released_motion_track']
        if not tracked:
            raise ValueError('Missing released source object bindings in the parent scene')
        if (scene/'CANONICAL_SOURCE.npz').is_file():
            with np.load(scene/'CANONICAL_SOURCE.npz',allow_pickle=False) as canonical:
                if set(tracked) != set(map(str,canonical['object_ids'])):
                    raise ValueError('Retained source object inventory changed')
        members = {row['object_id']:row for row in (*bindings,*separate)}
        write_compiled_membership(scene,model,list(members.values()),registered,tracked,
                                  json.loads((scene/'SUPPORTS.json').read_bytes()))
        initialize(model,positions,velocities,scene,cfg=settings,measure_installed_scene=True)
        with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as archive:
            new_reset = restore_integration_state(model,archive['source_initial_state'])
        if not (np.array_equal(new_reset.qpos[q],old_reset.qpos[old_q])
                and np.array_equal(new_reset.qvel[v],old_reset.qvel[old_v])
                and np.array_equal(new_reset.eq_active,old_reset.eq_active)):
            raise ValueError('Removing hands changed the source initial object state or mechanism activation')
        admission.pop('scene_reset_robot_pose',None)
        admission.update(scene_model_scope='objects_only',target_hand_ik_executed=False,
                         target_hand_proposal_owner='kinematics',physical_model_sha256=digest(scene/'model.mjb'),
                         initial_state_sha256=digest(scene/'INITIALIZATION.npz'))
        dump(scene/'INPUT_ADMISSION.json',admission)
        result = dict(parent_model_sha256=digest(model_path),parent_initialization_sha256=digest(reset_path),
                      model_sha256=admission['physical_model_sha256'],initialization_sha256=admission['initial_state_sha256'],
                      robot_bodies_removed=original.nbody-model.nbody,robot_actuators=int(model.nu),
                      scene_geoms_preserved=len(geoms),scene_joints_preserved=len(joints),source_pose_unchanged=True,
                      source_velocity_unchanged=True,mechanism_activation_unchanged=True,
                      authored_assets_rebuilt=False,requires_functional_acceptance=True)
        dump(scene/'OBJECT_SCENE_MIGRATION.json',result)
        scene.rename(output)
    return result
