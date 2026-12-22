"""Compile the first accepted set of source assets under Prelude ownership."""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
import hashlib
import io
import json

import numpy as np
import trimesh

from agent_retarget.common import verified_digest as digest, dump
from agent_retarget.rgbd.prepare_physical_assets import prepare, PARAMETERS, _prepare_locked
from agent_retarget.retarget.annotated_source import SCHEMA
from agent_retarget.scene_init.pipeline import Settings, prepare_scene, initialize
from .prelude_oakink_assets import dependency_paths

def collision_source(visual):
    """Weld export-format seams without changing any triangle or visual asset."""
    mesh = trimesh.load(visual, force='mesh')
    if mesh.is_watertight:
        return visual
    triangles = mesh.triangles.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if not mesh.is_watertight or not np.array_equal(mesh.triangles, triangles):
        return visual
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh)
    target = visual.with_name(visual.stem + '.collision-input.obj')
    mesh.export(target, digits=17)
    exported = trimesh.load(target, force='mesh')
    if not np.array_equal(exported.triangles, triangles):
        return visual
    return target


def bound_collision_proxy(specification, object_id, visual):
    binding = specification[object_id]
    if binding['current_mesh_sha256'] != digest(visual):
        raise ValueError(f'Precomputed collision proxy has a different visual source for {object_id}')
    parts = []
    for filename, signature in binding['convex_sha256'].items():
        path = Path(filename)
        if digest(path) != signature:
            raise ValueError(f'Precomputed collision proxy changed for {object_id}: {path.name}')
        mesh = trimesh.load(path, force='mesh')
        if not mesh.is_watertight or not mesh.is_convex or mesh.volume <= 0:
            raise ValueError(f'Invalid precomputed convex solid for {object_id}: {path.name}')
        parts.append(path)
    if not parts:
        raise ValueError(f'Precomputed collision proxy has no parts for {object_id}')
    return parts



@timed("prelude.collision_assets")
def physical_asset(visual, cache, read_only_caches):
    """Reproduce the original collider input independently of the released render material."""
    visual = Path(visual)
    import fcntl
    from importlib.metadata import version
    identity=json.dumps([digest(visual),version('trimesh'),'released-obj-metric-seam-weld-v1'])
    folder=Path(cache)/'normalized_inputs'/hashlib.sha256(identity.encode()).hexdigest()
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'claim.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=folder/'INPUT.json'
        if record.is_file():
            previous=json.loads(record.read_bytes())
            if previous['identity']!=identity or previous['file']!=Path(previous['file']).name:
                raise ValueError('Normalized collision source changed')
            mesh=folder/previous['file']
            sha=digest(mesh)
            if sha!=previous['sha256']:
                raise ValueError('Normalized collision bytes changed')
        else:
            normalized=folder/'source.obj'
            raw=trimesh.load(io.BytesIO(visual.read_bytes()),file_type='obj',force='mesh',
                             skip_materials=True,process=False)
            raw.export(normalized)
            mesh=collision_source(normalized)
            sha=digest(mesh)
            dump(record,dict(identity=identity,file=mesh.name,sha256=sha))
    key = hashlib.sha256((sha+json.dumps(PARAMETERS, sort_keys=True)).encode()).hexdigest()
    for bank in read_only_caches:
        slot = Path(bank)/key
        receipt = slot/'ASSET.json'
        if receipt.is_file():
            data = json.loads(receipt.read_bytes())
            hulls = [Path(p).name for p in data['collision_paths']]
            if (not hulls or len(set(hulls)) != len(hulls) or len(hulls) != data['hulls']
                    or set(data['files']) != {'source.obj', *hulls}
                    or any(Path(n).name != n for n in data['files'])):
                raise ValueError('Incomplete shared collision cache manifest')
            _, verified = _prepare_locked(mesh, sha, slot)
            # Keep current input provenance; archived case paths are not current inputs.
            return mesh, dict(verified, source_asset=str(mesh))
    _, result = prepare(mesh, cache)
    return mesh, result

@timed("prelude.scene_compile")
def finish_source(root,source,args,motion,context,geometry,ids,meshes,assets,topology, *, input_root=None, registered_background=(), prior_native_prefixes=None, operation=None, prior_context_indices=None, scene_only=False, retained_physics=None):
    inputs = Path(input_root or root)
    from agent_retarget.scene_init.assets import asset_inventory
    inventory=asset_inventory(context,ids,topology)
    if any(not entry['ready'] for entry in inventory):
        raise ValueError('Native asset inventory is incomplete')
    manifest=inputs/'INPUT.json'
    proxy_specification = json.loads(args.collision_proxy.read_text()) if args.collision_proxy else None
    if proxy_specification is not None and set(proxy_specification) != set(ids):
        raise ValueError('Precomputed collision proxy must separately bind every exact source object')
    native_parts={oid:entry for entry in inventory if entry.get('model_path') for oid in entry['parts']}
    from agent_retarget.scene_init.functional_collision import cached_convex, rigid_solid_members
    rigid = rigid_solid_members(operation)
    for oid, entry in native_parts.items():
        assets[oid]['physical']={k:entry.get(k) for k in
                                 ('asset_id','kind','model_sha256','registry_alias','functional_scope')}

    def collision_for(oid):
        # Native installation is validated before spending time on unrelated assets.
        if proxy_specification is not None:
            parts = bound_collision_proxy(proxy_specification, oid, meshes[oid])
            assets[oid]['physical'] = proxy_specification[oid]
            return parts
        physical = cached_convex(meshes[oid], args.cache, approximate=rigid[oid]['approximate']) if oid in rigid else None
        if physical is None:
            _, physical = physical_asset(meshes[oid], args.cache, args.read_only_caches)
        assets[oid]['physical'] = physical
        return [Path(p) for p in physical['collision_paths']]

    scene = root/'scene'
    robot = None if scene_only else args.robot
    result = prepare_scene(robot, motion, context, meshes, collision_for, topology, scene,
                           Settings(reuse_floor_for_coplanar_supports=scene_only),
                           activate_hand_contacts=not scene_only, inferred_support_multiccd=True, registered_background=registered_background,
                           prior_native_prefixes=prior_native_prefixes, prior_context_indices=prior_context_indices, retained_physics=retained_physics)
    if not result['prepared']:
        raise ValueError('Scene needs an explicit mechanism: ' + str(result))
    dump(root/'ASSET_RECEIPT.json', assets)
    initialize(result['model'], result['initial_qpos'], result['initial_qvel'], scene,
               measure_installed_scene=True)
    collision_profile = ('registered_native' if len(native_parts)==len(ids) else
                         'registered_and_rigid' if native_parts else
                         'precomputed_kinematic_pilot' if args.collision_proxy else 'flash-coacd32-pinned')
    # Bind the policy receipt to the installed geometry without changing the released visual.
    if any(row.get('physical', {}).get('rigid_solid_report') for row in assets.values()):
        collision_profile += '+prelude-rigid-solid-v1'
    dump(scene/'COLLISION_PROVIDER.json', dict(profile=collision_profile, objects=assets))
    dump(scene/'INPUT_ADMISSION.json', dict(source_sequence=source, task_results_consulted=False, target_hand_proposal_owner="kinematics",
        **({'scene_model_scope': 'objects_only'} if scene_only else {'scene_reset_robot_pose':'unchanged_compiled_template'}),
        target_hand_ik_executed=False,
        source_motion_sha256=digest(inputs/'motion.npz'), human_geometry_sha256=digest(inputs/'hand_geometry.npz'),
        source_context_sha256=digest(inputs/'CONTEXT.json'), physical_model_sha256=digest(scene/'model.mjb'),
        initial_state_sha256=digest(scene/'INITIALIZATION.npz'),
        source_meshes_sha256={k:digest(v) for k,v in meshes.items()}))
    print(source, 'compiled scene and first-frame reset', flush=True)

    original_inputs = {n: str(inputs/n) for n in ('ORIGINAL_SOURCE.json','camera.npz', 'camera.json', 'body_context.npz',
                         'ORIGINAL_GT.json', 'REMOTE_RGB_RECEIPT.json')}
    original_inputs['ASSET_RECEIPT.json'] = str(root/'ASSET_RECEIPT.json')
    original_inputs.update({str(file.relative_to(inputs)):str(file) for file in dependency_paths(meshes,assets)})
    for entry in topology.values():
        native=(entry.get('evidence') or {}).get('native') if isinstance(entry.get('evidence'),dict) else None
        if native:
            for path,signature in {**native['input_sha256'],native['path']:native['sha256']}.items():
                if digest(path)!=signature:
                    raise ValueError('USDCraft source or compiled artifact changed: '+path)
                original_inputs['native/'+entry['root_component_id']+'/'+str(path)] = str(path)
    if args.topology:
        original_inputs['physical_topology.json'] = str(args.topology.resolve())
    if args.registry or topology:
        dump(root/'REGISTERED_TOPOLOGY.json',topology)
        original_inputs['physical_topology_registered.json']=str(root/'REGISTERED_TOPOLOGY.json')
    if args.collision_proxy:
        original_inputs['precomputed_collision.json'] = str(args.collision_proxy.resolve())
    paths = [inputs/'motion.npz', inputs/'hand_geometry.npz', inputs/'CONTEXT.json', manifest,
             *meshes.values(), *[Path(p) for p in original_inputs.values()],
             *[inputs/row['rgb'] for row in json.loads(manifest.read_text())['frames']],
             *[p for p in scene.iterdir() if p.is_file()]]
    descriptor = root/'PROVIDED.json'
    dump(descriptor, dict(schema=SCHEMA, dataset='OakInk2', source_id=source, key='oakink2_' + source,
             motion=str(inputs/'motion.npz'), geometry=str(inputs/'hand_geometry.npz'), context=str(inputs/'CONTEXT.json'),
             scene=str(scene), meshes={k:str(v) for k,v in meshes.items()}, active_hands=['left','right'],
             original_inputs=original_inputs, input_sha256={str(p):digest(p) for p in paths}))
    return descriptor
