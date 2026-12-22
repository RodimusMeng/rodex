"""Admission checks for independently reconstructed, passive scene context."""
from pathlib import Path
import json
import numpy as np
from .assets import sha


def fixed_environment(record):
    if record.get('owner_fixed_placement') is True:
        support = record.get('support_reference',{})
        if support.get('kind') != 'stationary_observation' or not any(
                item.get('source_frames') for item in support.get('evidence',())):
            raise ValueError('An owner-fixed support needs its recorded source frames')
        return True
    if record.get('usdcraft_native') and record.get('usdcraft_registered_fixed'):
        from agent_retarget.rua.prelude_scene_scope import scope_by_id
        source=record.get('native_placement_source') or {}
        ref=source.get('card') or {}
        if not ref.get('path') or sha(ref['path'])!=ref.get('sha256'):
            raise ValueError('A fixed authored asset needs its reviewed source scope')
        scope=scope_by_id(json.loads(Path(ref['path']).read_bytes())['card'])
        if scope.get(source.get('entity_id'),{}).get('relevance')!='fixed_physical':
            raise ValueError('Fixed placement disagrees with the authored entity scope')
        return True
    return record.get('scene_geometry_role') in ('observed_working_surface','registered_fixed_fixture')


def load_prelude_assembly(binding, source, scene):
    """Admit separately reviewed supports and passive props in the current scene."""
    manifest = Path(binding['path']).resolve(strict=True)
    if sha(manifest) != binding['sha256']:
        raise ValueError('Reviewed scene assembly changed')
    content = json.loads(manifest.read_text())
    if content.get('schema') != 'dex-reviewed-prelude-scene-assembly-v1':
        raise ValueError('Use a reviewed Prelude scene assembly manifest')
    for key, path in (('source', source),('scene', scene)):
        current = Path(path).resolve(strict=True)
        expected = content[key]
        if Path(expected['path']).resolve()!=current or sha(current)!=expected['sha256']:
            from agent_retarget.rgbd.scene_appearance import geometry_ancestor
            if key!='scene' or not geometry_ancestor(current,expected):
                raise ValueError(f'Reviewed scene assembly belongs to another {key}')
    entries = content['fixtures']
    if not entries or len({row['object_id'] for row in entries})!=len(entries):
        raise ValueError('Reviewed scene assembly needs distinct scene entity IDs')
    for row in entries:
        if (row.get('scene_geometry_role') not in ('registered_fixed_fixture','registered_passive_prop')
                or row.get('placement_scene')!=content['scene']):
            raise ValueError('Registered scene geometry needs the current scene and an explicit fixed or passive role')
        validate_registration(row,())
        if row.get('placement_session') is None and row.get('placement_selection') is None:
            raise ValueError('Formal scene assembly requires an accepted placement session')
        if selection := row.get('placement_selection'):
            if json.loads(Path(selection['path']).read_text())['source'] != content['source']:
                raise ValueError('Selected scene geometry belongs to another source')
    return entries


def _selected_context_placement(binding, candidate, placement):
    """Verify the reviewed output of Prelude's normal two-step placement tool."""
    from agent_retarget.rua.image_delivery import verify_received_images

    path = Path(binding['path'])
    if sha(path) != binding['sha256']:
        raise ValueError('Context placement selection changed')
    record = json.loads(path.read_text())
    if (record.get('scope') != 'prelude_source_scene_placement'
            or record['candidate'] != placement['candidate'] or record['placement'] != candidate
            or record['scene'] != placement['scene'] or not record['reason'].strip()):
        raise ValueError('Context placement selection does not bind the current candidate')
    inputs = [item['image'] for item in placement['overlays']]
    views = record['views']
    if len(inputs) < 2 or [item['image'] for item in views] != inputs:
        raise ValueError('Context placement selection requires two independent reprojections')
    for item in views:
        receipt = Path(item['receipt']['path'])
        if (sha(receipt) != item['receipt']['sha256'] or sha(item['image']['path']) != item['image']['sha256']
                or item['record']['image_sha256'] != item['image']['sha256']
                or item['record'] not in verify_received_images(receipt)
                or json.loads((receipt.parent/'call.json').read_text()).get('stage') != 'reference.prelude'):
            raise ValueError('Use actually received current Prelude placement images')
    return True


def validate_registration(record,existing_ids):
    if not record.get('registration_accepted'):raise ValueError('Unverified background registration')
    if record.get('scene_geometry_role')=='calibrated_bearing_box':
        from agent_retarget.rua.prelude_measured_support import verify_geometry
        verify_geometry(record)
        if not fixed_environment(record):raise ValueError('Measured stationary bearing must remain fixed.')
    if record['object_id'] in existing_ids:raise ValueError('Background identity collides with source')
    if record.get('geometry_scale')!=1.:raise ValueError('Registered metric mesh must use unit runtime scaling')
    if sha(record['mesh_path'])!=record['mesh_sha256']:raise ValueError('Registered geometry changed')
    template=record.get('template_geometry')
    if template is not None:
        receipt=Path(template['path'])
        if sha(receipt)!=template['sha256']:raise ValueError('Estimated template geometry receipt changed')
        shape=json.loads(receipt.read_text())
        if (Path(shape['derived_mesh']).resolve()!=Path(record['mesh_path']).resolve()
                or shape['derived_mesh_sha256']!=record['mesh_sha256']
                or shape['template_asset_id']!=template['template_asset_id']
                or sha(shape['template_mesh'])!=shape['template_mesh_sha256']
                or shape.get('metric_mesh_units_to_m')!=1.
                or shape.get('original_template_modified') is not False
                or shape.get('original_tracked_objects_modified') is not False):
            raise ValueError('Estimated geometry must bind its original template and derived metric mesh')
    if record.get('scene_geometry_role')=='observed_working_surface':
        evidence=record['surface_evidence'];path=Path(evidence['path'])
        if sha(path)!=evidence['sha256']:raise ValueError('Observed surface evidence changed')
        value=json.loads(path.read_text())
        boundary=value.get('schema')=='dex-observed-boundary-support-v1'
        anchored=value.get('schema')=='dex-source-anchored-support-v1'
        if anchored:
            facts=value['estimate']['anchor_facts']
            if (not record.get('local_support') or not value.get('local_support')
                    or not facts or not value.get('source_frame_preserved')
                    or value.get('original_assets_modified') is not False
                    or value.get('absolute_depth_certified') is not False
                    or len(set(value['stationary_evidence']['source_frames']))<2
                    or not np.isfinite(value['estimate']['anchor_height_spread_m'])):
                raise ValueError('Bind the actual observed source-anchored local support estimate.')
        if boundary:
            bound=value['boundary_record']
            if (not record.get('local_support') or not value.get('local_support')
                    or sha(bound['path'])!=bound['sha256']
                    or len(set(value['stationary_evidence']['source_frames']))<2
                    or not np.isfinite(value['estimate']['maximum_reprojection_px'])):
                raise ValueError('Bind the actual calibrated, observed local support estimate.')
        if ((not boundary and not anchored and value.get('schema')!='dex-observed-common-support-surface-v1')
                or value.get('original_gt_or_trajectory_used') is not anchored
                or (not boundary and not anchored and value.get('relation_contact_within_existing_profile') is not True)
                or value.get('mesh_sha256')!=record['mesh_sha256']
                or not record.get('environment_stationary')
                or not np.allclose(value['estimate']['world_from_plane'],record['initial_transform_world'],atol=1e-10,rtol=0)):
            raise ValueError('Static observed surface requires its actual finite source-frame estimate and stationary relation')
        for name,signature in value['input_sha256'].items():
            if sha(name)!=signature:raise ValueError('Observed surface source evidence changed')
    if record.get('scene_geometry_role') in ('registered_fixed_fixture','registered_passive_prop'):
        candidate = record['placement_review']
        session = record.get('placement_session')
        for item in ([candidate, session] if session else [candidate]):
            if sha(item['path'])!=item['sha256']:
                raise ValueError('Registered scene placement review changed')
        placement = json.loads(Path(candidate['path']).read_text())
        review = json.loads(Path(session['path']).read_text()) if session else {}
        review_value = review.get('value') or {}
        selected = review_value.get('candidate') == placement.get('candidate')
        if record['scene_geometry_role'] == 'registered_passive_prop':
            candidates = review_value.get('candidates')
            selected = (isinstance(candidates, list)
                        and candidates.count(placement.get('candidate')) == 1
                        and placement.get('entity_id') == record['object_id'])
        if selection := record.get('placement_selection'):
            if session is not None or placement.get('entity_id') != record['object_id']:
                raise ValueError('Use one placement authority for the exact scene entity')
            selected = _selected_context_placement(selection, candidate, placement)
        elif not session and record['scene_geometry_role']=='registered_passive_prop':
            observations=placement.get('source_views',[])
            selected=(placement.get('schema')=='dex-projected-passive-prop-diagnostic-v1'
                and placement.get('entity_id')==record['object_id']
                and placement.get('scope')=='diagnostic'
                and len({row['frame_index'] for row in observations})>=2
                and all(sha(row['image']['path'])==row['image']['sha256'] for row in observations))
        elif review.get('status')!='stage_complete' or review_value.get('state')!='ready':
            selected=False
        if (not placement.get('candidate') or not selected
                or record.get('environment_stationary') is not fixed_environment(record)
                or placement.get('numerical_placement_pass') is not True
                or placement.get('scene')!=record['placement_scene']
                or placement.get('mesh',{}).get('sha256')!=record['mesh_sha256']
                or placement.get('initial_transform_world')!=record['initial_transform_world']):
            raise ValueError('Registered scene geometry requires its accepted attributed placement')
        if color := record.get('visual_rgba'):
            rgba = np.asarray(color, dtype=float)
            if (rgba.shape != (4,) or not np.isfinite(rgba).all() or np.any(rgba < 0) or np.any(rgba > 1)
                    or rgba[3] != 1 or color != placement.get('visual_rgba')):
                raise ValueError('Registered proxy display color must use the accepted RGB evidence')
        if appearance := record.get('native_appearance'):
            from .native_appearance import rigid_appearance
            # Normal placement binds the native URDF via its collision receipt.
            # Diagnostics can bind it directly alongside the measured contours.
            compile_binding = placement.get('compiled_asset')
            if compile_binding is None and (collision := placement.get('collision_proof')):
                collision_file = Path(collision['path'])
                if sha(collision_file) != collision['sha256']:
                    raise ValueError('Registered asset collision receipt changed')
                compiled_path = json.loads(collision_file.read_text()).get('native_urdf')
                if compiled_path:
                    compile_binding = dict(path=compiled_path,sha256=sha(compiled_path))
            if compile_binding != appearance['urdf'] or rigid_appearance(
                    appearance['urdf']['path']) != appearance:
                raise ValueError('Authored appearance must use the same compiled asset as the placement')
        if set(record['collision_sha256']) != set(record['collision_paths']) or any(
                sha(path)!=signature for path,signature in record['collision_sha256'].items()):
            raise ValueError('Registered scene collision geometry changed')
    pose=np.asarray(record['initial_transform_world'],dtype=float)
    if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):raise ValueError('Invalid registered transform')
    R=pose[:3,:3]
    if not np.allclose(R.T@R,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(R),1):raise ValueError('Invalid registered rotation')
    if not record.get('collision_paths') or any(not Path(p).is_file() for p in record['collision_paths']):raise ValueError('Missing registered collision geometry')
    if not record.get('evidence') or not record.get('parameter_status'):raise ValueError('Missing reconstruction provenance')
    return pose


def preprocessing_context(scene, ids, poses, mesh_paths):
    """Include attributed stationary props in the existing full-scene filters.

    This is a geometry/contact diagnostic view, never an additional GT motion
    track or a kinematic constraint on the passive body during execution.
    """
    import json
    from .pipeline import support_context
    path = Path(scene)/'RECONSTRUCTED_BACKGROUND.json'
    record = json.loads(path.read_text()) if path.is_file() else {}
    context_ids,context_poses,context_meshes,assumptions=list(ids),poses,dict(mesh_paths),[]
    hashes={}
    if record.get('objects'):
        if (record.get('original_task_objects') != list(ids)
            or record.get('original_task_reference_unchanged') is not True
            or record.get('estimated_props_not_task_targets') is not True):
            raise ValueError('Background context must preserve original tracked objects')
        context_ids, context_poses, context_meshes, assumptions = support_context(
            ids, poses, mesh_paths, record['objects'])
        hashes = dict(background_context_sha256=sha(path),
            background_meshes_sha256={oid: sha(context_meshes[oid]) for oid in context_ids if oid not in ids})
    support_file=Path(scene)/'SUPPORTS.json'
    supports=json.loads(support_file.read_text())
    if 'surface_meshes' in supports:
        preprocessing_support_disks(scene)  # Validate the explicit representation.
        for item in supports['surface_meshes']:
            oid='observed_surface:'+item['component_id'];mesh=Path(item['mesh'])
            if oid in context_ids or sha(mesh)!=item['sha256']:
                raise ValueError('Observed support identity or mesh changed')
            # add_supports exported these exact vertices in simulation-world
            # coordinates. They are fixed geometry, not new object GT tracks.
            context_ids.append(oid);context_meshes[oid]=str(mesh)
            context_poses=np.concatenate([context_poses,np.broadcast_to(np.eye(4),(len(poses),1,4,4))],axis=1)
            assumptions.append(dict(object_id=oid,kind='fixed_observed_support_mesh',
                coordinates='simulation_world',source='same mesh used by scene construction',task_target=False))
        hashes['observed_supports_sha256']=sha(support_file)
        hashes['observed_support_meshes_sha256']={i['component_id']:i['sha256'] for i in supports['surface_meshes']}
    return context_ids, context_poses, context_meshes, assumptions, hashes


def preprocessing_support_disks(scene):
    """Preserve disk inputs; surface scenes use their actual fixed meshes."""
    data=json.loads((Path(scene)/'SUPPORTS.json').read_text())
    if 'disks' in data:
        return np.asarray(data['disks'],dtype=float).reshape(-1,5)
    if (data.get('geometry_schema') not in ('dex-observation-scene-v2','dex-observation-scene-v3','dex-rgb-support-scene-v1')
            or 'surface_meshes' not in data):
        raise ValueError('Unknown support representation; never silently discard geometry')
    return np.empty((0,5),dtype=float)


def audit_compiled_membership(model, bindings, registered, tracked_ids):
    """Verify each admitted context body survived compilation with its actual role.

    An untracked passive prop must be free, massive, collide, and have no control.
    This is membership/role validation, not a claim that its reconstructed pose is correct.
    """
    import mujoco
    by_id={row['object_id']:row for row in bindings}
    context_ids={row['object_id'] for row in registered}
    if any(sum(row['object_id']==ident for row in bindings)!=1 for ident in context_ids):
        raise ValueError('Compiled scene context entity IDs are missing or duplicated')
    rows=[]
    for record in registered:
        ident=record['object_id']
        if ident in tracked_ids or ident not in by_id:
            raise ValueError(f'Context body {ident} omitted or incorrectly designated as a motion target')
        binding=by_id[ident];body=model.body(binding['body_name']).id
        fixed=fixed_environment(record)
        if binding.get('reference_scope')!='estimated_initial_environment_pose':
            raise ValueError(f'Context body {ident} has an invalid reference scope')
        joints=[j for j in range(model.njnt) if model.jnt_bodyid[j]==body]
        geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g]==body
               and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not geoms:
            raise ValueError(f'Context body {ident} has no enabled collision geometry')
        if fixed:
            if joints or binding['kind']!='fixed_environment':
                raise ValueError(f'Fixed context {ident} must remain fixed')
        else:
            if (binding['kind']!='free_component' or len(joints)!=1
                    or model.jnt_type[joints[0]]!=mujoco.mjtJoint.mjJNT_FREE
                    or model.body_mass[body]<=0):
                raise ValueError(f'Passive context {ident} requires an independent massive free body')
            transmissions={int(model.actuator_trnid[a,0]) for a in range(model.nu)
                if model.actuator_trntype[a] in (mujoco.mjtTrn.mjTRN_JOINT,mujoco.mjtTrn.mjTRN_JOINTINPARENT)}
            if transmissions.intersection(joints):
                raise ValueError(f'Passive context {ident} may not be actuated')
        rows.append(dict(object_id=ident,scene_geometry_role=record.get('scene_geometry_role','legacy_untyped_dynamic_context'),
            native_body=binding['body_name'],free_body=not fixed,source_pose_track_required=False,
            collision_geometry_count=len(geoms),body_mass_kg=float(model.body_mass[body])))
    return dict(context_objects=rows,tracked_object_ids=list(tracked_ids),membership_verified=True,
                scope='Compiled geometry and motion roles only, not task success')


def compiled_body_bindings(model, bindings):
    """Validate logical binding names against the current compiled body and joint table."""
    import mujoco

    indexed = {}
    body_names = set()
    for row in bindings:
        identity = row['object_id']
        name = row['body_name']
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if (identity in indexed or name in body_names or body < 1
                or row.get('body_id') != body):
            raise ValueError(f'{identity}: ambiguous or mismatched compiled body {name}')
        joints = tuple((model.joint(int(j)).name, int(model.jnt_type[j]))
                       for j in np.flatnonzero(model.jnt_bodyid == body))
        if joint_name := row.get('joint_name'):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if (joint < 0 or model.jnt_bodyid[joint] != body or row.get('joint_id', joint) != joint
                    or row.get('qpos_address', model.jnt_qposadr[joint]) != model.jnt_qposadr[joint]
                    or row.get('dof_address', model.jnt_dofadr[joint]) != model.jnt_dofadr[joint]):
                raise ValueError(f'{identity}: compiled joint/address mismatch for {joint_name}')
        if row['kind'] == 'free_component' and (
                len(joints) != 1 or joints[0] != (row.get('joint_name'), int(mujoco.mjtJoint.mjJNT_FREE))):
            raise ValueError(f'{identity}: expected the named native free joint')
        indexed[identity] = (name, row['kind'], row.get('reference_scope'), joints)
        body_names.add(name)
    return indexed


def verify_preserved_members(model, bindings, old_model, old_bindings, identities, *,
                             old_assets, assets, mesh_revisions=(), collision_revisions=(),
                             preserve_xml_roundoff=False):
    """Verify unchanged instances against the compiled scene, by source identity."""
    previous = compiled_body_bindings(old_model, old_bindings)
    current = compiled_body_bindings(model, bindings)
    before = {row['object_id']: row for row in old_bindings}
    after = {row['object_id']: row for row in bindings}
    for identity in identities:
        if current.get(identity) != previous[identity]:
            raise ValueError(f'{identity}: body, joint, type or role changed in the recompiled scene')
        old_binding, new_binding = before[identity], after[identity]
        old_frame = old_binding.get('body_from_source_m', np.eye(4))
        new_frame = new_binding.get('body_from_source_m', np.eye(4))
        if not np.allclose(old_frame, new_frame, rtol=0, atol=1e-9):
            raise ValueError(f'{identity}: unchanged source-to-body coordinates differ')
        if identity in mesh_revisions:
            continue  # The caller verifies an explicit, separate geometry revision.
        old_owner = old_binding.get('asset_id', identity)
        new_owner = new_binding.get('asset_id', identity)
        old_asset = old_assets.get(old_owner, {})
        new_asset = assets.get(new_owner, {})
        if old_owner != new_owner or old_asset.get('source_sha256') != new_asset.get('source_sha256'):
            raise ValueError(f'{identity}: a same-name body has a different source asset')
        body = previous[identity][0]
        for visual in (True, False):
            if not visual and identity in collision_revisions:
                continue
            if not _geometry_preserved(old_model, model, body, visual, preserve_xml_roundoff):
                role = 'visible' if visual else 'collision'
                raise ValueError(f'{identity}: a same-name body has different compiled {role} geometry')


def write_compiled_membership(folder, model, bindings, registered, tracked_ids, support_report):
    """Build membership from the saved, current model and previously attributed entities."""
    from agent_retarget.common import dump
    from agent_retarget.rgbd.observed_scene import verify_support_colliders

    folder = Path(folder)
    context_ids = {row['object_id'] for row in registered}
    roles = dict.fromkeys(tracked_ids, 'released_motion_track')
    roles.update(dict.fromkeys(context_ids, 'estimated_initial_environment_pose'))
    bindings = [dict(row, reference_scope=row.get('reference_scope', roles.get(row['object_id'])))
                for row in bindings]
    native = compiled_body_bindings(model, bindings)
    if any(identity not in native or native[identity][2] != 'released_motion_track' for identity in tracked_ids):
        raise ValueError('Compiled scene dropped or reassigned a tracked entity')
    receipt = audit_compiled_membership(model, bindings, registered, tracked_ids)
    receipt['working_supports'] = verify_support_colliders(model, support_report)
    receipt['model_sha256'] = sha(folder/'model.mjb')
    dump(folder/'SCENE_MEMBERSHIP.json', receipt)
    return receipt


def verify_derived_source_geometry(prepared, identity, asset, model_sha):
    """Prove that an attributed derivative is the visible mesh in the current body."""
    from types import SimpleNamespace
    from agent_retarget.retarget.source_observations import compiled_asset_geometry

    derivation = asset['source_geometry_derivation']
    mesh = Path(derivation['compiled_mesh']['path'])
    if (derivation['instance_id'] != identity or derivation['model_sha256'] != model_sha
            or derivation['original_source_sha256'] != asset.get('source_sha256')
            or sha(mesh) != derivation['compiled_mesh']['sha256']):
        raise ValueError(f'{identity}: revised geometry belongs to another source instance or model')
    checks, _ = compiled_asset_geometry(SimpleNamespace(meshes={identity:mesh}),prepared)
    if not checks[identity]['source_import_equivalent']:
        raise ValueError(f'{identity}: revised mesh and current compiled visible surface differ')
    return derivation

def _body_geometry(model, body, visual):
    body_id = model.body(body).id
    indices = np.flatnonzero(model.geom_bodyid == body_id)
    return sorted((model.geom(int(index)).name, int(index)) for index in indices
                  if visual == (model.geom_group[index] != 3 and not model.geom_contype[index]
                                and not model.geom_conaffinity[index])
                  and (not visual or model.geom_rgba[index, 3] > 0))


def _mesh_array(model, index, field, address, count):
    start = getattr(model, address)[index]
    length = getattr(model, count)[index]
    return getattr(model, field)[start:start + length] if start >= 0 else None


def _texture_equal(before, after, first, second):
    first, second = int(first), int(second)
    if first < 0 or second < 0:
        return first == second
    properties = ('tex_type', 'tex_width', 'tex_height', 'tex_nchannel', 'tex_colorspace')
    if any(getattr(before, field)[first] != getattr(after, field)[second] for field in properties):
        return False

    def pixels(model, index):
        start = model.tex_adr[index]
        end = model.tex_adr[index + 1] if index + 1 < model.ntex else len(model.tex_data)
        return model.tex_data[start:end]

    return np.array_equal(pixels(before, first), pixels(after, second))


def _material_equal(before, after, first, second):
    if first < 0 or second < 0:
        return first == second
    properties = ('mat_rgba', 'mat_metallic', 'mat_roughness', 'mat_emission',
                  'mat_specular', 'mat_shininess', 'mat_reflectance', 'mat_texrepeat', 'mat_texuniform')
    return (all(np.array_equal(getattr(before, field)[first], getattr(after, field)[second])
                for field in properties)
            and all(_texture_equal(before, after, i, j) for i, j in
                    zip(np.atleast_1d(before.mat_texid[first]), np.atleast_1d(after.mat_texid[second]), strict=True)))


def _geom_preserved(before, after, i, j, visual, xml_roundoff):
    """Compare one compiled geom, including its actual transformed mesh vertices."""
    import mujoco
    from scipy.spatial.transform import Rotation

    fields = ('geom_type', 'geom_size', 'geom_group', 'geom_contype', 'geom_conaffinity')
    fields += ('geom_rgba',) if visual else (
        'geom_condim', 'geom_priority', 'geom_friction', 'geom_solmix',
        'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap')
    if any(not np.array_equal(getattr(before, field)[i], getattr(after, field)[j])
                            for field in fields):
        return False
    same_pose = (np.array_equal(before.geom_pos[i], after.geom_pos[j])
                 and np.array_equal(before.geom_quat[i], after.geom_quat[j]))
    if visual and not _material_equal(before, after, before.geom_matid[i], after.geom_matid[j]):
        return False
    if before.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
        if same_pose:
            return True
        if not xml_roundoff or before.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            return False
        translation = np.linalg.norm(before.geom_pos[i] - after.geom_pos[j])
        pairs = Rotation.from_quat([before.geom_quat[i], after.geom_quat[j]], scalar_first=True)
        angle = (pairs[0].inv() * pairs[1]).magnitude()
        extent = max(before.geom_rbound[i], after.geom_rbound[j])
        if translation + angle * extent > 1e-7:
            return False
        return True
    aa, bb = before.geom_dataid[i], after.geom_dataid[j]
    mesh_fields = [('mesh_vert', 'mesh_vertadr', 'mesh_vertnum'),
                   ('mesh_face', 'mesh_faceadr', 'mesh_facenum')]
    if visual:
        mesh_fields.extend([('mesh_texcoord', 'mesh_texcoordadr', 'mesh_texcoordnum'),
                            ('mesh_facetexcoord', 'mesh_faceadr', 'mesh_facenum')])
    if any(not np.array_equal(_mesh_array(before, aa, *field), _mesh_array(after, bb, *field))
           for field in mesh_fields):
        return False
    if same_pose:
        return True
    if not xml_roundoff:
        return False
    vertices = _mesh_array(before, aa, *mesh_fields[0])
    angles = Rotation.from_quat([before.geom_quat[i], after.geom_quat[j]], scalar_first=True)
    xyz_a = angles[0].apply(vertices) + before.geom_pos[i]
    xyz_b = angles[1].apply(vertices) + after.geom_pos[j]
    if np.max(np.linalg.norm(xyz_a - xyz_b, axis=1), initial=0.) > 1e-7:
        return False
    return True


def _geometry_preserved(before, after, body, visual, xml_roundoff):
    """Compare geometry values without relying on compiled mesh or material indices."""
    a, b = _body_geometry(before, body, visual), _body_geometry(after, body, visual)
    return len(a) == len(b) and all(
        name == other and _geom_preserved(before, after, i, j, visual, xml_roundoff)
        for (name, i), (other, j) in zip(a, b))
