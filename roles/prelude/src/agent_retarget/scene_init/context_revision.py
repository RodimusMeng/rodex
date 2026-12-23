"""Version a provided scene with estimated passive context using existing tools.

Tracked source geometry/motion, robot and physics stay unchanged. This is the
shared host adapter for RUA1 scene completion, not another scene/IK pipeline.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import hashlib
import json,time
import numpy as np
from agent_retarget.common import digest,dump


def _retained_parent_inputs(record, old):
    # Original-source evidence is still referenced by the successor descriptor,
    # even when a receipt was originally stored beside the parent model.
    original = {Path(path).resolve() for path in record.get('original_inputs', {}).values()}
    return {path: checksum for path, checksum in record['input_sha256'].items()
            if not Path(path).is_relative_to(old) or Path(path).resolve() in original}


def bind_compiled_cell_components(components, parts, certificate, cell_ref, identity, tolerance):
    """Bind actual body-frame cells to the original exact production certificate."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree

    original_rows = certificate['components']
    by_path = {item['source_component_path']:item for item in original_rows}
    if (len(components) != len(parts) or len(components) != len(by_path)
            or len(by_path) != len(original_rows)
            or sorted(item['cell_index'] for item in original_rows) != list(range(len(parts)))):
        raise ValueError('Compiled cell components were omitted or duplicated')
    identities = identity['collision_sha256']
    matched, unknown, used = {}, [], set()

    def associate(index, item, original, extra=None):
        path = original['source_component_path']
        if (path in used or identities.get(path)!=original['source_component_sha256']):
            raise ValueError('Compiled cell component identity is missing or duplicated')
        used.add(path)
        matched[index]=dict(component_index=index,cell_index=original['cell_index'],
            geom_name=item['geom_name'],geom_id=item['geom_id'],mesh_name=item['mesh_name'],
            source_component_path=path,source_component_sha256=original['source_component_sha256'],
            **(extra or {}))

    for index,item in enumerate(components):
        if item['component_index'] != index:
            raise ValueError('Compiled cell component order differs from measured hulls')
        original = by_path.get(item['source_component_file'])
        if original is None:
            unknown.append((index,item))
        else:
            associate(index,item,original)
    if unknown:
        # Some XML serialization routes localize assets to preserve native
        # geom pos/quat. Paths no longer identify the original cell, so prove
        # the actual body-frame four vertices against the unused signed cells.
        path=Path(cell_ref['path'])
        if digest(path)!=cell_ref['sha256'] or not np.isfinite(tolerance) or tolerance<=0:
            raise ValueError('Exact original cell coordinate binding required')
        with np.load(path,allow_pickle=False) as data:
            points,cells=data['points'],data['elements']
        if cells.shape!=(len(parts),4) or not np.isfinite(points).all():
            raise ValueError('Original cell coordinates do not match the certified component inventory')
        unmatched=[row for row in original_rows if row['source_component_path'] not in used]
        if len(unmatched)!=len(unknown):
            raise ValueError('Missing installed cell identity or repeated source cell')
        vertices=points[cells[[row['cell_index'] for row in unmatched]]]
        tree=cKDTree(vertices.mean(axis=1))
        for index,item in unknown:
            compiled=parts[index]
            if len(compiled.vertices)!=4 or len(compiled.faces)!=4:
                raise ValueError('Localized installed cell is not a tetrahedron')
            actual=np.asarray(compiled.vertices)
            candidates=[]
            for candidate in tree.query_ball_point(actual.mean(axis=0),r=tolerance):
                distances=np.linalg.norm(actual[:,None]-vertices[candidate][None],axis=-1)
                row,col=linear_sum_assignment(distances)
                error=float(distances[row,col].max())
                if error<=tolerance:
                    candidates.append((candidate,error))
            if len(candidates)!=1:
                raise ValueError('Localized compiled tetrahedron has no unique original cell match')
            candidate,error=candidates[0]
            original=unmatched[candidate]
            actual_file=Path(item['source_component_file']) if item['source_component_file'] else None
            source_file=Path(original['source_component_path'])
            if (actual_file is None or not actual_file.is_file()
                    or digest(source_file)!=original['source_component_sha256']):
                raise ValueError('Localized installed mesh or original certified cell bytes are missing')
            associate(index,item,original,dict(actual_installed_mesh_file=str(actual_file),
                actual_installed_mesh_sha256=digest(actual_file),
                body_frame_vertex_assignment_maximum_m=error,
                binding_method='unique_unmatched_certified_tetrahedron_actual_body_frame_vertices'))
    if len(matched)!=len(by_path) or len(used)!=len(by_path):
        raise ValueError('Compiled cell components were omitted or duplicated')
    return [matched[index] for index in range(len(parts))]


def audit_geometry(source,prepared,profile,output,*,operation=None,checkpoint_key=None):
    """Actual deterministic source/import/collider measurements for the agent."""
    import trimesh
    from agent_retarget.retarget.source_observations import compiled_asset_geometry
    from .collision_audit import measure_geometry
    from .functional_collision import rigid_solid_members, verify_installed_solid
    from .geometry_shard import measure_member
    output=Path(output)
    if checkpoint_key is not None and (output.parent.name != checkpoint_key
            or len(checkpoint_key) != 64 or any(c not in '0123456789abcdef' for c in checkpoint_key)):
        raise ValueError('Geometry checkpoint does not belong to the selected measurement')
    output.mkdir(parents=True,exist_ok=checkpoint_key is not None)
    gate = None
    if operation is not None and (operation.card.get('scene_setup') or {}).get('inclusion_audit'):
        from .dexagent_admission import installed_geometry, object_alignment
        from .dexagent_admission import receiver_members, measured_receiver
        model, initial, groups, geoms, budget, identity = installed_geometry(source,prepared,operation)
        from .task_contact_window import interface_measurement
        receivers = receiver_members(operation)
        bindings = {v['object_id']:v for v in json.loads((Path(prepared)/'BINDINGS.json').read_bytes())}
        checks = {}
        def measure_group(uid, group, folder):
            result = object_alignment(model,initial,group,geoms,budget)
            if not result['ok'] or uid not in source.meshes:
                return result
            if uid in receivers:
                trial = measured_receiver(source,uid,bindings[uid],model,initial,group,geoms)
                if trial is not None:
                    result['vessel_fill'] = trial
                    if not trial['ok']:
                        result['issues'].append(
                            f"The released source has a measured opening. The sphere at {trial['ball_z_m']:.5f} m "
                            f"failed the 2 s gravity fill of the installed receiver (rim {trial['rim_z_m']:.5f} m).")
            if not result['issues']:
                window = interface_measurement(source,operation,uid,model,initial,group,geoms,bindings[uid])
                result['task_window'] = window
                result['issues'].extend(window['issues'])
            if not result['issues']:
                from .installed_mobility import measure_travel
                travel = measure_travel(operation,uid,prepared,model,bindings[uid],folder)
                if travel:
                    result['joint_travel'] = travel
                    if travel.get('status') == 'measured' and not travel['ok']:
                        result['issues'].append(travel['measurement']['verdict'])
            result['ok'] = not result['issues']
            return result
        for index, (uid, group) in enumerate(groups.items()):
            checks[uid] = measure_member(output/f'alignment_{index:03d}', checkpoint_key, uid,
                lambda dest: measure_group(uid,group,dest))
        if any(result.get('joint_travel') for result in checks.values()):
            from agent_retarget.common import verified_digest
            for name in ('scene.xml','ASSETS.json','ASSET_INVENTORY.json'):
                location = Path(prepared)/name
                if location.is_file():
                    identity['inputs'][name] = verified_digest(location)
        gate = dict(identity=identity, objects=checks, collision_budget=budget)
        # On a source-card run the standard is bound contact/operation evidence.
        # An unresolved special interface is a local construction request. No
        # whole-asset TetGen, mesh fitting or sub-millimetre profile is launched.
    imports,parts=compiled_asset_geometry(source,prepared,include_component_bindings=gate is None,
                                          measure_collision_shapes=gate is None)
    rows={}
    rigid = rigid_solid_members(operation)
    model_sha256 = digest(Path(prepared)/'model.mjb')
    if not isinstance(profile,dict) or not profile.get('maximum_surface_error_m'):
        raise ValueError('Bind an explicit source-fidelity profile; do not invent an acceptance bound')
    assets=json.loads((Path(prepared)/'ASSETS.json').read_text())
    provider_path=Path(prepared)/'COLLISION_PROVIDER.json'
    installed=json.loads(provider_path.read_text()).get('objects',{}) if provider_path.is_file() else {}
    def measure_one(uid, path, folder):
        row=dict(imports[str(uid)]);components=row.pop('collision_component_bindings', ())
        row['visual_alignment_diagnostic'] = ('exact_source_vertices' if row['source_import_equivalent']
                                              else 'compiled_visual_differs_from_source_vertices')
        if gate is not None:
            from .dexagent_admission import admission_basis, required_property
            check = gate['objects'][uid]
            basis = admission_basis(operation,uid,check)
            reasons = list(check['issues'])
            if check['ok'] and not basis:
                reasons.append('The working interface needs a same-model property test at the cited source nodes.')
            row.update(complete=not reasons, collision_components=check['collision_components'],
                       admission='dexagent_task_contact', admission_basis=basis, required_property=required_property(operation,uid), missing=' '.join(reasons) or None)
            return row
        if not parts[str(uid)]:
            row.update(complete=False,missing='No supported collision components on the bound compiled body')
            return row
        if uid in assets:
            record=assets[uid]
            provider = installed.get(uid, {}).get('physical', {})
            if uid in rigid and provider.get('rigid_solid_report'):
                proof = verify_installed_solid(path, parts[str(uid)], provider, record.get('collision_sha256'))
                if proof and (rigid[uid]['approximate'] or proof['exact_convex_source']):
                    row.update(complete=True, rigid_solid=proof, retarget_nodes=rigid[uid]['nodes'])
                    return row
        else:
            bindings=json.loads((Path(prepared)/'BINDINGS.json').read_text())
            bound=[b for b in bindings if b['object_id']==uid and b.get('kind')=='native_component']
            if len(bound)!=1 or assets.get(bound[0]['asset_id'],{}).get('component_bodies',{}).get(uid)!=row['body']:
                raise ValueError(f'No matching compiled asset or native component for {uid}')
            # Each body has its own colliders. Assembly metadata cannot certify their fidelity.
            record={}
            component=assets[bound[0]['asset_id']].get('component_collision_providers',{}).get(uid)
            if component is not None:
                if installed.get(uid)!=component:
                    raise ValueError('Native component installation and asset receipts differ')
                record=dict(collision_provider=component,collision_sha256=component['collision_sha256'])
            row['native_assembly_id']=bound[0]['asset_id']
            row['compiled_collision_components']=components
        identity=dict(source_sha256=digest(path),collision_sha256=record.get('collision_sha256',{}),
            compiled_model_sha256=model_sha256,object_id=str(uid))
        # Compiled body-frame convex hulls are the actual collision expression.
        # A missing cached metric stays None; fresh measurements cannot promote
        # an unbound legacy profile to an accepted provider.
        cached=None;qualified=False;cell_complex=None
        receipt=record.get('collision_provider',installed.get(uid,{})).get('production_admission',{})
        if receipt:
            from .collision_migration import production_collision_audit
            candidate=Path(receipt['result_path'])
            if digest(candidate)!=receipt['result_sha256']:raise ValueError('Installed collision provider receipt changed')
            raw=json.loads(candidate.read_text());raw['production_audit']=dict(path=str(candidate),sha256=receipt['result_sha256'])
            verified=production_collision_audit(raw,path)
            if verified['collision_sha256']!=record.get('collision_sha256') or verified['geometry_error_bound_m']!=profile['maximum_surface_error_m']:
                raise ValueError('Installed collision components/profile differ from measured production identity')
            proof=json.loads(Path(verified['measurements']['surface']['path']).read_text())
            cached=proof.get('maximum_cached_collision_to_source_sampled_error_m');qualified=True
            if verified.get('cell_complex'):
                certificate_ref=verified['measurements']['cell_complex'];certificate_path=Path(certificate_ref['path'])
                if digest(certificate_path)!=certificate_ref['sha256']:raise ValueError('Installed cell incidence certificate changed')
                certificate=json.loads(certificate_path.read_text())
                mapped=bind_compiled_cell_components(components,parts[str(uid)],certificate,
                    verified['cell_complex'],identity,min(row['source_import_numerical_tolerance_m'],
                                                          profile['maximum_surface_error_m']))
                binding=folder/'COMPILED_CELL_BINDING.json'
                dump(binding,dict(schema='dex-compiled-cell-binding-v1',compiled_model_sha256=identity['compiled_model_sha256'],
                    coordinate_tolerance_m=row['source_import_numerical_tolerance_m'],components=mapped,
                    source_cell_certificate=certificate_ref,coordinate_scope='Actual compiled geom vertices transformed through their native geom pose into the source body frame; no fitting, snapping or welding'))
                identity['collision_component_paths']=[item['source_component_path'] for item in mapped]
                cell_complex=dict(verified['cell_complex'],compiled_binding=dict(path=str(binding),sha256=digest(binding)))
                row['compiled_cell_binding']=dict(path=str(binding),sha256=digest(binding))
        summary = identity
        if cell_complex:
            # The signed cell mapping already binds each path. Persist the
            # complete measurement identity once and reference it from summaries.
            identity_path = folder/'MEASUREMENT_IDENTITY.json'
            dump(identity_path, identity)
            summary = {k:identity[k] for k in ('source_sha256', 'compiled_model_sha256', 'object_id')}
            summary['collision_identity'] = dict(path=str(identity_path),sha256=digest(identity_path))
        surface,void=measure_geometry(trimesh.load(path,force='mesh',process=False),parts[str(uid)],folder,
            profile=profile,cached_collision_error_m=cached,identity=identity,report_identity=summary,cell_complex=cell_complex)
        material_path=folder/'MATERIAL.json'
        material=json.loads(material_path.read_text()) if material_path.is_file() else None
        material_pass=bool(material and material.get('passed') is True and material.get('material_classification_reliable') is True)
        complete=bool(qualified and surface['passed'] and void['passed'] and material_pass)
        row.update(surface=surface,free_space=void,material=material,complete=complete,qualified_provider_verified=qualified,
            missing=None if complete else 'A qualified bound provider and complete actual union-boundary/material/void measurements within the frozen profile',
            actual_geometry_within_bound=bool(surface['maximum_source_to_collision_distance_m']<=profile['maximum_surface_error_m']
                and surface['maximum_collision_to_source_distance_m']<=profile['maximum_surface_error_m']
                and void['trusted_void_occupied_count']==0 and material_pass))
        return row

    for index, (uid, path) in enumerate(source.meshes.items()):
        folder = output/f'asset_{index:03d}'
        rows[str(uid)] = measure_member(folder, checkpoint_key, str(uid),
                                        lambda dest: measure_one(uid, path, dest))
    report=dict(schema='dex-rua1-compiled-geometry-audit-v1',objects=rows,profile=profile,
        model_sha256=model_sha256,geometry_only=True,physics_steps=0,
        complete=all(r.get('complete') is True for r in rows.values()))
    if gate is not None:
        report['dexagent'] = gate
        report['physics_steps'] = sum(v.get('vessel_fill',{}).get('steps',0) + v.get('joint_travel',{}).get('steps',0) for v in gate['objects'].values())
        report['complete'] = report['complete'] and all(v['ok'] for v in gate['objects'].values())
    if gate is not None or any('rigid_solid' in row for row in rows.values()):
        report['source_task_card'] = operation.binding
    dump(output/'GEOMETRY_AUDIT.json',report);return output/'GEOMETRY_AUDIT.json'


def _native_geom_match(old,new,gid):
    """Untouched unnamed visuals retain their original body-local ordinal."""
    name=old.geom(gid).name
    if name:return new.geom(name).id
    body=int(old.geom_bodyid[gid]);target_body=0 if body==0 else new.body(old.body(body).name).id
    before=[int(i) for i in np.flatnonzero(old.geom_bodyid==body) if not old.geom(int(i)).name]
    after=[int(i) for i in np.flatnonzero(new.geom_bodyid==target_body) if not new.geom(int(i)).name]
    if len(before)!=len(after):raise ValueError('Untouched unnamed native geometry count changed')
    return after[before.index(gid)]


def replace_collisions(source,source_plan,providers,output):
    """New scene version using qualified collision providers and native frames.

    This preserves original assets/GT and mechanics, while rebinding source
    objects to their verified source-first initialization. No settling or robot
    solve is executed. Existing prepare() can compose this with
    background construction before one final publication.
    """
    import shutil,mujoco
    from .collision_migration import compact_spec
    from agent_retarget.retarget.upstream import prepare_provided
    from agent_retarget.retarget.source_observations import compiled_asset_geometry
    if getattr(source,'kinematic_parent',None) is not None:
        raise ValueError('This collision installer does not yet preserve a separately selected historical robot proposal; explicit compatibility adaptation is required, never silently select the scene raw proposal')
    start=time.monotonic();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    old=Path(source.scene);scene=output/'scene';shutil.copytree(old,scene)
    model=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
    all_bindings=json.loads((old/'BINDINGS.json').read_text());selected=[b for b in all_bindings if b['object_id'] in providers]
    background_path=old/'RECONSTRUCTED_BACKGROUND.json';background=json.loads(background_path.read_text()) if background_path.is_file() else {'objects':[]}
    context={r['object_id']:r for r in background.get('objects',[])}
    if len(context)!=len(background.get('objects',[])):raise ValueError('Ambiguous registered context identity')
    context_ids=set(providers)-set(source.meshes)
    if len(selected)!=len(providers) or not context_ids<=set(context):raise ValueError('Select actual bound source or registered context objects, not replacement assets')
    assets_original=json.loads((old/'ASSETS.json').read_text())
    meshes=dict(source.meshes)
    for uid in context_ids:
        row=context[uid];asset=assets_original[uid];registration=asset.get('registration',{})
        path=Path(row['mesh_path']).resolve();signature=digest(path)
        if (row.get('registration_accepted') is not True or signature!=row.get('mesh_sha256')
                or signature!=asset.get('source_sha256') or registration.get('mesh_sha256')!=signature
                or registration.get('object_id')!=uid or registration.get('initial_transform_world')!=row.get('initial_transform_world')
                or registration.get('geometry_scale')!=row.get('geometry_scale')):
            raise ValueError('Registered context source, scale or pose identity changed: '+uid)
        meshes[uid]=path
    if context_ids:
        from types import SimpleNamespace
        context_imports,_=compiled_asset_geometry(SimpleNamespace(meshes={uid:meshes[uid] for uid in context_ids}),old)
        if not all(r['source_import_equivalent'] for r in context_imports.values()):
            raise ValueError('Registered context visual mesh differs from compiled body frame')
    selected_bodies={b['body_id'] for b in selected}
    if any(int(model.geom_bodyid[g]) in selected_bodies for g in np.r_[model.pair_geom1,model.pair_geom2]):
        raise ValueError('Explicit contact pairs on replaced colliders need semantic remapping; silently dropping them is unsupported')
    reports={};records={};fixed={str(source_plan):digest(source_plan)}
    for binding in selected:
        uid=binding['object_id'];ref=providers[uid];path=Path(ref['path'])
        if digest(path)!=ref['sha256']:raise ValueError('Collision candidate identity changed')
        record=json.loads(path.read_text());record['production_audit']=dict(path=str(path),sha256=ref['sha256'])
        records[uid]=record;fixed[str(path)]=digest(path)
        reports[uid]=dict(registration=dict(asset_id=uid,mesh_path=str(meshes[uid]),
            mesh_sha256=digest(meshes[uid]),scope='Unchanged bound metric asset frame; no new pose registration'))
        gs=[int(g) for g in np.flatnonzero(model.geom_bodyid==binding['body_id']) if model.geom_contype[g] or model.geom_conaffinity[g]]
        for field in ('contype','conaffinity','condim','priority','friction','solref','solimp','margin','gap'):
            values=np.asarray(getattr(model,'geom_'+field))[gs]
            if not len(values) or not np.all(values==values[0]):raise ValueError('Heterogeneous original contact settings cannot be collapsed: '+uid+'/'+field)
    spec,new,replacements,_=compact_spec(old,model,selected,reports,records,Path('.'),construction_output=scene/'MODEL_INPUT.xml')
    for field in ('nbody','njnt','nq','nv','nu','na','nuserdata'):
        if getattr(new,field)!=getattr(model,field):raise ValueError('Collision revision changed mechanical interface: '+field)
    for field in ('body_parentid','body_pos','body_quat','body_mass','body_inertia','body_ipos','body_iquat','body_gravcomp','body_mocapid',
            'jnt_type','jnt_bodyid','jnt_pos','jnt_axis','jnt_range','jnt_limited','jnt_stiffness',
            'dof_armature','dof_damping','dof_frictionloss','dof_solref','dof_solimp','actuator_trntype','actuator_trnid',
            'actuator_dyntype','actuator_gaintype','actuator_biastype','actuator_gainprm','actuator_biasprm','actuator_dynprm',
            'actuator_ctrlrange','actuator_forcerange','actuator_ctrllimited','actuator_forcelimited','eq_type','eq_obj1id','eq_obj2id','eq_data','exclude_signature','qpos0'):
        if not np.array_equal(getattr(new,field),getattr(model,field)):raise ValueError('Collision revision changed original mechanics: '+field)
    for field in ('timestep','integrator','solver','cone','jacobian','iterations','ls_iterations','noslip_iterations',
            'tolerance','ls_tolerance','noslip_tolerance','gravity','wind','magnetic','density','viscosity','impratio','disableflags','enableflags'):
        if not np.array_equal(np.asarray(getattr(new.opt,field)),np.asarray(getattr(model.opt,field))):raise ValueError('Collision revision changed physics option: '+field)
    replaced_bodies={b['body_id'] for b in selected}
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) in replaced_bodies and (model.geom_contype[g] or model.geom_conaffinity[g]):continue
        target=_native_geom_match(model,new,g)
        for field in ('type','size','pos','quat','rgba','contype','conaffinity','condim','friction','solref','solimp','margin','gap'):
            if not np.array_equal(getattr(new,'geom_'+field)[target],getattr(model,'geom_'+field)[g]):raise ValueError('Untouched source/visual/contact geom changed: '+str(model.geom(g).name))
    mujoco.mj_saveModel(new,str(scene/'model.mjb'));(scene/'scene.xml').write_text(spec.to_xml())
    with np.load(old/'INITIALIZATION.npz',allow_pickle=False) as initial_archive:
        from agent_retarget.retarget.execution import restore_integration_state
        source_initial=restore_integration_state(model,initial_archive['source_initial_state'])
    initial_rebind=_extend_initialization(model,new,old,scene,source_initial.qpos,source_initial.qvel,source=source)
    if context_ids and initial_rebind.get('initialization_condition_changed'):
        raise ValueError('Context collider replacement cannot change any original initialization state')
    imported,_=compiled_asset_geometry(source,scene,measure_collision_shapes=False)
    inherited_visual_diagnostics = {}
    failed_imports = {uid: row for uid, row in imported.items() if not row['source_import_equivalent']}
    if failed_imports:
        parent_imports, _ = compiled_asset_geometry(source, old, measure_collision_shapes=False)
        for uid, row in failed_imports.items():
            parent = parent_imports[uid]
            def visual_fields(row):
                return {k:v for k,v in row.items() if k!='collision_components'}
            if visual_fields(row) != visual_fields(parent):
                raise ValueError('Inherited source visual measurement changed: '+uid)
            body = int(row['body_id'])
            # The geometry loop already compared transforms, contact and
            # colours. Also verify inherited mesh contents before carrying
            # the original asset warning into the new candidate.
            for original_geom in np.flatnonzero(model.geom_bodyid == body):
                original_geom = int(original_geom)
                if model.geom_type[original_geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                if uid in providers and (model.geom_contype[original_geom] or model.geom_conaffinity[original_geom]):
                    continue
                target_geom = _native_geom_match(model, new, original_geom)
                for field in ('vert', 'face'):
                    prior_id = int(model.geom_dataid[original_geom])
                    actual_id = int(new.geom_dataid[target_geom])
                    prior_start = int(getattr(model, 'mesh_' + field + 'adr')[prior_id])
                    actual_start = int(getattr(new, 'mesh_' + field + 'adr')[actual_id])
                    prior_count = int(getattr(model, 'mesh_' + field + 'num')[prior_id])
                    actual_count = int(getattr(new, 'mesh_' + field + 'num')[actual_id])
                    prior_values = getattr(model, 'mesh_' + field)[prior_start:prior_start+prior_count]
                    actual_values = getattr(new, 'mesh_' + field)[actual_start:actual_start+actual_count]
                    if not np.array_equal(prior_values, actual_values):
                        raise ValueError('Inherited metric mesh changed: '+uid+'/'+model.geom(original_geom).name)
            inherited_visual_diagnostics[uid] = row
        dump(scene/'INHERITED_VISUAL_DIAGNOSTICS.json', dict(
            parent_model_sha256=digest(old/'model.mjb'), model_sha256=digest(scene/'model.mjb'),
            retained=inherited_visual_diagnostics,
            scope='Visual geometry is unchanged by this collision edit. Prior visual/source fit remains visible to the later functional gate.'))
    assets=json.loads((scene/'ASSETS.json').read_text())
    for uid,receipt in replacements.items():
        if uid in assets:
            assets[uid].update(collision_sha256=receipt['collision_sha256'],collision_provider=receipt)
        else:
            binding=next(b for b in selected if b['object_id']==uid)
            owner=assets[binding['asset_id']]
            if binding['kind']!='native_component' or uid not in owner['component_bodies']:
                raise ValueError('Replacement component differs from its registered asset')
            owner.setdefault('component_collision_providers',{})[uid]=receipt
    if context_ids:
        from types import SimpleNamespace
        new_context_imports,_=compiled_asset_geometry(SimpleNamespace(meshes={uid:meshes[uid] for uid in context_ids}),scene)
        if not all(r['source_import_equivalent'] for r in new_context_imports.values()):
            raise ValueError('Recompiled context visual mesh differs from original registered source')
        for uid in context_ids:
            receipt=replacements[uid];row=context[uid];prior=dict(row.get('collision_provider',{}));record=receipt.get('provider_record') or {}
            prior.update(method=receipt['provider'],record=record.get('path'),record_sha256=record.get('sha256'),
                hulls=receipt['hulls'],profile=receipt['parameters'],production_admission=receipt['production_admission'])
            row['collision_paths']=list(receipt['collision_sha256']);row['collision_provider']=prior
            assets[uid]['registration']=row
        dump(scene/'RECONSTRUCTED_BACKGROUND.json',background)
    dump(scene/'ASSETS.json',assets)
    from .background import verify_preserved_members, write_compiled_membership
    verify_preserved_members(new,all_bindings,model,all_bindings,
                             [row['object_id'] for row in all_bindings],old_assets=assets_original,assets=assets,
                             collision_revisions=providers)
    support_file=scene/'SUPPORTS.json'
    if (scene/'SCENE_MEMBERSHIP.json').is_file() or support_file.is_file() or context:
        supports=json.loads(support_file.read_text()) if support_file.is_file() else {}
        write_compiled_membership(scene,new,all_bindings,list(context.values()),
                                  list(map(str,source.motion['object_ids'])),supports)
    provider=json.loads((scene/'COLLISION_PROVIDER.json').read_text()) if (scene/'COLLISION_PROVIDER.json').exists() else {}
    provider.setdefault('objects',{}).update(replacements)
    if context_ids:
        rows=provider.get('new_background_registrations',[])
        for uid in context_ids:
            matches=[row for row in rows if row.get('object_id')==uid]
            if len(matches)!=1:raise ValueError('Registered context collision provenance is missing or ambiguous: '+uid)
            matches[0]['collision_provider']=context[uid]['collision_provider']
    provider.update(geometry_version_is_new_condition=True,source_visual_pose_reference_unchanged=True,
        original_preparation_scene=str(old),initial_state_origin='Source-first object binding with original robot channels, no new settling/IK/physics')
    dump(scene/'COLLISION_PROVIDER.json',provider)
    admission=json.loads((scene/'INPUT_ADMISSION.json').read_text());admission['physical_model_sha256']=digest(scene/'model.mjb');admission['initial_state_sha256']=digest(scene/'INITIALIZATION.npz')
    admission['original_combined_diagnostics_are_historical']=True;dump(scene/'INPUT_ADMISSION.json',admission)
    dump(scene/'COLLISION_REVISION.json',dict(parent_model_sha256=digest(old/'model.mjb'),new_model_sha256=digest(scene/'model.mjb'),
        replacements=replacements,compiled_visual_measurements=imported,context_visual_measurements=(new_context_imports if context_ids else {}),initialization_sha256=digest(scene/'INITIALIZATION.npz'),
        source_motion_sha256=digest(source.motion_path),source_geometry_sha256=digest(source.geometry_path),
        mechanics_and_contact_parameters_unchanged=True,source_initialization_rebind=initial_rebind,physics_steps=0,source_gt_modified=False))
    descriptor=json.loads(Path(source.manifest).read_text());schema=descriptor.get('schema')
    key={'dex-annotated-preparation-v1':'annotated_preparation','dex-original-preparation-v1':'original_preparation'}.get(schema)
    if key is None:raise ValueError('No original-scene descriptor adapter for collision revision')
    descriptor['scene']=str(scene);descriptor['input_sha256']=_retained_parent_inputs(descriptor,old)
    descriptor['input_sha256'].update({str(p):digest(p) for p in scene.iterdir() if p.is_file()})
    desc=output/'SOURCE_PREPARATION.json';dump(desc,descriptor)
    plan=json.loads(Path(source_plan).read_text());plan['provided_source']={key:str(desc),'active_hands':source.active_hands}
    plan['input_sha256'][str(desc)]=digest(desc);plan.pop('scene_completion',None);plan.pop('scene_review',None);plan.pop('reconstruction_audit_required',None)
    # A provided-annotation receipt pins its source bundle, including the MJB.
    # Validate its parent identity before rebinding the same annotations.
    from agent_retarget.retarget.stage_source import INTENT, read_intent
    original_intent = None
    if plan.get('observation'):
        observation = Path(plan['observation'])
        parent_intent = json.loads(observation.read_text())
        if parent_intent.get('schema') == INTENT:
            parent_bundle = Path(parent_intent['source_receipt']).parent
            read_intent(plan['manifest'], observation, provided_source=parent_bundle)
            original_intent = parent_intent
            plan['input_sha256'][str(observation)] = digest(observation)
            del plan['observation']
    plan_path=output/'REFERENCE_PLAN.json';dump(plan_path,plan)
    handoff=prepare_provided(plan_path,output/'provided_reference')
    if original_intent is not None:
        rebound = json.loads((output/'provided_reference/SOURCE_INTENT.json').read_text())
        for field in ('value','source_manifest_sha256','official_semantics','label_provenance'):
            if original_intent[field] != rebound[field]:
                raise ValueError('Collision revision changed provided intent field: '+field)
    if any(digest(p)!=h for p,h in fixed.items()):raise ValueError('Original/candidate input changed during collision revision')
    dump(output/'REVISION.json',dict(status='prepared',reference_plan=str(plan_path),handoff=str(handoff),
        geometry_only=True,original_gt_unchanged=True,physics_steps=0,wall_s=time.monotonic()-start,
        initialization_diagnostics_scope='Historical original scene; target-hand/physical diagnostics are not geometry acceptance',input_sha256=fixed))
    return output/'REVISION.json'


def _extend_initialization(old,new,original_scene,scene,qpos,qvel,*,source=None,retired_templates=()):
    """Extend the scene; preserve robot channels and rebind source-first objects."""
    import shutil,mujoco
    from agent_retarget.retarget.execution import integration_state,restore_integration_state
    original_scene,scene=Path(original_scene),Path(scene)
    parent=original_scene/'INITIALIZATION.npz'
    if not (scene/'PARENT_INITIALIZATION.npz').exists():shutil.copy2(parent,scene/'PARENT_INITIALIZATION.npz')
    widths={mujoco.mjtJoint.mjJNT_FREE:(7,6),mujoco.mjtJoint.mjJNT_BALL:(4,3),mujoco.mjtJoint.mjJNT_SLIDE:(1,1),mujoco.mjtJoint.mjJNT_HINGE:(1,1)}
    states={};preserved=[];changed_states=[];source_bodies=set();source_joints=set();source_checks=[];new_pose_checks=[];targets=[]
    with np.load(parent,allow_pickle=False) as archive:
        first=restore_integration_state(old,archive['source_initial_state'])
        if source is not None:
            from .source import world_from_source
            from scipy.spatial.transform import Rotation
            mujoco.mj_forward(old,first)
            bindings=json.loads((original_scene/'BINDINGS.json').read_text())
            for uid,pose in zip(map(str,source.motion['object_ids']),source.motion['object_transforms'][0]):
                binding=next(b for b in bindings if b['object_id']==uid);body=int(binding['body_id'])
                target=world_from_source(source.motion)@pose
                position=float(np.linalg.norm(first.xpos[body]-target[:3,3]))
                rotation=float(Rotation.from_matrix(Rotation.from_matrix(target[:3,:3]).as_matrix().T@first.xmat[body].reshape(3,3)).magnitude())
                direct=range(int(old.body_jntadr[body]),int(old.body_jntadr[body]+old.body_jntnum[body]))
                free=any(old.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE for j in direct) and binding.get('kind','free_component')=='free_component'
                if free and (position>1e-8 or rotation>1e-8):raise ValueError('Original source_initial_state is not bound to the reliable first source object pose; diagnose importer, never use a settled checkpoint')
                targets.append((uid,binding['body_name'],target,free))
                source_checks.append(dict(object_id=uid,position_error_m=position,rotation_error_rad=rotation,
                    scope='Exact canonical source-first free-body import' if free else 'Original native-mechanism source-first mapping; approximation reported, not GT modification'))
                while body:
                    source_bodies.add(body);body=int(old.body_parentid[body])
            source_joints={old.joint(j).name for j in range(old.njnt) if int(old.jnt_bodyid[j]) in source_bodies}
        for key in ('source_initial_state','settled_state','episode_initial_state'):
            previous=restore_integration_state(old,archive[key]);current=mujoco.MjData(new)
            current.qpos[:]=qpos;current.qvel[:]=qvel
            for j in range(old.njnt):
                # A fitted replacement has its own pose; do not inherit the removed free joint's state.
                if retired_templates and old.body(int(old.jnt_bodyid[j])).name in retired_templates:continue
                name=old.joint(j).name
                if not name:raise ValueError('State extension requires explicit original joint identities')
                k=new.joint(name).id
                if old.jnt_type[j]!=new.jnt_type[k]:raise ValueError('Original joint type changed')
                nq,nv=widths[old.jnt_type[j]];a=int(old.jnt_qposadr[j]);b=int(new.jnt_qposadr[k]);v=int(old.jnt_dofadr[j]);w=int(new.jnt_dofadr[k])
                authority=first if name in source_joints else previous
                current.qpos[b:b+nq]=authority.qpos[a:a+nq]
                for field in ('qvel','qacc_warmstart','qfrc_applied'):getattr(current,field)[w:w+nv]=getattr(authority,field)[v:v+nv]
            for field in ('act','ctrl','eq_active','userdata','plugin_state'):
                if getattr(current,field).shape!=getattr(previous,field).shape:raise ValueError('Original integration channel dimensions changed: '+field)
                getattr(current,field)[:]=getattr(previous,field)
            current.time=first.time if source is not None else previous.time
            for b in range(old.nbody):
                if retired_templates and b and old.body(b).name in retired_templates:continue
                k=0 if b==0 else new.body(old.body(b).name).id
                authority=first if b in source_bodies else previous
                current.xfrc_applied[k]=authority.xfrc_applied[b]
                a=int(old.body_mocapid[b]);c=int(new.body_mocapid[k])
                if a>=0:
                    if c<0:raise ValueError('Original mocap state changed')
                    current.mocap_pos[c]=previous.mocap_pos[a];current.mocap_quat[c]=previous.mocap_quat[a]
            if source is not None:
                mujoco.mj_forward(new,current)
                for uid,body_name,target,free in targets:
                    body=new.body(body_name).id
                    position=float(np.linalg.norm(current.xpos[body]-target[:3,3]))
                    rotation=float(Rotation.from_matrix(Rotation.from_matrix(target[:3,:3]).as_matrix().T@current.xmat[body].reshape(3,3)).magnitude())
                    if free and (position>1e-8 or rotation>1e-8):raise ValueError('New initialization does not preserve the reliable source first pose; inspect scene/frame import')
                    new_pose_checks.append(dict(state=key,object_id=uid,position_error_m=position,rotation_error_rad=rotation))
            states[key]=integration_state(new,current);preserved.append(key)
            if not np.array_equal(states[key],archive[key]):changed_states.append(key)
    if not changed_states:shutil.copy2(parent,scene/'INITIALIZATION.npz')
    else:atomic_npz(np.savez_compressed, scene/'INITIALIZATION.npz',**states)
    report=json.loads((original_scene/'INITIALIZATION.json').read_text())
    report.update(geometry_only_state_extension=True,original_integration_channels_preserved=not changed_states,
        robot_integration_channels_preserved=True,source_object_initialization_origin='Original source_initial_state verified against source first-frame poses' if source is not None else 'Parent checkpoint',
        source_first_pose_checks=source_checks,new_state_pose_checks=new_pose_checks,source_object_joint_names=sorted(source_joints),initialization_condition_changed=bool(changed_states),
        settled_state_scope='Source-first state alias for compatibility, not a new settled simulation' if source is not None else 'Parent state',
        parent_initialization_sha256=digest(parent),initialization_sha256=digest(scene/'INITIALIZATION.npz'),
        new_settling_or_physics_steps=0,diagnostics_scope='Original parent-scene diagnostics are historical; source-first rebinding is a new task condition, no same-condition repair or physics benefit claimed')
    if retired_templates:
        report.update(replaced_template_bodies=sorted(retired_templates),
            settled_state_scope='Parent channels retained; new passive member at registered pose, no new settling.')
    dump(scene/'INITIALIZATION.json',report)
    return dict(original_initialization_sha256=digest(parent),parent_archive_sha256=digest(scene/'PARENT_INITIALIZATION.npz'),
        states=preserved,original_joint_body_channels_preserved=not changed_states,robot_channels_preserved=True,source_first_pose_checks=source_checks,new_state_pose_checks=new_pose_checks,
        initialization_condition_changed=bool(changed_states),changed_states=changed_states,physics_steps=0)


def _same_fixed_geom_frame(before, after, first, second):
    """Require identical, joint-free owning body frames through the world root."""
    a,b=int(before.geom_bodyid[first]),int(after.geom_bodyid[second])
    while a or b:
        if (not a or not b or before.body(a).name != after.body(b).name
                or before.body_jntnum[a] or after.body_jntnum[b]
                or before.body_mocapid[a] >= 0 or after.body_mocapid[b] >= 0
                or not np.array_equal(before.body_pos[a],after.body_pos[b])
                or not np.array_equal(before.body_quat[a],after.body_quat[b])):
            return False
        a,b=int(before.body_parentid[a]),int(after.body_parentid[b])
    return True


def _require_template_replacement(source, previous, row):
    """A fresh metric registration may replace its own estimated free template only."""
    original = previous['registration']
    before, after = original.get('evidence', {}), row.get('evidence', {})
    member = before.get('construction_member')
    native = row['usdcraft_native']
    identity = row['object_id']
    if (source.admission.get('scene_model_scope') != 'objects_only'
            or identity in set(map(str, source.motion['object_ids']))
            or original.get('object_id') != identity or not original.get('registration_accepted')
            or previous.get('usdcraft_native') or previous.get('source_sha256') != original.get('mesh_sha256')
            or row.get('template_shape_estimate') or row.get('collision_only_reuse')
            or not member or member != after.get('construction_member') or not member.get('entity_id')
            or member != row.get('native_placement_source')
            or before.get('construction_instance') != after.get('construction_instance')
            or not before.get('scene_review_entity_handle')
            or before['scene_review_entity_handle'] != after.get('scene_review_entity_handle')
            or any(item.get('asset_provenance', {}).get('current_source_id') != source.original_source_id
                   for item in (original, row))
            or digest(member['card']['path']) != member['card']['sha256']
            or digest(after['registration']) != after['registration_sha256']):
        raise ValueError(f'{identity}: use a verified registration of this same free template and source member.')
    packet = json.loads(Path(after['registration']).read_bytes())
    selected = packet.get('selected')
    if type(selected) is not int or not 0 <= selected < len(packet['objects']):
        raise ValueError('Select the accepted registration.')
    fitted = packet['objects'][selected]
    if (fitted.get('registration_accepted') is not True
            or any(row.get(k) != v for k, v in fitted.items() if k not in ('evidence', 'parameter_status'))
            or any(not before.get(k+'_sha256') or before[k+'_sha256'] != fitted['evidence'].get(k+'_sha256')
                   or digest(fitted['evidence'][k]) != before[k+'_sha256'] for k in ('source_manifest','mask_manifest'))
            or row['collision_sha256'] != {native['path']:native['sha256']}
            or row['collision_paths'] != [native['path']]
            or native.get('links') != [native.get('root_link')] or native.get('joints') != []):
        raise ValueError(f'{identity}: use the measured asset, pose and original instance masks.')
    masks = json.loads(Path(fitted['evidence']['mask_manifest']).read_bytes())
    if (masks.get('object_id') != identity or masks.get('construction_instance') != before.get('construction_instance')
            or masks.get('source_manifest_sha256') != before['source_manifest_sha256']):
        raise ValueError(f'{identity}: mask attribution differs from the selected source object.')
    # An author can use another link name. Bind the *same* generated metric mesh and native asset.
    generation = Path(row['mesh_path']).parent
    compiled = json.loads((generation/'COMPILED_BINDING.json').read_bytes())
    urdf = compiled['urdf']
    if (compiled['mesh_sha256'] != row['mesh_sha256']
            or not compiled['input_sha256'].get(urdf)
            or compiled['input_sha256'][urdf] != native['input_sha256'].get(urdf)
            or json.loads((generation/'native/NATIVE.json').read_bytes()) != native):
        raise ValueError(f'{identity}: expected the original USDCraft author for the measured mesh.')
    from .retained_visual_collision import _installed
    author, _ = _installed(native)
    if not native.get('visuals') or not native.get('colliders') or not author.body_mass[1] > 0:
        raise ValueError('A massive, visible passive root with contact is required.')
    return author


def _append_native_context(source,registrations,scene,cfg,appearance_orders=()):
    """Reuse the complete native scene; append only genuinely missing context."""
    import shutil,mujoco
    from xml.etree import ElementTree as ET
    from .pipeline import add_passive_body
    from .background import fixed_environment,validate_registration,verify_preserved_members,write_compiled_membership
    old=source.scene;scene=Path(scene);original=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
    old_bindings=json.loads((old/'BINDINGS.json').read_text());bindings=[dict(row) for row in old_bindings]
    old_assets=json.loads((old/'ASSETS.json').read_text());assets=dict(old_assets)
    by_id = {row['object_id']: row for row in old_bindings}
    existing = set(by_id)
    def already_installed(row):
        prior = old_assets.get(row['object_id'], {}).get('registration', {})
        fields = ('mesh_sha256', 'initial_transform_world', 'geometry_scale', 'collision_sha256')
        return (bool(prior) and all(prior.get(k) == row.get(k) for k in fields)
                and fixed_environment(prior) == fixed_environment(row))
    registrations = [row for row in registrations if not already_installed(row)]
    replacements = [row for row in registrations if row['object_id'] in existing]
    appended = [row for row in registrations if row['object_id'] not in existing]
    for row in appended:
        ev = row.get('evidence') or {}
        if (row.get('usdcraft_native') and isinstance(ev, dict)
                and ev.get('scene_review_entity_handle') and not ev.get('construction_instance')):
            prior = old_assets.get('context_' + ev['scene_review_entity_handle'], {})
            if prior.get('registration', {}).get('template_shape_estimate'):
                raise ValueError('The registered free template keeps its installed object ID.')
    updated = {}
    movable_revisions = set()
    templates = {}
    if replacements:
        from .retained_visual_collision import install_registered_context
        tree = ET.parse(old/'scene.xml').getroot()
        for row in replacements:
            identity = row['object_id']
            binding = by_id[identity]
            movable = binding['kind'] == 'free_component' and old_assets[identity].get('passive_removable') is True
            fixed = binding['kind'] == 'fixed_environment'
            if (identity in updated or identity in templates or not (fixed or movable)
                    or fixed != fixed_environment(row)
                    or binding.get('reference_scope') != 'estimated_initial_environment_pose'):
                raise ValueError(f'{identity}: match the installed context body and preserve its mobility for a collision-only patch.')
            installed = old_assets[identity]
            if movable and installed.get('registration', {}).get('template_shape_estimate') and row.get('usdcraft_native'):
                author = _require_template_replacement(source, installed, row)
                # Retire just this estimated template. Use the normal native attachment and state-extension paths.
                body, = [b for b in tree.findall('worldbody/body') if b.get('name') == binding['body_name']]
                if any(c.tag not in ('inertial','joint','freejoint','geom') for c in body):
                    raise ValueError('Only a stand-alone free template can be replaced.')
                tree.find('worldbody').remove(body)
                templates[identity] = author
                existing.remove(identity)
                bindings.remove(binding)
                appended.append(row)
                continue
            if movable:
                movable_revisions.add(identity)
            validate_registration(row, existing - {identity})
            body = binding['body_name']
            updated[identity] = install_registered_context(tree, body, identity, old_assets[identity], row)
            native = row['usdcraft_native']
            assets[identity] = dict(old_assets[identity], registration=row, usdcraft_native=native,
                                    collision_sha256={native['path']:native['sha256']})
        if templates:
            # Flattened XML may list frame children before direct siblings. Retain binary order.
            world = tree.find('worldbody')
            roots = sorted(world.findall('body'), key=lambda node: original.body(node.get('name')).id)
            for node in roots:world.remove(node)
            world.extend(roots)
        spec = mujoco.MjSpec.from_string(ET.tostring(tree,encoding='unicode'))
    else:
        spec=mujoco.MjSpec.from_file(str(old/'scene.xml'))
    inferred=[geom for geom in spec.geoms if geom.name and geom.name.startswith('support_inferred_')]
    removed=[]
    selected=getattr(source,'superseded_support',None)
    replaced_default_floor = selected == 'floor'
    if replaced_default_floor:
        prior=json.loads((old/'RECONSTRUCTED_BACKGROUND.json').read_text())['objects']
        fixed_observed=[row for row in prior if row.get('registration_accepted') is True
                        and row.get('owner_fixed_placement') is True
                        and row.get('scene_geometry_role')=='observed_working_surface']
        floor=original.geom('floor')
        if ((old/'ARENA_GROUND.json').exists() or not fixed_observed or floor.bodyid[0]!=0
                or int(floor.type[0])!=int(mujoco.mjtGeom.mjGEOM_PLANE)
                or not (original.geom_contype[floor.id] or original.geom_conaffinity[floor.id])):
            raise ValueError('Only the active uncalibrated default world plane with an installed observed fixed working surface can be superseded.')
    elif selected:
        targets=[(i,geom) for i,geom in enumerate(inferred) if geom.name==selected]
        if len(targets)!=1:
            raise ValueError('Choose an existing inferred support on the selected parent.')
        selected_index,geom=targets[0]
        old_geom=original.geom(selected)
        if old_geom.bodyid[0]!=0 or int(old_geom.type[0])!=int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            raise ValueError('Only an inferred fixed world cylinder can be superseded by name.')
        spec.delete(geom);removed.append(selected)
    elif any(r.get('scene_geometry_role')=='observed_working_surface' and not r.get('local_support') for r in appended):
        for geom in inferred:
            removed.append(geom.name);spec.delete(geom)
    # As in compact_spec, explicit original inertial frames avoid re-estimation
    # when the source XML is compiled with additional assets.
    old_names={original.body(i).name:i for i in range(1,original.nbody)}
    for body in spec.bodies:
        if body.name not in old_names:continue
        bid=old_names[body.name];body.pos=original.body_pos[bid].copy();body.quat=original.body_quat[bid].copy()
        if original.body_mass[bid]>0:
            body.mass=float(original.body_mass[bid]);body.ipos=original.body_ipos[bid].copy();body.inertia=original.body_inertia[bid].copy();body.iquat=original.body_iquat[bid].copy();body.explicitinertial=True
            body.fullinertia=np.full(6,np.nan)
    revised_colliders = {name for _, names in updated.values() for name in names}
    for geom in spec.geoms:
        if (not geom.name or geom.name in revised_colliders
                or mujoco.mj_name2id(original,mujoco.mjtObj.mjOBJ_GEOM,geom.name)<0):
            continue
        parent=original.geom(geom.name).id
        if int(geom.type)!=int(original.geom_type[parent]):
            raise ValueError('Unchanged context geom type differs from its original MJB')
        # MjSpec.to_xml serializes numeric literals at short precision. Restore
        # the exact already-installed primitive size and local transform from
        # the signed MJB, rather than treating roundoff as an author change.
        if geom.type in (mujoco.mjtGeom.mjGEOM_PLANE,mujoco.mjtGeom.mjGEOM_CYLINDER,
                         mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_SPHERE,
                         mujoco.mjtGeom.mjGEOM_CAPSULE,mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            geom.pos=original.geom_pos[parent].copy()
            geom.quat=original.geom_quat[parent].copy()
            geom.size=original.geom_size[parent].copy()
        for field in ('friction','solref','solimp'):
            setattr(geom,field,getattr(original,'geom_'+field)[parent].copy())
        for field in ('solmix','margin','gap','condim','priority','contype','conaffinity','group'):
            setattr(geom,field,getattr(original,'geom_'+field)[parent].item())
    if replaced_default_floor:
        geom=spec.geom('floor')
        geom.contype=0;geom.conaffinity=0
    for actuator in spec.actuators:
        actuator.ctrlrange=original.actuator_ctrlrange[original.actuator(actuator.name).id].copy()
    for joint in spec.joints:
        index=original.joint(joint.name).id
        limits=original.jnt_range[index].copy()
        if spec.compiler.degree and joint.type in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_BALL):
            limits=np.rad2deg(limits)
        joint.range=limits
    names={b.name for b in spec.bodies};index=0
    reserved_native_names={item.name for namespace in (spec.bodies,spec.geoms,spec.materials,spec.meshes,spec.textures)
                           for item in namespace if item.name.startswith('context_')}
    for row in appended:
        pose=validate_registration(row,existing)
        if row['object_id'] in templates:
            name = by_id[row['object_id']]['body_name']
            if name.startswith('object_') and name[7:].isdecimal():
                index = int(name[7:])
        while (f'object_{index}' in names or any(name.startswith(f'context_{index}_') for name in reserved_native_names)):
            index+=1
        fixed=fixed_environment(row)
        if row.get('usdcraft_native'):
            from .usdcraft_native import attach_background
            binding,report=attach_background(spec,row,index,pose,fixed)
        else:
            binding,report=add_passive_body(spec,row['object_id'],index,pose,row['mesh_path'],row['collision_paths'],cfg,
                fixed_environment=fixed,visual_rgba=row.get('visual_rgba'),native_appearance=row.get('native_appearance'))
        names.add(binding['body_name']);existing.add(row['object_id']);binding['reference_scope']='estimated_initial_environment_pose';bindings.append(binding)
        assets[row['object_id']]=dict(report,registration=row,passive_removable=not fixed)
        index+=1
    if appearance_orders:
        from agent_retarget.rua.scene_appearance import apply,verify_compiled
        applied=apply(spec,original,appearance_orders)
    model=spec.compile()
    if templates:
        from .retained_visual_collision import _collision_equal
        for identity, author in templates.items():
            name = next(b['body_name'] for b in bindings if b['object_id'] == identity)
            bid = model.body(name).id
            geoms = [i for i in np.flatnonzero(model.geom_bodyid == bid)
                     if model.geom_contype[i] or model.geom_conaffinity[i]]
            if not _collision_equal(author, model, geoms) or model.body_mass[bid] != author.body_mass[1]:
                raise ValueError(f'{identity}: compiled passive member differs from the registered author.')
    if updated:
        from .retained_visual_collision import _collision_equal
        for identity, (author,names) in updated.items():
            idx = [model.geom(name).id for name in names]
            if not _collision_equal(author,model,idx):
                raise ValueError(f'{identity}: compiled context differs from the authored colliders.')
    if appearance_orders:
        verify_compiled(original,model,appearance_orders,has_geometry_revision=bool(removed or registrations))
        dump(scene/'SCENE_APPEARANCE.json',dict(schema='dex-compiled-scene-appearance-v1',
            parent_model_sha256=digest(old/'model.mjb'),source_id=source.original_source_id,
            modified_visual_geom_names=applied,orders=appearance_orders,physics_steps=0))
    for b in bindings:
        b['body_id']=model.body(b['body_name']).id
        if 'joint_name' in b:
            jid=model.joint(b['joint_name']).id
            b.update(joint_id=jid,qpos_address=int(model.jnt_qposadr[jid]),dof_address=int(model.jnt_dofadr[jid]))
    mujoco.mj_saveModel(model,str(scene/'model.mjb'));(scene/'scene.xml').write_text(spec.to_xml())
    dump(scene/'BINDINGS.json',bindings);dump(scene/'ASSETS.json',assets)
    for name in ('COLLISION_PROVIDER.json','ASSET_CAPABILITIES.json','ASSET_INVENTORY.json'):
        if (old/name).is_file():shutil.copy2(old/name,scene/name)
    previous=json.loads((old/'RECONSTRUCTED_BACKGROUND.json').read_text()).get('objects',[]) if (old/'RECONSTRUCTED_BACKGROUND.json').is_file() else []
    current = [row for row in previous if row['object_id'] not in updated and row['object_id'] not in templates] + registrations
    dump(scene/'RECONSTRUCTED_BACKGROUND.json',dict(objects=current,original_task_objects=list(map(str,source.motion['object_ids'])),original_task_reference_unchanged=True,estimated_props_not_task_targets=True))
    if replaced_default_floor:
        supports=json.loads((old/'SUPPORTS.json').read_text())
        supports['superseded_default_world_plane']=dict(geom='floor',
            observed_fixed_objects=[row['object_id'] for row in fixed_observed])
        dump(scene/'SUPPORTS.json',supports)
    elif selected:
        supports=json.loads((old/'SUPPORTS.json').read_text())
        if len(supports['disks'])!=len(inferred):
            raise ValueError('Inferred support records do not match the compiled parent.')
        supports['superseded_disk']=dict(geom=selected,original=supports['disks'][selected_index])
        supports['disks']=[r for i,r in enumerate(supports['disks']) if i!=selected_index]
        dump(scene/'SUPPORTS.json',supports)
    elif removed:dump(scene/'SUPPORTS.json',dict(provider='Explicit finite static observed working surfaces',disks=[],removed_inferred_geoms=removed,trajectory_supports_used=False,estimated_geometry=True))
    elif (old/'SUPPORTS.json').is_file():shutil.copy2(old/'SUPPORTS.json',scene/'SUPPORTS.json')
    support_file=scene/'SUPPORTS.json'
    supports=json.loads(support_file.read_text()) if support_file.is_file() else {}
    verify_preserved_members(model,bindings,original,old_bindings,
                             [row['object_id'] for row in old_bindings if row['object_id'] not in templates],old_assets=old_assets,assets=assets,
                             preserve_xml_roundoff=True,collision_revisions=updated)
    write_compiled_membership(scene,model,bindings,current,
                              list(map(str,source.motion['object_ids'])),supports)
    inherited=json.loads((old/'ROBOT_REFERENCE.json').read_text()) if (old/'ROBOT_REFERENCE.json').is_file() else {}
    dump(scene/'NATIVE_CONTEXT_INHERITANCE.json',dict(original_native_scene_xml=str(old/'scene.xml'),original_native_scene_xml_sha256=digest(old/'scene.xml'),original_model_sha256=digest(old/'model.mjb'),
        original_robot_metadata_template_sha256=inherited.get('robot_model_sha256'),legacy_template_hash_unknown='robot_model_sha256' not in inherited,robot_rebuilt_from_template=False,
        original_robot_and_source_native_subtrees_inherited=True,removed_inferred_support_geoms=removed,appended_context_ids=[r['object_id'] for r in appended if r['object_id'] not in templates],
        **(dict(replaced_template_ids=sorted(templates)) if templates else {}),
        revised_fixed_context_ids=[identity for identity in updated if identity not in movable_revisions],
        revised_movable_context_ids=sorted(movable_revisions),physics_steps=0))
    return dict(prepared=True,model=model,bindings=bindings,initial_qpos=model.qpos0.copy(),initial_qvel=np.zeros(model.nv),
        explicit_fixed_collision_revisions=[identity for identity in updated if identity not in movable_revisions],
        explicit_movable_collision_revisions=sorted(movable_revisions),
        **(dict(retired_templates=[by_id[k]['body_name'] for k in templates]) if templates else {}))


def _constructor_collision_hashes(record, oid):
    """Resolve a native constructor's declared hulls against their original cache receipts."""
    import xml.etree.ElementTree as ET
    xml = Path(record['model_path'])
    if digest(xml) != record['model_sha256']:
        raise ValueError('Original mechanism XML hash changed')
    root = ET.parse(xml)
    name = record['body_mapping'][oid]
    bodies = [b for b in root.iter('body') if b.get('name') == name]
    if len(bodies) != 1:
        raise ValueError('Native component body mapping is ambiguous')
    paths = {m.get('name'): xml.parent/m.get('file') for m in root.findall('./asset/mesh')}
    result = []
    for geom in bodies[0].findall('geom'):
        if geom.get('contype') == geom.get('conaffinity') == '0':
            continue
        path = paths[geom.attrib['mesh']].resolve()
        cache = json.loads((path.parent/'ASSET.json').read_text())
        if str(path) not in cache['collision_paths'] or digest(path) != cache['files'][path.name]:
            raise ValueError('Native component hull differs from its compiler receipt')
        result.append(cache['files'][path.name])
    if not result:
        raise ValueError('Missing native component collision geometry')
    return sorted(result)


def _publish_scene_plan(source,source_plan,scene,output,appearance_orders=()):
    old=Path(source.scene)
    all_files=[p for p in scene.iterdir() if p.is_file()]
    original_record=json.loads(source.manifest.read_text())
    if original_record.get('schema')=='dex-annotated-preparation-v1':
        descriptor=dict(original_record,scene=str(scene),input_sha256={**_retained_parent_inputs(original_record,old),**{str(p):digest(p) for p in all_files}})
        key='annotated_preparation'
    elif source.dataset=='OakInk2' and hasattr(source,'storage'):
        paths=[source.motion_path,source.geometry_path,source.context_path,*source.meshes.values(),*all_files]
        descriptor=dict(schema='dex-original-preparation-v1',storage=str(source.storage),source_id=source.original_source_id,scene=str(scene),input_sha256={str(p):digest(p) for p in paths});key='original_preparation'
    else:raise ValueError('No explicit prepared-source descriptor adapter for this source')
    for appearance in appearance_orders:
        descriptor['input_sha256'].update(appearance['input_sha256'])
    descriptor_path=output/'SOURCE_PREPARATION.json';dump(descriptor_path,descriptor)
    plan=json.loads(source_plan.read_text());old_provider=plan['provided_source'];plan['provided_source']={key:str(descriptor_path),'active_hands':old_provider['active_hands']}
    plan['input_sha256']={p:h for p,h in plan['input_sha256'].items() if p not in {old_provider.get('original_preparation'),old_provider.get('annotated_preparation')}}
    plan['input_sha256'][str(descriptor_path)]=digest(descriptor_path);plan.pop('scene_completion',None);plan.pop('scene_review',None)
    if plan.get('observation'):
        from agent_retarget.retarget.stage_source import INTENT
        original_intent=json.loads(Path(plan['observation']).read_text())
        if original_intent.get('schema')==INTENT:
            # prepare_provided binds source annotations to the new SOURCE.json.
            # Parent plan and input_sha256 retain the original intent and reviewed card.
            plan.pop('observation')
    plan['scene_condition']=dict(new_environment_identity=True,original_gt_reference_unchanged=True,parent_plan=str(source_plan),parent_plan_sha256=digest(source_plan))
    plan_path=output/'REFERENCE_PLAN.json';dump(plan_path,plan)
    return plan_path


def retained_contact_request(work, selected, owner=None):
    """Resolve the actual prior scene chosen by the same owner, without accepting numeric overrides."""
    from agent_retarget.rua.prelude_delivery import read
    current = work.scenes[selected]
    signed = dict(path=current['revision'], sha256=current['sha256'])
    order = read(signed).get('author_order') or {}
    if order.get('repair_scope') != 'physical_properties_only' or order.get('source_card') != work.plan.get('source_task_card'):
        raise ValueError('Use a same-source physical-properties-only revision.')
    parent = Path(order['parent']['path']).parents[1].name
    if owner is not None and owner != {'object_id': order['object_id'], 'inherit_contact_from': parent}:
        raise ValueError('Choose the registered direct parent without other field changes.')
    previous = work.scenes.get(parent)
    if previous is None or selected == parent:
        raise ValueError('No distinct retained contact parent.')
    prev_ref = dict(path=previous['revision'], sha256=previous['sha256'])
    old = read(prev_ref)
    estimate = old.get('scene_contact_estimate')
    if (not estimate or not estimate.get('geoms') or set(estimate) !=
            {'authority', 'source_sha256', 'parent_model_sha256', 'geoms'}):
        raise ValueError('Select an intact surface-only estimate by this scene owner.')
    _, prior = work.current_installed_candidate(parent)
    _, successor = work.current_installed_candidate(selected)
    if (prior['manifest'] != work.plan['manifest'] or successor['manifest'] != prior['manifest']
            or prior.get('source_task_card') != order['source_card'] or not order['source_card']):
        raise ValueError('The prior contact estimate does not match this source and card.')
    read(order['source_card'])
    prepared = Path(prior['prepared'])
    paths = {name: str(prepared/name) for name in ('model.mjb', 'BINDINGS.json', 'ASSETS.json')}
    old_refs = {key: dict(path=name, sha256=prior['input_sha256'][name]) for key, name in paths.items()}
    # The handoff contains the tracked projection. The signed author request used
    # the unprojected installation, including untracked context. Compare by ID.
    complete = read(order['parent_bindings'])
    projected = read(old_refs['BINDINGS.json'])
    if (order['parent']['sha256'] != old_refs['model.mjb']['sha256']
            or digest(order['parent']['path']) != order['parent']['sha256']
            or Path(order['parent']['path']).with_name('BINDINGS.json') != Path(order['parent_bindings']['path'])
            or len({r['object_id'] for r in complete}) != len(complete)
            or sorted((r for r in complete if r.get('reference_scope')=='released_motion_track'),key=lambda r:r['object_id'])
                != sorted(projected,key=lambda r:r['object_id'])):
        raise ValueError('The signed author request used another parent.')
    group, = [(k,v) for k,v in read(old_refs['ASSETS.json']).items() if order['object_id'] in v.get('component_bodies',{})]
    identity, asset = group
    if (asset.get('source_model_sha256') != estimate['source_sha256']
            or asset.get('asset_provenance', {}).get('scene_contact_estimate') != estimate):
        raise ValueError('The registered asset did not carry this estimate.')
    args = dict(object_id=order['object_id'], inherit_contact_from=parent)
    return dict(old=old_refs, previous_revision=prev_ref, current_revision=signed, asset_id=identity,
                old_scene=parent, current_scene=selected, estimate=estimate,
                successor_sha256=successor['input_sha256'][str(Path(successor['prepared'])/'model.mjb')],
                prepare_completed_scene=dict(parent_scene_handle=selected, registration_handles=[],
                    stationary_evidence_frames=[], collision_candidate_handles=None, authored_physics_recovery=args,
                    reason='Restore the previous owner-estimated response only on the unchanged working surfaces.'))

def _install_retained_contacts(model, scene, request, old_model):
    """Carry a recorded local estimate only across the same bound, unchanged contact surfaces."""
    import mujoco
    from xml.etree import ElementTree as ET
    from .source_frame_registration import source_body_transform
    from agent_retarget.rua.prelude_delivery import read
    old = request['old']
    receipt = read(request['previous_revision'])
    order = read(request['current_revision'])['author_order']
    estimate = receipt['scene_contact_estimate']
    old_asset = read(old['ASSETS.json'])[request['asset_id']]
    bindings = json.loads((scene/'BINDINGS.json').read_bytes())
    assets = json.loads((scene/'ASSETS.json').read_bytes())
    current = assets[request['asset_id']]
    if (request['successor_sha256'] != old_model or request['estimate'] != estimate
            or order['parent']['sha256'] != old['model.mjb']['sha256']
            or digest(old['model.mjb']['path']) != old['model.mjb']['sha256']
            or old_asset['component_bodies'] != current['component_bodies'] or old_asset['prefix'] != current['prefix']
            or old_asset['asset_provenance'].get('scene_contact_estimate') != estimate
            or current['asset_provenance'].get('scene_contact_estimate') is not None
            or order['object_id'] not in current['component_bodies']):
        raise ValueError('The repair must be derived from the exact installed parent.')
    original = mujoco.MjModel.from_binary_path(old['model.mjb']['path'])
    if original.nu or model.nu or original.opt.timestep != model.opt.timestep:
        raise ValueError('Use the original object-only time base.')
    def surface(m, objects, name):
        g = m.geom(name).id
        joint_body = m.body(int(m.geom_bodyid[g])).name
        if (joint_body not in current['component_bodies'].values() or not (m.geom_contype[g] or m.geom_conaffinity[g])
                or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH):
            raise ValueError('A selected working mesh is not on the same active body.')
        obj, = [row for row in objects if row['body_name']==joint_body]
        data = mujoco.MjData(m)
        mujoco.mj_fwdPosition(m, data)
        local = source_body_transform(data, obj)
        idx = m.geom_dataid[g]
        a,b = m.mesh_vertadr[idx],m.mesh_faceadr[idx]
        verts = m.mesh_vert[a:a+m.mesh_vertnum[idx]]
        xyz = (verts @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g] - local[:3,3]) @ local[:3,:3]
        return obj['object_id'],g,xyz,m.mesh_face[b:b+m.mesh_facenum[idx]]
    tree = ET.parse(scene/'scene.xml')
    before, after = {}, {}
    old_bindings = read(old['BINDINGS.json'])
    for key, fields in estimate['geoms'].items():
        name = current['prefix']+key
        a,i,x,f = surface(original, old_bindings, name)
        b,k,y,t = surface(model, bindings, name)
        # Re-authoring binary32 meshes may perturb the local frames below a micrometre.
        if (a != b or not np.array_equal(f,t) or x.shape!=y.shape or not np.allclose(x,y,rtol=0,atol=1.e-6)
                or any(not np.array_equal(getattr(original,'geom_'+p)[i],getattr(model,'geom_'+p)[k]) for p in
                       ('contype','conaffinity','condim','friction','solimp','priority','margin','gap'))):
            raise ValueError('The source member, contact mesh or material changed.')
        node, = [v for v in tree.getroot().iter('geom') if v.get('name') == name]
        if set(fields) != {'solmix','solref'}:
            raise ValueError('Only a recorded complete solref/solmix pair is restorable.')
        defaults = dict(solmix=1.0, solref=[0.02,1.0])
        before[name], after[name] = {}, {}
        for prop, value in fields.items():
            orig = getattr(original,'geom_'+prop)[i]
            dest = getattr(model,'geom_'+prop)
            if (not np.array_equal(orig,value) or not np.isfinite(orig).all()
                    or not (np.array_equal(dest[k],defaults[prop]) or np.array_equal(dest[k],orig))):
                raise ValueError('An explicit contact change cannot be overwritten.')
            before[name][prop] = dest[k].tolist()
            after[name][prop] = orig.tolist()
            dest[k] = orig
            node.set(prop,' '.join(repr(float(v)) for v in np.atleast_1d(orig)))
    if not after or before == after:
        raise ValueError('Reuse the existing identical response.')
    return tree, bindings, dict(estimate=estimate, previous=before, installed=after, source=request,
                                geometry_changed=False, original_source_modified=False)



def _install_passive_joint_friction(model, scene, request, old_model):
    """Install the owner's named, bounded passive joint parameters on an exact scene."""
    import mujoco
    from xml.etree import ElementTree as ET
    from .background import write_compiled_membership, verify_derived_source_geometry

    record = request['parameters']
    bindings = json.loads((scene/'BINDINGS.json').read_bytes())
    binding = next((row for row in bindings if row['object_id'] == record['object_id']), None)
    if not binding or model.nu:
        raise ValueError('Select a bound object in the compiled object-only scene.')
    body = model.body(binding['body_name']).id
    if not model.body_parentid[body]:
        raise ValueError('Select a passive internal mechanism member.')
    parameters = record['joints']
    if not parameters:
        raise ValueError('Choose named passive joints to revise.')
    tree = ET.parse(scene/'scene.xml')
    # Work on the published scene copy only. The binary preserves every
    # other compiled channel exactly; the XML carries the same parameters
    # into the normal hand attachment and future native scene assembly.
    before = {}
    for name, fields in parameters.items():
        index = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if (index < 0 or model.jnt_bodyid[index] != body
                or model.jnt_type[index] not in (mujoco.mjtJoint.mjJNT_HINGE,
                    mujoco.mjtJoint.mjJNT_SLIDE,mujoco.mjtJoint.mjJNT_BALL)):
            raise ValueError('Choose a named internal joint on the selected member: '+name)
        if set(fields) != {'frictionloss','solreffriction','solimpfriction'}:
            raise ValueError('Supply the complete requested friction parameters for '+name)
        loss = float(fields['frictionloss'])
        ref = np.asarray(fields['solreffriction'],float)
        imp = np.asarray(fields['solimpfriction'],float)
        if (ref.shape != (2,) or imp.shape != (5,) or not np.isfinite(np.r_[loss,ref,imp]).all()
                or loss<0 or not (np.all(ref>0) or np.all(ref<=0))
                or not (0 <= imp[0] <= imp[1] <= 1 and imp[2]>=0 and 0<=imp[3]<=1 and imp[4]>=1)):
            raise ValueError('Invalid passive MuJoCo friction parameters for '+name)
        count=3 if model.jnt_type[index]==mujoco.mjtJoint.mjJNT_BALL else 1
        start=int(model.jnt_dofadr[index]);dofs=slice(start,start+count)
        before[name] = dict(frictionloss=model.dof_frictionloss[dofs].tolist(),
                            solreffriction=model.dof_solref[dofs].tolist(),
                            solimpfriction=model.dof_solimp[dofs].tolist())
        item = next((joint for joint in tree.getroot().iter('joint') if joint.get('name')==name), None)
        if item is None:
            raise ValueError('The installed XML has no matching passive joint '+name)
        item.set('frictionloss',repr(loss))
        item.set('solreffriction',' '.join(repr(float(v)) for v in ref))
        item.set('solimpfriction',' '.join(repr(float(v)) for v in imp))
        model.dof_frictionloss[dofs]=loss
        model.dof_solref[dofs]=ref
        model.dof_solimp[dofs]=imp
    model_sha=_save_local_physics_revision(model,scene,tree,bindings,old_model)
    receipt=dict(parent_model_sha256=old_model,model_sha256=model_sha,object_id=record['object_id'],
                 previous=before,installed=parameters,measurement=request['measurement'],
                 command=request['command'],geometry_changed=False,original_source_modified=False)
    dump(scene/'PASSIVE_JOINT_FRICTION.json',receipt)
    return receipt


def _save_local_physics_revision(model,scene,tree,bindings,old_model):
    import mujoco
    from .background import write_compiled_membership, verify_derived_source_geometry
    tree.write(scene/'scene.xml', encoding='unicode')
    mujoco.mj_saveModel(model,str(scene/'model.mjb'))
    model_sha=digest(scene/'model.mjb')
    assets=json.loads((scene/'ASSETS.json').read_bytes())
    derived=False
    for identity,asset in assets.items():
        if geometry:=asset.get('source_geometry_derivation'):
            if geometry['model_sha256']!=old_model:
                raise ValueError('The retained source geometry has another model identity.')
            geometry['model_sha256']=model_sha
            verify_derived_source_geometry(scene,geometry['instance_id'],asset,model_sha)
            derived=True
    if derived:dump(scene/'ASSETS.json',assets)
    previous=scene/'RECONSTRUCTED_BACKGROUND.json'
    registered=json.loads(previous.read_bytes())['objects'] if previous.is_file() else []
    membership=json.loads((scene/'SCENE_MEMBERSHIP.json').read_bytes())
    write_compiled_membership(scene,model,bindings,registered,membership['tracked_object_ids'],
                              json.loads((scene/'SUPPORTS.json').read_bytes()))
    return model_sha


def refresh_installed_initialization(source,source_plan,output,*,replacement=None,passive_friction=None,retained_contact=None):
    # Preserve the existing model and start settling from its exact source state.
    import shutil
    import mujoco
    from .pipeline import initialize,Settings
    from agent_retarget.retarget.upstream import prepare_provided

    started=time.monotonic()
    old=Path(source.scene)
    output=Path(output).resolve()
    scene=output/'scene'
    report=json.loads((old/'INITIALIZATION.json').read_bytes())
    model=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
    if source.admission.get('scene_model_scope')!='objects_only' or model.nu:
        raise ValueError('Choose an already compiled object-only Prelude scene.')
    with np.load(old/'INITIALIZATION.npz',allow_pickle=False) as archive:
        initial=archive['source_initial_state'].copy()
    settings=Settings(timestep_s=model.opt.timestep,settling_s=report['settling_s'],
                      verification_s=report['verification_s'])
    old_reset=digest(old/'INITIALIZATION.npz')
    old_model=digest(old/'model.mjb')
    installed_reset = None
    if retained_contact is not None and (replacement is not None or passive_friction is not None):
        raise ValueError('Do not combine contact inheritance with other changes.')
    if replacement is not None and passive_friction is not None:
        raise ValueError('Choose either a measured episode reset or a measured passive joint revision.')
    if replacement is not None:
        from io import BytesIO
        from agent_retarget.retarget.execution import assert_passive_objects

        artifact = replacement['measurements']
        payload = Path(artifact['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != artifact['sha256']:
            raise ValueError('The sealed episode initialization changed.')
        with (np.load(old/'INITIALIZATION.npz',allow_pickle=False) as base,
                np.load(BytesIO(payload),allow_pickle=False) as revised):
            if set(base.files) != set(revised.files) or any(
                    base[key].dtype != revised[key].dtype
                    or not np.array_equal(base[key],revised[key])
                    for key in base.files if key != 'episode_initial_state'):
                raise ValueError('Only episode_initial_state may change; preserve source, settled and measurement arrays.')
            episode = revised['episode_initial_state']
            prior = base['episode_initial_state']
            if (episode.dtype!=prior.dtype or episode.shape!=prior.shape
                    or episode.shape!=(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_INTEGRATION),)
                    or not np.isfinite(episode).all() or episode[0]!=0 or np.array_equal(episode,prior)):
                raise ValueError('Supply a changed finite complete time-zero episode state for the same model.')
        data=mujoco.MjData(model)
        mujoco.mj_setState(model,data,episode,mujoco.mjtState.mjSTATE_INTEGRATION)
        bindings=json.loads((old/'BINDINGS.json').read_text())
        assert_passive_objects(model,data,bindings)
        mujoco.mj_forward(model,data)
        if not np.isfinite(data.xpos).all():
            raise ValueError('The episode reset produces non-finite object poses.')
        installed_reset = dict(job=replacement['job'],artifact=artifact,
                               command=replacement['command'],parent_report_sha256=digest(old/'INITIALIZATION.json'))
    output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(old,scene,symlinks=True,
        ignore=shutil.ignore_patterns('INITIALIZATION.npz','INITIALIZATION.json','PARENT_INITIALIZATION.npz'))
    physics_revision = None
    if passive_friction is not None or retained_contact is not None:
        # Both files in the parent remain immutable even when copytree has
        # preserved an original symlink.
        for name in ('model.mjb','scene.xml'):
            path=scene/name
            if path.is_symlink():
                data=path.read_bytes();path.unlink();path.write_bytes(data)
            path.chmod(path.stat().st_mode|0o200)
        if retained_contact is None:
            physics_revision = _install_passive_joint_friction(model,scene,passive_friction,old_model)
        else:
            tree,bindings,physics_revision=_install_retained_contacts(model,scene,retained_contact,old_model)
            model_sha=_save_local_physics_revision(model,scene,tree,bindings,old_model)
            compiled=mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
            for name,pair in physics_revision['installed'].items():
                if any(not np.array_equal(getattr(compiled,'geom_'+field)[compiled.geom(name).id],value)
                       for field,value in pair.items()):
                    raise ValueError('Installed response does not match the recorded surface.')
            physics_revision.update(parent_model_sha256=old_model, model_sha256=model_sha)
            dump(scene/'RETAINED_CONTACT.json',physics_revision)
    new_model=physics_revision['model_sha256'] if physics_revision else old_model
    if installed_reset is None:
        initialize(model,None,None,scene,cfg=settings,source_reset=initial)
    else:
        (scene/'INITIALIZATION.npz').write_bytes(payload)
        dump(scene/'INITIALIZATION.json',dict(settling_s=report['settling_s'],
            verification_s=report['verification_s'],initialization_sha256=artifact['sha256'],
            source_reference_modified=False,object_external_force=False,object_gravity_compensation=False,
            parent_settling_report=installed_reset['parent_report_sha256'],
            installed_episode_initialization=installed_reset,
            interpretation='Owner-selected measured episode reset. The original passive settling is retained; '
                           'use this installed candidate for the actual physical recheck.'))
    with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as archive:
        if not np.array_equal(initial,archive['source_initial_state']):
            raise ValueError('Passive initialization altered the exact source reset.')
    if (digest(scene/'model.mjb')!=new_model or digest(old/'model.mjb')!=old_model
            or digest(old/'INITIALIZATION.npz')!=old_reset):
        raise ValueError('Passive revision changed the selected model during initialization, or changed its parent.')
    reset=digest(scene/'INITIALIZATION.npz')
    admission=json.loads((scene/'INPUT_ADMISSION.json').read_bytes())
    admission.update(physical_model_sha256=new_model,initial_state_sha256=reset)
    dump(scene/'INPUT_ADMISSION.json',admission)
    if (revision:=scene/'COLLISION_REVISION.json').is_file():
        record=json.loads(revision.read_bytes())
        if record['initialization_sha256']!=old_reset:
            raise ValueError('The existing collision installation does not bind the parent reset.')
        if physics_revision:
            if record['new_model_sha256']!=old_model:
                raise ValueError('The existing collision installation does not bind the selected model.')
            record['new_model_sha256']=new_model
        dump(revision,dict(record,initialization_sha256=reset,parent_initialization_sha256=old_reset))
    result=dict(status='prepared',admission=admission,old_initialization_sha256=old_reset,
                new_initialization_sha256=reset,model_sha256=new_model,source_reset_preserved=True,
                settling_steps=0 if installed_reset else round(settings.settling_s/settings.timestep_s),
                verification_steps_per_copy=0 if installed_reset else round(settings.verification_s/settings.timestep_s),
                recompiled=False,source_gt_modified=False,full_task_physics_executed=False,
                original_owner_approval_required=True)
    if installed_reset:
        result['installed_episode_initialization']=installed_reset
    if physics_revision:
        result['restored_contact' if retained_contact else 'installed_passive_joint_friction']=physics_revision
    dump(scene/'INITIALIZATION_REFRESH.json',result)
    plan=_publish_scene_plan(source,Path(source_plan),scene,output)
    publication=prepare_provided(plan,output/'provided_reference')
    path=output/'REVISION.json'
    dump(path,dict(result,handoff=str(publication),reference_plan=str(plan),
                   wall_s=time.monotonic()-started))
    return path


def prepare(source,source_plan,registrations,robot_template,output,*,collision_providers=None,
            appearance_orders=(),_publish=True,_preserve_initialization=False,retain_parent_state=False):
    if collision_providers:
        import copy
        overall_started=time.monotonic()
        output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
        if getattr(source,'kinematic_parent',None) is not None:raise ValueError('Separately selected historical robot proposal composition is unsupported; never replace it')
        background=prepare(source,source_plan,registrations,robot_template,output/'background_construction',appearance_orders=appearance_orders,_publish=False,_preserve_initialization=True)
        evidence=json.loads(background.read_text());proxy=copy.copy(source)
        proxy.scene=background.parent/'scene';proxy.manifest=background.parent/'SOURCE_PREPARATION.json'
        started=time.monotonic();final=replace_collisions(proxy,evidence['reference_plan'],collision_providers,output/'final')
        value=json.loads(final.read_text());value.update(background_construction=str(background),
            intermediate_published=False,new_geometry_versions=1,background_and_tracked_collision_composed=True,
            background_wall_s=evidence['wall_s'],collision_compile_and_publish_wall_s=time.monotonic()-started,
            wall_s=time.monotonic()-overall_started,state_extension=evidence['state_extension'])
        dump(output/'REVISION.json',value);return output/'REVISION.json'
    import mujoco
    from agent_retarget.rgbd.ground import ArenaGround
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.upstream import prepare_provided
    from .pipeline import prepare_scene,initialize,Settings
    from .source_screening import inspect_prepared_source
    from agent_retarget.retarget.conditioning import _robot_channels, robot_reference_array

    start=time.monotonic();output=Path(output).resolve();robot_template=Path(robot_template).resolve() if robot_template is not None else None;source_plan=Path(source_plan).resolve()
    if output.exists():raise ValueError('A scene revision is a new immutable output')
    output.mkdir(parents=True);scene=output/'scene';scene.mkdir()
    old=source.scene;model=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
    deferred = source.admission.get('target_hand_proposal_owner') == 'kinematics' and not (old/'ROBOT_REFERENCE.npz').exists()
    if not deferred:
        reference_meta=json.loads((old/'ROBOT_REFERENCE.json').read_text())
        # The original native robot is inherited; a missing legacy metadata hash
        # is explicitly unknown, never manufactured or used to rebuild the robot.
        with np.load(old/'ROBOT_REFERENCE.npz',allow_pickle=False) as z:reference={k:z[k].copy() for k in z.files}
        reference_origin=old/'ROBOT_REFERENCE.npz'
        if getattr(source,'kinematic_parent',None) is not None:
            # Use the same explicitly selected, already validated pre-execution IK
            # authority as ProvidedSource.prepare_parent. The scene's older raw IK
            # cache may differ; it is not allowed to replace this selected version.
            reference_origin=source.kinematic_parent/'reference.npz'
            with np.load(reference_origin,allow_pickle=False) as z:
                if not np.array_equal(z['time_s'],reference['time_s']):raise ValueError('Original pre-execution robot reference clocks differ')
                reference.update(time_s=z['time_s'], qpos=z['qpos'], qvel=z['qvel'])
        is_compact = (reference_origin == old/'ROBOT_REFERENCE.npz'
                      and reference_meta.get('coordinate_layout') == 'actuator_order')
        compact_q = robot_reference_array(model, reference['qpos'], actuator_order=is_compact)
        compact_v = robot_reference_array(model, reference['qvel'], velocity=True, actuator_order=is_compact)
    import xml.etree.ElementTree as ET
    ids=list(map(str,source.motion['object_ids']))
    assets=json.loads((old/'ASSETS.json').read_text())
    bindings={r['object_id']:r for r in json.loads((old/'BINDINGS.json').read_text())}
    inventory={r['asset_id']:r for r in json.loads((old/'ASSET_INVENTORY.json').read_text())} if (old/'ASSET_INVENTORY.json').is_file() else {}
    from .authored_contacts import _mesh_files, verify_authored_contacts

    retained_collision = {}
    collision_revision = old/'COLLISION_REVISION.json'
    if collision_revision.is_file():
        revision=json.loads(collision_revision.read_bytes())
        if (revision.get('new_model_sha256')!=digest(old/'model.mjb')
                or revision.get('initialization_sha256')!=digest(old/'INITIALIZATION.npz')
                or revision.get('source_motion_sha256')!=digest(source.motion_path)):
            raise ValueError('Retained collision revision belongs to a different installed scene')
        retained_collision=revision['replacements']
    authored_groups = {}
    for oid in ids:
        if oid in retained_collision:
            continue
        binding = bindings[oid]
        asset_id = binding.get('asset_id')
        record = inventory.get(asset_id, {})
        if (isinstance(record.get('evidence'), dict) and record['evidence'].get('native')
                and 'collision_components' not in record
                and 'collision_sha256' not in assets.get(oid, {})):
            authored_groups.setdefault(asset_id, []).append(binding)
    if authored_groups:
        installed_meshes = _mesh_files(old/'scene.xml')
        for asset_id, members in authored_groups.items():
            verify_authored_contacts(inventory[asset_id], model, installed_meshes, members)
    authored_ids = {row['object_id'] for members in authored_groups.values() for row in members}
    for oid in ids:
        if oid in authored_ids:
            continue
        if oid in retained_collision:
            revision = retained_collision[oid]
            pins = revision['collision_sha256']
            if (not pins or len(pins)!=revision['hulls']
                    or revision['source_sha256']!=digest(source.meshes[oid])
                    or any(digest(p)!=h for p,h in pins.items())):
                raise ValueError('Retained per-part collider no longer matches its signed revision')
            xml = ET.parse(old/'scene.xml')
            link=xml.find(".//body[@name='%s']" % bindings[oid]['body_name'])
            by_name={m.get('name'):(old/m.get('file')).resolve()
                     for m in xml.findall('./asset/mesh') if m.get('file')}
            installed=[]
            for geom in link.findall('geom'):
                g=model.geom(geom.attrib['name']).id
                if model.geom_contype[g] or model.geom_conaffinity[g]:
                    installed.append(str(by_name[geom.attrib['mesh']]))
            if sorted(installed)!=sorted(str(Path(x).resolve()) for x in pins):
                raise ValueError('Installed edited body differs from its per-part collision revision: '+oid)
            continue
        if oid in assets and 'collision_sha256' in assets[oid]:
            if any(digest(p)!=h for p,h in assets[oid]['collision_sha256'].items()):
                raise ValueError('Original tracked collision changed')
        else:
            binding=bindings[oid]
            record=inventory[binding['asset_id']]
            parts=record.get('collision_components',{}).get(oid)
            xml=ET.parse(old/'scene.xml')
            body=xml.find(".//body[@name='%s']" % binding['body_name'])
            meshes={r.get('name'):old/r.get('file') for r in xml.findall('.//asset/mesh') if r.get('file')}
            loaded={digest(meshes[g.get('mesh')]) for g in body.findall('geom') if g.get('mesh') in meshes}
            if 'collision_components' not in record:
                expected = _constructor_collision_hashes(record, oid)
                contacts = []
                for geom in body.findall('geom'):
                    gid = model.geom(geom.attrib['name']).id
                    if model.geom_contype[gid] or model.geom_conaffinity[gid]:
                        contacts.append(digest(meshes[geom.attrib['mesh']]))
                if sorted(contacts) != expected:
                    raise ValueError('Compiled native body has missing or changed constructor hulls')
            elif not parts or any(r['sha256'] not in loaded for r in parts):
                raise ValueError('Native component collision bytes differ from original inventory')
    background_path=old/'RECONSTRUCTED_BACKGROUND.json'
    original_background=json.loads(background_path.read_text()).get('objects',[]) if background_path.is_file() else []
    props={r['object_id']:r for r in original_background}
    for r in registrations:
        if r['object_id'] in ids:raise ValueError('Scene completion may not replace a tracked source object')
        props[r['object_id']]=r
    settings=Settings();old_init=json.loads((old/'INITIALIZATION.json').read_text())
    if settings.timestep_s!=model.opt.timestep or settings.settling_s!=old_init['settling_s'] or settings.verification_s!=old_init['verification_s']:raise ValueError('Retain the original initialization and physical clock')
    result=_append_native_context(source,registrations,scene,settings,appearance_orders)
    if not result['prepared']:raise ValueError('Existing scene builder could not resolve source assets')
    new=result['model'];q=result['initial_qpos'].copy();v=result['initial_qvel'].copy()
    for field in ('timestep','integrator','solver','cone','jacobian','iterations','ls_iterations','noslip_iterations','tolerance','ls_tolerance','noslip_tolerance','gravity','wind','magnetic','density','viscosity','impratio','disableflags','enableflags'):
        if not np.array_equal(np.asarray(getattr(model.opt,field)),np.asarray(getattr(new.opt,field))):raise ValueError('Original physical option changed: '+field)
    with np.load(old/'INITIALIZATION.npz',allow_pickle=False) as z:original=restore_integration_state(model,z['source_initial_state'])
    old_j, old_q, old_v = _robot_channels(model)
    new_j, new_q, new_v = _robot_channels(new)
    old_channels = [(model.actuator(a).name,model.joint(j).name) for a,j in enumerate(old_j)]
    new_channels = [(new.actuator(a).name,new.joint(j).name) for a,j in enumerate(new_j)]
    if old_channels != new_channels:
        raise ValueError('Scene context revision changed the existing actuator interface')
    q[new_q] = original.qpos[old_q]
    v[new_v] = original.qvel[old_v]
    original_bindings=json.loads((old/'BINDINGS.json').read_text());old_by={b['object_id']:b for b in original_bindings};new_by={b['object_id']:b for b in result['bindings']}
    def collision_bounds(m,body):
        low, high = [], []
        for g in np.flatnonzero(m.geom_bodyid==body):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            kind = m.geom_type[g]
            position = m.geom_pos[g]
            flat = np.empty(9)
            mujoco.mju_quat2Mat(flat,m.geom_quat[g])
            rotation = flat.reshape(3,3)
            size = m.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mid=int(m.geom_dataid[g])
                start,count=int(m.mesh_vertadr[mid]),int(m.mesh_vertnum[mid])
                points=m.mesh_vert[start:start+count]@rotation.T+position
                low.append(points.min(0))
                high.append(points.max(0))
                continue
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = np.full(3,size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = np.abs(rotation) @ size
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                half = np.linalg.norm(rotation*size,axis=1)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                half = np.linalg.norm(rotation[:,:2],axis=1)*size[0] + abs(rotation[:,2])*size[1]
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                half = size[0] + abs(rotation[:,2])*size[1]
            else:
                raise ValueError('Unsupported retained tracked collision type '+str(kind))
            low.append(position-half)
            high.append(position+half)
        if not low:
            raise ValueError('Missing retained tracked colliders')
        return np.array([np.min(low,axis=0),np.max(high,axis=0)])
    invariants={}
    for field in ('actuator_gainprm','actuator_biasprm','actuator_ctrlrange','actuator_forcerange','actuator_trntype','jnt_type','jnt_range'):
        if not np.array_equal(getattr(model,field)[:model.nu],getattr(new,field)[:model.nu]):raise ValueError('Original robot parameter changed')
    for oid in ids:
        a=old_by[oid]['body_id'];b=new_by[oid]['body_id']
        for field in ('body_mass','body_inertia','body_ipos','body_iquat'):
            if not np.allclose(getattr(model,field)[a],getattr(new,field)[b],atol=1e-12,rtol=1e-12):raise ValueError('Original tracked inertial property changed')
        error=float(np.max(np.abs(collision_bounds(model,a)-collision_bounds(new,b))))
        if error>1e-7:raise ValueError('Tracked body-local collision changed')
        names={model.geom(int(g)).name for g in np.flatnonzero(model.geom_bodyid==a)
               if model.geom_contype[g] or model.geom_conaffinity[g]}
        if names!={new.geom(int(g)).name for g in np.flatnonzero(new.geom_bodyid==b)
                   if new.geom_contype[g] or new.geom_conaffinity[g]}:
            raise ValueError('Original collider names or owning bodies changed')
        for name in names:
            ga,gb=model.geom(name).id,new.geom(name).id
            qa,qb=model.geom_quat[ga],new.geom_quat[gb]
            if np.linalg.norm(model.geom_pos[ga]-new.geom_pos[gb])>1e-7:
                raise ValueError('Original retained collider origin changed')
            if min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb))>1e-6:
                raise ValueError('Original retained collider orientation changed')
        channels=('geom_type','geom_size','geom_contype','geom_conaffinity','geom_condim','geom_friction','geom_solref','geom_solimp','geom_margin','geom_gap')
        def contact_rows(m,body):
            return sorted(tuple(np.concatenate([np.asarray(getattr(m,f)[g]).reshape(-1) for f in channels])) for g in np.flatnonzero(m.geom_bodyid==body) if m.geom_contype[g] or m.geom_conaffinity[g])
        if contact_rows(model,a)!=contact_rows(new,b):raise ValueError('Original tracked contact parameters changed')
        invariants[oid]=dict(collision_bounds_error_m=error,original_collision_paths_unchanged=True,mass_and_inertia_unchanged=True)
    for field in ('geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity','geom_solref','geom_solimp','geom_margin','geom_gap','geom_condim'):
        if getattr(source,'superseded_support',None)=='floor' and field in ('geom_contype','geom_conaffinity'):
            if getattr(new,field)[new.geom('floor').id]!=0:raise ValueError('Superseded default plane still carries contact.')
        elif not np.array_equal(getattr(model,field)[model.geom('floor').id],getattr(new,field)[new.geom('floor').id]):raise ValueError('Inherited floor contact changed')
    # Inferred disks are intentionally recomputed by the existing full-scene
    # support provider, so a new real container can remove its phantom disks.
    # Other pre-existing fixed supports must not disappear behind that rebuild.
    old_support=json.loads((old/'SUPPORTS.json').read_text());new_support=json.loads((scene/'SUPPORTS.json').read_text())
    scene_only = source.admission.get('scene_model_scope') == 'objects_only'
    robot_names = set()
    if not scene_only:
        old_robot = mujoco.MjModel.from_xml_path(str(robot_template))
        robot_names = {old_robot.geom(i).name for i in range(old_robot.ngeom)}
    preserved_static=[]
    revised_context_ids = result.get('explicit_fixed_collision_revisions', [])
    revised_movable_ids = result.get('explicit_movable_collision_revisions', [])
    revised_context_bodies = {model.body(bindings[identity]['body_name']).id for identity in revised_context_ids}
    for g in range(model.ngeom):
        name=model.geom(g).name
        if not (model.geom_contype[g] or model.geom_conaffinity[g]) or name=='floor' or name in robot_names or name.startswith('support_inferred_'):continue
        body=int(model.geom_bodyid[g])
        if body in revised_context_bodies:
            continue  # This exact authored revision is checked in _append_native_context.
        fixed_body=True
        while body:
            if model.body_jntnum[body] or model.body_mocapid[body]>=0:fixed_body=False;break
            body=int(model.body_parentid[body])
        if fixed_body:
            try:other=new.geom(name).id
            except KeyError:raise ValueError('Original non-inferred static support was not inherited: '+name)
            for field in ('geom_type','geom_size','geom_pos','geom_quat','geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_solimp'):
                if np.array_equal(np.asarray(getattr(model,field)[g]),np.asarray(getattr(new,field)[other])):
                    continue
                # The existing native context rebuild already verifies mesh vertices
                # and contact fields, including XML serialization roundoff. Apply
                # that same check for the fixed-support mesh frame, with both fixed
                # body hierarchies still identical. Primitive checks stay exact.
                if field in ('geom_pos','geom_quat') and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    from .background import _geom_preserved
                    if (_same_fixed_geom_frame(model,new,g,other)
                            and _geom_preserved(model,new,g,other,False,True)):
                        continue
                raise ValueError('Original fixed support changed: '+name)
            preserved_static.append(name)
    dump(scene/'SUPPORT_REVISION.json',dict(original_supports_sha256=digest(old/'SUPPORTS.json'),new_supports_sha256=digest(scene/'SUPPORTS.json'),original_provider=old_support.get('provider'),new_provider=new_support.get('provider'),original_disks=old_support.get('disks'),new_disks=new_support.get('disks'),preserved_noninferred_static_supports=preserved_static,explicit_fixed_collision_revisions=revised_context_ids,explicit_movable_collision_revisions=revised_movable_ids,method='Native original-scene inheritance; only explicit observed working surfaces may replace inferred disks; original fixed supports cannot silently disappear'))
    state_extension=None
    if _preserve_initialization:
        # A collision patch keeps the selected parent's measured episode reset.
        state_extension = _extend_initialization(model,new,old,scene,result['initial_qpos'],result['initial_qvel'],
                                                 source=None if revised_context_ids or revised_movable_ids or retain_parent_state else source,
                                                 retired_templates=result.get('retired_templates', ()))
        # A newly installed measured stationary bearing changes the support at
        # the source pose. In this object-only construction, use the existing
        # finite passive initialization rather than carrying a fallen parent reset.
        if scene_only and any(
                row.get('scene_geometry_role') == 'calibrated_bearing_box'
                and row['object_id'] not in bindings for row in registrations):
            with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as archive:
                exact_source = archive['source_initial_state'].copy()
            initialize(new,None,None,scene,cfg=settings,source_reset=exact_source)
            with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as archive:
                if not np.array_equal(archive['source_initial_state'],exact_source):
                    raise ValueError('The new bearing initialization changed the original source reset.')
            settling = round(settings.settling_s / new.opt.timestep)
            verification = round(settings.verification_s / new.opt.timestep)
            state_extension.update(
                original_joint_body_channels_preserved=False,
                initialization_condition_changed=True,
                changed_states=['settled_state','episode_initial_state'],
                physics_steps=settling+2*verification,
                measured_bearing_reset=dict(source_initial_state_preserved=True,
                    settling_steps=settling,verification_steps_per_copy=verification))
    else:initialize(new,q,v,scene,cfg=settings)
    if not deferred:
        safe_copy = (reference_origin == old/'ROBOT_REFERENCE.npz'
                     and (is_compact or (model.nq == new.nq and model.nv == new.nv
                                           and np.array_equal(old_q,new_q) and np.array_equal(old_v,new_v))))
        inherited_meta = dict(reference_meta)
        if _preserve_initialization and safe_copy:
            import shutil
            shutil.copy2(reference_origin,scene/'ROBOT_REFERENCE.npz')
        else:
            reference.update(qpos=compact_q, qvel=compact_v)
            atomic_npz(np.savez_compressed, scene/'ROBOT_REFERENCE.npz',**reference)
            inherited_meta['coordinate_layout'] = 'actuator_order' 
        if reference_origin!=old/'ROBOT_REFERENCE.npz' and 'quality' in inherited_meta:
            inherited_meta['previous_raw_scene_ik_diagnostics']=inherited_meta.pop('quality')
            inherited_meta['diagnostic_scope']='Previous raw scene IK diagnostics are historical, not new measurements of the explicitly selected robot reference'
        dump(scene/'ROBOT_REFERENCE.json',dict(inherited_meta,reference_sha256=digest(scene/'ROBOT_REFERENCE.npz'),original_reference=str(reference_origin),original_reference_sha256=digest(reference_origin),all_original_scalar_robot_reference_values_unchanged=True,solved_controls_loaded=False))
    fixed={str(p):digest(p) for p in [source.manifest,source.motion_path,source.geometry_path,source.context_path,
        *source.meshes.values(),*(() if scene_only else (robot_template,)),old/'model.mjb',old/'INITIALIZATION.npz',
        *(() if deferred else (reference_origin,old/'ROBOT_REFERENCE.npz'))]}
    for appearance in appearance_orders:
        fixed.update(appearance['input_sha256'])
    profile=source.admission.get('preprocessing_profile')
    if _preserve_initialization:
        admission=dict(source.admission,physical_model_sha256=digest(scene/'model.mjb'),initial_state_sha256=digest(scene/'INITIALIZATION.npz'),
            source_meshes_sha256={uid:digest(p) for uid,p in source.meshes.items()},task_results_consulted=False,
            original_combined_diagnostics_are_historical=True)
    else:admission=inspect_prepared_source(source.motion,source.geometry,source.meshes,scene,
        source_identity=source.original_source_id,input_hashes=fixed,canonical_fps=60 if profile=='fixed_cohort_60hz_v1' else None)
    admission.update(source_sequence=source.original_source_id,source_motion_sha256=digest(source.motion_path),human_geometry_sha256=digest(source.geometry_path),source_context_sha256=digest(source.context_path),task_results_consulted=False)
    if scene_only:
        if new.nu or not deferred:
            raise ValueError('An object-only revision cannot acquire robot actuation or reference')
        admission.update(scene_model_scope='objects_only',target_hand_proposal_owner='kinematics',target_hand_ik_executed=False)
    dump(scene/'INPUT_ADMISSION.json',admission)
    dump(scene/'CONDITION_INVARIANTS.json',dict(original_robot_unchanged=True,inherited_floor_unchanged=getattr(source,'superseded_support',None)!='floor',explicit_default_floor_superseded=getattr(source,'superseded_support',None)=='floor',tracked_objects=invariants,new_environment_identity=True,original_gt_unchanged=True))
    dump(scene/'COLLISION_PROVIDER.json',dict(original_tracked_provider=str(old/'COLLISION_PROVIDER.json'),original_tracked_provider_sha256=digest(old/'COLLISION_PROVIDER.json'),tracked_collision_geometry_unchanged=True,new_background_registrations=list(props.values())))
    plan_path=_publish_scene_plan(source,source_plan,scene,output,appearance_orders)
    # The combined historical screening contains robot initialization and source
    # heuristics. Retain every result, but publish independently verified source
    # geometry/reference through the common audit, not a robot-dynamics gate.
    handoff=prepare_provided(plan_path,output/'provided_reference') if _publish else None
    dump(output/'REVISION.json',dict(status='prepared',admission=admission,
        legacy_combined_admission_eligible=admission.get('eligible'),
        admission_is_not_geometry_acceptance=True,reference_plan=str(plan_path),handoff=str(handoff) if handoff else None,intermediate_published=_publish,
        state_extension=state_extension,source_scope_unchanged=True,source_clock_unchanged=True,full_task_physics_executed=False,wall_s=time.monotonic()-start,input_sha256=fixed))
    if any(digest(p)!=h for p,h in fixed.items()):raise ValueError('Source changed while preparing revision')
    return output/'REVISION.json'
