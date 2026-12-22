"""Join source-instance evidence to compiled bodies before assigning phase-specific roles."""
from pathlib import Path
import json
import fcntl

from agent_retarget.common import digest, dump


def _read(path):
    return json.loads(Path(path).read_text())


def _verified(path, signature, label):
    if not signature or digest(path) != signature:
        raise ValueError(f'{label} changed or has no content binding. Reopen the current source bundle.')
    return signature


def _source_identity(path):
    from agent_retarget.retarget import stage_source

    path = Path(path)
    if path.is_dir():
        path, record = stage_source.receipt(path)
    else:
        record = _read(path)
    if path.name != 'SOURCE.json':
        return record, None
    source = stage_source.load(path)
    motion = str(source.motion_path.resolve())
    signature = _verified(motion, record['input_sha256'].get(motion), 'Provided object motion')
    meshes = {}
    for identity, mesh in source.meshes.items():
        mesh = str(Path(mesh).resolve())
        _verified(mesh, record['input_sha256'].get(mesh), f'{identity} provided mesh')
        meshes[identity] = mesh
    return {'object_assets': meshes}, signature


def _seeds(bundle, manifest):
    reference = bundle.get('object_reference')
    if not reference:
        return {}
    _verified(reference, bundle.get('input_sha256', {}).get(str(reference)), 'Object reference')
    collection = _read(reference)
    tracks = collection.get('tracks', ())
    if not tracks:
        return {}
    manifest_hash = digest(manifest)
    original = _read(manifest)['frames']
    seeds = {}
    for track in tracks:
        paths, hashes = track['paths'], track['hashes']
        _verified(paths['objects'], hashes['objects'], 'Constituent object track')
        _verified(paths['seeds'], hashes['seeds'], 'Constituent RGB seeds')
        observations = _read(paths['objects'])
        ids = set(observations['object_ids']) if 'object_ids' in observations else {
            obj['object_id'] for frame in observations['frames'] for obj in frame['object_estimates']}
        if len(ids) != 1:
            raise ValueError('Use a separately identified track for each compiled instance.')
        identity = ids.pop()
        handle = collection['object_handles'][identity]
        origin = track.get('object_handle') or (observations.get('initial_mask_provenance') or {}).get('object_handle')
        if identity in seeds or origin != handle:
            raise ValueError(f'Ambiguous tracking/visual identity for {identity}. Inspect its original seed.')
        seed_set = _read(paths['seeds'])
        candidates = [row for row in seed_set['objects'] if row['handle'] == handle]
        if seed_set.get('source_manifest_sha256') != manifest_hash or len(candidates) != 1:
            raise ValueError(f'{identity} needs one matching visual handle on the case source clock.')
        row = candidates[0]
        frame = row['frame_index']
        if type(frame) is not int or not 0 <= frame < len(original):
            raise ValueError(f'{identity} has a seed outside the source video.')
        original_frame = original[frame]
        rgb_sha = _verified(Path(manifest).parent/original_frame['rgb'], row['rgb_sha256'], 'Source seed frame')
        if original_frame['source_time_s'] != row['source_time_s']:
            raise ValueError(f'{identity} seed timestamp differs from original F{frame}.')
        seeds[identity] = dict(visual_handle=handle, description=row['description'], frame=frame,
                               source_time_s=original_frame['source_time_s'], rgb_sha256=rgb_sha,
                               track_sha256=hashes['objects'], seeds_sha256=hashes['seeds'])
    return seeds


def compiled_scene_membership(prepared, model_sha=None):
    """Read the compiled membership belonging to these actual model bytes."""
    prepared = Path(prepared)
    path = prepared/'SCENE_MEMBERSHIP.json'
    if not path.is_file():
        return {}
    membership = _read(path)
    current = model_sha or digest(prepared/'model.mjb')
    previous = membership.get('model_sha256')
    if previous != current:
        raise ValueError(f'{path} belongs to compiled model {previous}; current model is {current}. '
                         'Rebuild the membership using the current compiled bodies, tracked bindings '
                         'and passive props. Verify object identities before resuming this operation.')
    return membership


def measurement_partners(model, membership, bindings, *, support_component_id, instance_ids):
    """Resolve a witnessed support and every contact-capable geom of each named physical participant."""
    from agent_retarget.retarget.kinematic import contact_capable_geometries

    selected = [item for item in membership.get('working_supports', [])
                if item.get('component_id') == support_component_id]
    if len(selected) != 1 or not selected[0].get('geom_names'):
        raise ValueError('Select one compiled working_supports component_id and inspect its named surfaces.')
    frames = []
    for name in selected[0]['geom_names']:
        geom = model.geom(name)
        body = int(model.geom_bodyid[geom.id])
        frames.append(dict(geometry=name, geometry_id=geom.id, body=model.body(body).name, body_id=body,
                           rotation_field='geom_xmat', position_field='geom_xpos'))
    bound_rows = [row for row in bindings if 'body_id' in row]
    by_root = {int(row['body_id']): row['object_id'] for row in bound_rows}
    if (len(by_root) != len(bound_rows) or len(set(by_root.values())) != len(bound_rows)
            or any(model.body(int(row['body_id'])).name != row['body_name'] for row in bound_rows)):
        raise ValueError('The provided object bindings do not match unique current model bodies.')
    requested = set(instance_ids)
    if requested - set(by_root.values()):
        raise ValueError(f'Choose current independently bound object IDs. Unknown IDs: {sorted(requested-set(by_root.values()))}')
    if len(requested) != len(instance_ids):
        raise ValueError('Each selected object instance must appear only once.')
    contact = {identity: [] for identity in instance_ids}
    for geom in sorted(contact_capable_geometries(model)):
        body = int(model.geom_bodyid[geom])
        while body and body not in by_root:
            body = int(model.body_parentid[body])
        if body in by_root and by_root[body] in requested:
            contact[by_root[body]].append(int(geom))
    return dict(support_component_id=support_component_id, support_geometry_frames=frames,
                contact_geometry_ids_by_instance=contact)


def instance_inventory(bundle_path, prepared, source_manifest):
    """Resolve observed seeds and current asset bytes. Preserve unseeded context separately."""
    import mujoco

    prepared = Path(prepared)
    bundle = {}
    provided_sha = None
    if bundle_path is not None:
        bundle_path = Path(bundle_path)
        bundle, provided_sha = _source_identity(bundle_path)
    bindings = _read(prepared/'BINDINGS.json')
    assets = _read(prepared/'ASSETS.json')
    seeds = _seeds(bundle, source_manifest)
    model_path = prepared/'model.mjb'
    model_sha = digest(model_path)
    membership = compiled_scene_membership(prepared, model_sha)
    context = {row['object_id']: row for row in membership.get('context_objects', ())}
    model = mujoco.MjModel.from_binary_path(str(model_path))
    rows = {}
    bodies = set()
    for binding in bindings:
        if 'body_id' not in binding:
            continue
        identity, body = binding['object_id'], binding['body_name']
        if identity in rows or body in bodies or model.body(binding['body_id']).name != body:
            raise ValueError(f'{identity} lacks a unique current native body. Inspect the compiled bindings.')
        if identity in context and context[identity]['native_body'] != body:
            raise ValueError(f'{identity} has conflicting scene membership and body bindings.')
        bodies.add(body)
        asset = assets.get(identity, {})
        source_mesh = bundle.get('object_assets', {}).get(identity)
        derived = asset.get('source_geometry_derivation')
        source_component_sha = None
        if provided_sha and binding.get('kind') == 'native_component' and isinstance(source_mesh, str):
            # A single-component native asset may have the same key as its
            # component. The assembly map, not key absence, identifies it.
            assembly = assets.get(binding.get('asset_id'), {})
            if assembly.get('component_bodies', {}).get(identity) != body:
                raise ValueError(f'{identity} differs from the compiled assembly component')
            if (component_sha := asset.get('source_sha256')) is not None:
                _verified(source_mesh, component_sha, f'{identity} original source mesh')
            # _source_identity has already checked this path against SOURCE.json.
            source_component_sha = digest(source_mesh)
        elif isinstance(source_mesh, str):
            _verified(source_mesh, asset.get('source_sha256'), f'{identity} original source mesh')
        if derived:
            from agent_retarget.scene_init.background import verify_derived_source_geometry

            if not isinstance(source_mesh,str):
                raise ValueError(f'{identity}: anchor the derived geometry to its original source mesh')
            verify_derived_source_geometry(prepared,identity,asset,model_sha)
        rows[identity] = dict(instance_id=identity, body_name=body, body_id=binding['body_id'],
                              reference_scope=binding.get('reference_scope'), source_seed=seeds.get(identity),
                              scene_role=context.get(identity, {}).get('scene_geometry_role'),
                              compiled_source_mesh_sha256=derived['compiled_mesh']['sha256'] if derived else asset.get('source_sha256'),
                              current_source_mesh_verified=isinstance(source_mesh, str),
                              **({'provided_component_mesh_sha256': source_component_sha} if source_component_sha else {}),
                              **({'source_geometry_derivation': derived} if derived else {}))
    if missing := sorted(set(seeds)-rows.keys()):
        raise ValueError(f'Seeded instances missing in the compiled model: {missing}')
    return dict(model_sha256=model_sha, instances=list(rows.values()),
                working_supports=membership.get('working_supports',[]))


def assign_roles(inventory, phase, assignments):
    """Relate semantic entities to native instances using explicit phase/source claims."""
    members = {row['instance_id'] for row in inventory['instances']}
    result = []
    used = set()
    for item in assignments:
        identity, entity = item['instance_id'], item['entity_id']
        if identity not in members:
            raise ValueError(f'{phase["id"]}: unknown compiled instance {identity}. Use one of {sorted(members)}.')
        if entity not in phase['entity_ids']:
            raise ValueError(f'{phase["id"]}: source entity {entity} is outside this phase. '
                             f'Use one of {sorted(phase["entity_ids"])}.')
        if identity in used:
            raise ValueError(f'{phase["id"]}: assign compiled instance {identity} only once in a query.')
        if item['role'] not in ('active','passive','unresolved') or not item['basis'].strip():
            raise ValueError(f'{phase["id"]}: state an active, passive or unresolved role for {identity} '
                             'and the original source evidence supporting it.')
        frames = item['evidence_frames']
        if not frames or any(type(f) is not int or not phase['start'] <= f <= phase['end'] for f in frames):
            raise ValueError('Cite frames inside the specified source phase for every participant assignment.')
        motion = item.get('source_motion')
        if motion is not None and motion not in ('responds', 'remains_in_region', 'unresolved'):
            raise ValueError('Describe an observed response, a neighbor remaining in its source region, or unresolved motion.')
        hands = item.get('contact_hands', [])
        if not isinstance(hands, list) or any(hand not in ('left', 'right') for hand in hands) or len(set(hands)) != len(hands):
            raise ValueError('contact_hands must name distinct observed left or right hands.')
        used.add(identity)
        result.append(dict(item))
    return dict(**inventory, phase_id=phase['id'], assignments=result,
                unassigned_instances=sorted(members-used),
                assignment_authority='Agent phase interpretation. Confirm the named instance in the received original RGB; actual movement and load are verified in replay.')


def response_motion_scope(spec, rows, received_frames):
    """Separate desired passive motion from collateral displacement using signed phase evidence."""
    collateral = any(check.get("field", "").startswith("peak_incidental_object_")
                     for check in spec.get("checks", []))
    if collateral:
        resolved_by_plan = set(spec.get("other_active_objects") or ())
        peers = {}
        for row in rows:
            if row["instance_id"] != spec["object_id"]:
                peers.setdefault(row["entity_id"], []).append(row)
        for entity, group in peers.items():
            # A passive body can move in response to another body. Older role-only
            # assignments do not establish which member should stay in place.
            identified_in_plan = any(row["instance_id"] in resolved_by_plan for row in group)
            missing = [row["instance_id"] for row in group if row.get("role") in ("passive", "unresolved")
                       and "source_motion" not in row]
            if len(group) > 1 and missing and not identified_in_plan:
                raise ValueError(f'{spec["phase_id"]}: collateral motion mixes separately moving instances of '
                                 f'{entity}. Reopen its phase-specific source frames and record source_motion for '
                                 f'{sorted(missing)} as responds, remains_in_region or unresolved. Keep uncertain '
                                 'instances visible in the report. Supply explicit additional IDs for intended motion.')
    response = {row['instance_id']:row for row in rows if row.get('source_motion')=='responds'
                and row['instance_id'] != spec['object_id']}
    stationary = {row['instance_id'] for row in rows if row.get('source_motion')=='remains_in_region'}
    declared = spec.get('expected_response_objects')
    if declared is not None:
        if not isinstance(declared,list) or not all(isinstance(x,str) for x in declared) or len(declared)!=len(set(declared)):
            raise ValueError('expected_response_objects must contain distinct compiled instance IDs.')
        if set(declared)!=set(response):
            raise ValueError(f'{spec["phase_id"]}: expected passive responses must match the source-grounded instance '
                             f'assignments {sorted(response)}. Record source_motion and observed source frames first.')
    if stationary.intersection(spec.get('other_active_objects',[])):
        raise ValueError(f'{spec["phase_id"]}: a source neighbor marked remains_in_region was excluded from '
                         'collateral motion. Reopen its exact phase assignment.')
    for identity,row in response.items():
        if not set(row['evidence_frames']) <= received_frames:
            raise ValueError(f'{spec["phase_id"]}: receive the original frames {row["evidence_frames"]} for the '
                             f'observed response of {identity} before changing the collateral-motion scope.')
    return list(response.values())


def tracking_binding(bundle_path):
    if bundle_path is None:
        return None
    path = Path(bundle_path)
    bundle, provided_sha = _source_identity(path)
    if provided_sha is not None:
        return provided_sha
    reference = bundle.get('object_reference')
    return _verified(reference, bundle.get('input_sha256', {}).get(str(reference)),
                     'Object reference') if reference else None


def phase_binding_path(root, card_sha, model_sha, phase_id, tracking_sha=None):
    from .operation_task import digest as identity

    return Path(root)/(identity([card_sha, model_sha, tracking_sha, phase_id])+'.json')


def phase_assignment_inputs(root, card_sha, model_sha, phase_ids, tracking_sha):
    """Expose only receipts that belong to the requested phase and current inputs."""
    import re

    files = {}
    missing = []
    for phase_id in dict.fromkeys(phase_ids):
        path = phase_binding_path(root,card_sha,model_sha,phase_id,tracking_sha)
        if path.is_file():
            label = phase_id if re.fullmatch(r'[a-zA-Z0-9._-]{1,90}',phase_id) else path.stem
            files[f'instance_assignments_{label}.json'] = path
        else:
            missing.append(phase_id)
    return files, missing


def retained_assignments(root, card_sha, model_sha, phase_id, tracking_sha=None):
    path = phase_binding_path(root, card_sha, model_sha, phase_id, tracking_sha)
    return _read(path) if path.is_file() else []


def contact_instances(entity_id, hand, actual_ids, assignments, received_frames):
    """Resolve an observed grip to native bodies without guessing from scene order or a group label."""
    rows = [row for row in assignments if row['entity_id'] == entity_id]
    if not rows:
        if entity_id in actual_ids and not any(row['instance_id'] == entity_id for row in assignments):
            return {entity_id}
        raise ValueError(f'Use inspect_native_instance_bindings for {hand} hand on source entity {entity_id}. '
                         'Assign the observed compiled instance and cite an original frame from this phase.')
    selected = ([rows[0]] if len(rows) == 1 and 'contact_hands' not in rows[0]
                else [row for row in rows if hand in row.get('contact_hands', ())])
    if not selected or any(row['role'] == 'unresolved' or row['instance_id'] not in actual_ids
                           or not received_frames.intersection(row['evidence_frames']) for row in selected):
        raise ValueError(f'For {hand} hand on {entity_id}, inspect a cited original frame and assign '
                         'contact_hands to the particular observed instance(s) in this phase.')
    return {row['instance_id'] for row in selected}


def measurement_target(spec, actual_ids, source_entities, acting_grasps, assignments, received_frames):
    """Verify the measured body is the source participant the trial intends to evaluate."""
    instance = spec['object_id']
    if instance not in actual_ids:
        raise ValueError(f'{instance} is not a current compiled object ID. Use inspect_native_instance_bindings.')
    claimed = spec.get('measurement_entity_id')
    if claimed is None and len(acting_grasps) == 1:
        claimed = next(iter(acting_grasps))
    if claimed is None:
        return None
    if claimed not in source_entities:
        raise ValueError(f'{claimed} is not a source entity in this phase. Check the original phase and instance inventory.')
    targets = acting_grasps.get(claimed)
    if targets is None:
        rows = [row for row in assignments if row['entity_id'] == claimed]
        targets = {row['instance_id'] for row in rows if row['role'] != 'unresolved'
                   and row['instance_id'] in actual_ids and received_frames.intersection(row['evidence_frames'])}
        if not rows and claimed in actual_ids:
            targets.add(claimed)
    if instance not in targets:
        raise ValueError(f'{spec["phase_id"]}: measurement object {instance} does not match source entity {claimed}. '
                         f'Current verified instances for {claimed}: {sorted(targets)}. Assign the source entity '
                         'to the visible native object with inspect_native_instance_bindings. If measuring a '
                         'different participant from the acting hand grip, name it with measurement_entity_id.')
    return dict(entity_id=claimed, instance_id=instance)


def measured_grasp_instances(grasp, instance_ids, phase_pairs):
    """Find actual solver contacts on the named hand surfaces for each assigned body."""
    names = set(grasp['hand_geometries'])
    result = []
    for instance in sorted(instance_ids):
        contacts = []
        for pair in phase_pairs:
            first, second = pair['geometries']
            for surface, obj in ((first,second),(second,first)):
                if surface.get('hand') == grasp['hand'] and surface['geom'] in names and obj.get('object_id') == instance:
                    contacts.append(dict(hand_geom=surface['geom'],object_geom=obj['geom'],relation=pair['relation'],
                        first_source_time_s=pair['first']['source_time_s'], peak_normal_N=pair['peak_force']['normal_force_N'],
                        normal_impulse_Ns=pair['normal_impulse_Ns']))
                    break
        result.append(dict(hand=grasp['hand'],entity_id=grasp['entity_id'],instance_id=instance,
                           measured_pairs=contacts))
    return result


def compiled_instance_geometries(prepared, inventory, instance, offset=0):
    """Read exact model geometry IDs without interpreting geometry names as semantic parts."""
    import mujoco

    owned = {row['instance_id']: row for row in inventory['instances']}
    if instance not in owned:
        raise ValueError(f'Unknown geometry owner {instance}. Choose a compiled instance from {sorted(owned)}.')
    path = Path(prepared)/'model.mjb'
    if digest(path) != inventory['model_sha256']:
        raise ValueError('The compiled model changed before inspecting its geometry. Read the current instance binding.')
    model = mujoco.MjModel.from_binary_path(str(path))
    root = owned[instance]['body_id']
    descendants = {root}
    for body in range(root+1, model.nbody):
        if int(model.body_parentid[body]) in descendants:
            descendants.add(body)
    explicit = set(model.pair_geom1) | set(model.pair_geom2)
    geometry = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in descendants]
    if type(offset) is not int or not 0 <= offset <= len(geometry):
        raise ValueError(f'Geometry offset must be an integer from 0 to {len(geometry)}.')
    geometries = []
    for index in geometry[offset:offset+32]:
        body = int(model.geom_bodyid[index])
        geom = model.geom(index)
        geometries.append(dict(geom_id=index, geom_name=geom.name, parent_body=model.body(body).name,
                               type=mujoco.mjtGeom(int(model.geom_type[index])).name.removeprefix('mjGEOM_').lower(),
                               material_or_collision_group=int(model.geom_group[index]),
                               mask_type=int(model.geom_contype[index]), mask_affinity=int(model.geom_conaffinity[index]),
                               has_explicit_contact_pair=index in explicit,
                               position_in_parent_m=model.geom_pos[index].tolist()))
    return dict(instance_id=instance, model_sha256=inventory['model_sha256'], geometries=geometries,
                total_geometries=len(geometry), next_offset=offset+32 if offset+32<len(geometry) else None)


def instance_tool(operation, prepared_path, bundle_path, *, bindings_root=None):
    from .program import Tool, ToolFeedbackError

    def inspect_native_instance_bindings(phase_id, assignments, geometry_instance=None, geometry_offset=0,
                                         support_component_id=None):
        try:
            operation.node(phase_id, ('kinematics','dynamics'))
            prepared = prepared_path()
            inventory = instance_inventory(bundle_path(), prepared, operation.manifest)
            result = assign_roles(inventory,operation.phases[phase_id],assignments)
            if bindings_root is not None:
                path = phase_binding_path(bindings_root, operation.binding['sha256'], inventory['model_sha256'],
                                          phase_id, tracking_binding(bundle_path()))
                if assignments:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.with_suffix('.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        retained = {row['instance_id']:row for row in (_read(path) if path.is_file() else [])}
                        retained.update({row['instance_id']:row for row in result['assignments']})
                        dump(path,list(retained.values()))
                result = assign_roles(inventory,operation.phases[phase_id],_read(path) if path.is_file() else [])
            entities = [dict(id=row['id'],name=row['name'],source_roles=row.get('roles',[]))
                        for row in getattr(operation,'card',{}).get('entities',[])
                        if row['id'] in operation.phases[phase_id]['entity_ids']]
            if geometry_instance is not None:
                result['selected_native_geometry'] = compiled_instance_geometries(
                    prepared, inventory, geometry_instance, geometry_offset)
            if support_component_id is not None:
                import mujoco

                path = Path(prepared)/'model.mjb'
                current = compiled_scene_membership(prepared)
                if current.get('model_sha256') != inventory['model_sha256']:
                    raise ValueError('The support frame belongs to another compiled model. Reopen its bindings.')
                assigned = [row['instance_id'] for row in result['assignments']]
                members = ([geometry_instance] if geometry_instance is not None else assigned)
                result['measurement_partners'] = measurement_partners(
                    mujoco.MjModel.from_binary_path(str(path)), current, _read(Path(prepared)/'BINDINGS.json'),
                    support_component_id=support_component_id, instance_ids=members)
            return dict(task_card_sha256=operation.binding['sha256'], source_entities=entities, **result)
        except (KeyError, OSError, IndexError, TypeError, ValueError) as exc:
            raise ToolFeedbackError(f'Instance binding could not be verified. {exc}') from exc

    from .contact_iteration import _object
    text = dict(type='string',minLength=1)
    row = _object(entity_id=text, instance_id=text, role=dict(enum=['active','passive','unresolved']),
                  basis=text, evidence_frames=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='integer')))
    row['properties']['source_motion'] = dict(enum=['responds','remains_in_region','unresolved'],
        description='Separate the observed motion from the mechanism. A passive participant can move by design; '
                    'other passive neighbors can stay in place. Cite the source phase observations for the classification.')
    row['properties']['contact_hands'] = dict(type='array', uniqueItems=True, items=dict(enum=['left','right']),
        description='For a source entity with multiple instances, identify exactly which visible hand contacts this instance.')
    schema = _object(phase_id=text,assignments=dict(type='array',items=row))
    schema['properties'].update(geometry_instance=text, geometry_offset=dict(type='integer',minimum=0),
                                support_component_id=text)
    return Tool('inspect_native_instance_bindings','Resolve original tracking seed, source mesh, compiled body and '
                'working support identities. Use an empty assignments list to see the source entity names and current inventory. '
                'For a grouped source entity, identify each constituent first, then assign its role in this phase '
                'before attributing motion, support or incidental collisions. Use geometry_instance for exact compiled '
                'geometry names, groups and contact masks of one selected body. With support_component_id get the actual '
                'geom frame plus complete collision sets for assigned participants or the selected geometry_instance.',
                inspect_native_instance_bindings,schema,dict(type='object'))
