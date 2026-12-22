"""Apply DexAgent collision checks to the released scene in its actual episode initial state."""
import json
from pathlib import Path

import mujoco
import numpy as np

from agent_retarget.common import verified_digest
from agent_retarget.retarget.execution import restore_integration_state
from .dexagent import scene_assert_geometry as geometry
from .dexagent.collision_budget import local_density
from .dexagent.collision_visual_alignment import collision_visual_alignment_check

POLICY = 'dexagent-e29bdad8-compiled-contact-v2'


def ordinary_members(operation):
    """Bodies whose own shape is rigid. Seating two bodies is checked by the installed pair gate."""
    card = operation.card
    setup = card.get('scene_setup') or {}
    if not setup.get('inclusion_audit'):
        return set()
    accepted_roles = {'manipulated','tool','target','passive_prop','support','obstacle'}
    ordinary = {e['id'] for e in card['entities']
                if e['disposition']=='reuse' and set(e['roles']) <= accepted_roles}
    # A handle or other fixed feature of the same mesh is not a second mechanism.
    for part in card.get('parts',()):
        if part['mobility'] != 'fixed':
            ordinary.discard(part['entity_id'])
    for site in setup.get('attachment_sites',()):
        if site['subject'] != site['reference']:
            ordinary.difference_update((site['subject'], site['reference']))
    for row in setup.get('relations',()):
        if row['kind'] in ('containment','opening','insertion'):
            ordinary.discard(row['reference'])
        if row['kind'] in ('attachment','release_latch') and row['subject'] != row['reference']:
            ordinary.difference_update((row['subject'],row['reference']))
    return ordinary


def installed_geometry(source, prepared, operation):
    from agent_retarget.retarget.source_bundle import inspection_scene_context

    prepared = Path(prepared)
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as archive:
        data = restore_integration_state(model, archive['episode_initial_state'])
    bindings, _ = inspection_scene_context(prepared)
    by_root = {}
    by_id = {}
    for item in bindings:
        body = model.body(item['body_name']).id
        uid = str(item['object_id'])
        if body == 0 or body != item.get('body_id',body) or body in by_root or uid in by_id:
            raise ValueError('Ambiguous compiled object binding: ' + uid)
        by_id[uid] = dict(id=uid, root=body, bodies=set())
        by_root[body] = uid
    if not set(source.meshes) <= set(by_id):
        raise ValueError('The tracked source mesh has no compiled body')
    owners = {}
    for body in range(1, model.nbody):
        uid = by_root.get(body, owners.get(int(model.body_parentid[body])))
        if uid is not None:
            owners[body] = uid
            by_id[uid]['bodies'].add(body)
    explicit = set(map(int,model.pair_geom1)) | set(map(int,model.pair_geom2))
    geom_ids = {g:owners[int(model.geom_bodyid[g])] for g in range(model.ngeom)
                if int(model.geom_bodyid[g]) in owners and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                and (geometry.geom_collidable(model,g) or g in explicit)}
    budget = local_density(model,data,geom_ids)
    compiled_inputs = {name:verified_digest(prepared/name) for name in
                       ('model.mjb','INITIALIZATION.npz','BINDINGS.json','BACKGROUND_BINDINGS.json','RECONSTRUCTED_BACKGROUND.json')
                       if (prepared/name).is_file()}
    identity = dict(policy=POLICY, inputs=compiled_inputs, initialization='episode_initial_state',
                    card=operation.binding, reach_m=.06, max_local_geoms=48,
                    tol_m=.005, thin_m=.004, min_frac=.02, decoration_m=.015)
    return model, data, by_id, geom_ids, budget, identity


def primary_budget_owner(budget):
    """Repair the dense region once under its largest contributing body."""
    return min(budget['owners'], key=lambda uid: (-budget['owners'][uid], uid))


def object_alignment(model, data, group, geom_ids, budget):
    uid = group['id']
    count = sum(owner == uid for owner in geom_ids.values())
    errors = []
    if not count:
        errors.append('No contact geometry belongs to this installed member')
    if not budget['ok'] and uid == primary_budget_owner(budget):
        errors.append(f"{budget['count']} contact geometries within 6 cm of compiled geom "
                      f"{budget['center']} (DexAgent limit 48); contributors {budget['owners']}")
    alignment = None
    if not errors:
        alignment = collision_visual_alignment_check(model,data,[group])
        errors.extend(alignment['issues'])
    return dict(body=model.body(group['root']).name, collision_components=count, issues=errors,
                alignment=alignment, ok=not errors)



def receiver_members(operation):
    entities = {row['id']:row for row in operation.card['entities']}
    relations = (operation.card.get('scene_setup') or {}).get('relations', ())
    # A handled pan can also contain a payload. Its signed relation names the
    # receiving body even when the entity's primary role is manipulation.
    return {row['reference'] for row in relations
            if (row['kind'] == 'containment' and row['requirement'].get('authority') in ('observed', 'inferred'))
            or (row['kind'] in ('containment', 'opening')
                and 'receiver' in entities.get(row['reference'], {}).get('roles', ()))}



def measured_receiver(source, uid, binding, model, data, group, geom_ids):
    from .dexagent.vessel_fill import fill_trial, source_opening
    if not np.allclose(model.opt.gravity[:2], 0.) or model.opt.gravity[2] >= 0:
        return None
    body = group['root']
    ids = [g for g, owner in geom_ids.items() if owner == uid]
    for geom in ids:
        ancestor = int(model.geom_bodyid[geom])
        while ancestor != body:
            if ancestor == 0 or model.body_jntnum[ancestor]:
                return None
            ancestor = int(model.body_parentid[ancestor])
    world = np.eye(4)
    world[:3,:3] = data.xmat[body].reshape(3,3)
    world[:3,3] = data.xpos[body]
    frame = binding.get('body_from_source_m')
    if frame is not None:
        world = world @ np.asarray(frame)
    opening = source_opening(source.meshes[uid],world)
    if opening is None:
        return None
    return fill_trial(model,data,ids,opening)



def admission_basis(operation, uid, check):
    """Evidence covers contact geometry only. Mechanisms and pairs keep their actual scene gates."""
    if not check['ok']:
        return []
    basis=[]
    if uid in ordinary_members(operation):
        basis.append('installed_rigid_exterior')
    if uid in receiver_members(operation) and check.get('vessel_fill',{}).get('ok') is True:
        basis.append('measured_receiver_gravity_fill')
    from .working_face import surface_role
    face = (check.get('task_window') or {}).get('working_face') or {}
    if surface_role(operation,uid) and face.get('ok') is True and face.get('source_frames'):
        basis.append('measured_compiled_working_face')
    travel = check.get('joint_travel') or {}
    if travel.get('ok') is True and travel.get('status') == 'measured':
        from .installed_mobility import declared_travel_only
        if declared_travel_only(operation, uid, travel):
            basis.append('explicit_passive_joint_travel')
    # A close surface sample is useful for locating a defect. It cannot
    # establish support, articulation, release or another task property.
    return basis


def required_property(operation, uid):
    setup=operation.card.get('scene_setup') or {}
    facts = [row['working_geometry'] for row in setup.get('fidelity_requirements',())
             if row['entity_id']==uid and row.get('working_geometry')]
    return dict(requirements=[v['statement'] for v in facts],
                frames=sorted({f for v in facts for f in v.get('frames',())}))


def contact_evidence(report, uid):
    """Give the author and independent reviewer the same installed measurements."""
    gate = report['dexagent']
    check = gate['objects'][uid]
    row = report['objects'].get(uid, {})
    result = dict(object_id=uid, body=check['body'], policy=gate['identity']['policy'],
                  model_sha256=report['model_sha256'], collision_components=check['collision_components'],
                  issues=check['issues'], admission_basis=row.get('admission_basis', []))
    if row.get('required_property'):
        result['required_property'] = row['required_property']
    alignment = check.get('alignment')
    if alignment is not None:
        result['exterior_alignment'] = dict(ok=alignment['ok'], worst_m=alignment['worst'],
                                            warnings=alignment['warnings'])
    if check.get('vessel_fill'):
        trial = check['vessel_fill']
        result['vessel_fill'] = {k:trial[k] for k in ('ok', 'below_rim', 'above_floor', 'inside_radius',
                                                     'ball_z_m', 'rim_z_m', 'floor_z_m','ball_radius_m','inner_radius_m')}
        if 'radius_basis' in trial:
            result['vessel_fill']['radius_basis'] = trial['radius_basis']
    if check.get('task_window'):
        window = check['task_window']
        result['task_window'] = {k:window[k] for k in ('status', 'near_surface_points', 'witnesses', 'working_face')
                                 if k in window}
    if check.get('joint_travel'):
        result['joint_travel'] = check['joint_travel']
    budget = gate['collision_budget']
    if not budget['ok'] and uid in budget['owners']:
        result['local_collision_budget'] = budget
    return result


def validate_installed_inputs(report, prepared, operation=None):
    """Use the same geometry receipt only for the actual compiled reset and card."""
    gate = report['dexagent']
    files = gate['identity']['inputs']
    required = {'model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json'}
    allowed = required | {'BACKGROUND_BINDINGS.json', 'RECONSTRUCTED_BACKGROUND.json',
                          'scene.xml', 'ASSETS.json', 'ASSET_INVENTORY.json'}
    if not required <= files.keys() <= allowed:
        raise ValueError('Missing or unknown compiled input in the DexAgent geometry report')
    for name, signature in files.items():
        if verified_digest(Path(prepared)/name) != signature:
            raise ValueError('Different installed input in the DexAgent geometry report: ' + name)
    for uid, row in report['objects'].items():
        check = gate['objects'][uid]
        if (travel := check.get('joint_travel')) and travel.get('status') == 'measured':
            if (travel.get('scene_xml_sha256') != files.get('scene.xml')
                    or not {'ASSET_INVENTORY.json', 'ASSETS.json'} <= files.keys()
                    or verified_digest(travel['source_asset']) != travel['source_asset_sha256']):
                raise ValueError('Mobility trial belongs to another assembled component')
        if operation is not None and (row.get('admission_basis') != admission_basis(operation, uid, check)
                or row.get('required_property') != required_property(operation, uid)):
            raise ValueError('The compiled measurement does not support this source operation')


def scope_findings(report):
    """Consume exactly the signed numerical gate used in construction and at handoff."""
    gate = report['dexagent']
    ident = gate['identity']
    if (ident.get('policy') != POLICY or ident.get('initialization') != 'episode_initial_state'
            or ident.get('card') != report.get('source_task_card')
            or ident.get('inputs',{}).get('model.mjb') != report['model_sha256']
            or any(ident.get(k) != v for k,v in (
                ('tol_m',.005),('thin_m',.004),('min_frac',.02),('decoration_m',.015),
                ('reach_m',.06),('max_local_geoms',48)))):
        raise ValueError('Compiled DexAgent policy, model or source changed')
    findings = []
    checks = gate['objects']
    if not set(report['objects']) <= set(checks):
        raise ValueError('Source object missing from installed-geometry evidence')
    if any(row.get('admission') != 'dexagent_task_contact' for row in report['objects'].values()):
        raise ValueError('Mixed legacy and DexAgent geometry cannot certify one candidate')
    budget = gate['collision_budget']
    if not budget['ok']:
        owner = checks.get(primary_budget_owner(budget))
        if not owner or not any('DexAgent limit 48' in issue for issue in owner['issues']):
            raise ValueError('Dense collision region must remain visible in the scene findings')
    for uid, result in checks.items():
        aligned = result['alignment']
        if (result['ok'] != (not result['issues']) or
                (result['ok'] and (not result['collision_components'] or not aligned or aligned.get('ok') is not True))):
            raise ValueError('Inconsistent installed collision-geometry verdict')
        member=report['objects'].get(uid)
        if member and not member.get('complete') and not result['issues']:
            prop=member['required_property']
            requirements=' '.join(prop['requirements']) or 'Verify the source-designated working interface.'
            trial = result.get('joint_travel') or {}
            if trial.get('status') == 'measured' and trial.get('ok'):
                explanation = ('Passive joint travel has already been physically measured on this installed component. '
                               'Any remaining task property must be identified from the cited node; do not measure that travel twice.')
            elif trial.get('status') == 'unsupported':
                explanation = 'The compiled joint requires a different property trial: ' + trial['detail']
            else:
                explanation = 'No task-bound contact or functional trial covers this interface on the current candidate.'
            findings.append(dict(entity=uid,role='Functional interface',task_relevant=True,
                assessment_domain='scene_geometry',status='uncertain',model_bodies=[result['body']],
                evidence_frames=prop['frames'],geometry_function=requirements,
                explanation=explanation,
                required_change='Use the compiled asset and original nodes for this property test: '+requirements))
        if result['issues']:
            findings.append(dict(entity=uid,role='Compiled contact geometry',task_relevant=True,
                assessment_domain='scene_geometry',status='incorrect',model_bodies=[result['body']],
                evidence_frames=[],geometry_function='Touch and support the represented object with the installed contacts.',
                explanation=' '.join(result['issues']),required_change='Adjust only the named contact shapes or their placement. Reuse the released native asset and its task interface.'))
    return findings
