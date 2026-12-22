"""Descriptive contact wrenches. These are never task or controller predicates."""
import numpy as np

from .rigid_load import RigidLoadScope

GROUPS = ('left_distal', 'left_other', 'right_distal', 'right_other', 'support', 'other')


def contact_wrench_world(frame, local_wrench, position, center_of_mass, *, on_geom2):
    """Force then torque on the requested geom, about the body's current COM.

    MuJoCo's contact frame axes are rows; positive wrench acts on geom2.
    https://mujoco.readthedocs.io/en/latest/computation.html#contact
    """
    rotation = np.asarray(frame).reshape(3, 3).T
    sign = 1. if on_geom2 else -1.
    force = sign * (rotation @ np.asarray(local_wrench)[:3])
    torque = sign * (rotation @ np.asarray(local_wrench)[3:])
    torque += np.cross(np.asarray(position) - center_of_mass, force)
    return np.concatenate([force, torque])


def fixed_environment_geom(model, geom):
    """Resolve a stationary scene surface from the compiled body structure."""
    if geom < 0:
        return False
    body = int(model.geom_bodyid[geom])
    while body:
        if model.body_jntnum[body] or model.body_mocapid[body] >= 0:
            return False
        body = int(model.body_parentid[body])
    return True


def contact_groups(model, roles=None):
    """Assign hands by their compiled anatomy and static support by its kinematic tree."""
    from .retarget.operation_contacts import geometry_roles
    if roles is None:
        roles = geometry_roles(model, [])
    groups = []
    for geom in range(model.ngeom):
        role = roles[geom]
        if 'hand' in role:
            group = role['hand'] + ('_distal' if role.get('link') == 'distal' else '_other')
        elif role['geom'].startswith(('collision_hand_left_', 'collision_hand_right_')):
            # Incomplete older hand profiles can identify the side, but not the phalanx.
            group = role['geom'].split('_')[2] + '_other'
        else:
            group = 'support' if fixed_environment_geom(model, geom) else 'other'
        groups.append(group)
    return groups


def read_contact_row(model, row, scope, groups):
    """Validate measurement coverage and safely interpret old root-only archives."""
    if not isinstance(row, dict) or not isinstance(row.get('contacts'), list):
        return None, 'missing_contact_samples'
    saved = row.get('load_scope')
    if saved is not None:
        if saved != scope.describe():
            return None, 'incompatible_load_scope_or_units'
        return row['contacts'], row.get('contact_coverage', 'compiled_rigid_component')
    if len(scope.ids) != 1:
        return None, 'legacy_root_only_missing_fixed_descendant_contacts'
    contacts = []
    for patch in row['contacts']:
        geom = patch.get('other_geom_id')
        name = patch.get('other_geom')
        if geom is None and name:
            try:
                geom = model.geom(name).id
            except KeyError:
                pass
        if (geom is None or not 0 <= geom < model.ngeom
                or (name and model.geom(geom).name != name)):
            return None, 'legacy_unresolved_contact_partner'
        contacts.append(dict(patch, other_geom_id=geom, group=groups[geom]))
    return contacts, 'legacy_single_body_reclassified'


def summarize_contacts(patches):
    totals = {group: np.zeros(6) for group in GROUPS}
    counts = dict.fromkeys(GROUPS, 0)
    normals = dict.fromkeys(GROUPS, 0.)
    for contact in patches:
        group = contact['group']
        totals[group] += contact['wrench_world_com']
        counts[group] += 1
        normals[group] += contact['normal_force_n']
    return dict(wrenches_world_com={g: w.tolist() for g, w in totals.items()},
                contact_counts=counts, normal_force_n=normals)


def normalized_contact_records(model, bindings, records, *, lazy=False, summary_only=False):
    """Derive comparable read-time totals without changing the original archive."""
    if records is None:
        return None
    groups = contact_groups(model)
    scopes = {}
    for binding in bindings:
        if 'body_id' in binding:
            body = binding['body_id']
        elif 'joint_id' in binding:
            body = model.jnt_bodyid[binding['joint_id']]
        else:
            continue
        scopes[binding['object_id']] = RigidLoadScope(model, body)
    def normalize(original):
        frame = {}
        if not isinstance(original, dict):
            return {oid: dict(contact_coverage='unbound_legacy_samples') for oid in scopes}
        for oid, row in original.items():
            scope = scopes.get(oid)
            if scope is None:
                frame[oid] = dict(contact_coverage='unbound_object')
                continue
            if summary_only:
                if not isinstance(row, dict) or row.get('load_scope') != scope.describe():
                    frame[oid] = dict(contact_coverage='incompatible_load_scope_or_units')
                else:
                    coverage = row.get('contact_coverage', 'compiled_rigid_component')
                    frame[oid] = dict(row, contact_coverage=coverage)
                continue
            patches, coverage = read_contact_row(model, row, scope, groups)
            if patches is None:
                frame[oid] = dict(contact_coverage=coverage)
            elif coverage == 'compiled_rigid_component':
                frame[oid] = dict(row, contact_coverage=coverage)
            else:
                frame[oid] = dict(row) | dict(summarize_contacts(patches), contacts=patches,
                    contact_coverage=coverage, load_scope=scope.describe())
        return frame

    if lazy:
        from .retarget.contact_archive import MappedContactRows
        return MappedContactRows(records, normalize)
    return [normalize(original) for original in records]


def scopes_by_contact_geom(model, scopes):
    """Map compiled geom IDs to the rigid components that contain them."""
    by_body=[set() for _ in range(model.nbody)]
    for object_id,scope in scopes.items():
        for member in scope.members:
            by_body[member].add(object_id)
    return tuple(frozenset(by_body[body]) for body in model.geom_bodyid)


def indexed_contact_patches(data, by_geom):
    """Keep per-component boundary contacts in their original MuJoCo order."""
    outside=frozenset()
    result={}
    for index,contact in enumerate(data.contact):
        first,second=int(contact.geom1),int(contact.geom2)
        first_scopes=by_geom[first] if first>=0 else outside
        second_scopes=by_geom[second] if second>=0 else outside
        for object_id in first_scopes ^ second_scopes:
            result.setdefault(object_id,[]).append(index)
    return result


def object_contact_wrenches(model, data, body, *, scope=None, geom_groups=None, contact_sink=None,
                           contact_indices=None):
    import mujoco
    scope = scope if scope is not None else RigidLoadScope(model, body)
    geom_groups = geom_groups if geom_groups is not None else contact_groups(model)
    contacts = [] if contact_sink is None else None
    # Static zero-mass geometry can have contact forces but has no moment about COM.
    # Keep the compiled inertial-frame origin used by archived solver measurements.
    center = scope.center(data) if scope.mass > 0 else data.xipos[body]
    contract = scope.describe()
    def measured_patches():
        patches = (enumerate(data.contact) if contact_indices is None else
                   ((index,data.contact[index]) for index in contact_indices))
        for index, contact in patches:
            first, second = int(contact.geom1), int(contact.geom2)
            on_first = first >= 0 and int(model.geom_bodyid[first]) in scope.members
            on_second = second >= 0 and int(model.geom_bodyid[second]) in scope.members
            if on_first == on_second:
                continue
            other = first if on_second else second
            name = (model.geom(other).name or '') if other >= 0 else ''
            group = geom_groups[other] if other >= 0 else 'other'
            local = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, local)
            wrench = contact_wrench_world(contact.frame, local, contact.pos, center, on_geom2=on_second)
            yield dict(other_geom=name, other_geom_id=other,
                object_geom_id=second if on_second else first,
                group=group, position_world_m=contact.pos.tolist(),
                normal_on_object_world=(np.asarray(contact.frame)[:3] * (1. if on_second else -1.)).tolist(),
                normal_force_n=float(local[0]), wrench_world_com=wrench.tolist())

    record = contacts.append if contacts is not None else contact_sink

    def record_and_summarize():
        for patch in measured_patches():
            record(patch)
            yield patch

    return dict(summarize_contacts(record_and_summarize()), contacts=contacts, load_scope=contract,
                moment_origin_world_m=center.tolist(), gravity_force_world_n=(model.opt.gravity * scope.mass).tolist())
