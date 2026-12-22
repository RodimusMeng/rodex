"""Operational relation certificates from independent, complete execution.

These evaluate source-defined relations, not reconstruction or planner rewards.
Open receptacles use their original mesh envelope plus actual receiving-body
support. This is a disclosed geometric certificate, not a watertight SDF claim.
Thread engagement, permanent joint removal and untracked targets remain unknown.
"""
import numpy as np
from agent_retarget.evaluation import quaternion_matrix, rotation_error_deg


def terminal_deadline(stages, current, oid, end, duration):
    """Last available completion time before the object's next official use.

    A manipulation interval does not include the demonstrated withdrawal. Use
    the official object timeline, never a per-case grace period or a best frame.
    """
    next_uses = []
    for stage in stages:
        if stage['segment_id'] == current:
            continue
        for side, suffix in (('left', 'lh'), ('right', 'rh')):
            interval = stage.get('role_intervals_source_s', {}).get(side)
            ids = stage['annotation'].get('obj_list_' + suffix) or []
            if interval is not None and oid in ids and interval[0] >= end - 1e-9:
                next_uses.append(float(interval[0]))
    return min([float(duration)] + next_uses)


def terminal_indices(clock, start, end, window, *, deadline=None):
    """Fixed settling window before the next official use, or episode end.

    No window search or best-frame selection. A missing/short tail cannot earn
    a placement certificate. Legacy callers keep their historical interval.
    """
    if deadline is not None:
        hi = min(float(deadline), float(clock[-1]))
        lo = hi - window
        resolution = float(np.median(np.diff(clock))) if len(clock) > 1 else 0.
        if deadline < end - 1e-9 or lo < end - 1e-9 or clock[-1] < deadline - resolution - 1e-9:
            return np.empty(0, dtype=int)
        # Exclude the first endpoint of a new manipulation at the deadline.
        return np.flatnonzero((clock >= lo - 1e-9) & (clock < hi - 1e-9))
    if clock[-1] >= end + window - 1e-9:
        lo, hi = end, end + window
    else:
        lo, hi = max(start, end - window), end
    return np.flatnonzero((clock >= lo - 1e-9) & (clock <= hi + 1e-9))


def relative_velocity(child, parent, child_velocity, parent_velocity):
    """Twist relative to the receiving body, including its rotation."""
    r = quaternion_matrix(parent[..., 3:])
    offset = child[..., :3] - parent[..., :3]
    linear = child_velocity[..., :3] - parent_velocity[..., :3] - np.cross(parent_velocity[..., 3:], offset)
    angular = child_velocity[..., 3:] - parent_velocity[..., 3:]
    return np.concatenate((np.einsum('...ji,...j->...i', r, linear),
                           np.einsum('...ji,...j->...i', r, angular)), axis=-1)


def relative_pose(child, parent):
    r = quaternion_matrix(parent[..., 3:])
    position = np.einsum('...ji,...j->...i', r, child[..., :3] - parent[..., :3])
    rotation = np.einsum('...ji,...jk->...ik', r, quaternion_matrix(child[..., 3:]))
    return position, rotation


def manipulation_contact(clock, poses, reference, observations, oid, roles, thresholds):
    """Each officially manipulating hand needs actual contact during motion."""
    evidence = {}
    for side, interval in roles.items():
        rows = np.flatnonzero((clock >= interval[0]) & (clock < interval[1]))
        if len(rows) < 2:
            evidence[side] = dict(passed=False, reason='official_role_not_observed')
            continue
        widths = np.diff(np.r_[max(interval[0], clock[rows[0]-1] if rows[0] else 0.), clock[rows]])
        force = np.array([sum(observations[i][oid]['normal_force_n'][side+'_'+part]
                             for part in ('distal', 'other')) for i in rows])
        touch = force >= thresholds['contact_force_n']
        motion = np.linalg.norm(np.diff(poses[rows, :3], axis=0), axis=1)
        distance = float(motion[touch[:-1] | touch[1:]].sum())
        exposure = float(widths[touch].sum())
        required = float(np.linalg.norm(reference[rows[-1], :3]-reference[rows[0], :3]))
        needed = min(thresholds['contact_motion_m'], required*.5)
        angles = rotation_error_deg(poses[rows[:-1],3:], poses[rows[1:],3:])
        rotation = float(angles[touch[:-1] | touch[1:]].sum())
        required_rotation = float(rotation_error_deg(reference[rows[:1],3:], reference[rows[-1:],3:])[0])
        needed_rotation = min(15., required_rotation*.5)
        evidence[side] = dict(passed=bool(exposure >= thresholds['contact_duration_s'] and distance >= needed and rotation >= needed_rotation),
            contact_duration_s=exposure, movement_during_contact_m=distance, required_contact_motion_m=needed,
            rotation_during_contact_deg=rotation, required_contact_rotation_deg=needed_rotation)
    return dict(passed=bool(evidence) and all(e['passed'] for e in evidence.values()), hands=evidence)


def _pair_load(model, observations, rows, oid, target_body):
    from ..rigid_load import RigidLoadScope
    receiving = RigidLoadScope(model, target_body)
    gravity = np.asarray(model.opt.gravity)
    up = -gravity / max(float(np.linalg.norm(gravity)), 1e-12)
    load = []
    for i in rows:
        total = np.zeros(3)
        for c in observations[i][oid]['contacts']:
            other = c.get('other_geom_id')
            if other is None:
                other = model.geom(c['other_geom']).id
            if other >= 0 and int(model.geom_bodyid[other]) in receiving.members:
                total += np.asarray(c['wrench_world_com'])[:3]
        load.append(float(total @ up))
    return np.asarray(load)


def evaluate_relation(model, execution, actual, reference, bindings, stage, contract,
                      observations, thresholds, pose_thresholds, geometry, point_sets, *, deadlines=None):
    relation = contract.get('relation')
    if not relation or relation['status'] != 'identity_resolved_geometry_review_required':
        return dict(registered=False, passed=None, reason='official_relation_identity_unresolved')
    mapping = {b['object_id']: i for i, b in enumerate(bindings)}
    kind = relation['kind']
    if kind == 'closure':
        pair = relation['candidates'][0]; target = pair['body']; moved = [pair['lid']]
        if bindings[mapping[moved[0]]].get('kind') == 'native_component':
            return dict(registered=False, passed=None, reason='native_joint_closure_requires_joint_state_certificate')
    else:
        target = relation['target_candidates'][0]; moved = relation['manipulated_objects']
    if not moved or any(oid not in mapping or oid not in geometry for oid in moved+[target]):
        return dict(registered=False, passed=None, reason='relation_geometry_or_body_binding_missing')
    clock = np.asarray(execution['time_s']); lo = stage['source_start_s']; hi = stage['source_end_s']
    target_index = mapping[target]; certificates = {}
    from agent_retarget.scene_init.bindings import component_velocities
    for oid in moved:
        index = mapping[oid]
        deadline = (deadlines or {}).get(oid)
        rows = terminal_indices(clock, lo, hi, thresholds['settle_window_s'], deadline=deadline)
        if len(rows) < 2 or len(observations) != len(clock):
            return dict(registered=True, passed=False, reason='relation_terminal_window_not_executed')
        goal_time = hi if deadline is None else deadline
        endpoint = max(0, min(len(reference)-1, int(np.searchsorted(clock[:len(reference)], goal_time, side='left')-1)))
        velocity = component_velocities(model, execution['qpos'][rows], execution['qvel'][rows], bindings)
        roles = {side: stage['role_intervals_source_s'][side]
                 for side, role in contract['official_roles'].items()
                 if role['primitive'] == stage['annotation']['primitive'] and oid in role['object_ids']}
        contact = manipulation_contact(clock, actual[:, index], reference[:, index], observations, oid, roles, thresholds)
        ap, ar = relative_pose(actual[rows, index], actual[rows, target_index])
        gp, gr = relative_pose(reference[endpoint, index], reference[endpoint, target_index])
        angle = np.rad2deg(np.arccos(np.clip((np.trace(np.einsum('ij,tjk->tik', gr.T, ar), axis1=1, axis2=2)-1)/2, -1, 1)))
        position = np.linalg.norm(ap-gp, axis=1)
        checks = dict(official_manipulation_contact=contact['passed'],
                      relative_goal_position=bool(np.all(position <= pose_thresholds['position_m'])),
                      relative_goal_rotation=bool(np.all(angle <= pose_thresholds['rotation_deg'])))
        detail = dict(contact=contact, terminal_deadline_s=deadline, goal_reference_time_s=float(clock[endpoint]), terminal_window_s=[float(clock[rows[0]]),float(clock[rows[-1]])], maximum_relative_position_error_m=float(position.max()),
                      maximum_relative_rotation_error_deg=float(angle.max()))
        centroid = np.asarray(geometry[oid]['centroid'])
        center = ap + np.einsum('tij,j->ti', ar, centroid)
        source_center = gp + gr @ centroid
        bounds = np.asarray(geometry[target]['bounds'])
        if kind in ('containment', 'extraction'):
            # Elongated tools can be correctly inserted with their centroid
            # above the rim. Evaluate the unchanged sampled object surface,
            # not an invented requirement that the complete object fits.
            points = np.asarray(point_sets[index])
            source_surface = points @ gr.T + gp
            observed_surface = np.einsum('tij,kj->tki',ar,points) + ap[:,None]
            source_overlap = np.all((source_surface >= bounds[0]) & (source_surface <= bounds[1]),axis=1)
            overlap = np.all((observed_surface >= bounds[0]) & (observed_surface <= bounds[1]),axis=2)
            source_inside = bool(source_overlap.any())
            expected_inside = kind == 'containment'
            if source_inside != expected_inside:
                return dict(registered=False, passed=None, reason='source_goal_does_not_certify_mesh_envelope_relation',
                            target=target, object_id=oid, source_surface_overlap_fraction=float(source_overlap.mean()),mesh_bounds=bounds.tolist())
            checks['mesh_envelope_relation'] = bool(np.all(overlap.any(axis=1) == expected_inside))
            detail.update(source_center_target_frame_m=source_center.tolist(),
                          source_surface_overlap_fraction=float(source_overlap.mean()),
                          observed_surface_overlap_fraction=overlap.mean(axis=1).tolist(),
                          original_mesh_bounds=bounds.tolist(),
                          geometry_scope='Fixed area-weighted original object surface samples intersect the receiving mesh envelope; release, relative goal pose and actual receiving-body support are separate mandatory gates. Not watertight interior inference.')
        if kind == 'closure' and stage['annotation']['primitive'] in ('remove_lid', 'uncap'):
            cp, cr = relative_pose(reference[0, index], reference[0, target_index])
            points = np.asarray(point_sets[index])
            goal_surface = points @ gr.T + gp
            closed_surface = points @ cr.T + cp
            separation = float(np.linalg.norm(goal_surface-closed_surface, axis=1).mean())
            if separation <= 1e-8:
                return dict(registered=False, passed=None, reason='source_open_and_closed_states_indistinguishable')
            observed_surface = np.einsum('tij,kj->tki', ar, points) + ap[:, None]
            goal_distance = np.linalg.norm(observed_surface-goal_surface, axis=-1).mean(axis=1)
            closed_distance = np.linalg.norm(observed_surface-closed_surface, axis=-1).mean(axis=1)
            checks['closer_to_demonstrated_open_state_than_closed'] = bool(np.all(goal_distance < closed_distance))
            detail.update(open_closed_surface_separation_m=separation,
                          distance_to_open_state_m=goal_distance.tolist(), distance_to_closed_state_m=closed_distance.tolist(),
                          mechanism_scope='Contact assembly separation; no screw/thread engagement claim')
        else:
            # A released placement needs physical support, not just a matching
            # pose while a hand or an unrelated surface carries its weight.
            forces = np.array([sum(observations[i][oid]['normal_force_n'][g]
                                   for g in ('left_distal','left_other','right_distal','right_other')) for i in rows])
            checks['released'] = bool(np.all(forces <= thresholds['release_force_n']))
            twist = velocity[:, index] if kind == 'extraction' else relative_velocity(actual[rows,index], actual[rows,target_index], velocity[:,index], velocity[:,target_index])
            checks['stable_linear'] = bool(np.all(np.linalg.norm(twist[:, :3], axis=1) <= thresholds['settle_linear_mps']))
            checks['stable_angular'] = bool(np.all(np.linalg.norm(twist[:, 3:], axis=1) <= thresholds['settle_angular_radps']))
            detail['maximum_terminal_linear_speed_mps'] = float(np.linalg.norm(twist[:,:3],axis=1).max())
            detail['maximum_terminal_angular_speed_radps'] = float(np.linalg.norm(twist[:,3:],axis=1).max())
            detail['stability_frame'] = 'world' if kind == 'extraction' else 'official_receiving_body'
            from ..rigid_load import RigidLoadScope
            moved_scope = RigidLoadScope(model, bindings[index]['body_id'])
            if moved_scope.moving_children:
                return dict(registered=False, passed=None, reason='articulated_object_requires_component_load_review')
            weight = moved_scope.mass * float(np.linalg.norm(model.opt.gravity))
            if kind != 'extraction':
                load = _pair_load(model, observations, rows, oid, bindings[target_index]['body_id'])
                checks['supported_by_official_receiving_body'] = bool(weight > 0 and np.all(load >= thresholds['support_weight_fraction']*weight))
                detail.update(receiving_body_support_load_n=load.tolist(), object_weight_n=weight)
            else:
                up = -np.asarray(model.opt.gravity)/max(float(np.linalg.norm(model.opt.gravity)), 1e-12)
                load = np.array([np.dot(np.asarray(observations[i][oid]['wrenches_world_com']['support'])[:3]+
                                       np.asarray(observations[i][oid]['wrenches_world_com']['other'])[:3], up) for i in rows])
                checks['passive_support_after_extraction'] = bool(weight > 0 and np.all(load >= thresholds['support_weight_fraction']*weight))
                detail.update(passive_support_load_n=load.tolist(), object_weight_n=weight)
        certificates[oid] = dict(passed=all(checks.values()), checks=checks, **detail)
    return dict(registered=True, passed=all(c['passed'] for c in certificates.values()), kind=kind,
                target_object_id=target, object_certificates=certificates,
                terminal_window_s=[float(clock[rows[0]]), float(clock[rows[-1]])],
                criterion='Official identities/roles, unchanged relative pose tolerances, actual contacts, release/support where required; no planner reward or Astra-generated truth')
