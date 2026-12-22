"""Measure grasp drift and support transfer on an independently integrated replay."""

from pathlib import Path
import json

import numpy as np

from agent_retarget.common import digest
from agent_retarget.retarget.hand_model import inventory


def _bound_artifact(request, key, receipt):
    path = Path(request[key])
    expected = receipt['input_sha256'].get(path.name.removeprefix('actual_'))
    if not expected or digest(path) != expected:
        raise ValueError(f'{key} differs from the execution receipt. Mount the current actual artifact.')
    return path, expected


def _span(clock, start, end):
    if start > end or start < 0 or end > clock[-1] + 1e-8:
        raise ValueError('Use an ordered window on the original replay clock.')
    selection = (start - 1e-8 <= clock) & (clock <= end + 1e-8)
    if np.count_nonzero(selection) < 2:
        raise ValueError('Choose a window with at least two recorded endpoints.')
    return selection


def _stable_start(times, valid, elapsed):
    start = None
    for clock, supported in zip(times, valid):
        if supported:
            start = clock if start is None else start
            if clock - start + 1e-9 >= elapsed:
                return float(start)
        else:
            start = None
    return None


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1.) / 2., -1., 1.))))


def observed_contact_gaps(clock, contacts, object_id, indices):
    """Find contact-free endpoints within one source window and name their neighbors."""
    def witness(index):
        if index < 0 or index >= len(clock):
            return None
        names = sorted({row['other_geom'] for row in contacts[index][object_id]['contacts']})
        return dict(source_time_s=float(clock[index]), other_geometries=names)

    gaps = []
    free = [not contacts[i][object_id]['contacts'] for i in indices]
    edges = np.diff(np.asarray([False, *free, False], dtype=int))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        first, last = int(indices[start]), int(indices[stop - 1])
        gaps.append(dict(first_sample_s=float(clock[first]), last_sample_s=float(clock[last]),
                         sample_count=int(stop - start), sampled_span_s=float(clock[last] - clock[first]),
                         previous_endpoint=witness(first - 1), next_endpoint=witness(last + 1)))
    return gaps


def _axis(values, description):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-9:
        raise ValueError(f'{description} must be a finite nonzero 3D vector.')
    return vector / np.linalg.norm(vector)


def _compile_grasp_groups(groups, model, object_body, roles):
    """Bind observed grip regions to the current object and native hand."""
    if not isinstance(groups, list) or len(groups) < 2:
        raise ValueError('Specify at least two evidenced grasp groups, or omit grasp_groups.')
    hand_roles = {'/'.join(value) for value in roles.values()}
    geometry_names = {model.geom(int(g)).name for g in np.flatnonzero(model.geom_bodyid == object_body)}
    bound = {}
    claimed_pairs = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError('Each grasp group must contain its ID, hand roles and object geometries.')
        name = group.get('id')
        if (not isinstance(name, str) or not name.strip() or name in bound
                or not isinstance(group.get('hand_roles'), list)
                or not isinstance(group.get('object_geometries'), list)):
            raise ValueError('Grasp groups require unique IDs and lists of hand roles and object geometries.')
        selectors = group['hand_roles'] + group['object_geometries']
        if not all(isinstance(selector, str) for selector in selectors):
            raise ValueError('Use string names for compiled hand roles and object geometries.')
        actors = set(group['hand_roles'])
        materials = set(group['object_geometries'])
        pairs = {(actor, material) for actor in actors for material in materials}
        if (not actors or not materials or not actors <= hand_roles or not materials <= geometry_names
                or pairs & claimed_pairs):
            raise ValueError('Use nonoverlapping hand/material pairs with current compiled names.')
        claimed_pairs.update(pairs)
        bound[name] = (actors, materials)
    return bound


def _grasp_group_loading(rows, groups, minimum_contact):
    """Measure which selected regions were loaded together, and their signed output."""
    by_endpoint = []
    group_up = {name: [] for name in groups}
    for row in rows:
        loaded = []
        signed_up = 0.
        for name, (actors, materials) in groups.items():
            matching = [pair for pair in row['hand_material_pairs']
                        if pair['hand_role'] in actors and pair['geometry'] in materials]
            upward = sum(pair['force_up_n'] for pair in matching)
            if sum(pair['normal_n'] for pair in matching) >= minimum_contact:
                loaded.append(name)
            group_up[name].append(upward)
            signed_up += upward
        by_endpoint.append(dict(source_time_s=row['source_time_s'], loaded_groups=loaded,
                                selected_net_force_up_n=signed_up))
    together = [sample['selected_net_force_up_n'] for sample in by_endpoint
                if len(sample['loaded_groups']) == len(groups)]
    return dict(samples=len(rows), all_groups_loaded_endpoints=len(together),
                partial_group_loaded_endpoints=sum(0 < len(s['loaded_groups']) < len(groups) for s in by_endpoint),
                all_loaded_fraction=len(together)/len(rows),
                all_loaded_signed_up_n_range=[min(together), max(together)] if together else None,
                selected_group_signed_up_n_range={name: [min(values), max(values)] for name, values in group_up.items()},
                by_endpoint=by_endpoint)


def _planar_seating(rows, spec, supported, has_hand, duration):
    """Use declared material frames and measured loaded patches on the receiving surface."""
    from scipy.spatial import ConvexHull, QhullError

    base = _axis(spec['base_up_object'], 'Inward base normal')
    normal = _axis(spec['up_support_geom'], 'Receiving plane normal in geom frame')
    if ('forward_object' in spec) != ('forward_support_geom' in spec):
        raise ValueError('Bind both the material direction and its expected direction, or omit both for symmetric objects.')
    forward = _axis(spec['forward_object'], 'Object material heading') if 'forward_object' in spec else None
    target = (_axis(spec['forward_support_geom'], 'Intended heading in receiving geom frame')
              if forward is not None else np.eye(3)[np.argmin(abs(normal))])
    target = _axis(target - normal*(normal @ target), 'Intended heading on receiving plane')
    lateral = np.cross(normal,target)
    point = np.asarray(spec['base_point_object_m'],float)
    tolerance = float(spec['bottom_band_m'])
    area_min = float(spec['bearing_area_m2'])
    if (point.shape != (3,) or not np.isfinite(point).all() or
            not all(np.isfinite(v) and v > 0 for v in (tolerance,area_min))):
        raise ValueError('Use a verified base point, positive material band and supported footprint area.')
    samples = []
    heights = []
    planar_xy = []
    for row in rows:
        R = row['support_world_rotation']
        object_rotation = row['object_world_rotation']
        up = R @ normal
        xy = None
        if forward is not None:
            direction = R.T @ object_rotation @ forward
            xy = [direction @ target, direction @ lateral]
        surface_points = []
        for p in row['loaded_support_points']:
            obj_local = object_rotation.T @ (p-row['object_world_m'])
            if abs((obj_local-point) @ base) <= tolerance:
                surface_points.append([p @ (R @ target), p @ (R @ lateral)])
        area = 0.
        if len(surface_points) >= 3:
            try:
                area = float(ConvexHull(surface_points).volume)
            except QhullError:
                pass  # Fewer than three non-collinear loaded material locations.
        relative = R.T @ (row['object_world_m'] - row['support_world_origin'])
        heights.append(float(normal @ relative))
        planar_xy.append([target @ relative,lateral @ relative])
        samples.append(dict(source_time_s=row['source_time_s'],
                            loaded_surface=bool(len(row['loaded_support_points'])),
                            bottom_loaded_area_m2=area, net_support_n=row['net_support_n'],
                            hand_normal_n=row['hand_normal_n'],
                            bottom_to_surface_deg=float(np.degrees(np.arccos(np.clip(up @ object_rotation @ base,-1,1)))),
                            heading_error_deg=float(np.degrees(np.arctan2(xy[1],xy[0]))) if xy is not None and np.linalg.norm(xy)>1e-6 else None))
    times = np.array([r['source_time_s'] for r in samples])
    face = supported & np.array([r['bottom_loaded_area_m2'] >= area_min for r in samples])
    def at(stamp):
        if stamp is None:
            return None
        i = int(np.searchsorted(times, stamp))
        velocity = (heights[i]-heights[i-1])/(times[i]-times[i-1]) if i else None
        return dict(samples[i], preceding_relative_center_normal_velocity_m_s=velocity)
    first = next((r['source_time_s'] for r in samples if r['loaded_surface']),None)
    face_time = _stable_start(times,face,duration)
    travel = None
    if first is not None and face_time is not None:
        interval = (times >= first) & (times <= face_time)
        xy = np.asarray(planar_xy)[interval]
        travel = dict(duration_s=float(face_time-first),
                      net_translation_m=float(np.linalg.norm(xy[-1]-xy[0])),
                      maximum_excursion_m=float(np.linalg.norm(xy-xy[0],axis=1).max()),
                      path_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    return dict(first_sampled_loaded_contact=at(first), window_begins_loaded=samples[0]['loaded_surface'],
                first_contact_to_face_center_motion_in_support=travel,
                first_sustained_face_support=at(face_time),
                first_sustained_unheld_face_support=at(_stable_start(times,face & ~has_hand,duration)),
                last_endpoint=samples[-1], material_frame=spec, sample_basis='recorded control endpoints')


def measure_contact_stability(request):
    """Read bound endpoint forces and evaluate object/palm poses in matching frames."""
    import mujoco

    receipt = json.loads(Path(request['receipt']).read_text())
    if not (receipt.get('full_source_coverage') and receipt.get('independently_replayed')
            and receipt.get('replay', {}).get('verified')):
        raise ValueError('Run the complete independent replay before measuring stability.')
    model_path, model_sha = _bound_artifact(request, 'model', receipt)
    episode_path, episode_sha = _bound_artifact(request, 'execution', receipt)
    contact_path, contact_sha = _bound_artifact(request, 'contacts', receipt)
    bindings = json.loads(Path(request['bindings']).read_text())
    members = json.loads(Path(request['membership']).read_text())
    if members.get('model_sha256') != model_sha:
        raise ValueError('Mount the compiled scene membership for this replay model.')
    object_id, actor = request['object_id'], request['hand_side']
    objects = [entry for entry in bindings if entry['object_id'] == object_id]
    if len(objects) != 1 or object_id not in members['tracked_object_ids']:
        raise ValueError('Choose a tracked object from the current compiled bindings.')
    supports = {name for part in members['working_supports'] if part['collision_enabled']
                for name in part['geom_names']}
    surface = request['support_geometry']
    if surface not in supports:
        raise ValueError('Choose the receiving geometry from active working supports.')
    if actor not in {'left', 'right'}:
        raise ValueError('Choose an anatomical hand side from the compiled model.')
    model = mujoco.MjModel.from_binary_path(str(model_path))
    body = model.body(objects[0]['body_name']).id
    if body != objects[0]['body_id']:
        raise ValueError('The object identity and body index disagree. Remount the matching bindings.')
    anatomy_inventory = inventory(model, actor)
    palm = anatomy_inventory['palm_site']
    if palm < 0:
        raise ValueError('Choose an active hand with a registered palm site.')
    compiled_roles = {s['geometry_id']: (finger, s['link'])
                     for finger, group in anatomy_inventory['actors'].items() for s in group['surfaces']}
    compiled_roles.update({g: ('palm', 'palm') for g in anatomy_inventory['palm_surfaces']})
    surface_id = model.geom(surface).id
    axis_up = _axis(-model.opt.gravity, 'Replay gravity')
    object_axis = _axis(request['object_axis_local'], 'Local object working axis')
    min_contact = float(request.get('minimum_hand_normal_n', 0.1))
    min_supported_fraction = float(request.get('stable_support_fraction', .7))
    stable_for = float(request.get('stable_support_s', .10))
    max_opposing_fraction = float(request.get('maximum_opposing_support_fraction', .15))
    if not (0 < min_supported_fraction <= 1 and 0 <= max_opposing_fraction < 1
            and np.isfinite(stable_for) and stable_for > 0 and np.isfinite(min_contact) and min_contact > 0):
        raise ValueError('Specify valid positive load and sustained-support diagnostic parameters.')
    weight = np.linalg.norm(model.opt.gravity) * model.body_subtreemass[body]
    if weight <= 0:
        raise ValueError('This check applies to a dynamic object with positive mass.')
    contacts = json.loads(contact_path.read_text())
    with np.load(episode_path, allow_pickle=False) as episode:
        clock, qpos = episode['reference_source_time_s'], episode['qpos']
    if (len(clock) != len(qpos) or len(clock) != len(contacts)
            or len(clock) != receipt['control_frames'] or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0) or not np.isfinite(qpos).all()):
        raise ValueError('Clock, contact endpoints and replay states must be complete and aligned.')
    windows = request['windows']
    if not windows or len({w['id'] for w in windows}) != len(windows):
        raise ValueError('Provide distinct original source windows for hold, transfer or settled phases.')
    data = mujoco.MjData(model)
    state = {}
    planar_requested = any('planar_seating' in w for w in windows)

    def read(k):
        if k in state:
            return state[k]
        data.qpos[:] = qpos[k]
        mujoco.mj_fwdPosition(model, data)
        object_rotation = data.xmat[body].reshape(3, 3).copy()
        palm_rotation = data.site_xmat[palm].reshape(3, 3)
        signed = []
        loaded_surface = []
        hand_up = hand_normal = 0.
        hand_force = np.zeros(3)
        exact_actors = set()
        actual_pairs = []
        for contact in contacts[k][object_id]['contacts']:
            force = float(np.asarray(contact['wrench_world_com'][:3]) @ axis_up)
            if not np.isfinite(force):
                raise ValueError('The actual contact record contains a nonfinite force.')
            if contact['other_geom'] == surface:
                if contact['other_geom_id'] != surface_id:
                    raise ValueError('Receiving surface index changed between model and contact archive.')
                signed.append(force)
                if planar_requested and float(contact['normal_force_n']) >= min_contact:
                    loaded_surface.append(np.asarray(contact['position_world_m'], dtype=float))
            geom_id = int(contact['other_geom_id'])
            if geom_id < 0 or geom_id >= model.ngeom or model.geom(geom_id).name != contact['other_geom']:
                raise ValueError('Contact geometry differs from the verified compiled model.')
            role_and_link = compiled_roles.get(geom_id)
            if role_and_link:
                normal = float(contact['normal_force_n'])
                if not np.isfinite(normal) or normal < 0:
                    raise ValueError('The actual contact record contains an invalid normal force.')
                hand_force += np.asarray(contact['wrench_world_com'][:3])
                hand_up += force
                hand_normal += normal
                if normal >= min_contact:
                    role = '/'.join(role_and_link)
                    exact_actors.add(role)
                    target = int(contact['object_geom_id'])
                    point = np.asarray(contact['position_world_m'], dtype=float)
                    actual_pairs.append(dict(geometry=model.geom(target).name, hand_role=role,
                        hand_geometry=contact['other_geom'], object_local_point_m=(
                            object_rotation.T @ (point-data.xpos[body])).tolist(), normal_n=normal,
                        force_up_n=force))
        support_up = sum(max(0., force) for force in signed)
        support_inverse = -sum(min(0., force) for force in signed)
        item = dict(source_time_s=float(clock[k]), control_index=int(k),
                    object_world_m=data.xpos[body].copy(),
                    object_world_rotation=object_rotation, loaded_support_points=loaded_surface,
                    support_world_origin=data.geom_xpos[surface_id].copy(),
                    support_world_rotation=data.geom_xmat[surface_id].reshape(3,3).copy(),
                    object_in_palm_m=palm_rotation.T @ (data.xpos[body] - data.site_xpos[palm]),
                    object_in_palm_rotation=palm_rotation.T @ object_rotation,
                    object_axis_up_cos=float(axis_up @ (object_rotation @ object_axis)),
                    support_up_n=support_up, support_down_n=support_inverse,
                    net_support_n=support_up-support_inverse, hand_up_n=hand_up,
                    hand_normal_n=hand_normal, hand_force_world_n=hand_force.tolist(), contact_actors=sorted(exact_actors), hand_material_pairs=actual_pairs)
        state[k] = item
        return item

    output = []
    for window in windows:
        start, end = window['time_s']
        kind = window['kind']
        if kind not in {'carry', 'transfer', 'settled', 'release'}:
            raise ValueError('Window kind must be carry, transfer, settled, or release.')
        which = np.flatnonzero(_span(clock, start, end))
        rows = [read(k) for k in which]
        times = clock[which]
        has_hand = np.array([r['hand_normal_n'] >= min_contact for r in rows])
        supported = np.array([r['net_support_n'] >= min_supported_fraction * weight
                              and r['support_down_n'] <= max_opposing_fraction * weight for r in rows])
        support_start = _stable_start(times, supported, stable_for)
        supported_release = _stable_start(times, supported & ~has_hand, stable_for)
        origin = rows[0]
        hold = np.flatnonzero(has_hand)
        anchor = rows[hold[0]] if len(hold) else None
        palm_drift = [float(np.linalg.norm(rows[i]['object_in_palm_m']-anchor['object_in_palm_m'])) for i in hold]
        palm_turn = [_angle(rows[i]['object_in_palm_rotation'], anchor['object_in_palm_rotation']) for i in hold]
        world_position = np.asarray([r['object_world_m'] for r in rows])
        sample_dt = np.diff(times)
        signed_down = np.maximum(0., -np.array([r['hand_up_n'] for r in rows]))
        upward = np.array([r['support_up_n'] for r in rows])
        inverse = np.array([r['support_down_n'] for r in rows])
        axis_agreement = np.array([r['object_axis_up_cos'] for r in rows])
        no_bearing = ~has_hand & ~supported
        changes = np.diff(np.r_[False, no_bearing, False].astype(int))
        gaps = [(float(times[a]), float(times[min(b, len(times)-1)]))
                for a, b in zip(np.where(changes == 1)[0], np.where(changes == -1)[0])]
        grip_rows = [rows[i] for i in hold]
        material_at_start = anchor['hand_material_pairs'] if anchor else []
        material_at_drift = grip_rows[np.argmax(palm_drift)]['hand_material_pairs'] if grip_rows else []
        result = dict(id=window['id'], kind=kind, source_time_s=list(window['time_s']),
            zero_recorded_contact_episodes=observed_contact_gaps(clock, contacts, object_id, which),
            sampled_endpoints=len(rows), contacted_endpoints=len(hold),
            palm_relative_translation_peak_m=max(palm_drift, default=None),
            palm_relative_rotation_peak_deg=max(palm_turn, default=None),
            palm_relative_peak_time_s=grip_rows[np.argmax(palm_drift)]['source_time_s'] if grip_rows else None,
            scene_relative_translation_peak_m=float(np.max(np.linalg.norm(world_position-world_position[0],axis=1))),
            scene_relative_rotation_peak_deg=max(_angle(r['object_world_rotation'],origin['object_world_rotation']) for r in rows),
            object_axis_up_cos_range=[float(axis_agreement.min()), float(axis_agreement.max())],
            first_sustained_support_s=support_start, first_sustained_release_s=supported_release,
            longest_low_support_episode_s=max((b-a for a,b in gaps), default=0.),
            lowest_hand_net_up_n=min(r['hand_up_n'] for r in rows),
            hand_downward_impulse_sampled_ns=float(np.sum(.5*(signed_down[1:]+signed_down[:-1])*sample_dt)),
            peak_support_up_n=float(upward.max()), peak_support_opposing_n=float(inverse.max()),
            peak_support_opposing_time_s=rows[int(np.argmax(inverse))]['source_time_s'],
            distinct_hand_material_actors=sorted({actor for r in rows for actor in r['contact_actors']}),
            loaded_patch_at_start=sorted(material_at_start, key=lambda r: -r['normal_n'])[:4],
            loaded_patch_at_peak_relative_drift=sorted(material_at_drift, key=lambda r: -r['normal_n'])[:4])
        peak = max(rows,key=lambda row:row['hand_normal_n'])
        result['highest_summed_hand_normals'] = dict(
            source_time_s=peak['source_time_s'], sum_normal_n=peak['hand_normal_n'],
            sum_normal_over_weight=peak['hand_normal_n']/float(weight), net_force_world_n=peak['hand_force_world_n'],
            net_up_over_weight=peak['hand_up_n']/float(weight),
            strongest_material_contacts=sorted(peak['hand_material_pairs'],key=lambda pair:-pair['normal_n'])[:4])
        if 'planar_seating' in window:
            result['planar_seating'] = _planar_seating(rows,window['planar_seating'],supported,has_hand,stable_for)
        if 'grasp_groups' in window:
            groups = _compile_grasp_groups(window['grasp_groups'], model, body, compiled_roles)
            result['grasp_group_loading'] = _grasp_group_loading(rows, groups, min_contact)
        output.append(result)
    return dict(schema='native-contact-stability-v1', model_sha256=model_sha, replay_sha256=episode_sha,
        endpoint_contacts_sha256=contact_sha, object_id=object_id, body_name=model.body(body).name,
        palm_site=model.site(palm).name, support_geometry=surface, object_weight_n=float(weight),
        hand_anatomy_authority='Native inventory joined to hashed actual contact geometry IDs and names.',
        criteria=dict(minimum_hand_normal_n=min_contact, stable_support_fraction=min_supported_fraction,
                      stable_support_s=stable_for, maximum_opposing_support_fraction=max_opposing_fraction),
        scope='Original-clock endpoint diagnostics. Relative changes include intended manipulation. Compare the source before intervening.',
        physical_gate_passed=receipt.get('physical_valid'), summary=output)
