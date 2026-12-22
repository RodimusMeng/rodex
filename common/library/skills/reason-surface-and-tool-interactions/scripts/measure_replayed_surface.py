"""Measure a named point's signed footprint at the clock of a sealed native replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from agent_retarget.common import digest, dump
from agent_retarget.rua.stationary_support import mesh_vertices


def _plane_axes(normal):
    tangent = np.eye(3)[np.argmin(abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((tangent, np.cross(normal,tangent)))


def _working_face(request):
    face = request.get('working_face')
    if face is None:
        return None
    origin, normal = (np.asarray(face[k],dtype=float) for k in ('point_geom_m','normal_geom'))
    if (origin.shape!=(3,) or normal.shape!=(3,) or not np.isfinite([origin,normal]).all()
            or np.linalg.norm(normal)<1e-12):
        raise ValueError('Choose a finite point and a nonzero oriented normal on the compiled working face.')
    side = face.get('expected_side')
    tolerance = float(face['tolerance_m'])
    if side not in ('positive','negative') or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Specify the source-required positive or negative side and a nonnegative tolerance in metres.')
    normal = normal / np.linalg.norm(normal)
    return origin,normal,_plane_axes(normal),1. if side=='positive' else -1.,tolerance


def _markers(request, default):
    source = request.get('target_material_points_geom_m', {'selected_point': default})
    if not isinstance(source,dict) or not source or any(not isinstance(name,str) or not name.strip() for name in source):
        raise ValueError('Name each target material point in the selected geometry frame.')
    points = np.asarray(list(source.values()),dtype=float)
    if points.shape!=(len(source),3) or not np.isfinite(points).all():
        raise ValueError('Target material points must be finite three-vectors in metres.')
    return list(source),points


def _wrong_side_intervals(rows):
    groups=[]
    for i,row in enumerate(rows):
        if not row['wrong_side_material_points']:
            continue
        if not groups or groups[-1][-1] != i-1:
            groups.append([])
        groups[-1].append(i)
    return [dict(first_sample_s=rows[g[0]]['source_time_s'],last_sample_s=rows[g[-1]]['source_time_s'],
                 preceding_sample_s=(rows[g[0]-1]['source_time_s'] if g[0] else None),
                 preceding_observed_relation=(rows[g[0]-1]['side_relation'] if g[0] else None),
                 first=rows[g[0]],peak=min((rows[i] for i in g),key=lambda r:r['minimum_in_footprint_expected_side_m']),
                 sample_count=len(g)) for g in groups]


def _margin(target, vertices, hull=None):
    hull = ConvexHull(vertices) if hull is None else hull
    residuals = hull.equations[:, :2] @ target + hull.equations[:, 2]
    inside_margin = float(-residuals.max())
    if inside_margin >= 0:
        return inside_margin, np.zeros(2)
    points = hull.points[hull.vertices]
    edges = np.roll(points, -1, axis=0) - points
    length_sq = np.einsum('ij,ij->i', edges, edges)
    fraction = np.einsum('ij,ij->i', target - points, edges) / length_sq
    offsets = points + np.clip(fraction, 0, 1)[:, None] * edges - target
    lengths = np.linalg.norm(offsets, axis=1)
    closest = lengths.argmin()
    return -float(lengths[closest]), offsets[closest]


def _signed_contact_load(model, replay, receipt, request, surface, target, face, up, start, end):
    """Resolve actual forces on the selected target against a moving material normal."""
    import mujoco
    from agent_retarget.retarget.execution import audit_replay

    options = request['signed_contact_load']
    if face is None:
        raise ValueError('Supply working_face to measure a load on its directed material side.')
    force_floor = float(options['minimum_normal_force_N'])
    direction_cosine = float(options.get('minimum_side_cosine', .5))
    if not np.isfinite(force_floor) or force_floor < 0 or not 0 < direction_cosine <= 1:
        raise ValueError('Choose a nonnegative load floor and an orientation cosine in (0, 1].')
    protocol_path = Path(options['execution_protocol'])
    protocol_sha = digest(protocol_path)
    if protocol_sha != receipt['input_sha256'].get('protocol.json'):
        raise ValueError('The execution protocol must match the independent execution receipt.')
    protocol = json.loads(protocol_path.read_text())
    bindings = protocol['object_bindings'] + protocol.get('passive_scene_bindings', [])
    if any(model.body(int(row['body_id'])).name != row['body_name'] for row in bindings):
        raise ValueError('The execution protocol binds different bodies than the replayed model.')
    root = model.body_weldid[model.geom_bodyid[target]]
    if root == 0 or model.body_weldid[model.geom_bodyid[surface]] == root:
        raise ValueError('Select a movable rigid contact recipient and its external working face.')
    owned = set(np.flatnonzero(model.body_weldid[model.geom_bodyid] == root))
    selected = {model.geom(name).id for name in options.get('target_geometries', [model.geom(target).name])}
    if target not in selected or not selected <= owned:
        raise ValueError('Target geometries must include the main target and belong to the same rigid recipient.')
    source, physical = (replay[k] for k in ('source_clock_knots_s', 'execution_clock_knots_s'))
    if (source.ndim != 1 or physical.shape != source.shape or len(source) < 2
            or not np.isfinite([source, physical]).all() or np.any(np.diff(source) <= 0)
            or np.any(np.diff(physical) <= 0) or start < source[0] or end > source[-1]
            or not np.allclose(np.interp(replay['time_s'], physical, source),
                               replay['reference_source_time_s'], rtol=0, atol=1e-7)):
        raise ValueError('The source interval must use the execution archive’s matching clock.')
    dt = float(model.opt.timestep)
    categories = ('expected_side', 'opposite_side', 'edge_or_oblique',
                  'expected_side_without_other_load', 'shared_with_other_partner')
    counts = {key: 0 for key in categories}
    intervals = {key: [] for key in categories}
    partner_counts = {}
    force = np.zeros(6)
    impulse = np.zeros(2)
    exclusive_impulse = np.zeros(2)
    samples = 0
    _, normal, _, direction, _ = face

    def observe(data):
        nonlocal samples
        stamp = float(np.interp(data.time, physical, source))
        if data.time <= physical[0] or not start <= stamp <= end:
            return
        samples += 1
        face_up = data.geom_xmat[surface].reshape(3, 3) @ (direction * normal)
        step_impulse = np.zeros(2)
        present = set()
        partners = set()
        for i, contact in enumerate(data.contact):
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in owned) == (second in owned):
                continue
            recipient, peer = (first, second) if first in owned else (second, first)
            mujoco.mj_contactForce(model, data, i, force)
            if force[0] <= force_floor:
                continue
            if peer != surface or recipient not in selected:
                partners.add(model.geom(peer).name or str(peer))
                continue
            axes = contact.frame.reshape(3, 3)
            sign = 1. if recipient == second else -1.
            alignment = float(sign * axes[0] @ face_up)
            step_impulse[0] += dt * alignment * float(force[0])
            if alignment >= direction_cosine:
                present.add('expected_side')
                step_impulse[1] += dt * float((sign * axes.T @ force[:3]) @ up)
            elif alignment <= -direction_cosine:
                present.add('opposite_side')
            else:
                present.add('edge_or_oblique')
        if present and partners:
            present.add('shared_with_other_partner')
        if not partners:
            exclusive_impulse[:] += step_impulse
        impulse[:] += step_impulse
        if present == {'expected_side'} and not partners:
            present.add('expected_side_without_other_load')
        for partner in partners:
            partner_counts[partner] = partner_counts.get(partner, 0) + 1
        for key in present:
            counts[key] += 1
            windows = intervals[key]
            if not windows or windows[-1]['last_step'] != samples - 1:
                windows.append(dict(first_source_s=stamp, last_source_s=stamp, last_step=samples, step_count=1))
            else:
                windows[-1].update(last_source_s=stamp, last_step=samples, step_count=windows[-1]['step_count'] + 1)

    verification = audit_replay(model, replay['initial_integration_state'], replay, bindings,
        assemblies=protocol.get('passive_assemblies'), collect_contact_observations=False, observer=observe)
    if not verification['verified']:
        raise ValueError('Re-executed controls disagree with the sealed native states. Run and seal a new '
                         'independent replay after changing a control, initial state or model.')
    if not samples:
        raise ValueError('Choose a covered source interval containing at least one actual integration step.')
    for windows in intervals.values():
        for window in windows:
            window.pop('last_step')
    return dict(independent_reexecution=verification, execution_protocol_sha256=protocol_sha,
        counts=counts, windows=intervals, other_partner_step_counts=partner_counts, sampled_steps=samples,
        integration_step_s=dt, minimum_normal_force_N=force_floor, minimum_side_cosine=direction_cosine,
        expected_normal_impulse_Ns=float(impulse[0]), expected_face_upward_impulse_Ns=float(impulse[1]),
        exclusive_surface_normal_impulse_Ns=float(exclusive_impulse[0]),
        exclusive_expected_face_upward_impulse_Ns=float(exclusive_impulse[1]))


def inspect(request):
    import mujoco

    model_path, replay_path, receipt_path = (Path(request[key]) for key in ('model', 'replay', 'receipt'))
    hashes = dict(model=digest(model_path), replay=digest(replay_path))
    receipt = json.loads(receipt_path.read_text())
    bindings = receipt['input_sha256']
    if (bindings['model.mjb'] != hashes['model'] or bindings['execution.npz'] != hashes['replay']
            or not receipt.get('independently_replayed') or not receipt.get('full_source_coverage')):
        raise ValueError('Use the exact model and full independent replay named in the execution receipt.')
    model = mujoco.MjModel.from_binary_path(str(model_path))
    surface = model.geom(request['working_surface_geom']).id
    target = model.geom(request['target_geom']).id
    if model.geom_bodyid[target] == model.geom_bodyid[surface]:
        raise ValueError('Select independently moving or fixed participants, each with its own compiled geometry.')
    marker = np.asarray(request.get('target_point_geom_m', [0., 0., 0.]), dtype=float)
    if marker.shape != (3,) or not np.isfinite(marker).all():
        raise ValueError('Set the physical target marker as a finite three-vector in its geometry frame.')
    gravity = model.opt.gravity
    if np.linalg.norm(gravity) == 0:
        raise ValueError('The gravity-aligned footprint requires a nonzero compiled gravity vector.')
    up = -gravity / np.linalg.norm(gravity)
    axes = _plane_axes(up)
    face = _working_face(request)
    if face is not None:
        names, markers = _markers(request, marker)
    start, end = map(float, request['source_interval_s'])
    rows, groups = [], []
    loads = None
    with np.load(replay_path, allow_pickle=False) as replay:
        clock, qpos = replay['reference_source_time_s'], replay['qpos']
        if not 0 <= start < end <= clock[-1] or not np.isfinite([start, end]).all():
            raise ValueError('Use a nonempty interval inside the sealed source clock.')
        data = mujoco.MjData(model)
        samples = np.flatnonzero((clock >= start) & (clock <= end))
        if not len(samples) and 'signed_contact_load' not in request:
            raise ValueError('The source interval contains no native control endpoint.')
        for index in samples:
            data.qpos[:] = qpos[index]
            mujoco.mj_fwdPosition(model, data)
            point = data.geom_xpos[target] + data.geom_xmat[target].reshape(3, 3) @ marker
            vertices = mesh_vertices(model, data, surface)
            margin, toward = _margin(point @ axes, vertices @ axes)
            limit = 1.
            gap = float(mujoco.mj_geomDistance(model, data, surface, target, limit, None))
            row = dict(sample=int(index), source_time_s=float(clock[index]),
                       signed_footprint_margin_m=margin, target_offset_toward_surface_world_m=(axes @ toward).tolist(),
                       native_shape_gap_m=gap if gap < limit else None)
            if face is not None:
                origin,normal, face_axes, direction,tolerance = face
                rotation=data.geom_xmat[surface].reshape(3,3)
                target_world=markers @ data.geom_xmat[target].reshape(3,3).T + data.geom_xpos[target]
                target_local=(target_world-data.geom_xpos[surface]) @ rotation
                if index==samples[0]:
                    footprint_local=(vertices-data.geom_xpos[surface]) @ rotation
                    footprint = footprint_local @ face_axes
                    face_hull = ConvexHull(footprint)
                signed=(target_local-origin) @ normal
                material=[]
                for label,local,height in zip(names,target_local,signed):
                    footprint_margin,_=_margin(local@face_axes,footprint,face_hull)
                    material.append(dict(name=label,signed_face_height_m=float(height),
                                         expected_side_height_m=float(direction*height),
                                         signed_face_footprint_margin_m=footprint_margin))
                inside=[m for m in material if m['signed_face_footprint_margin_m']>=0]
                wrong=[m for m in inside if m['expected_side_height_m'] < -tolerance]
                row.update(side_relation=('outside_footprint' if not inside else 'all_in_footprint_points_wrong'
                                          if len(wrong)==len(inside) else 'some_in_footprint_points_wrong'
                                          if wrong else 'expected_side_or_within_tolerance'),
                           minimum_in_footprint_expected_side_m=min((x['expected_side_height_m'] for x in inside),default=None),
                           wrong_side_material_points=[m['name'] for m in wrong], material_points=material)
            rows.append(row)
            if margin < 0:
                if not groups or groups[-1][-1]['sample'] != index - 1:
                    groups.append([])
                groups[-1].append(row)
        if 'signed_contact_load' in request:
            loads = _signed_contact_load(model, replay, receipt, request, surface, target, face, up, start, end)
    result = dict(model_sha256=hashes['model'], replay_sha256=hashes['replay'],
                execution_receipt_sha256=digest(receipt_path), source_interval_s=[start, end],
                working_surface_geom=request['working_surface_geom'], target_geom=request['target_geom'],
                measure='A point relative to the projected convex hull of a compiled mesh, along gravity. '
                        'Holes, contact force, and the source meaning of an overlap need separate checks.',
                samples=rows,
                missed_intervals=[dict(start_s=group[0]['source_time_s'], end_s=group[-1]['source_time_s'],
                    samples=len(group), worst=min(group, key=lambda row: row['signed_footprint_margin_m']))
                    for group in groups])
    if face is not None:
        result.update(working_face=request['working_face'],material_points_geom_m={n:p.tolist() for n,p in zip(names,markers)},
                      wrong_side_intervals=_wrong_side_intervals(rows),
                      face_scope='Normal is carried by the named compiled surface and keeps its sign through rotation. '
                                 'Side tests apply only to sampled target points inside its projected convex footprint; '
                                 'excluded holes, unsampled portions and between-endpoint motion require separate evidence.')
    if loads is not None:
        result['signed_contact_load'] = loads
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    dump(args.output, inspect(json.loads(args.request.read_text())))
