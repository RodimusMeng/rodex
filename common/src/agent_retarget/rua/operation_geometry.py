"""Geometry and load checks for proposed material contact and environmental support."""
import numpy as np

from ..rigid_load import component as rigid_component


def measure_held_axis_turn(contact_points_world, hand_axis_points_world, object_axis_world,
                           source_pixels_from_world, angle_limits_deg, target_angles_deg, samples=121):
    """Screen projected wrist and palm directions while two world contact points stay fixed."""
    contacts, hand, obj, camera, limits, target = map(np.asarray, (
        contact_points_world, hand_axis_points_world, object_axis_world,
        source_pixels_from_world, angle_limits_deg, target_angles_deg))
    if (tuple(v.shape for v in (contacts, hand, obj, camera, limits, target))
            != ((2, 3), (3, 3), (2, 3), (3, 4), (2,), (2,))
            or not all(np.isfinite(v).all() for v in (contacts, hand, obj, camera, limits, target))):
        raise ValueError('Use two loaded contact points, three named hand points, a directed object axis, '
                         'a registered 3x4 camera and two angle bounds and targets')
    if not (-180 <= limits[0] <= 0 <= limits[1] <= 180 and type(samples) is int and 3 <= samples <= 721):
        raise ValueError('Include zero in the sampled angle range within ±180 degrees and use 3–721 samples')
    chord = contacts[1]-contacts[0]
    length = np.linalg.norm(chord)
    if length < 1e-6:
        raise ValueError('Two distinct loaded contact points are required')
    axis = chord/length
    angles = np.unique(np.r_[np.linspace(*limits, samples), 0.])
    k = np.deg2rad(angles)[:, None, None]
    offset = hand-contacts[0]
    parallel = (offset@axis)[:, None]*axis
    turn = contacts[0]+parallel+(offset-parallel)*np.cos(k)+np.cross(axis,offset)*np.sin(k)

    def project(points):
        normalized = points@camera[:, :3].T+camera[:, 3]
        valid = np.all(normalized[..., 2] > 0, axis=-1)
        return normalized[..., :2]/np.where(normalized[..., 2:]>0, normalized[..., 2:], 1.), valid

    image, valid = project(turn)
    object_image, visible = project(obj)
    directed = object_image[1]-object_image[0]
    if not visible or np.linalg.norm(directed) < 1e-6:
        raise ValueError('The directed object axis must be in front of the camera with nonzero projected length')
    hand_vectors = image[:, 2:3]-image[:, :2]
    valid &= np.all(np.linalg.norm(hand_vectors,axis=2)>1e-6,axis=1)
    if not np.any(valid):
        raise ValueError('No sampled turn keeps both named hand axes visible')
    projected = np.rad2deg(np.arctan2(directed[0]*hand_vectors[..., 1]-directed[1]*hand_vectors[..., 0],
                                      hand_vectors@directed))
    error = abs((projected-target+180) % 360-180)
    chosen = np.flatnonzero(valid)[np.argmin(error[valid].sum(axis=1))]
    zero = int(np.flatnonzero(angles==0.)[0])
    return dict(
        loaded_chord_world=axis.tolist(), contact_separation_m=float(length), order=['wrist_to_knuckle','palm_to_knuckle'],
        current_deg=projected[zero].tolist() if valid[zero] else None, best_chord_turn_deg=float(angles[chosen]),
        best_projected_deg=projected[chosen].tolist(), best_abs_error_deg=error[chosen].tolist(),
        sampled_turn_limits_deg=limits.tolist(), valid_samples=int(valid.sum()),
        scope='Rigid hand rotation about two fixed sampled support points. No contact loads, joint travel, '
              'visibility by occlusion or clearance are inferred.')


def _vector(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Use a finite three-vector')
    return value


def _unit(value):
    vector = _vector(value)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError('Use a nonzero direction')
    return vector / norm


def material_query_schema():
    number = dict(type='number')
    vector = dict(type='array', items=number, minItems=3, maxItems=3)
    text = dict(type='string')
    patch = dict(center_hand_geom_m=vector, toward_object_hand_geom=vector,
                 tangent_hand_geom=vector, half_extents_m=dict(type='array', items=number, minItems=2, maxItems=2),
                 probe_range_m=number, uncertainty_m=number)
    fields = dict(event_id=text, object_id=text, time_s=number, hand_geom=text, object_geom=text,
                  patch=dict(type='object', properties=patch, required=list(patch)))
    required = list(fields)
    fields.update(support_geom=dict(type=['string', 'null']), support=dict(type=['object', 'null']))
    return dict(type='object', properties=fields, required=required, additionalProperties=False)


def inspect_material(state, object_id, time_s, hand_geom, object_geom, patch,
                     support_geom=None, support=None, *, _inputs=None):
    """Project a named hand material patch onto the compiled facing surface."""
    import mujoco as mj
    from .contact_iteration import _body, _prepared, _reference_pose, _under
    from ..retarget.operation_contacts import geometry_roles

    model, reference, bindings, hashes = _prepared(state) if _inputs is None else _inputs
    clock = reference['time_s']
    if not clock[0] <= time_s <= clock[-1]:
        raise ValueError('Query a time on the current source clock')
    data = mj.MjData(model)
    data.qpos[:] = _reference_pose(model, reference, time_s, np.zeros(model.nv))
    mj.mj_fwdPosition(model, data)
    h, o = (mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name) for name in (hand_geom, object_geom))
    body = _body(bindings, object_id)
    roles = geometry_roles(model, bindings)
    if min(h, o) < 0 or 'hand' not in roles[h] or not _under(model, int(model.geom_bodyid[o]), body):
        raise ValueError('Resolve the exact current hand material geom and bound object geom')
    center = _vector(patch['center_hand_geom_m'])
    normal = _unit(patch['toward_object_hand_geom'])
    tangent = _vector(patch['tangent_hand_geom'])
    tangent = _unit(tangent - normal * (tangent @ normal))
    other = np.cross(normal, tangent)
    half_extents = np.asarray(patch['half_extents_m'], dtype=float)
    reach = float(patch['probe_range_m'])
    uncertainty = float(patch['uncertainty_m'])
    if (half_extents.shape != (2,) or not np.isfinite(half_extents).all()
            or np.any(half_extents <= 0) or not np.isfinite([reach, uncertainty]).all()
            or not 0 <= uncertainty < reach):
        raise ValueError('Supply positive patch extents and a range larger than its positional uncertainty')
    rotation = data.geom_xmat[h].reshape(3, 3)
    axis = rotation @ normal
    samples = []
    for a in (-1., 0., 1.):
        for b in (-1., 0., 1.):
            point = data.geom_xpos[h] + rotation @ (center + a*half_extents[0]*tangent + b*half_extents[1]*other)
            origin = point - axis * reach
            surface_normal = np.zeros(3)
            if model.geom_type[o] == mj.mjtGeom.mjGEOM_MESH:
                distance = mj.mj_rayMesh(model, data, o, origin, axis, surface_normal)
            else:
                distance = mj.mju_rayGeom(data.geom_xpos[o], data.geom_xmat[o], model.geom_size[o],
                                         origin, axis, model.geom_type[o], surface_normal)
            gap = float(distance - reach) if 0 <= distance <= 2*reach else None
            samples.append(dict(patch_uv=[a, b], sample_world_m=point.tolist(), signed_axial_gap_m=gap,
                gap_with_uncertainty_m=[gap-uncertainty, gap+uncertainty] if gap is not None else None,
                opposed_normal_alignment=float(-surface_normal @ axis) if gap is not None else None,
                object_surface_world_m=(origin+axis*distance).tolist() if gap is not None else None))
    support_gap = None
    if support_geom is not None:
        g = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, support_geom)
        if g < 0 or g in (h, o):
            raise ValueError('Select a separate compiled support geometry')
        for_geom = {}
        for label, geo in (('whole_hand_link', h), ('object_section', o)):
            witness = np.zeros(6)
            distance = mj.mj_geomDistance(model, data, geo, g, reach, witness)
            for_geom[label] = dict(signed_gap_m=float(distance),
                gap_with_uncertainty_m=[float(distance-uncertainty), float(distance+uncertainty)],
                closest_points_world_m=witness.reshape(2, 3).tolist()) if distance < reach else None
        support_gap = dict(geom=support_geom, **for_geom)
    mechanics = None
    if support is not None:
        component = rigid_component(model, data, body)
        mechanics = planar_support_balance(component['mass_kg'], component['com_world_m'], model.opt.gravity, support)
    gaps = [row['signed_axial_gap_m'] for row in samples if row['signed_axial_gap_m'] is not None]
    return dict(evidence_kind='target_material_and_support_hypothesis', object_id=object_id,
        source_time_s=time_s, hand=roles[h], object_geom=object_geom, samples=samples,
        projected_coverage_fraction=len(gaps)/len(samples), signed_axial_gap_range_m=[min(gaps), max(gaps)] if gaps else None,
        support_clearance=support_gap, support_balance=mechanics, input_sha256=hashes,
        scope='Nine rays on a declared hand material region. A missing witness may be out of range or unsupported. Coverage and clearance are pose measurements, before contact or sufficient force is established.')


def planar_support_balance(mass, com, gravity, scenario):
    """Quasistatic slip and pivot estimates for a declared local support plane."""
    normal = _unit(scenario['normal_out_of_support_world'])
    origin = _vector(scenario['point_world_m'])
    weight = mass * _vector(gravity)
    mu = float(scenario['support_friction'])
    applied = _vector(scenario.get('applied_hand_force_world_N', [0, 0, 0]))
    position = _vector(scenario.get('hand_force_point_world_m', com))
    if not np.isfinite(mu) or mu < 0 or not str(scenario.get('basis', '')).strip():
        raise ValueError('Attribute a finite nonnegative support coefficient and the current support scenario')
    normal_load = float(-(weight + applied) @ normal)
    tangent = weight + applied + normal_load * normal
    result = dict(basis=scenario['basis'], normal_load_N=normal_load,
        tangential_load_N=float(np.linalg.norm(tangent)),
        friction_capacity_N=mu*normal_load if normal_load >= 0 else None,
        sliding_margin_N=mu*normal_load-float(np.linalg.norm(tangent)) if normal_load >= 0 else None)
    if 'pivot_axis_world' in scenario:
        axis = _unit(scenario['pivot_axis_world'])
        result.update(gravity_moment_about_axis_Nm=float(np.cross(com-origin, weight) @ axis),
                      applied_moment_about_axis_Nm=float(np.cross(position-origin, applied) @ axis))
    if 'hand_friction' in scenario:
        hand_mu = float(scenario['hand_friction'])
        if not np.isfinite(hand_mu) or hand_mu < 0:
            raise ValueError('Use a finite nonnegative hand friction coefficient')
        # Horizontal pressure-driven slide. Other mechanisms use the actual vector balance above.
        horizontal = abs(float(weight @ normal)) > 0 and np.linalg.norm(weight - normal*(weight @ normal)) < 1e-8
        result['pressure_slide_breakaway_N'] = (
            mu * float(-weight @ normal) / (hand_mu-mu)
            if horizontal and weight @ normal < 0 and hand_mu > mu else None)
    return result
