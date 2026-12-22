"""Read-only calculations and current-version evidence for operation repair."""
import builtins
from functools import cache
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from agent_retarget.common import dump
from .perception import digest
from agent_retarget.rigid_load import ArticulatedLoadScope, RigidLoadScope, comparable_scopes, component as rigid_component
from agent_retarget.retarget.hand_model import inventory
from .program import Tool, ToolFeedbackError

LIBRARY = Path(__file__).resolve().parents[3] / 'library'
SKILLS = ('analyze-object-load', 'coordinate-native-contact', 'recheck-operation-effects')
PREPARED_NAMES = ('model.mjb', 'reference.npz', 'BINDINGS.json')
REPLAY_NAMES = ('execution.npz', 'EXECUTION.json', 'CONTACTS.json', 'model.mjb')


@cache
def _method(name):
    # Load historical numeric modules without modifying their frozen contents or import paths.
    package = 'agent_retarget._contact_methods'
    module = ModuleType(package)
    module.__path__ = [str(LIBRARY / 'reference/physical_contact_cycle_v45/code')]
    sys.modules.setdefault(package, module)
    qualified = f'{package}.{name}'
    if name != 'action_wrench':
        return importlib.import_module(qualified)

    def import_dependency(request, globals=None, locals=None, fromlist=(), level=0):
        if request == 'contact_cycle' and level == 0:
            return _method(request)
        return builtins.__import__(request, globals, locals, fromlist, level)

    spec = importlib.util.find_spec(qualified)
    calculator = importlib.util.module_from_spec(spec)
    calculator.__dict__['__builtins__'] = dict(vars(builtins), __import__=import_dependency)
    spec.loader.exec_module(calculator)
    return calculator


def read_skill(name):
    if name not in SKILLS:
        raise ToolFeedbackError('Select an available operation skill')
    path = LIBRARY / 'skills' / name / 'SKILL.md'
    if not path.is_file():
        skill = {'analyze-object-load': 'reason-support-transfer-and-carry',
                 'coordinate-native-contact': 'reason-contact-grasp-families',
                 'recheck-operation-effects': 'inspect-and-repair-held-contact'}[name]
        path = LIBRARY / 'skills' / skill / 'SKILL.md'
    return dict(name=name, guidance=path.read_text())


def _prepared(state, *, reference_fields=('time_s', 'qpos', 'qvel')):
    import mujoco

    path = Path(state['prepared']) if state.get('prepared') else None
    if path is None or not (path / 'reference.npz').is_file():
        raise ValueError('Prepare and inspect the current native preview first')
    files = [path / name for name in PREPARED_NAMES]
    hashes = {str(file): digest(file) for file in files}
    model = mujoco.MjModel.from_binary_path(str(files[0]))
    ref = {}
    if reference_fields:
        with np.load(files[1], allow_pickle=False) as archive:
            ref = {name: archive[name] for name in reference_fields}
    bindings = json.loads(files[2].read_text())
    return model, ref, bindings, hashes


def _body(bindings, object_id):
    matches = [int(row['body_id']) for row in bindings if row['object_id'] == object_id]
    if len(matches) != 1:
        choices = [row['object_id'] for row in bindings if 'body_id' in row]
        raise ValueError(f'{object_id!r} does not identify one bound compiled object. '
                         f'Compiled IDs: {choices[:20]}. If this is a source entity label, '
                         'use inspect_native_instance_bindings for the source phase to resolve its instance.')
    return matches[0]


def _under(model, body, root):
    while body and body != root:
        body = int(model.body_parentid[body])
    return body == root


def _surfaces(hand):
    return {row['geometry_id'] for actor in hand['actors'].values() for row in actor['surfaces']} | set(hand['palm_surfaces'])


def _collision_geometry(model, geom):
    from mujoco import mjtGeom
    from scipy.spatial import ConvexHull, QhullError

    kind = mjtGeom(int(model.geom_type[geom]))
    x, y, z = model.geom_size[geom]
    mesh = int(model.geom_dataid[geom]) if kind == mjtGeom.mjGEOM_MESH else None
    volume = None
    authority = None
    if kind == mjtGeom.mjGEOM_MESH:
        start = int(model.mesh_vertadr[mesh])
        try:
            volume = ConvexHull(model.mesh_vert[start:start+int(model.mesh_vertnum[mesh])]).volume
            authority = 'per-geom convex hull of compiled mesh vertices, not asset solid or union'
        except QhullError:
            pass
    else:
        volume = {
            mjtGeom.mjGEOM_BOX: 8*x*y*z,
            mjtGeom.mjGEOM_SPHERE: 4*np.pi*x**3/3,
            mjtGeom.mjGEOM_ELLIPSOID: 4*np.pi*x*y*z/3,
            mjtGeom.mjGEOM_CYLINDER: 2*np.pi*x*x*y,
            mjtGeom.mjGEOM_CAPSULE: 2*np.pi*x*x*y + 4*np.pi*x**3/3,
        }.get(kind)
        if volume is not None:
            authority = 'compiled primitive collision volume'
    return dict(geom=model.geom(geom).name, geometry_id=geom, kind=kind.name, mesh_id=mesh,
                body=model.body(int(model.geom_bodyid[geom])).name, friction=model.geom_friction[geom].tolist(),
                geometry_size_m=model.geom_size[geom].tolist(), volume_m3=volume, volume_authority=authority)


def _reference_pose(model, ref, time, delta):
    import mujoco

    clock = ref['time_s']
    index = int(np.clip(np.searchsorted(clock, time, side='right') - 1, 0, len(clock) - 1))
    pose = ref['qpos'][index].copy()
    if time > clock[index] and index + 1 < len(clock):
        dt = float(clock[index + 1] - clock[index])
        mujoco.mj_differentiatePos(model, delta, dt, pose, ref['qpos'][index + 1])
        mujoco.mj_integratePos(model, pose, delta, time - clock[index])
    return pose


def _object_contacts(model, data, bodies):
    for contact in data.contact:
        a, b = int(contact.geom1), int(contact.geom2)
        on_a, on_b = (int(model.geom_bodyid[g]) in bodies for g in (a, b))
        if on_a == on_b:
            continue
        obj, other = (a, b) if on_a else (b, a)
        frame = contact.frame.reshape(3, 3).copy()
        if on_a:
            frame[[0, 2]] *= -1
        yield dict(object_geom_id=obj, object_geom=model.geom(obj).name, other_geom_id=other,
                   other_geom=model.geom(other).name, point_world_m=contact.pos.tolist(),
                   normal_on_object_world=frame[0].tolist(), contact_frame_world=frame.tolist(),
                   signed_distance_m=float(contact.dist), friction=contact.friction.tolist(),
                   dimension=int(contact.dim))


def _contact_coordinates(data, rows, body, source_to_world=None):
    """Record transforms from the same compiled pose as the contact witnesses."""
    component_rotation = data.xmat[body].reshape(3, 3)
    component_origin = data.xpos[body]
    component = np.eye(4)
    component[:3, :3] = component_rotation
    component[:3, 3] = component_origin
    frames = dict(T_world_from_component=component.tolist())
    if source_to_world is not None:
        source_to_world = np.asarray(source_to_world, dtype=float)
        frames['T_world_from_reference_source'] = source_to_world.tolist()
    for row in rows:
        point = np.asarray(row['point_world_m'])
        normal = np.asarray(row['normal_on_object_world'])
        geom = row['other_geom_id']
        geom_rotation = data.geom_xmat[geom].reshape(3, 3)
        row.update(
            point_component_m=(component_rotation.T @ (point - component_origin)).tolist(),
            normal_on_object_component=(component_rotation.T @ normal).tolist(),
            point_other_geom_m=(geom_rotation.T @ (point - data.geom_xpos[geom])).tolist(),
            normal_on_object_other_geom=(geom_rotation.T @ normal).tolist(),
        )
        if source_to_world is not None:
            rotation, origin = source_to_world[:3, :3], source_to_world[:3, 3]
            row.update(point_reference_source_m=(rotation.T @ (point - origin)).tolist(),
                       normal_on_object_reference_source=(rotation.T @ normal).tolist())
    return frames


def _compiled_constraints(model, data, sides, patches):
    import mujoco as mj

    hands = [inventory(model, side) for side in dict.fromkeys(sides)]
    geometry = {}
    for hand in hands:
        geometry.update({row['geometry_id']: (hand['side'], actor, row['link'])
                         for actor, group in hand['actors'].items() for row in group['surfaces']})
        geometry.update({geom: (hand['side'], 'palm', 'palm') for geom in hand['palm_surfaces']})
    records = [row for hand in hands for row in (
        hand['wrist_coordinates'] + [j for actor in hand['actors'].values() for j in actor['joints']])]
    joints = {row['id']: row for row in records}
    if not joints or any(not row['scalar'] or row['joint_actuator_force_limited'] for row in joints.values()):
        raise ValueError('Shared effort estimate needs scalar coordinates without unsupported aggregate force limits')
    dofs = [row['dof_adr'] for row in joints.values()]
    moment, bounds, names = [], [], []
    effort = _method('actuated_support').servo_effort_bounds
    for row in joints.values():
        for actuator in row['actuators']:
            a = actuator['id']
            if (actuator['transmission_type'] != int(mj.mjtTrn.mjTRN_JOINT) or
                    actuator['gain_type'] != int(mj.mjtGain.mjGAIN_FIXED) or
                    actuator['bias_type'] not in (int(mj.mjtBias.mjBIAS_NONE), int(mj.mjtBias.mjBIAS_AFFINE)) or
                    actuator['dynamics_type'] != int(mj.mjtDyn.mjDYN_NONE) or
                    not actuator['control_limited']):
                raise ValueError('Shared effort estimate needs a supported bounded fixed-gain drive')
            bias = 0.
            if actuator['bias_type'] == int(mj.mjtBias.mjBIAS_AFFINE):
                bias = model.actuator_biasprm[a, :3] @ [1., data.actuator_length[a], data.actuator_velocity[a]]
            bounds.append(effort(model.actuator_gainprm[a, 0], bias, actuator['ctrlrange'],
                                 actuator['forcerange'] if actuator['force_limited'] else None))
            column = np.zeros(len(dofs))
            column[dofs.index(row['dof_adr'])] = actuator['gear'][0]
            moment.append(column)
            names.append(actuator['name'])
    if not moment:
        raise ValueError('The selected hands have no mapped drives')
    jacobians, rotations, bindings = [], [], []
    for patch in patches:
        geom = patch.get('hand_geom_id')
        if geom not in geometry:
            raise ValueError('Every load-bearing patch needs a current selected hand_geom_id')
        point = np.asarray(patch['point_world_m'], dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('Patch point must be a finite world position')
        linear = np.zeros((3, model.nv))
        angular = np.zeros_like(linear)
        mj.mj_jac(model, data, linear, angular, point, int(model.geom_bodyid[geom]))
        jacobians.append(linear[:, dofs])
        rotations.append(angular[:, dofs])
        side, actor, link = geometry[geom]
        bindings.append(dict(side=side, actor=actor, link=link, geom_id=geom,
                             geom_name=model.geom(geom).name,
                             point_in_hand_geom_m=data.geom_xmat[geom].reshape(3, 3).T @
                             (point - data.geom_xpos[geom])))
    return dict(contact_jacobians=jacobians, contact_rotational_jacobians=rotations,
                actuator_moment=np.array(moment).T,
                hand_bias_minus_passive=(data.qfrc_bias - data.qfrc_passive)[dofs],
                actuator_force_bounds=bounds, hand_dof_indices=dofs), names, bindings


def inspect_load(state, object_id, time_s, patches=None, scenarios=None, sides=None,
                 component_body=None, native_contact_pairs=None, *, use_current_hand_contacts=False, phase_relations=None, _inputs=None):
    """Compute current target demand; named hypotheses may add capacity scenarios."""
    if patches is True or isinstance(scenarios, bool):
        raise ValueError('patches and scenarios are lists, not flags. Omit both for reference demand. '
                         'Use explicit contact patches or scenarios=[{"label":"hand_alone"}]. '
                         'Use inspect_operation_execution for actual replay loads.')
    import mujoco

    model, ref, bindings, hashes = _prepared(state) if _inputs is None else _inputs
    body = _body(bindings, object_id)
    if component_body is not None:
        part = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, component_body)
        if part < 1 or not _under(model, part, body):
            raise ValueError('Choose a named rigid component of the current bound object')
        body = part
    scope = RigidLoadScope(model, body)
    assembly = None
    if scope.moving_children:
        owner = next(row for row in bindings if row['object_id'] == object_id)
        # Components of one compiled mechanism contribute to the net external demand.
        # A different bound object remains an external contact partner.
        excluded = {int(row['body_id']) for row in bindings if 'body_id' in row
                    and row['object_id'] != object_id and not (
                        owner.get('kind') == row.get('kind') == 'native_component'
                        and owner.get('asset_id') and row.get('asset_id') == owner['asset_id'])}
        assembly = ArticulatedLoadScope(model, body, excluded)
    clock = ref['time_s']
    if not float(clock[0]) <= time_s <= float(clock[-1]):
        raise ValueError('Choose a time inside the current reference clock')
    index = int(np.argmin(abs(clock - time_s)))
    indices = range(max(0, index - 1), min(len(clock), index + 2))
    from .native_initial_boundary import load_compiled_state
    archive = Path(state['prepared'])/'INITIALIZATION.npz'
    if archive.is_file():
        hashes = dict(hashes)
        hashes[str(archive)] = digest(archive)
        data = load_compiled_state(model, archive)
    elif model.neq:
        raise ValueError('The saved complete initialization is required for a model with equality constraints.')
    else:
        data = mujoco.MjData(model)
    samples = []
    for i in indices:
        data.qpos[:] = ref['qpos'][i]
        data.qvel[:] = ref['qvel'][i]
        mujoco.mj_forward(model, data)
        samples.append(assembly.snapshot(model, data) if assembly else rigid_component(model, data, body))
    local = index - indices.start
    obj = samples[local]
    derivative = _method('phase_loads').local_derivative
    acceleration = derivative(clock[list(indices)], [x['com_velocity_world_m_s'] for x in samples], local)
    if assembly:
        demand = assembly.demand_terms(clock[list(indices)], samples, local, derivative)
        angular = dict(value=None, authority='Angular acceleration is defined per moving member; see multibody_demand.')
    else:
        demand = None
        angular = derivative(clock[list(indices)], [x['angular_velocity_world_rad_s'] for x in samples], local)
    from ..retarget.kinematic import contact_capable_geometries

    materials = [_collision_geometry(model, i) for i in sorted(contact_capable_geometries(model))
                 if int(model.geom_bodyid[i]) in obj['body_ids']]
    data.qpos[:] = ref['qpos'][index]
    data.qvel[:] = ref['qvel'][index]
    mujoco.mj_forward(model, data)
    geometry = list(_object_contacts(model, data, obj['body_ids']))
    frames = _contact_coordinates(data, geometry, body, state.get('world_from_source'))
    declared = []
    for relation in phase_relations or ():
        if relation['relation'] not in ('intended', 'support'):
            continue
        names = relation['geoms']
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
        if min(ids) < 0:
            raise ValueError(f'Unknown declared contact geometry in {names}')
        on_target = [int(model.geom_bodyid[g]) in obj['body_ids'] for g in ids]
        if on_target.count(True) != 1:
            continue
        target_side = on_target.index(True)
        matched = [row for row in geometry if row['object_geom_id'] == ids[target_side]
                   and row['other_geom_id'] == ids[1-target_side]]
        touching = [row for row in matched if row['signed_distance_m'] <= 0]
        region = relation.get('region')
        region_count = None
        if region is not None:
            gid = ids[names.index(region['geom'])]
            rotation = data.geom_xmat[gid].reshape(3, 3)
            center = data.geom_xpos[gid] + rotation @ np.asarray(region['center_geom_m'])
            region_count = sum(np.linalg.norm(np.asarray(row['point_world_m'])-center) <= region['radius_m']
                               for row in touching)
        declared.append(dict(relation=relation['relation'], target_surface=names[target_side],
                             partner_surface=names[1-target_side], touching_at_reference_pose=bool(touching),
                             touching_points=len(touching), points_in_declared_region=region_count,
                             minimum_contact_distance_m=min((row['signed_distance_m'] for row in matched), default=None),
                             source_basis=relation.get('basis'), region=region))
    native_patches = []
    selection = 'declared' if native_contact_pairs or patches else 'unspecified'
    if use_current_hand_contacts and sides and not native_contact_pairs and not patches:
        from ..retarget.operation_contacts import geometry_roles

        ownership = geometry_roles(model, bindings)
        native_contact_pairs = sorted({(row['other_geom'], row['object_geom']) for row in geometry
            if row['signed_distance_m'] <= 0 and ownership[row['other_geom_id']].get('hand') in sides})
        selection = 'compiled_hand_contacts'
    if native_contact_pairs:
        if patches or not sides:
            raise ValueError('For compiled contact capacity select hand sides and exact current hand/object geometry pairs')
        desired = {tuple(pair) for pair in native_contact_pairs}
        native_patches = [row for row in geometry if (row['other_geom'], row['object_geom']) in desired
                          and row['signed_distance_m'] <= 0.]
        if {(row['other_geom'],row['object_geom']) for row in native_patches} != desired:
            raise ValueError('Some named pairs have no compiled touching patch; use proposed material and force hypotheses')
        patches = [dict(row, actor=row['other_geom'], material_region=row['object_geom'],
                        role='selected_compiled_contact', hand_geom_id=row['other_geom_id'],
                        friction=min(row['friction'][:2])) for row in native_patches]
    constraints, names, patch_bindings, capacity_note = None, [], [], None
    inertial_load = None
    if sides and patches:
        try:
            constraints, names, patch_bindings = _compiled_constraints(model, data, sides, patches)
            qacc = np.gradient(ref['qvel'][list(indices)], clock[list(indices)], axis=0,
                               edge_order=1 if len(indices) == 2 else 2)[local]
            inertial_load = np.empty(model.nv)
            mujoco.mj_mulM(model, data, inertial_load, qacc)
        except ValueError as error:
            capacity_note = str(error)
    if scenarios is None:
        scenarios = [dict(label='hand_alone')]
        if phase_relations is not None and use_current_hand_contacts:
            from ..contact_observation import object_contact_wrenches
            observed = object_contact_wrenches(model, data, body, scope=assembly or scope)
            declared_supports = {(x['target_surface'], x['partner_surface']) for x in declared
                                 if x['relation'] == 'support'}
            supports = {}
            for patch in observed['contacts']:
                pair = model.geom(patch['object_geom_id']).name, patch['other_geom']
                if patch['group'] == 'support' or (pair in declared_supports and patch['group'] == 'other'):
                    wrench = supports.setdefault(patch['other_geom'], np.zeros(6))
                    wrench += patch['wrench_world_com']
            # mj_forward gives a reference-pose hypothesis, distinct from independent integration.
            external = [dict(owner=geom, authority='planned_hypothesis',
                             basis='Fixed or declared scene support in mj_forward at the reference pose.',
                             point_world_m=observed['moment_origin_world_m'],
                             force_world_N=wrench[:3].tolist(), couple_world_Nm=wrench[3:].tolist())
                        for geom, wrench in sorted(supports.items())]
            scenarios.append(dict(label='hand_with_current_scene_support', external_wrenches=external,
                                  basis=('Nominal support contact at the target pose.' if supports else
                                         'No fixed or declared supporting contact was present at this pose.')))
    cases = []
    for case in scenarios:
        if not isinstance(case, dict) or 'label' not in case:
            raise ValueError('scenarios expects a list of labelled objects such as [{"label":"hand_alone"}]. '
                             'Omit scenarios for reference demand. For measured loads use the recorded probe '
                             'or inspect_operation_execution on an independent replay.')
        mass_scale = float(case.get('mass_scale', 1))
        friction_scale = float(case.get('friction_scale', 1))
        if not np.all(np.isfinite([mass_scale, friction_scale])) or mass_scale <= 0 or friction_scale < 0:
            raise ValueError('Use a finite positive mass scale and nonnegative friction scale')
        if (mass_scale != 1 or friction_scale != 1) and not case.get('basis'):
            raise ValueError('Explain the source or model uncertainty motivating this sensitivity case')
        surfaces = [dict(patch, friction=friction_scale * float(patch['friction'])) for patch in patches or []]
        capacity = case.get('actuator_constraints')
        if capacity is not None and not case.get('basis'):
            raise ValueError('Attribute any caller-supplied actuator constraints')
        bounds = case.get('normal_force_limits')
        if bounds is not None and not case.get('basis'):
            raise ValueError('Attribute any caller-supplied force bounds')
        compiled = constraints
        accelerated = bool(case.get('include_hand_inertia')) and compiled is not None and capacity is None
        if accelerated:
            compiled = dict(compiled, hand_bias_minus_passive=
                            compiled['hand_bias_minus_passive'] + inertial_load[compiled['hand_dof_indices']])
        solver = _method('action_wrench')
        capacity_args = dict(actuator_constraints=compiled if capacity is None else capacity)
        external = case.get('external_wrenches', [])
        if assembly:
            net = np.r_[demand['force_world_N'], demand['moment_about_assembly_com_world_Nm']]
            result = solver.analyze_external_demand(net * mass_scale, model.opt.gravity, obj['com_world_m'],
                                                    surfaces, external, bounds, **capacity_args)
        else:
            result = solver.analyze(obj['mass_kg'] * mass_scale, model.opt.gravity, acceleration['value'],
                                    obj['inertia_world_kg_m2'] * mass_scale, obj['angular_velocity_world_rad_s'],
                                    angular['value'], obj['com_world_m'], surfaces, external, bounds, **capacity_args)
        if capacity is None and constraints is not None:
            result['actuator_names'] = names
            result['actuation_scope'] = (
                'Compiled shared bounds and M(q)qacc from the target clock; tracking and contact still require replay.'
                if accelerated else 'Compiled shared bounds at target state and quasistatic hand balance.')
        if native_patches:
            if capacity is not None:
                raise ValueError('Compiled contact capacity uses native rather than caller-ordered actuator constraints')
            if constraints is None and bounds is None:
                result['native_capacity_unavailable'] = capacity_note
            else:
                result['native_capacity'] = _method('native_patch_capacity').solve(
                    [row['point_world_m'] for row in native_patches],
                    [row['normal_on_object_world'] for row in native_patches],
                    [row['contact_frame_world'] for row in native_patches],
                    [np.asarray(row['friction'])*friction_scale for row in native_patches],
                    [row['dimension'] for row in native_patches], obj['com_world_m'],
                    result['required_hand_wrench_world'],
                    cone='pyramidal' if model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL else 'elliptic',
                    actuator_constraints=compiled, normal_force_limits=bounds)
        cases.append(dict(label=case['label'], basis=case.get('basis'), mass_scale=mass_scale,
                          friction_scale=friction_scale, **result))
    return dict(object_id=object_id, source_time_s=float(clock[index]), requested_time_s=time_s,
                **({'multibody_demand': demand} if assembly else {}),
                object=obj, component_body=model.body(body).name,
                gravity_world_m_s2=model.opt.gravity.tolist(), materials=materials,
                current_contact_geometry=geometry, coordinate_frames=frames,
                contact_evidence=dict(selection=selection, declared_target_contacts=declared,
                    candidate_target_surfaces=[model.geom(i).name for i in sorted(contact_capable_geometries(model))
                                               if int(model.geom_bodyid[i]) in obj['body_ids']]
                                              if not patches else [],
                    compiled_pair_count=len({
                    (p['other_geom_id'], p['object_geom_id']) for p in native_patches}),
                    capacity_status=('unresolved' if not patches or capacity_note else 'hypothesis_only'),
                    actual_support='requires_replay',
                    next='Use actual object motion, support partners and force/torque about its COM over the source window.'),
                capacity_note=capacity_note, estimated_hand_patch_bindings=patch_bindings,
                acceleration=acceleration, angular_acceleration=angular, scenarios=cases,
                input_sha256=hashes, evidence_kind='target_load_hypothesis',
                reusable_methods=['action_wrench.analyze_external_demand' if assembly else 'action_wrench.analyze']
                    + (['native_patch_capacity.solve'] if any('native_capacity' in case for case in cases) else []))


def inspect_environment(state, time_s=None, object_ids=None, geometries=None, sides=None, start=0, count=20, snapshot=None):
    """Read compiled scene authority without treating reference FK as an executed state."""
    import mujoco as mj
    from ..retarget.kinematic import contact_capable_geometries
    from ..retarget.operation_contacts import geometry_roles
    from ..retarget.source_bundle import inspection_scene_context
    from ..retarget.hand_model import joint_record

    model, ref, _, hashes = _prepared(state)
    prepared = Path(state['prepared'])
    metadata = {}
    for filename in ('ASSETS.json', 'ASSET_CAPABILITIES.json', 'SUPPORTS.json',
                     'RECONSTRUCTED_BACKGROUND.json', 'BACKGROUND_BINDINGS.json', 'protocol.json'):
        path = prepared / filename
        if path.is_file():
            hashes[str(path)] = digest(path)
            metadata[filename] = json.loads(path.read_text())
    bindings, scene = inspection_scene_context(prepared)
    by_id = {str(row['object_id']): row for row in bindings if 'body_id' in row}
    if object_ids is not None and (not isinstance(object_ids, list) or any(oid not in by_id for oid in object_ids)):
        raise ValueError(f'Choose compiled object IDs from {sorted(by_id)}')
    from .native_initial_boundary import load_compiled_state, equality_evidence
    archive = prepared/'INITIALIZATION.npz'
    clock = ref['time_s']
    if snapshot is not None and time_s is not None:
        raise ValueError('Choose either a complete initial snapshot or a time on the source reference clock.')
    if archive.is_file():
        hashes[str(archive)] = digest(archive)
        data = load_compiled_state(model, archive, snapshot or 'episode_initial_state')
    elif snapshot is not None or model.neq:
        raise ValueError('This compiled scene has no saved complete initialization for the requested constraint check.')
    else:
        data = mj.MjData(model)
    if snapshot is None:
        time_s = float(clock[0]) if time_s is None else time_s
        if not clock[0] <= time_s <= clock[-1]:
            raise ValueError('Use an instant on the current source clock')
        data.qpos[:] = _reference_pose(model, ref, time_s, np.zeros(model.nv))
        mj.mj_fwdPosition(model, data)
    owners = geometry_roles(model, bindings)
    names = {row['geom']: gid for gid, row in owners.items() if row['geom']}
    if geometries is not None and (not isinstance(geometries, list) or any(name not in names for name in geometries)):
        raise ValueError('Use exact compiled geometry names. Omit geometries to page the available names.')
    ids = [names[name] for name in dict.fromkeys(geometries)] if geometries is not None else list(owners)
    if not 0 <= start <= len(ids) or not 1 <= count <= 50:
        raise ValueError('Page up to 50 compiled geometries at a time')
    enabled = contact_capable_geometries(model)
    views = []
    for geom in ids[start:start+count]:
        kind = mj.mjtGeom(int(model.geom_type[geom]))
        rotation = data.geom_xmat[geom].reshape(3, 3)
        material = int(model.geom_matid[geom])
        views.append(dict(owners[geom], type=kind.name, contact_capable=geom in enabled,
            contype=int(model.geom_contype[geom]), conaffinity=int(model.geom_conaffinity[geom]),
            friction=model.geom_friction[geom].tolist(), contact_dimension=int(model.geom_condim[geom]),
            position_world_m=data.geom_xpos[geom].tolist(), axes_world=rotation.tolist(),
            geometry_size_m=model.geom_size[geom].tolist(), rgba=model.geom_rgba[geom].tolist(),
            visual_material=model.material(material).name if material >= 0 else None,
            **(dict(plane_normal_world=rotation[:, 2].tolist()) if kind == mj.mjtGeom.mjGEOM_PLANE else {})))
    objects = {}
    for oid in dict.fromkeys(object_ids or []):
        row = by_id[oid]
        root = int(row['body_id'])
        body_ids = [b for b in range(1, model.nbody) if _under(model, b, root)]
        joints = [joint_record(model, j) for j, b in enumerate(model.jnt_bodyid) if int(b) in body_ids]
        try:
            component = rigid_component(model, data, root)
            physical = {key: component[key] for key in ('mass_kg', 'com_world_m', 'inertia_world_kg_m2', 'authority', 'load_scope')}
        except ValueError as error:
            physical = dict(component_status=str(error), bodies=[
                dict(name=model.body(b).name, mass_kg=float(model.body_mass[b]),
                     com_world_m=data.xipos[b].tolist(),
                     inertia_principal_kg_m2=model.body_inertia[b].tolist()) for b in body_ids])
        asset = metadata.get('ASSETS.json', {}).get(oid, {})
        objects[oid] = dict(binding=row, physical=physical, joints=joints,
                            geometries=[v['geom'] for v in owners.values() if str(v['object_id']) == oid],
                            asset_source_sha256=asset.get('source_sha256'),
                            collision_mesh_sha256=sorted(asset.get('collision_sha256', {}).values()))
    wanted = set(ids[start:start+count])
    pairs = [dict(geometries=[owners[int(model.pair_geom1[i])]['geom'], owners[int(model.pair_geom2[i])]['geom']],
                  friction=model.pair_friction[i].tolist(), dimension=int(model.pair_dim[i]))
             for i in range(model.npair)
             if int(model.pair_geom1[i]) in wanted or int(model.pair_geom2[i]) in wanted]
    return dict(evidence_kind='target_compiled_environment', source_time_s=time_s,
                state_basis='complete_saved_integration_state' if snapshot else 'reference_pose',
                integration_snapshot=snapshot, simulation_time_s=float(data.time) if snapshot else None,
                equality_constraints=equality_evidence(model,data),
                tracked_ids=scene['tracked_reference_objects'],
                scene_instances=[{key: row.get(key) for key in ('object_id', 'body_name', 'body_kind', 'scene_geometry_role',
                                  'mesh_sha256', 'parameter_status')} for row in scene['estimated_environment_objects']],
                objects=objects, geometries=views, total_geometries=len(ids),
                next_start=start+count if start+count < len(ids) else None,
                explicit_contact_pairs=pairs, hands={side: inventory(model, side) for side in sides or []},
                gravity_world_m_s2=model.opt.gravity.tolist(), solver_timestep_s=float(model.opt.timestep),
                friction_cone=mj.mjtCone(int(model.opt.cone)).name,
                compiled_camera_names=[model.camera(i).name for i in range(model.ncam)],
                compiled_light_names=[model.light(i).name for i in range(model.nlight)],
                available_metadata=list(metadata), input_sha256=hashes,
                scope='Compiled properties plus poses from the current FK reference. Per-geom friction is not '
                      'the realized combined coefficient. Use actual replay for contact, load and object motion.')


def _path_contacts(model, data, relevant_mask, names, time, first, worst):
    # Preserve native contact order so an equal-distance tie retains the exact
    # first record. Avoid constructing Python records that cannot win.
    contacts = data.contact
    geometries = contacts.geom
    distances = contacts.dist
    relevant = (geometries >= 0) & relevant_mask[np.maximum(0, geometries)]
    selected = np.flatnonzero(relevant.any(axis=1) & ~(distances > 0))
    if not len(selected):
        return
    pairs = np.sort(geometries[selected], axis=1)
    for index, geom_pair in zip(selected, pairs):
        pair = tuple(map(int,geom_pair))
        distance = float(distances[index])
        current = worst.get(pair)
        if current is not None and not distance < current['signed_distance_m']:
            continue
        row = dict(time_s=time, geoms=[names[g] if g >= 0 else str(g) for g in pair],
                   signed_distance_m=distance, point_world_m=contacts.pos[index].tolist())
        if current is None:
            first[pair] = row
        worst[pair] = row


def _cross_digit_path_witnesses(hands, first, worst, parent_first=None, parent_worst=None):
    anatomy = {surface['geometry_id']: dict(hand=side, actor=actor, link=surface['link'])
               for side, hand in hands.items() for actor, values in hand['actors'].items()
               for surface in values['surfaces']}
    rows = []
    for pair in sorted(set(worst) | set(parent_worst or ())):
        a, b = map(anatomy.get, pair)
        if not a or not b or a['hand'] != b['hand'] or a['actor'] == b['actor']:
            continue
        candidate = dict(first=first[pair], worst=worst[pair]) if pair in worst else None
        row = dict(anatomy=[a, b], candidate=candidate)
        if parent_worst is not None:
            previous = dict(first=parent_first[pair], worst=parent_worst[pair]) if pair in parent_worst else None
            # Absence means no enabled non-positive contact was sampled for the pair.
            new_gap = candidate['worst']['signed_distance_m'] if candidate else 0.
            old_gap = previous['worst']['signed_distance_m'] if previous else 0.
            row.update(parent=previous, additional_penetration_m=old_gap-new_gap)
        rows.append(row)
    return sorted(rows, key=lambda row: (-(row.get('additional_penetration_m', 0.)),
        row['candidate']['worst']['signed_distance_m'] if row['candidate'] else 0.))


class _PathNearbyGeometry:
    """Find optional direct-distance candidates without a geom Cartesian product."""

    def __init__(self, model, relevant, target, hand_geoms, declared, limit, adaptive):
        from collections import defaultdict
        from mujoco import mjtGeom
        from scipy.spatial import cKDTree
        from ..retarget.kinematic import contact_capable_geometries

        collision = np.array(sorted(contact_capable_geometries(model)), dtype=int)
        self.dense = adaptive and len(collision) * len(relevant) > 1_000_000
        self.anchors = np.array(sorted(hand_geoms if self.dense else relevant), dtype=int)
        self.excluded_by_body = model.geom_bodyid
        self.hand = np.isin(np.arange(model.ngeom), list(hand_geoms))
        self.target = np.isin(np.arange(model.ngeom), list(target))
        self.anchor_mask = np.isin(np.arange(model.ngeom), self.anchors)
        self.declared = set(declared)
        self.limit = limit
        self.radii = model.geom_rbound
        is_plane = model.geom_type == mjtGeom.mjGEOM_PLANE
        self.planes = collision[is_plane[collision]]
        self.plane_anchors = set(self.anchors[is_plane[self.anchors]])
        finite = collision[~is_plane[collision]]
        # Collision geom transforms are fixed within their own rigid body.
        levels = np.frexp(np.maximum(self.radii[finite], np.finfo(float).tiny))[1]
        parts = defaultdict(list)
        for g, level in zip(finite, levels):
            parts[(int(model.geom_bodyid[g]), int(level))].append(g)
        centers, bodies, extents, groups = [], [], [], []
        for (body, _), items in parts.items():
            ids = np.asarray(items, dtype=int)
            points = model.geom_pos[ids]
            center = .5 * (points.min(axis=0) + points.max(axis=0))
            radius = float(self.radii[ids].max())
            centers.append(center)
            bodies.append(body)
            extents.append(float(np.linalg.norm(points-center, axis=1).max())+radius)
            groups.append((ids, cKDTree(points), radius))
        self.centers = np.asarray(centers).reshape(-1,3)
        self.bodies = np.asarray(bodies, dtype=int)
        self.extents = np.asarray(extents)
        self.groups = groups
        self.mode = ('all_selected_hand_pairs' if self.dense else 'all_selected_hand_and_object_pairs')

    def pairs(self, data):
        positions = data.geom_xpos
        rotation = data.xmat[self.bodies].reshape(-1, 3, 3)
        body_positions = data.xpos[self.bodies]
        centers = np.einsum('ijk,ik->ij', rotation, self.centers) + body_positions
        # The spatial tests are only an acceleration. The final exact world
        # sphere and MuJoCo distance checks below decide every returned witness.
        pad = 32*np.finfo(float).eps * max(1., float(np.abs(positions).max(initial=0.)))
        for g1 in self.anchors:
            radius = self.radii[g1] + self.limit
            offset = positions[g1] - body_positions
            if g1 in self.plane_anchors:
                possible = range(len(self.groups))
            else:
                possible = np.flatnonzero(np.linalg.norm(centers-positions[g1],axis=1)
                                          <= self.extents + radius + pad)
            for index in possible:
                ids, tree, largest = self.groups[index]
                if g1 not in self.plane_anchors:
                    local = offset[index] @ rotation[index]
                    ids = ids[tree.query_ball_point(local, radius+largest+pad)]
                    distances = np.linalg.norm(positions[ids] - positions[g1], axis=1)
                    ids = ids[distances <= (self.radii[g1] + self.radii[ids]) + self.limit]
                yield from self._allowed(g1, ids)
            yield from self._allowed(g1, self.planes)

    def _allowed(self, g1, ids):
        ids = ids[self.excluded_by_body[ids] != self.excluded_by_body[g1]]
        if self.hand[g1]:
            ids = ids[~self.hand[ids]]
        if self.target[g1]:
            ids = ids[~self.target[ids]]
        if not self.dense:
            ids = ids[~((ids < g1) & self.anchor_mask[ids])]
        for g2 in ids:
            pair = (int(min(g1, g2)), int(max(g1, g2)))
            if pair not in self.declared:
                yield pair


def _path_times(clock, window_s):
    start, end = clock[[0, -1]] if window_s is None else window_s
    if not clock[0] <= start <= end <= clock[-1]:
        raise ValueError('Select an ordered path window inside the current reference clock')
    times = sorted(set(clock[(clock >= start) & (clock <= end)]).union((start, end)))
    if len(times) > 1:
        times = [float(t) for lo, hi in zip(times,times[1:])
                 for t in np.linspace(lo,hi,int(np.ceil((hi-lo)/.01))+1)[:-1]]+[float(end)]
    return float(start), float(end), times


def inspect_nearby_geometry(state, sides, object_id, window_s, scope, clearance_pairs=None):
    """Exact optional geometry-only observations on a case-bound pose window."""
    import mujoco

    if not sides or not all(side in ('left','right') for side in sides):
        raise ValueError('Select active hand sides for the claimed object relation')
    model, ref, bindings, hashes = _prepared(state)
    start, end, times = _path_times(ref['time_s'],window_s)
    body = _body(bindings,object_id)
    target = {g for g in range(model.ngeom) if _under(model,int(model.geom_bodyid[g]),body)}
    hand = set().union(*(_surfaces(inventory(model,side)) for side in sides))
    limit = .03
    declared = set()
    for a,b in clearance_pairs or []:
        numbers = tuple(sorted(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name) for name in (a,b)))
        if numbers[0]<0 or numbers[0]==numbers[1] or not (target|hand).intersection(numbers):
            raise ValueError('Use distinct model geometry names involving the selected hand or object')
        declared.add(numbers)
    if scope not in ('hand_to_object','all_selected_pairs'):
        raise ValueError('Choose hand_to_object or all_selected_pairs')
    # The hand-only scope uses the same geometric query and explicitly keeps
    # only sides on the selected instance. Dense automatic diagnostics use
    # broader hand/environment scope; this request is deliberately sharper.
    search = _PathNearbyGeometry(model, hand if scope=='hand_to_object' else target|hand,
                                  target, hand, declared, limit, False)
    data = mujoco.MjData(model)
    delta = np.zeros(model.nv)
    segment = np.zeros(6)
    near = {}
    named = {}
    for time in times:
        data.qpos[:] = _reference_pose(model,ref,time,delta)
        mujoco.mj_kinematics(model,data)
        mujoco.mj_comPos(model,data)
        for pair in search.pairs(data):
            if scope=='hand_to_object' and not target.intersection(pair):
                continue
            _remember_geometry_distance(model,data,pair,time,limit,segment,near)
        for pair in declared:
            _remember_geometry_distance(model,data,pair,time,limit,segment,named)
    return dict(interval_s=[start,end],samples=len(times),scope=scope,object_id=object_id,
                named_clearance=[dict(geoms=[model.geom(g).name for g in pair], minimum_witness=named.get(pair))
                                 for pair in sorted(declared)],
                input_sha256=hashes,rows=_nearby_rows(model,near),
                evidence_kind='direct_compiled_geometry_distance_at_selected_reference_poses')


def _remember_geometry_distance(model, data, pair, time, limit, segment, rows):
    import mujoco

    distance = float(mujoco.mj_geomDistance(model,data,*pair,limit,segment))
    if distance < limit and (pair not in rows or distance < rows[pair]['signed_distance_m']):
        rows[pair] = dict(time_s=time,signed_distance_m=distance,
                          closest_points_world_m=segment.reshape(2,3).tolist())


def _nearby_rows(model, rows):
    return [dict(geoms=[model.geom(g).name or str(g) for g in pair],**row)
            for pair,row in sorted(rows.items(),key=lambda item:(item[1]['signed_distance_m'],item[0]))]


def inspect_path(state, sides, object_id=None, window_s=None, clearance_pairs=None,
                 clearance_limit_m=.03, nearby=False, *, comparison_state=None, _inputs=None, _spatial=None, _parent_inputs=None):
    """Check sampled native limits and first/worst contacts through a proposal."""
    import mujoco

    model, ref, bindings, original_hashes = _prepared(state) if _inputs is None else _inputs
    hashes = original_hashes.copy()
    hands = {side: inventory(model, side) for side in sides}
    if not hands:
        raise ValueError('Select at least one relevant hand side')
    clock = ref['time_s']
    start, end, times = _path_times(clock,window_s)
    body = _body(bindings, object_id) if object_id is not None else None
    target = {i for i in range(model.ngeom) if body is not None and _under(model, int(model.geom_bodyid[i]), body)}
    hand_geoms = set().union(*(_surfaces(hand) for hand in hands.values()))
    relevant = target | hand_geoms
    joints = {row['id']: row for hand in hands.values() for row in (
        hand['wrist_coordinates'] + [j for actor in hand['actors'].values() for j in actor['joints']])}
    data = mujoco.MjData(model)
    names = [model.geom(g).name or str(g) for g in range(model.ngeom)]
    relevant_mask = np.zeros(model.ngeom, dtype=bool)
    relevant_mask[list(relevant)] = True
    hand_mask = np.zeros(model.ngeom,dtype=bool)
    hand_mask[list(hand_geoms)] = True
    first, worst, minimum = {}, {}, {}
    parent_first = parent_worst = None
    parent_ref = parent_data = None
    if comparison_state is not None:
        parent_path = Path(comparison_state['prepared'])
        parent_hashes = (_parent_inputs[3] if _parent_inputs is not None else
                         {str(parent_path/name): digest(parent_path/name) for name in PREPARED_NAMES})
        state_path = Path(state['prepared'])
        if parent_hashes[str(parent_path/'model.mjb')] != hashes[str(state_path/'model.mjb')]:
            raise ValueError('Compare digit contacts on the same compiled native model')
        hashes.update(parent_hashes)
        if _parent_inputs is None:
            with np.load(parent_path/'reference.npz', allow_pickle=False) as archive:
                parent_ref = {name: archive[name] for name in ('time_s', 'qpos')}
        else:
            parent_ref = _parent_inputs[1]
        if not np.array_equal(parent_ref['time_s'], clock):
            raise ValueError('Compare digit contacts on the same native reference clock')
        parent_first, parent_worst = {}, {}
        if np.array_equal(parent_ref['qpos'], ref['qpos']):
            parent_ref = None
            parent_first, parent_worst = first, worst
        else:
            parent_data = mujoco.MjData(model)
    declared = {}
    if not np.isfinite(clearance_limit_m) or clearance_limit_m <= 0:
        raise ValueError('Use a finite positive clearance search distance')
    for a, b in clearance_pairs or []:
        if a == b:
            raise ValueError('A clearance witness requires two distinct compiled geometries')
        g1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, a)
        g2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b)
        if min(g1, g2) < 0 or not relevant.intersection((g1, g2)):
            raise ValueError('Name compiled geometry pairs involving the selected hand or object')
        declared[tuple(sorted((g1, g2)))] = None
    segment = np.zeros(6)
    nearby_geometry = None
    if nearby:
        key = (frozenset(target), frozenset(hand_geoms), tuple(sorted(declared)), clearance_limit_m, nearby)
        nearby_geometry = _spatial.get(key) if _spatial is not None else None
        if nearby_geometry is None:
            nearby_geometry = _PathNearbyGeometry(model, relevant, target, hand_geoms, declared,
                                                  clearance_limit_m, nearby == 'adaptive_interaction')
            if _spatial is not None:
                _spatial[key] = nearby_geometry
    near = {}
    delta = np.zeros(model.nv)
    for time in times:
        pose = _reference_pose(model, ref, time, delta)
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        if parent_data is not None:
            parent_data.qpos[:] = _reference_pose(model, parent_ref, time, delta)
            mujoco.mj_fwdPosition(model, parent_data)
            _path_contacts(model, parent_data, hand_mask, names, time, parent_first, parent_worst)
        for record in joints.values():
            bounds = record['position_range']
            if bounds is None:
                continue
            value = float(pose[record['qpos_adr']])
            margin = min(value - bounds[0], bounds[1] - value)
            name = record['name']
            if name not in minimum or margin < minimum[name]['margin']:
                minimum[name] = dict(margin=margin, value=value, range=bounds,
                                     unit=record['position_unit'], time_s=time)
        _path_contacts(model, data, relevant_mask, names, time, first, worst)
        for pair, record in declared.items():
            distance = float(mujoco.mj_geomDistance(model, data, *pair, clearance_limit_m, segment))
            if distance < clearance_limit_m and (record is None or distance < record['signed_distance_m']):
                declared[pair] = dict(time_s=time, signed_distance_m=distance,
                                      closest_points_world_m=segment.reshape(2, 3).tolist())
        if nearby_geometry is not None:
            for pair in nearby_geometry.pairs(data):
                _remember_geometry_distance(model,data,pair,time,clearance_limit_m,segment,near)
    return dict(object_id=object_id, interval_s=[float(start), float(end)], samples=len(times),
        joint_margins=minimum, joint_limits_violated=[key for key, row in minimum.items() if row['margin'] < -1e-8],
        contacts=[dict(first=first[pair], worst=row) for pair, row in sorted(worst.items())],
        same_hand_cross_digit_contacts=_cross_digit_path_witnesses(hands, first, worst, parent_first, parent_worst),
        clearance_checks=[dict(geoms=[model.geom(g).name for g in pair], minimum_witness=row,
                               search_distance_m=clearance_limit_m) for pair, row in declared.items()],
        nearby_geometry=_nearby_rows(model,near) if nearby_geometry is not None else None,
        nearby_geometry_scope=(nearby_geometry.mode if nearby_geometry else 'disabled'),
        selected_hand_collision_geoms=len(hand_geoms), input_sha256=hashes,
        evidence_kind='sampled_kinematic_limits_and_enabled_contacts',
        scope='Sampled enabled contacts plus optional direct geometry distances, independent of collision masks. No witness can also mean a pair is unsupported by the distance routine; confirm using geometry and views.')


def inspect_execution(state, object_id, side, window_s, component_joint=None, *,
                      compare_hand_object_geometry=False):
    """Measure an actual replay window, pairing targets and controls by source time."""
    reader = execution_window_reader(state)
    return reader(object_id, side, window_s, component_joint, compare_hand_object_geometry=compare_hand_object_geometry)


def execution_window_reader(state):
    """Share signed replay arrays across hand and phase measurements in one trial."""
    from .perception import _file_identity
    folder = Path(state['execution'])
    prepared = Path(state['prepared'])
    inputs = list(dict.fromkeys([prepared / n for n in PREPARED_NAMES] + [folder / n for n in REPLAY_NAMES]))
    identities = {path: _file_identity(path) for path in inputs}
    model, ref, bindings, hashes = _prepared(state)
    files = [folder / name for name in REPLAY_NAMES]
    contact_path = folder / 'CONTACTS.json'
    hashes.update({str(path): digest(path) for path in files if path != contact_path})
    receipt = json.loads(files[1].read_text())
    from .native_dynamics import verify_replay_pair
    verify_replay_pair(state['prepared'], folder, hashes=hashes,
                       reference_version=state.get('reference_version'))
    from ..retarget.contact_evidence import ReplayContacts
    contacts = ReplayContacts(contact_path, receipt['input_sha256'].get('CONTACTS.json'))
    hashes.update(contacts.bindings)
    with np.load(files[0], allow_pickle=False) as archive:
        clock = archive['reference_source_time_s']
        qpos, controls = archive['qpos'], archive['ctrl']
    contacts.validate_clock(clock)
    if (not len(clock) == len(qpos) == len(controls)
            or np.any(np.diff(clock) < 0)):
        raise ValueError('Replay state, command and contact clocks differ')
    def measure(object_id, side, window_s, component_joint=None, *, compare_hand_object_geometry=False):
        def verify_inputs():
            if any(_file_identity(path) != identity for path, identity in identities.items()):
                raise ValueError('Signed replay inputs changed during the operation measurements')
            contacts.verify()

        verify_inputs()
        result = _measure_execution_window(model, ref, bindings, hashes, contacts, clock, qpos, controls,
                                           object_id, side, window_s, component_joint, compare_hand_object_geometry)
        verify_inputs()
        return result
    return measure


def _measure_execution_window(model, ref, bindings, hashes, contacts, clock, qpos, controls,
                              object_id, side, window_s, component_joint, compare_hand_object_geometry):
    import mujoco
    from scipy.spatial.transform import Rotation
    from ..contact_observation import contact_groups, read_contact_row

    start, stop = window_s
    indices = np.flatnonzero((clock >= start - 1e-8) & (clock <= stop + 1e-8))
    if not len(indices) or not ref['time_s'][0] <= start <= stop <= ref['time_s'][-1]:
        raise ValueError('Choose a window with real samples on the original clock')
    body = _body(bindings, object_id)
    component = None
    joint_feedback = None
    if component_joint is not None:
        from agent_retarget.retarget.hand_model import joint_record
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, component_joint)
        if joint_id >= 0:
            joint_body = int(model.jnt_bodyid[joint_id])
            value = joint_record(model, joint_id)
            if value['scalar'] and _under(model, joint_body, body):
                component = value
            else:
                joint_feedback = dict(status='not_a_scalar_joint_of_this_object', compiled_body=model.body(joint_body).name,
                    owner_object_ids=[row['object_id'] for row in bindings if _under(model, joint_body, int(row['body_id']))])
        else:
            joint_feedback = dict(status='joint_not_in_compiled_model')
        if joint_feedback is not None:
            joint_feedback['next'] = 'Keep the valid object measurements. Measure the relative motion of separately bound bodies, or ask for the joint on its actual owner.'
    hand = inventory(model, side)
    actors_by_id = {row['geometry_id']: actor + '/' + row['link']
                    for actor, group in hand['actors'].items() for row in group['surfaces']}
    actors_by_id.update({i: 'palm' for i in hand['palm_surfaces']})
    load_scope = RigidLoadScope(model, body)
    geom_groups = contact_groups(model)
    actuators = sorted({a['id'] for joint in (
        hand['wrist_coordinates'] + [j for actor in hand['actors'].values() for j in actor['joints']])
        for a in joint['actuators'] if a['control_limited']})
    up = -model.opt.gravity / max(float(np.linalg.norm(model.opt.gravity)), 1e-12)
    data = mujoco.MjData(model)
    delta = np.zeros(model.nv)
    comparison_gaps = {}
    pairs = []
    if compare_hand_object_geometry:
        from ..retarget.kinematic import collision_enabled_pairs

        binding = next(row for row in bindings if row['object_id'] == object_id)
        if binding['kind'] != 'free_component':
            raise ValueError('Geometry attribution requires a rigid object with an independent free joint.')
        address = binding['qpos_address']
        object_columns = slice(address, address + 7)
        collision_geoms = [i for i in range(model.ngeom) if _under(model, int(model.geom_bodyid[i]), body)]
        pairs = collision_enabled_pairs(model, list(actors_by_id), collision_geoms)
        if not pairs:
            raise ValueError('The current acting hand and object have no compiled collision-enabled geometry pair.')

    def measure_gap(q, time):
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        gap, geoms = min((float(mujoco.mj_geomDistance(model, data, a, b, 1., None)), (a, b))
                         for a, b in pairs)
        return dict(gap_m=gap, source_time_s=time, geometry_names=[model.geom(i).name for i in geoms])

    def pose(q):
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        palm_id = hand['palm_site']
        if palm_id >= 0:
            palm, rotation = data.site_xpos[palm_id], data.site_xmat[palm_id].reshape(3, 3)
        else:
            palm, rotation = data.xpos[hand['palm_body']], data.xmat[hand['palm_body']].reshape(3, 3)
        point = data.xpos[body]
        return (palm.copy(), rotation.copy(), point.copy(), rotation.T @ (point - palm),
                rotation.T @ data.xmat[body].reshape(3, 3), data.xmat[body].reshape(3,3).copy())

    rows = []
    paired = None
    palm_offsets = []
    witnessed = contacts.rows(int(indices[0]), int(indices[-1]))
    for i, frame_contacts in zip(indices, witnessed, strict=True):
        actual = pose(qpos[i])
        target_time = float(np.clip(clock[i], ref['time_s'][0], ref['time_s'][-1]))
        target_qpos = _reference_pose(model, ref, target_time, delta)
        target = pose(target_qpos)
        if pairs:
            with_actual_object = target_qpos.copy()
            with_actual_object[object_columns] = qpos[i, object_columns]
            measurements = dict(reference_hand_and_object=measure_gap(target_qpos, target_time),
                reference_hand_with_actual_object=measure_gap(with_actual_object, target_time),
                actual_hand_and_object=measure_gap(qpos[i], target_time))
            probe = 'reference_hand_with_actual_object'
            if paired is None or measurements[probe]['gap_m'] < paired[probe]['gap_m']:
                paired = measurements
            for label, gap in measurements.items():
                if label not in comparison_gaps or gap['gap_m'] < comparison_gaps[label]['gap_m']:
                    comparison_gaps[label] = gap
        palm_offsets.append(actual[0] - target[0])
        saved = frame_contacts.get(object_id)
        patches, coverage = read_contact_row(model, saved, load_scope, geom_groups)
        acting, environment, other, opposite_hand, mobile = np.zeros((5, 6))
        contact_geoms, actor_wrenches = set(), {}
        if patches is not None:
            for patch in patches:
                geom = patch['other_geom']
                actor = actors_by_id.get(patch['other_geom_id'])
                group = patch['group']
                if actor or group.startswith(side + '_'):
                    actor = actor or 'unmapped_hand_surface'
                    acting += patch['wrench_world_com']
                    contact_geoms.add(geom or str(patch['other_geom_id']))
                    actor_wrenches.setdefault(actor, np.zeros(6))[:] += patch['wrench_world_com']
                elif group == 'support':
                    environment += patch['wrench_world_com']
                else:
                    other += patch['wrench_world_com']
                    if group.startswith(('left_', 'right_')):
                        opposite_hand += patch['wrench_world_com']
                    else:
                        mobile += patch['wrench_world_com']
        control = controls[i, actuators]
        limits = model.actuator_ctrlrange[actuators]
        bound = [model.actuator(a).name for a, hit in zip(actuators, np.any(
            np.isclose(control[:, None], limits, rtol=0, atol=1e-8), axis=1)) if hit]
        rows.append(dict(time_s=float(clock[i]), target_time_s=target_time,
            palm_tracking_error_m=float(np.linalg.norm(palm_offsets[-1])),
            actual_minus_target_palm_world_m=palm_offsets[-1].tolist(),
            object_position_error_m=float(np.linalg.norm(actual[2] - target[2])),
            object_orientation_error_rad=float(Rotation.from_matrix(actual[5] @ target[5].T).magnitude()),
            object_origin_height_m=float(actual[2] @ up), object_in_palm_m=actual[3],
            object_in_palm_rotation=actual[4],
            in_hand_position_error_m=float(np.linalg.norm(actual[3] - target[3])),
            in_hand_orientation_error_rad=float(Rotation.from_matrix(actual[4] @ target[4].T).magnitude()),
            palm_orientation_tracking_error_rad=float(Rotation.from_matrix(actual[1] @ target[1].T).magnitude()),
            contact_coverage=coverage,
            moment_origin_world_m=saved.get('moment_origin_world_m') if saved else None,
            other_hand_wrench_world_about_com=opposite_hand if patches is not None else None,
            other_partner_wrench_world_about_com=mobile if patches is not None else None,
            acting_hand_wrench_world_about_com=acting if patches is not None else None,
            environment_wrench_world_about_com=environment if patches is not None else None,
            other_wrench_world_about_com=other if patches is not None else None,
            acting_hand_upward_N=float(acting[:3] @ up) if patches is not None else None,
            environment_upward_N=float(environment[:3] @ up) if patches is not None else None,
            acting_contact_geoms=sorted(contact_geoms) if patches is not None else None,
            acting_actor_wrenches_world_about_com=actor_wrenches if patches is not None else None,
            functional_joint_position=float(qpos[i, component['qpos_adr']]) if component else None,
            commands_at_control_limit=bound))
    peak = max(range(len(rows)), key=lambda i: rows[i]['palm_tracking_error_m'])
    palm_tracking_peak = dict(side=side, source_time_s=rows[peak]['time_s'],
        error_m=rows[peak]['palm_tracking_error_m'], actual_minus_target_world_m=palm_offsets[peak].tolist())
    measured = dict(
        peak_palm_tracking_error_m=palm_tracking_peak['error_m'],
        peak_palm_orientation_tracking_error_rad=max(row['palm_orientation_tracking_error_rad'] for row in rows),
        peak_object_position_error_m=max(row['object_position_error_m'] for row in rows),
        terminal_object_position_error_m=rows[-1]['object_position_error_m'],
        peak_object_orientation_error_rad=max(row['object_orientation_error_rad'] for row in rows),
        terminal_object_orientation_error_rad=rows[-1]['object_orientation_error_rad'],
        peak_in_hand_position_error_m=max(row['in_hand_position_error_m'] for row in rows),
        peak_in_hand_orientation_error_rad=max(row['in_hand_orientation_error_rad'] for row in rows),
        peak_actual_in_hand_displacement_m=max(float(np.linalg.norm(row['object_in_palm_m'] -
            rows[0]['object_in_palm_m'])) for row in rows),
        object_origin_height_change_m=rows[-1]['object_origin_height_m'] - rows[0]['object_origin_height_m'],
        commands_at_limit_samples=sum(bool(row['commands_at_control_limit']) for row in rows))
    if all(row['acting_hand_upward_N'] is not None for row in rows):
        longest=0.; gap_start=None
        for row in rows:
            loaded=np.linalg.norm(row['acting_hand_wrench_world_about_com'][:3])>1e-9
            if not loaded:
                if gap_start is None: gap_start=row['time_s']
                longest=max(longest,row['time_s']-gap_start)
            elif gap_start is not None:
                longest=max(longest,row['time_s']-gap_start);gap_start=None
        measured.update(longest_acting_load_gap_s=longest,
            min_acting_hand_upward_N=min(row['acting_hand_upward_N'] for row in rows),
            mean_acting_hand_upward_N=float(np.mean([row['acting_hand_upward_N'] for row in rows])),
            mean_environment_upward_N=float(np.mean([row['environment_upward_N'] for row in rows])),
            samples_without_acting_contact=sum(not row['acting_contact_geoms'] for row in rows))
    if component:
        positions = [row['functional_joint_position'] for row in rows]
        measured.update(functional_joint_signed_travel=positions[-1] - positions[0],
                        functional_joint_excursion=max(positions) - min(positions))
    result = dict(object_id=object_id, side=side, interval_s=list(window_s), samples=len(rows), rows=rows,
                component_joint=component_joint, functional_joint_unit=component['position_unit'] if component else None,
                load_scope=load_scope.describe(),
                contact_coverage=sorted({row['contact_coverage'] for row in rows}),
                measurements=measured, palm_tracking_peak=palm_tracking_peak,
                input_sha256=hashes, evidence_kind='actual_independent_replay')
    if joint_feedback:
        result['functional_joint_feedback'] = joint_feedback
    if comparison_gaps:
        result['minimum_geometry_gaps'] = comparison_gaps
        result['same_time_geometry_gaps'] = paired
        result['geometry_attribution'] = ('Exact pose geometry on the source clock. The cross-pose comparison '
                                          'is hypothetical. Use actual contact wrenches to establish support.')
    return result


def compare_measurements(before, after, checks):
    """Compare like-for-like named measurements without promoting a verdict."""
    rows = []
    for check in checks:
        field = check['field']
        old, new = before.get(field), after.get(field)
        direction = check['direction']
        amount = float(check.get('amount', 0))
        if not check.get('basis') or not np.isfinite(amount) or amount < 0:
            raise ValueError('A prediction needs a measurement basis and finite nonnegative amount')
        if direction not in ('increase', 'decrease', 'preserve'):
            raise ValueError('Choose increase, decrease or preserve')
        row = dict(field=field, before=old, after=new, finding='uncertain', basis=check['basis'])
        if old is not None and new is not None:
            change = float(new) - float(old)
            if not np.isfinite(change):
                raise ValueError('Compare finite, like-for-like measurements')
            if direction == 'preserve':
                supported = abs(change) <= amount
            else:
                progress = change if direction == 'increase' else -change
                supported = progress > 0 and progress >= amount
            row.update(delta=change, finding='supported' if supported else 'contradicted')
        rows.append(row)
    return rows


def read_evidence(output, ident):
    from .operation_task import digest as identity

    if not isinstance(ident, str) or len(ident) != 64 or any(c not in 'abcdef0123456789' for c in ident):
        raise ValueError('Use an exact returned evidence_id')
    row = json.loads((Path(output) / f'{ident}.json').read_text())
    if identity(row) != ident:
        raise ValueError('Evidence or its bound inputs changed')
    if row.get('report_kind') == 'object_operation_response':
        from .object_operation_response import verify_response_inputs
        verify_response_inputs(row)
    elif any(digest(p) != h for p, h in row['input_sha256'].items()):
        raise ValueError('Evidence or its bound inputs changed')
    return row


def calculation_tools(current, output, *, baseline=None, replay_only=False, prepare_current=None,
                      event_windows=None, execution_provider=None, parent_provider=None, parent_execution_provider=None):
    """Bind reports to host-selected current files and retain their evidence."""
    cached_loads = {}
    from .object_operation_response import inspect_object_response, object_response_reader, verify_response_inputs
    object_readers = {}

    def reply(result, ident):
        value = {key: row for key, row in result.items() if key != 'rows'}
        if 'rows' in result:
            rows = result['rows']
            sample = np.linspace(0, len(rows) - 1, min(9, len(rows)), dtype=int)
            value['representative_rows'] = [rows[i] for i in sample]
            if result.get('report_kind') == 'object_operation_response':
                value['representative_rows'] = [
                    dict(row, force_partners={actor:dict(item,
                        material_contacts=sorted(item['material_contacts'],
                            key=lambda p:-p['normal_force_N'])[:2])
                        for actor,item in row['force_partners'].items()})
                    for row in value['representative_rows']]
        return dict(value, evidence_id=ident)

    def bind(result, query, state, provider):
        hashes = result['input_sha256']
        if result.get('report_kind') == 'object_operation_response':
            verify_response_inputs(result)
            changed = False
        else:
            changed = any(digest(path) != sha for path, sha in hashes.items())
        if changed or provider() != state:
            raise ValueError('Current inputs changed during measurement; repeat on the new version')
        result = _plain(dict(result, event_id=query['event_id'], reference_version=state['reference_version']))
        from .operation_task import digest as identity
        ident = identity(result)
        dump(Path(output) / f'{ident}.json', result)
        return reply(result, ident)

    def dispatch(method, query, provider):
        state = provider()
        args = dict(query)
        event = args.pop('event_id')
        if not isinstance(event, str) or not event.strip() or not state.get('reference_version'):
            raise ValueError('Name the source event and prepare a current reference')
        if method is inspect_environment and event_windows is not None:
            if event not in event_windows:
                raise ValueError('Read the affected source phase before selecting a scene inspection time.')
            start, stop = event_windows[event]
            if args.get('snapshot') is None:
                if args.get('time_s') is None:
                    args['time_s'] = start
                if not start <= args['time_s'] <= stop:
                    raise ValueError('Pick a scene inspection time inside the named source phase.')
        if (prepare_current is not None and not replay_only and method is not inspect_execution
                and prepare_current()):
            updated = provider()
            if updated.get('reference_version') != state['reference_version']:
                raise ValueError('Current reference changed during preparation; use its new version')
            state = updated
        if method not in (inspect_load, inspect_object_response):
            return bind(method(state, **args), query, state, provider)
        from .operation_task import digest as identity

        key = identity(dict(state=state, query=query, method=method.__name__))
        if ident := cached_loads.get(key):
            try:
                record = read_evidence(output, ident)
            except (OSError, ValueError):
                cached_loads.pop(key)
            else:
                if provider() != state:
                    raise ValueError('Current inputs changed during measurement; repeat on the new version')
                return reply(record, ident)
        if method is inspect_object_response:
            if event_windows is not None:
                window=args.get('window_s',[])
                if (event not in event_windows or len(window)!=2
                        or not event_windows[event][0]<=window[0]<=window[1]<=event_windows[event][1]):
                    raise ValueError('Choose an actual window on the named source node; check adjacent nodes separately.')
            reader_key=identity(state)
            if reader_key not in object_readers:
                # A new parent replaces the cached model/arrays; do not retain every candidate in RAM.
                object_readers.clear()
                object_readers[reader_key] = object_response_reader(state)
            result=object_readers[reader_key](**args)
        else:
            result=method(state, **args)
        measurement = bind(result, query, state, provider)
        cached_loads[key] = measurement['evidence_id']
        return measurement

    def tool(name, description, method, provider=current, *, query_schema=None, parent=None):
        def calculate(query):
            try:
                args = dict(query)
                scope = args.pop('reference_scope', 'current')
                if scope not in ('current', 'parent') or (scope == 'parent' and parent is None):
                    raise ValueError('Choose current or an available parent reference for this measurement')
                return dispatch(method, args, provider if scope == 'current' else parent)
            except (KeyError, ValueError, OSError, IndexError, TypeError, ImportError) as error:
                raise ToolFeedbackError(str(error)) from error
        return Tool(name, description, calculate, _object(query=query_schema or dict(type='object')), dict(type='object'))

    def compare(before_id, after_id, checks):
        from .operation_task import digest as identity

        try:
            before, after = read_evidence(output, before_id), read_evidence(output, after_id)
            keys = ('object_id', 'side', 'event_id', 'interval_s', 'evidence_kind',
                    'component_joint', 'functional_joint_unit')
            if (before['evidence_kind'] != 'actual_independent_replay' or
                    any(before[key] != after[key] for key in keys)):
                raise ValueError('Compare the same event, object, hand and clock window in two actual replays')
            before_clock = [row['time_s'] for row in before['rows']]
            after_clock = [row['time_s'] for row in after['rows']]
            if (len(before_clock) != len(after_clock) or
                    not np.allclose(before_clock, after_clock, atol=1e-8, rtol=0)):
                raise ValueError('Replay endpoint clocks differ; make a source-time comparison with explicit resampling')
            if before['reference_version'] == after['reference_version'] and before_id == after_id:
                raise ValueError('A before/after check needs two different measured executions')
            if any(check['field'] in ('mean_acting_hand_upward_N', 'mean_environment_upward_N',
                                      'samples_without_acting_contact') for check in checks):
                if not comparable_scopes(before.get('load_scope'), after.get('load_scope')):
                    raise ValueError('Force comparison needs matching component, mass and wrench convention; remeasure both archived executions with inspect_operation_execution')
            rows = compare_measurements(before['measurements'], after['measurements'], checks)
            result = dict(before_id=before_id, after_id=after_id, event_id=after['event_id'],
                          reference_version=after['reference_version'], results=rows, accepted=False)
            ident = identity(result)
            dump(Path(output) / f'{ident}.json', result)
            return dict(result, comparison_id=ident)
        except (KeyError, ValueError, TypeError, OSError) as error:
            raise ToolFeedbackError(str(error)) from error

    def compare_object_response(before_id,after_id):
        from .object_operation_response import compare_responses
        try:
            before,after=read_evidence(output,before_id),read_evidence(output,after_id)
            return dict(compare_responses(before,after),before_id=before_id,after_id=after_id)
        except (KeyError,ValueError,OSError,TypeError) as error:
            raise ToolFeedbackError(str(error)) from error

    tools = [
        Tool('read_operation_skill', 'Open one optional operation skill for load analysis, coordinated native edits or current-version verification.',
             read_skill, _object(name=dict(enum=list(SKILLS))), dict(type='object')),
    ]
    if not replay_only:
        from .operation_geometry import inspect_material, material_query_schema
        tools.extend([
            tool('inspect_operation_environment', 'Read the compiled scene before choosing a physical or visual check. '
                 'Query event_id and optionally time_s, object_ids, geometries, sides, start, count. For actual '
                 'initial constraints, use snapshot=source_initial_state, settled_state or episode_initial_state '
                 'instead of time_s; inspect state_active and solver_rows on the restored complete state. Includes '
                 'object/environment identity, gravity, mass/COM/inertia, functional joint limits/drives, '
                 'named surface pose/friction/collision, explicit pairs and available asset/support receipts.', inspect_environment),
            tool('inspect_operation_load', 'Calculate object force and moment at a current event time. Query event_id, object_id, time_s and optionally sides, patches, scenarios and component_body. Native roles may use reference_scope=parent for the selected parent. Read analyze-object-load for arguments.',
                 inspect_load, parent=parent_provider),
            tool('inspect_operation_path', 'Measure native joint margins and first/worst enabled contact pairs. Query event_id, sides and optionally object_id, window_s. Omit window_s to inspect the full path.', inspect_path),
            tool('inspect_operation_material', 'Measure one named hand surface against one object surface at a source time. Use inspect_operation_environment to identify current geometry names. Read coordinate-native-contact for physical conventions.', inspect_material, query_schema=material_query_schema()),
        ])
    if replay_only or execution_provider is not None or current().get('execution'):
        execution_help = ('Measure the authorized independent replay for event_id, object_id, side, window_s. '
                          'Read actual loads, tracking, retained motion and control limit hits.')
        if execution_provider is not None:
            execution_help += (' Use read_operation_trial_contacts for a named retained replay when the '
                               'current candidate has no execution yet.')
        tools += [
            tool('inspect_operation_execution', execution_help, inspect_execution, execution_provider or current),
            tool('inspect_object_operation_response',
                 'Independent replay only in native dynamics. For a draft or probe use recorded_python directly. Replay loads: compiled mass/inertia, signed forces and torques by hand/material/support/neighbor, relative motion and functional-axis load. Query event_id, object_id, window_s, optionally reference_object_id and functional_joint. Native roles may use reference_scope=parent. Endpoint loads are not solver-step impulses. Use the evidence_id in the matching object-centric control repair.', inspect_object_response, execution_provider or current,
                 parent=parent_execution_provider,
                 query_schema=dict(type='object',required=['event_id','object_id','window_s'],additionalProperties=False,
                    properties=dict(event_id=dict(type='string'),object_id=dict(type='string'),
                        window_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
                        reference_object_id=dict(type=['string','null']),functional_joint=dict(type=['string','null']),
                        **({'reference_scope': dict(enum=['current','parent'])} if parent_execution_provider else {})))),
            Tool('compare_object_operation_response','Compare two signed actual object responses on the same node and clock window. Reports relative movement and actual load change by participant, not automatic acceptance.',
                 compare_object_response,_object(before_id=dict(type='string'),after_id=dict(type='string')),dict(type='object')),
            Tool('compare_operation_execution', 'Check predictions for the same event across two read-only evidence IDs in this journal. Each check names field, direction, amount and basis.',
                 compare, _object(before_id=dict(type='string'), after_id=dict(type='string'),
                                  checks=dict(type='array', items=dict(type='object'))), dict(type='object')),
        ]
        if baseline is not None:
            tools.append(tool('inspect_baseline_operation_execution',
                'Read the host-bound earlier replay using the same event_id, object_id, side and window_s as the current replay.',
                inspect_execution, baseline))
    return tools


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _object(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)

def compiled_object_brief(model, bindings):
    """Object and component inventory for navigation across the compiled scene."""
    import mujoco
    contact_ids=np.flatnonzero((model.geom_contype!=0)|(model.geom_conaffinity!=0))
    result=[]
    for binding in bindings:
        body=int(binding['body_id'])
        scope=RigidLoadScope(model,body)
        ids=[int(g) for g in contact_ids if int(model.geom_bodyid[g]) in scope.members]
        slides=[]
        for j in range(model.njnt):
            if (int(model.jnt_bodyid[j]) not in scope.members or
                    model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            slides.append(dict(joint=model.joint(j).name,type='slide' if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_SLIDE else 'hinge',
                               axis_local=model.jnt_axis[j].tolist(),
                               range=model.jnt_range[j].tolist() if model.jnt_limited[j] else None))
        result.append(dict(object_id=binding['object_id'],body=model.body(body).name,
            role=binding.get('kind'),mass_kg=float(scope.mass),collision_geometry_count=len(ids),
            sliding_friction_range=[float(model.geom_friction[ids,0].min()),float(model.geom_friction[ids,0].max())] if ids else None,
            component_joints=slides,inspection_tool='inspect_operation_environment'))
    return result
