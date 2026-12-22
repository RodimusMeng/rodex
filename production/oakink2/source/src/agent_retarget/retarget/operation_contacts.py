"""Source-scoped contact and drive witnesses from independent native replay."""
import numpy as np


def geometry_roles(model, bindings):
    from .hand_model import inventory

    owners = {}
    objects = {row['body_id']: row['object_id'] for row in bindings if 'body_id' in row}
    for g in range(model.ngeom):
        name = model.geom(g).name or ''
        body = int(model.geom_bodyid[g])
        parent = body
        while parent not in objects and parent:
            parent = int(model.body_parentid[parent])
        owners[g] = dict(geom_id=g, geom=name, body=model.body(body).name,
                         object_id=objects.get(parent))
    for side in ('left', 'right'):
        try:
            hand = inventory(model, side)
        except ValueError:
            continue
        links = {row['geometry_id']: (actor, row['link'])
                 for actor, values in hand['actors'].items() for row in values['surfaces']}
        links.update({g: ('palm', 'palm') for g in hand['palm_surfaces']})
        for g, (actor, link) in links.items():
            owners[g].update(hand=side, actor=actor, link=link)
    return owners


def contact_contract(model, rows, phases):
    """Resolve exact compiled geometry pairs against original event windows."""
    import mujoco

    unknown = {name for row in rows for name in row['geoms']
               if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) < 0}
    if unknown:
        from .kinematic import contact_capable_geometries
        from difflib import get_close_matches
        enabled = sorted(contact_capable_geometries(model))
        choices = {}
        for name in sorted(unknown):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            owned = [model.geom(g).name for g in enabled if int(model.geom_bodyid[g]) == body]
            choices[name] = owned or get_close_matches(name, [model.geom(g).name for g in enabled if model.geom(g).name], n=5)
        raise ValueError(f'contact_relations.geoms needs compiled collision geometry names. Unknown names and candidate surfaces: {choices}. '
                         'Use inspect_operation_environment or inspect_operation_trial_model to confirm ownership.')
    rules = {}
    for row in rows:
        phase, relation = row['phase_id'], row['relation']
        ids = tuple(sorted(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                           for name in row['geoms']))
        if (phase not in phases or relation not in ('intended', 'support', 'avoid')
                or len(ids) != 2 or ids[0] < 0 or ids[0] == ids[1]
                or not isinstance(row.get('basis'), str) or not row['basis'].strip()):
            raise ValueError('Bind two exact compiled geometry names, a source phase, relation and basis')
        key = phase, ids
        if key in rules:
            raise ValueError('Declare one relation for each geometry pair in a source phase')
        if 'region' in row:
            zone = row['region']
            center = np.asarray(zone['center_geom_m'], dtype=float)
            radius = float(zone['radius_m'])
            if (relation != 'intended' or zone['geom'] not in row['geoms']
                    or center.shape != (3,) or not np.isfinite(center).all()
                    or not np.isfinite(radius) or radius <= 0):
                raise ValueError('A material region requires a positive radius on an intended exact pair')
        rules[key] = row
    return rules


def hand_penetration_witnesses(report, phase_id=None, limit=8):
    """Expose the deepest hand overlap per phase and physical relation."""
    groups = {}
    for pair in report['pairs']:
        phase = pair['phase_id']
        if phase_id is not None and phase != phase_id:
            continue
        a, b = pair['geometries']
        hands = [g for g in (a,b) if g.get('hand')]
        gap = pair['deepest']['signed_gap_m']
        if not hands or gap >= 0:
            continue
        if len(hands)==2:
            role = 'same_hand' if a['hand']==b['hand'] else 'between_hands'
        else:
            role = 'hand_object' if a.get('object_id') or b.get('object_id') else 'hand_environment'
        key = phase, role, pair['relation']
        if key not in groups or gap < groups[key]['signed_gap_m']:
            groups[key] = dict(phase_id=phase, relationship=role, declared_relation=pair['relation'],
                source_time_s=pair['deepest']['source_time_s'], signed_gap_m=gap,
                geometry_names=[a['geom'],b['geom']],
                anatomy=[dict(hand=g['hand'],actor=g['actor'],link=g['link']) for g in hands])
    return sorted(groups.values(),key=lambda row:row['signed_gap_m'])[:limit]


def cross_digit_contact_witnesses(report, phase_id, limit=8):
    """Relate first inter-digit contact and depth to its actual native load."""
    rows = []
    for pair in report['pairs']:
        if pair['phase_id'] != phase_id:
            continue
        a, b = pair['geometries']
        if (not a.get('hand') or a['hand'] != b.get('hand') or a.get('actor') == b.get('actor')
                or 'palm' in (a.get('actor'), b.get('actor'))):
            continue
        rows.append(dict(geometry_names=[a['geom'], b['geom']],
                         anatomy=[{k:g[k] for k in ('hand','actor','link')} for g in (a,b)],
                         relation=pair['relation'], first=pair['first'], worst=pair['deepest'],
                         peak_force=pair['peak_force'], normal_impulse_Ns=pair['normal_impulse_Ns']))
    return sorted(rows, key=lambda row: (-row['normal_impulse_Ns'], row['worst']['signed_gap_m']))[:limit]


def load_partner_summary(report, phase_id, object_id):
    """Read one object's solver-sample contacts without paging its geometry pairs."""
    if 'concurrent_loads' not in report:
        return dict(available=False, reason='This archived replay predates concurrent load measurement')
    group = next((row for row in report['concurrent_loads']
                  if row['phase_id'] == phase_id and row['object_id'] == object_id), None)
    if group is None:
        raise ValueError(f'{object_id} has no concurrent load record in {phase_id}; use a current native object ID and source phase')
    return dict(available=True, **group, antigravity_axis_world=report['antigravity_axis_world'],
                contact_coverage=('compiled_rigid_component' if 'load_scope' in group
                                  else 'legacy_solver_groups_without_verified_component_scope'))


MOTION_PEAK_FIELDS = {
    'peak_incidental_object_translation_m': ('peak_translation_m', 'peak_translation_time_s'),
    'peak_incidental_object_rotation_rad': ('peak_rotation_rad', 'peak_rotation_time_s'),
}


def motion_check_limits(specs):
    """Only keep thresholds requested on this source phase and physical version."""
    return {spec['phase_id']: {field: sorted({check['max'] for check in spec.get('checks', ())
                                              if check['field'] == field and 'max' in check})
                               for field in MOTION_PEAK_FIELDS}
            for spec in specs}


def motion_check_witness(check, neighbors):
    field = check['field']
    if field not in MOTION_PEAK_FIELDS or not neighbors:
        return {}
    peak_field, peak_time = MOTION_PEAK_FIELDS[field]
    peak = max(neighbors, key=lambda row: row[peak_field])
    report = dict(peak_witness=dict(object_id=peak['object_id'], value=peak[peak_field],
                                    source_time_s=peak.get(peak_time), source='independent_solver_sample'))
    crossings = [(event['source_time_s'],row['object_id'],event) for row in neighbors
                 for event in row.get('first_motion_exceedances', ()) if event['field']==field
                 and event['threshold']==check.get('max')]
    if crossings:
        _, oid, event = min(crossings,key=lambda item:item[0])
        report['first_exceedance'] = dict(event, object_id=oid, source='independent_solver_sample')
    return report


class ReplayWitness:
    def __init__(self, model, bindings, source_at, phases, rows, motion_limits=None):
        self.model = model
        self.source_at = source_at
        self.phases = phases
        self.motion_limits = motion_limits or {}
        self.hit_limits = set()
        self.rules = contact_contract(model, rows, phases)
        self.owners = geometry_roles(model, bindings)
        self.objects = {row['object_id']: row['body_id'] for row in bindings if 'body_id' in row}
        from ..contact_observation import contact_groups
        from ..rigid_load import RigidLoadScope
        self.groups = contact_groups(model, self.owners)
        self.scopes = {oid: RigidLoadScope(model, body) for oid, body in self.objects.items()}
        self.pairs = {}
        self.drives = {}
        self.object_motion = {}
        self.hand_material_runs = {}
        self.concurrent_loads = {}
        self.prior_load_sets = {}
        gravity = np.asarray(model.opt.gravity)
        magnitude = np.linalg.norm(gravity)
        self.anti_gravity = -gravity / magnitude if magnitude else None
        self.first = True

    def observe(self, data):
        import mujoco

        time = float(self.source_at(data.time))
        active = [phase for phase, (start, end) in self.phases.items() if start <= time <= end]
        active = active or ['outside_planned_phases']
        self._drives(data, time, active)
        for phase in active:
            for name, body in self.objects.items():
                key = phase, name
                pose = self.object_motion.get(key)
                if pose is None:
                    self.object_motion[key] = pose = dict(
                        first_position_world_m=data.xpos[body].copy(), first_quat_wxyz=data.xquat[body].copy(),
                        peak_translation_m=0., peak_rotation_rad=0., peak_translation_time_s=time,
                        peak_rotation_time_s=time, first_motion_exceedances=[])
                distance = float(np.linalg.norm(data.xpos[body] - pose['first_position_world_m']))
                radians = float(2*np.arccos(np.clip(abs(data.xquat[body] @ pose['first_quat_wxyz']), 0, 1)))
                if distance > pose['peak_translation_m']:
                    pose.update(peak_translation_m=distance, peak_translation_time_s=time)
                if radians > pose['peak_rotation_rad']:
                    pose.update(peak_rotation_rad=radians, peak_rotation_time_s=time)
                for field, limits in self.motion_limits.get(phase, {}).items():
                    value = distance if field == 'peak_incidental_object_translation_m' else radians
                    for limit in limits:
                        crossing = (phase, name, field, limit)
                        if value > limit and crossing not in self.hit_limits:
                            self.hit_limits.add(crossing)
                            pose['first_motion_exceedances'].append(dict(field=field, threshold=limit,
                                                                         source_time_s=time, value=value))
        initial = self.first
        self.first = False
        step_loads = {}
        material_pairs = {}
        # Scratch never escapes this observation. Reset before each contact,
        # retaining the original Jacobian and velocity operations in order.
        local = np.empty(6)
        jac = np.empty((3, self.model.nv))
        relative = np.empty(3)
        geom_bodyid = self.model.geom_bodyid
        qvel = data.qvel
        dt = float(self.model.opt.timestep)
        for i, contact in enumerate(data.contact):
            if contact.dist > 0 and contact.efc_address < 0:
                continue
            order = (int(contact.geom1), int(contact.geom2))
            pair = tuple(sorted(order))
            world = np.asarray(contact.frame).reshape(3, 3)
            local.fill(0.)
            mujoco.mj_contactForce(self.model, data, i, local)
            normal = float(max(0., local[0]))
            jac.fill(0.)
            relative.fill(0.)
            for geom, sign in zip(order, (-1, 1)):
                mujoco.mj_jac(self.model, data, jac, None, contact.pos,
                              int(geom_bodyid[geom]))
                relative += sign * (jac @ qvel)
            speed = float(np.linalg.norm(world[1:] @ relative))
            # Build the full witness only for first samples and new extrema.
            # Loaded contacts always contribute, even if no peak changes.
            gap = float(contact.dist)
            measured = force_world = None
            if not initial and normal > 0.:
                force_world = (world.T @ local[:3]).tolist()
                self._collect_load(step_loads, order, normal, force_world)
            for phase in active:
                rule = self.rules.get((phase, pair))
                relation = rule['relation'] if rule else 'unclassified'
                if rule and 'region' in rule:
                    region = rule['region']
                    zone = next(g for g in pair if self.owners[g]['geom'] == region['geom'])
                    point = data.geom_xmat[zone].reshape(3, 3).T @ (contact.pos-data.geom_xpos[zone])
                    if np.linalg.norm(point-np.array(region['center_geom_m'])) > region['radius_m']:
                        relation = 'outside_intended_region'
                if not initial and normal > 0.:
                    a, b = self.owners[order[0]], self.owners[order[1]]
                    for hand, obj in ((a, b), (b, a)):
                        if hand.get('hand') and obj.get('object_id') is not None:
                            sample = (hand['hand'], hand['geom'], obj['geom'], relation)
                            material_pairs.setdefault((phase, obj['object_id']), set()).add(sample)
                key = (phase, pair, relation)
                record = self.pairs.get(key)
                deeper = record is None or gap < record['deepest']['signed_gap_m']
                stronger = record is None or normal > record['peak_force']['normal_force_N']
                faster = record is None or speed > record['peak_tangent_speed']['relative_tangent_speed_m_s']
                if measured is None and (deeper or stronger or faster):
                    if force_world is None:
                        force_world = (world.T @ local[:3]).tolist()
                    measured = dict(source_time_s=time, signed_gap_m=gap,
                        position_world_m=contact.pos.tolist(), normal_force_N=normal,
                        contact_geom_order=list(order), normal_geom1_to_geom2_world=world[0].tolist(),
                        force_on_geom2_world_N=force_world,
                        couple_on_geom2_world_Nm=(world.T @ local[3:]).tolist(),
                        relative_tangent_speed_m_s=speed, relative_normal_speed_m_s=float(world[0] @ relative),
                        friction=contact.friction.tolist(), dimensions=int(contact.dim))
                if record is None:
                    self.pairs[key] = record = dict(phase_id=phase,
                        geometries=[self.owners[g] for g in pair],
                        relation=relation,
                        basis=rule['basis'] if rule else None, first=measured, deepest=measured,
                        peak_force=measured, peak_tangent_speed=measured, normal_impulse_Ns=0.,
                        impulse_on_second_geometry_world_Ns=[0.,0.,0.],
                        first_loaded_source_time_s=None, last_loaded_source_time_s=None)
                else:
                    if deeper:
                        record['deepest'] = measured
                    if stronger:
                        record['peak_force'] = measured
                    if faster:
                        record['peak_tangent_speed'] = measured
                if not initial:
                    record['normal_impulse_Ns'] += normal * dt
                    if normal > 0.:
                        if record['first_loaded_source_time_s'] is None:
                            record['first_loaded_source_time_s'] = time
                        record['last_loaded_source_time_s'] = time
                        # MuJoCo reports force on contact.geom2. The archived
                        # pair is sorted, so bind the sign to its named receiver.
                        sign = 1. if order[1] == pair[1] else -1.
                        impulse = record['impulse_on_second_geometry_world_Ns']
                        for axis, force in enumerate(force_world):
                            impulse[axis] += sign * dt * force
        if not initial:
            self._record_load_sets(step_loads, active, time)
            for phase in active:
                for oid in self.objects:
                    key = (phase, oid)
                    surfaces = sorted(material_pairs.get(key, ()))
                    runs = self.hand_material_runs.setdefault(key, [])
                    if not runs or runs[-1]['pairs'] != surfaces:
                        runs.append(dict(first_source_time_s=time, pairs=surfaces, steps=0))
                    runs[-1]['last_source_time_s'] = time
                    runs[-1]['steps'] += 1

    def _collect_load(self, step_loads, order, normal, force_on_second):
        owners = [self.owners[g] for g in order]
        projected = (float(self.anti_gravity @ force_on_second)
                     if self.anti_gravity is not None else 0.)
        for target, peer, sign in ((owners[0], owners[1], -1.), (owners[1], owners[0], 1.)):
            object_id = target['object_id']
            if (object_id is None or int(self.model.geom_bodyid[target['geom_id']]) not in self.scopes[object_id].members
                    or (object_id == peer['object_id'] and int(self.model.geom_bodyid[peer['geom_id']]) in self.scopes[object_id].members)):
                continue
            category = self.groups[peer['geom_id']]
            if category.startswith(('left_', 'right_')):
                group = ('hand', category.split('_')[0])
            elif category == 'support':
                name = peer['geom'] if peer['body'] in ('', 'world') else peer['body']
                group = ('environment', peer.get('object_id') or name)
            elif peer['object_id'] is not None:
                group = ('object', peer['object_id'])
            else:
                group = ('other', peer['body'] or peer['geom'])
            record = step_loads.setdefault(object_id, {}).setdefault(group, [0., 0., set()])
            record[0] += normal
            record[1] += sign * projected
            record[2].add((target['geom'], peer['geom']))

    def _record_load_sets(self, step_loads, phases, time):
        dt = float(self.model.opt.timestep)
        for phase in phases:
            for object_id in self.objects:
                loads = step_loads.get(object_id, {})
                groups = tuple(sorted(loads))
                key = (phase, object_id)
                record = self.concurrent_loads.setdefault(key, {}).setdefault(groups, dict(
                    solver_steps=0, first_source_time_s=time, last_source_time_s=time,
                    longest_consecutive_solver_steps=0, partners={}))
                previous_groups, consecutive = self.prior_load_sets.get(key, (None, 0))
                consecutive = consecutive + 1 if previous_groups == groups else 1
                self.prior_load_sets[key] = (groups, consecutive)
                record['solver_steps'] += 1
                record['last_source_time_s'] = time
                record['longest_consecutive_solver_steps'] = max(record['longest_consecutive_solver_steps'], consecutive)
                for group, (normal, projected, geometry_pairs) in loads.items():
                    partner = record['partners'].setdefault(group, dict(
                        normal_impulse_Ns=0., signed_antigravity_impulse_Ns=0.,
                        first_geometry_pairs=sorted(geometry_pairs)))
                    partner['normal_impulse_Ns'] += dt * normal
                    partner['signed_antigravity_impulse_Ns'] += dt * projected

    def _drives(self, data, time, phases):
        for phase in phases:
            state = self.drives.get(phase)
            if state is None:
                state = dict(force=np.array(data.actuator_force), speed=np.array(data.qvel),
                             time=np.full(self.model.nu, time), effort_limited=np.zeros(self.model.nu, int),
                             constraint=np.array(data.qfrc_constraint), actuator=np.array(data.qfrc_actuator),
                             acceleration=np.array(data.qacc), passive=np.array(data.qfrc_passive),
                             bias=np.array(data.qfrc_bias))
                self.drives[phase] = state
            force = np.asarray(data.actuator_force)
            mask = abs(force) > abs(state['force'])
            state['force'][mask] = force[mask]
            state['time'][mask] = time
            limited = self.model.actuator_forcelimited.astype(bool)
            state['effort_limited'] += limited & np.any(
                np.isclose(force[:, None], self.model.actuator_forcerange, rtol=0, atol=1e-7), axis=1)
            for key, value in (('constraint', data.qfrc_constraint), ('actuator', data.qfrc_actuator),
                               ('acceleration', data.qacc), ('passive', data.qfrc_passive),
                               ('bias', data.qfrc_bias), ('speed', data.qvel)):
                mask = abs(value) > abs(state[key])
                state[key][mask] = value[mask]

    def report(self):
        drives = {}
        for phase, row in self.drives.items():
            drives[phase] = dict(actuators=[
                dict(name=self.model.actuator(i).name, peak_signed_force=float(force),
                     source_time_s=float(row['time'][i]), force_limit_samples=int(row['effort_limited'][i]))
                for i, force in enumerate(row['force'])],
                peak_signed_channels_by_dof={key: row[key].tolist() for key in
                    ('constraint', 'actuator', 'passive', 'bias', 'acceleration', 'speed')})
        concurrency = [
            dict(phase_id=phase, object_id=oid, load_scope=self.scopes[oid].describe(), sets=[
                dict({key: value for key, value in group.items() if key != 'partners'},
                     partners=[dict(kind=kind, id=identity, **forces)
                               for (kind, identity), forces in sorted(group['partners'].items())])
                for group in sorted(groups.values(), key=lambda row: row['first_source_time_s'])])
            for (phase, oid), groups in self.concurrent_loads.items()]
        return dict(pairs=sorted(self.pairs.values(), key=lambda row: row['first']['source_time_s']),
                    drive_checks=drives, phases=self.phases,
                    concurrent_loads=concurrency,
                    hand_material_runs=[dict(phase_id=phase, object_id=oid, runs=runs)
                                        for (phase, oid), runs in self.hand_material_runs.items()],
                    antigravity_axis_world=self.anti_gravity.tolist() if self.anti_gravity is not None else None,
                    object_motion=[dict(phase_id=phase, object_id=oid,
                        **{key: val.tolist() if isinstance(val, np.ndarray) else val for key, val in row.items()})
                        for (phase, oid), row in self.object_motion.items()],
                    timing='Solver sample tagged with integration endpoint; initial sample contributes no impulse')
