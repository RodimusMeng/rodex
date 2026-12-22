"""Object-first physical evidence from the actual independently replayed candidate."""
from pathlib import Path
import json

import numpy as np


def inspect_object_response(state, object_id, window_s, reference_object_id=None, functional_joint=None):
    return object_response_reader(state)(object_id, window_s, reference_object_id, functional_joint)


def object_response_reader(state):
    """Reuse signed model, replay clock and component metadata across event windows."""
    from .contact_iteration import _prepared
    from .native_dynamics import verify_replay_pair
    from .perception import digest, _file_identity
    from ..retarget.contact_evidence import ReplayContacts
    model, reference, bindings, hashes = _prepared(state)
    execution = Path(state['execution'])
    for name in ('execution.npz','EXECUTION.json','model.mjb','protocol.json'):
        hashes[str(execution/name)] = digest(execution/name)
    version = verify_replay_pair(state['prepared'], execution, hashes=hashes,
                                 reference_version=state.get('reference_version'))
    receipt = json.loads((execution/'EXECUTION.json').read_bytes())
    contacts = ReplayContacts(execution/'CONTACTS.json',receipt['input_sha256']['CONTACTS.json'])
    hashes.update(contacts.bindings)
    identities = {name:list(_file_identity(Path(name))) for name in hashes}
    with np.load(execution/'execution.npz', allow_pickle=False) as archive:
        clock, qpos = archive['reference_source_time_s'], archive['qpos']
    contacts.validate_clock(clock)
    if len(clock)!=len(qpos) or np.any(np.diff(clock)<0):
        raise ValueError('Contact and actual replay clocks differ')
    geometry_cache = {}
    tracked = {str(row['object_id']):row for row in bindings}
    scene = None

    def reference_binding(object_id):
        nonlocal scene
        if object_id is None or object_id in tracked:
            return tracked.get(object_id)
        if scene is None:
            from ..retarget.source_bundle import inspection_scene_context

            prepared = Path(state['prepared'])
            files = [prepared/name for name in ('BACKGROUND_BINDINGS.json','RECONSTRUCTED_BACKGROUND.json',
                                                  'ASSETS.json','protocol.json','scene.xml') if (prepared/name).is_file()]
            recorded = {str(path):digest(path) for path in files}
            inspected, _ = inspection_scene_context(prepared)
            if any(digest(path)!=recorded[str(path)] for path in files):
                raise ValueError('The selected replay environment binding changed during its read.')
            scene = {str(row['object_id']):row for row in inspected}
            hashes.update(recorded)
            identities.update({str(path):list(_file_identity(path)) for path in files})
        if object_id not in scene:
            raise ValueError(f'Choose a reference exposed by the compiled scene inspection: {sorted(scene)}.')
        return scene[object_id]

    def check_identities():
        # Staging an immutable contact shard with another hard link changes
        # ctime. A changed timestamp is a reason to reverify the sealed bytes,
        # while inode replacement and content modifications remain errors.
        for name, stamp in identities.items():
            path = Path(name)
            current = list(_file_identity(path))
            if current == stamp:
                continue
            if (current[:-1] != stamp[:-1] or digest(path) != hashes[name]
                    or list(_file_identity(path)) != current):
                raise ValueError('Signed prepared or replay input changed: '+name)
            identities[name] = current

    def measure(object_id,window_s,reference_object_id=None,functional_joint=None):
        check_identities()
        ref = reference_binding(reference_object_id)
        result = _measure_response(model, reference, bindings, hashes, version, contacts, clock, qpos,
                                   geometry_cache, object_id, window_s, ref, functional_joint)
        check_identities()
        if contacts.indexed:
            result['archive_member_identity'] = {path:identities[path] for path in contacts.bindings
                                                  if path.endswith('.arrow')}
        return result
    return measure


def verify_response_inputs(result):
    """Validate exact signed index and immutable shard identity without whole-shard cold reads."""
    from .perception import digest, _file_identity
    from ..retarget.contact_evidence import ReplayContacts
    hashes=result['input_sha256']
    members=result.get('archive_member_identity',{})
    if members:
        files=[p for p in hashes if p.endswith('/CONTACTS.json')]
        if len(files)!=1:
            raise ValueError('Expected one signed contact manifest.')
        archive=ReplayContacts(files[0],hashes[files[0]])
        expected={p:h for p,h in archive.bindings.items() if p.endswith('.arrow')}
        if set(expected)!=set(members) or any(hashes.get(p)!=h for p,h in expected.items()):
            raise ValueError('Object evidence has inconsistent signed archive members.')
    for path,sha in hashes.items():
        p=Path(path)
        if path in members and not p.is_symlink() and list(_file_identity(p))==members[path]:
            continue
        if digest(p)!=sha:
            raise ValueError('Evidence or its bound inputs changed: '+path)
    return True


def _measure_response(model, reference, bindings, hashes, version, contacts, clock, qpos, geometry_cache,
                      object_id, window_s, reference_binding, functional_joint):
    import mujoco
    from scipy.spatial.transform import Rotation
    from ..contact_observation import contact_groups, read_contact_row
    from ..rigid_load import RigidLoadScope
    from ..retarget.operation_contacts import geometry_roles
    from ..retarget.kinematic import contact_capable_geometries
    from .contact_iteration import _body, _collision_geometry, _under
    from agent_retarget.scene_init.source_frame_registration import source_body_transform

    lo, hi = map(float, window_s)
    ids = np.flatnonzero((clock >= lo-1e-8) & (clock <= hi+1e-8))
    if not (reference['time_s'][0] <= lo <= hi <= reference['time_s'][-1]) or not len(ids):
        raise ValueError('Choose a window containing actual samples on the original source clock.')
    body = _body(bindings,object_id)
    relative_body = int(reference_binding['body_id']) if reference_binding is not None else None
    reference_object_id = reference_binding['object_id'] if reference_binding is not None else None
    by_id={str(binding['object_id']):binding for binding in bindings}
    observed_binding=by_id[str(object_id)]
    scope = RigidLoadScope(model,body)
    roles = geometry_roles(model,bindings)
    groups = contact_groups(model,roles)
    palm_frames={}
    for side in ('left','right'):
        bodies={int(model.geom_bodyid[g]) for g,role in roles.items()
                if role.get('hand')==side and role.get('actor')=='palm'}
        if len(bodies)==1:palm_frames[side]=next(iter(bodies))
    geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in scope.members]
    enabled = set(contact_capable_geometries(model))
    target_geoms = [g for g in geom_ids if g in enabled]
    joint = None
    if functional_joint is not None:
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,functional_joint)
        if joint < 0 or model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('Choose a compiled scalar functional joint.')
        joint_body=int(model.jnt_bodyid[joint])
        if (not _under(model,joint_body,body) and
                (relative_body is None or not _under(model,joint_body,relative_body))):
            raise ValueError('Choose the functional joint on the target or its explicitly selected reference mechanism.')
    joint_acting_scope = joint is not None and (int(model.jnt_bodyid[joint]) in scope.members or
                         (relative_body is not None and _under(model,int(model.jnt_bodyid[joint]),relative_body)))
    is_slide = joint is not None and model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_SLIDE
    data = mujoco.MjData(model)
    gravity = np.asarray(model.opt.gravity)
    up = -gravity/max(float(np.linalg.norm(gravity)),1e-12)
    rows, touched = [], set()
    with contacts.open() as archive:
        frames = (archive.rows(first_step=int(ids[0]),last_step=int(ids[-1]))
                  if hasattr(archive,'rows') else (archive[i] for i in ids))
        for i, frame in zip(ids,frames,strict=True):
            data.qpos[:] = qpos[i]
            mujoco.mj_kinematics(model,data)
            observed=source_body_transform(data,observed_binding)
            pos=observed[:3,3];rot=observed[:3,:3]
            center = scope.center(data) if scope.mass > 0 else data.xipos[body].copy()
            if relative_body is not None:
                observed_reference=source_body_transform(data,reference_binding)
                basis=observed_reference[:3,:3]
                relative=basis.T@(pos-observed_reference[:3,3])
                relative_rot = basis.T @ rot
            else:
                relative, relative_rot = pos.copy(), rot.copy()
            palms={}
            for side,palm in palm_frames.items():
                basis=data.xmat[palm].reshape(3,3)
                palms[side]=dict(body=model.body(palm).name,position_m=basis.T@(pos-data.xpos[palm]),
                                 rotation=basis.T@rot)
            saved = frame.get(object_id)
            patches, coverage = read_contact_row(model,saved,scope,groups)
            partners = {}
            if patches is not None:
                for patch in patches:
                    partner = roles.get(patch['other_geom_id'],dict(geom_id=patch['other_geom_id'],geom='unresolved',object_id=None))
                    actor = ('/'.join((partner['hand'],partner.get('actor','unknown'),partner.get('link','unknown')))
                             if 'hand' in partner else partner.get('object_id') or patch['group']+'/'+(partner['geom'] or str(partner['geom_id'])))
                    item = partners.setdefault(actor,dict(role=partner,contact_samples=0,wrench_about_com=np.zeros(6),
                        normal_force_N=0.,tangent_force_magnitude_N=0.,functional_axis_torque_Nm=0. if joint_acting_scope else None,
                        functional_axis_force_N=0. if joint_acting_scope else None,
                        material_contacts=[]))
                    wrench = np.asarray(patch['wrench_world_com'],float)
                    normal = float(patch['normal_force_n'])
                    n = np.asarray(patch['normal_on_object_world'])
                    item['contact_samples'] += 1
                    item['wrench_about_com'] += wrench
                    item['normal_force_N'] += normal
                    item['tangent_force_magnitude_N'] += float(np.linalg.norm(wrench[:3]-normal*n))
                    if joint_acting_scope:
                        moment = wrench[3:] + np.cross(center-data.xanchor[joint],wrench[:3])
                        item['functional_axis_torque_Nm'] += float(moment@data.xaxis[joint])
                        item['functional_axis_force_N'] += float(wrench[:3]@data.xaxis[joint])
                    g = patch.get('object_geom_id')
                    if g is not None:
                        touched.add(int(g))
                    # Preserve every contact in the signed archive. Keep only the eight strongest
                    # exemplar patches per partner here; aggregate wrenches include all patches.
                    sample=dict(target_geometry_id=g,partner_geometry_id=patch['other_geom_id'],
                        point_world_m=patch.get('position_world_m'),normal_on_object_world=patch['normal_on_object_world'],
                        force_world_N=wrench[:3],normal_force_N=normal,
                        lever_about_com_m=(np.asarray(patch['position_world_m'])-center if patch.get('position_world_m') is not None else None),
                        torque_about_com_Nm=wrench[3:])
                    points=item['material_contacts']
                    if len(points)<8:
                        points.append(sample)
                    else:
                        weakest=min(range(len(points)),key=lambda j:points[j]['normal_force_N'])
                        if normal>points[weakest]['normal_force_N']:points[weakest]=sample
            for item in partners.values():
                item['upward_force_N'] = float(item['wrench_about_com'][:3]@up)
            rows.append(dict(time_s=float(clock[i]),endpoint=int(i),object_position_world_m=pos,com_world_m=center,
                             relative_position_m=relative,relative_rotation=relative_rot,object_in_palm_frames=palms,
                             functional_joint_position=float(qpos[i,model.jnt_qposadr[joint]]) if joint is not None else None,
                             contact_coverage=coverage,contacts_available=patches is not None,force_partners=partners))
        io = dict(getattr(archive,'io',{}))
    # Endpoint velocities retain the observed clock rather than claiming unseen substep motion.
    for index, row in enumerate(rows):
        if index:
            previous=rows[index-1];dt=row['time_s']-previous['time_s']
            row['relative_linear_velocity_m_s']=(row['relative_position_m']-previous['relative_position_m'])/dt if dt>0 else None
            row['relative_angular_speed_rad_s']=float(Rotation.from_matrix(row['relative_rotation']@previous['relative_rotation'].T).magnitude()/dt) if dt>0 else None
        else:
            row['relative_linear_velocity_m_s']=None
            row['relative_angular_speed_rad_s']=None
    known = [r for r in rows if r['contacts_available']]
    actor_summary=[]
    for actor in sorted({a for r in known for a in r['force_partners']}):
        forces=[r['force_partners'].get(actor) for r in known]
        present=[f for f in forces if f is not None]
        actor_summary.append(dict(actor=actor,loaded_endpoints=sum(np.linalg.norm(f['wrench_about_com'][:3])>0 for f in present),
            first_contact_s=next(r['time_s'] for r in known if actor in r['force_partners']),
            last_contact_s=next(r['time_s'] for r in reversed(known) if actor in r['force_partners']),
            mean_wrench_world_about_com=np.mean([f['wrench_about_com'] if f is not None else np.zeros(6) for f in forces],axis=0),
            peak_upward_N=max(f['upward_force_N'] for f in present),peak_normal_force_N=max(f['normal_force_N'] for f in present),
            mean_functional_axis_torque_Nm=(float(np.mean([f['functional_axis_torque_Nm'] if f is not None else 0 for f in forces])) if joint_acting_scope else None),
            mean_functional_axis_force_N=(float(np.mean([f['functional_axis_force_N'] if f is not None else 0 for f in forces])) if joint_acting_scope else None)))
    start,end=rows[0],rows[-1]
    data.qpos[:]=qpos[ids[0]];mujoco.mj_kinematics(model,data)
    inertia=None
    if scope.mass>0:
        center=scope.center(data);inertia=np.zeros((3,3))
        for member,mass in zip(scope.ids,scope.masses):
            rotation=data.ximat[member].reshape(3,3);offset=data.xipos[member]-center
            inertia += rotation@np.diag(model.body_inertia[member])@rotation.T+mass*((offset@offset)*np.eye(3)-np.outer(offset,offset))
    relative_hand_motion={}
    for side in palm_frames:
        a,b=start['object_in_palm_frames'][side],end['object_in_palm_frames'][side]
        relative_hand_motion[side]=dict(body=a['body'],displacement_m=b['position_m']-a['position_m'],
            relative_rotation_rad=float(Rotation.from_matrix(b['rotation']@a['rotation'].T).magnitude()),
            interpretation='Object motion in the anatomical palm frame; intentional rolling, regrasp and apparent slip need the source goal and contact timing.')
    functional=None if joint is None else dict(name=functional_joint,axis_world_at_start=data.xaxis[joint].tolist(),
            pivot_world_m=data.xanchor[joint].tolist(),range=model.jnt_range[joint].tolist() if model.jnt_limited[joint] else None,
            initial_position=start['functional_joint_position'],final_position=end['functional_joint_position'],
            coordinate_unit='m' if is_slide else 'rad',joint_body=model.body(int(model.jnt_bodyid[joint])).name,
            torque_scope=('external contact wrench on selected component about this actual functional axis, not constraint reaction'
                          if joint_acting_scope else
                          'joint is on an excluded movable descendant; query its separately bound component for actual contact torque'))
    for geom in target_geoms:
        if geom not in geometry_cache:
            geometry_cache[geom] = _collision_geometry(model,geom)
    return dict(report_kind='object_operation_response',evidence_kind='actual_independent_replay',reference_version=version,object_id=object_id,
        reference_object_id=reference_object_id,interval_s=[lo,hi],input_sha256=hashes.copy(),
        physical_properties=dict(load_scope=scope.describe(),mass_kg=scope.mass,inertia_world_at_start_kg_m2=inertia,
          gravity_world_m_s2=gravity,gravity_force_world_N=scope.mass*gravity,enabled_collision_geometry_ids=target_geoms,
          enabled_collision_surfaces=[geometry_cache[g] for g in target_geoms],
          contacted_geometry_ids=sorted(touched),
          volume_authority='Per-geometry compiled primitive or convex hull volume only; no solid union/asset volume inferred',
          functional_joint=functional),
        actual_response=dict(endpoint_count=len(rows),contact_known_endpoint_count=len(known),
          relative_displacement_m=end['relative_position_m']-start['relative_position_m'],
          relative_rotation_rad=float(Rotation.from_matrix(end['relative_rotation']@start['relative_rotation'].T).magnitude()),
          relative_frame=reference_object_id or 'world',
          relative_frame_authority=(reference_binding.get('reference_scope','tracked_object')
                                    if reference_binding is not None else 'world'),
          relative_hand_motion=relative_hand_motion,actor_loads=actor_summary,
          contact_detail='All patches contribute to aggregates; up to eight strongest sample patches per actor/endpoint are copied here. Exact contacts remain in the signed indexed archive.',
          unknown='Constraint reactions, unobserved inter-endpoint forces and unmeasured friction capacity are unresolved; use read_operation_trial_contacts for solver-step support changes and effort/constraint evidence.'),
        contact_read_io=io,rows=rows)


def compare_responses(before,after):
    """Compare actual response in matching source windows; no hand-fidelity or metric gate."""
    keys=('event_id','object_id','reference_object_id','interval_s')
    if (any(before.get(k)!=after.get(k) for k in keys)
            or any(x.get('report_kind')!='object_operation_response' for x in (before,after))):
        raise ValueError('Use two actual target responses on the same source node, object, reference and window.')
    if [r['time_s'] for r in before['rows']] != [r['time_s'] for r in after['rows']]:
        raise ValueError('Actual source endpoint clocks differ; compare with explicit resampling.')
    if before['reference_version']==after['reference_version']:
        raise ValueError('Use observations from different control versions.')
    def act(row):
        return {a['actor']:a for a in row['actual_response']['actor_loads']}
    actors0,actors1=act(before),act(after)
    def values(d,k):
        return d.get(k,{}).get('mean_wrench_world_about_com')
    by_actor=[dict(actor=k,mean_wrench_before=values(actors0,k),mean_wrench_after=values(actors1,k),
        contact_endpoints_before=actors0.get(k,{}).get('loaded_endpoints'),
        contact_endpoints_after=actors1.get(k,{}).get('loaded_endpoints'))
        for k in sorted(actors0.keys()|actors1.keys())]
    a,b=before['actual_response'],after['actual_response']
    def values_rel(x):
        return {k:x[k] for k in ('relative_displacement_m','relative_rotation_rad','contact_known_endpoint_count')}
    return dict(object_id=before['object_id'],event_id=before['event_id'],interval_s=before['interval_s'],
                before=values_rel(a),after=values_rel(b),actors=by_actor,
                note='A missing participant is not an inferred zero when source contact coverage is incomplete. Compare functional progress and actual geometry separately; this is not an automatic acceptance decision.')
