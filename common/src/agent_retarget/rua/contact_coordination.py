"""Six-actor native kinematic contact evidence, never a grasp-success oracle."""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import os
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation

ACTORS=('thumb','index','middle','ring','pinky','palm')
GEOMETRY_PANELS = ('distances', 'distance_kind', 'poses', 'palms', 'support_distance', 'support_id')


def coordination(clock,object_poses,material_points_world):
    """Compare velocity at the SAME spatial location, including rigid rotation.

    Equal scalar speeds do not prove coordination; a turning rigid grasp need
    not give its centre and fingers equal linear velocities. Frame derivatives
    are diagnostic estimates with finite-sampling error, not measured forces.
    """
    t=np.asarray(clock,float);poses=np.asarray(object_poses,float);points=np.asarray(material_points_world,float)
    if len(t)<3 or poses.shape!=(len(t),4,4) or points.shape[0]!=len(t) or points.shape[-1]!=3 or np.any(np.diff(t)<=0):
        raise ValueError('At least three consistent increasing native timestamps and finite material points required')
    if not np.isfinite(poses).all() or not np.isfinite(points).all():raise ValueError('Unknown samples cannot be zero-filled')
    v=np.gradient(poses[:,:3,3],t,axis=0,edge_order=2)
    rot=poses[:,:3,:3];omega=np.empty((len(t),3))
    omega[1:-1]=Rotation.from_matrix(rot[2:]@rot[:-2].transpose(0,2,1)).as_rotvec()/(t[2:]-t[:-2])[:,None]
    omega[0]=Rotation.from_matrix(rot[1]@rot[0].T).as_rotvec()/(t[1]-t[0])
    omega[-1]=Rotation.from_matrix(rot[-1]@rot[-2].T).as_rotvec()/(t[-1]-t[-2])
    pv=np.gradient(points,t,axis=0,edge_order=2)
    induced=v[:,None,:]+np.cross(omega[:,None,:],points-poses[:,None,:3,3])
    return dict(material_relative_velocity_world_mps=pv-induced,
        object_induced_point_velocity_world_mps=induced,actor_point_velocity_world_mps=pv,
        instantaneous_relative_position_object_m=np.einsum('tij,taj->tai',rot.transpose(0,2,1),points-poses[:,None,:3,3]))


def environment_witness(clock, distances, geometry_ids, phase_s, geometry_names):
    """Locate the actual sample and opposing geometry for a signed minimum."""
    start, stop = phase_s
    samples = np.flatnonzero((clock >= start) & (clock <= stop) & np.isfinite(distances) & (geometry_ids >= 0))
    if not len(samples):
        return None
    index = int(samples[np.argmin(distances[samples])])
    geometry = int(geometry_ids[index])
    return dict(native_index=index, source_time_s=float(clock[index]), signed_distance_m=float(distances[index]),
                opposing_geometry_id=geometry, opposing_geometry=geometry_names[str(geometry)])


def read_environment(report, measurement_file):
    """Recover the exact witness from an existing contact audit."""
    environment = dict(report['object_environment'])
    if 'minimum_witness' not in environment and measurement_file.is_file():
        with np.load(measurement_file, allow_pickle=False) as data:
            witness = environment_witness(data['time_s'], data['object_support_signed_distance_m'],
                data['object_support_geom_id'], report['diagnostic_phase_s'], environment['support_geom_names'])
        if witness and witness['signed_distance_m'] != environment.get('minimum_signed_distance_m'):
            raise ValueError('Retained native environment witness differs from the recorded minimum')
        environment['minimum_witness'] = witness
    return environment


def _enclosing_radii(model, indices):
    """Conservative radii about geom_xpos; unsupported or infinite shapes stay unbounded."""
    from mujoco import mjtGeom

    finite = {
        mjtGeom.mjGEOM_SPHERE: lambda size: size[0],
        mjtGeom.mjGEOM_CAPSULE: lambda size: size[0]+size[1],
        mjtGeom.mjGEOM_CYLINDER: lambda size: np.hypot(size[0],size[1]),
        mjtGeom.mjGEOM_BOX: np.linalg.norm,
        mjtGeom.mjGEOM_ELLIPSOID: np.max,
    }
    radii = []
    for geom in indices:
        kind = model.geom_type[geom]
        if kind == mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            vertices = model.mesh_vert[start:start+int(model.mesh_vertnum[mesh])]
            radius = np.linalg.norm(vertices,axis=1).max(initial=0.)
        else:
            bound = finite.get(kind)
            radius = bound(model.geom_size[geom]) if bound is not None else np.inf
        radii.append(radius)
    return np.asarray(radii)


def _environment_distance(model, data, objects, supports, object_radii, support_radii):
    """Keep every possible overlap and query until remaining pairs cannot beat an exact gap."""
    from .native_distance_witness import query

    if not len(objects) or not len(supports):
        return np.nan,-1,0
    supports = np.asarray(supports,dtype=int)
    centers = data.geom_xpos[supports]
    best, support_id, excluded = np.inf,-1,0
    exact = np.inf
    for geom, radius in zip(objects,object_radii):
        gap = np.linalg.norm(centers-data.geom_xpos[geom],axis=1)-radius-support_radii
        order = np.argsort(gap,kind='stable')
        for offset, index in enumerate(order):
            # Nonpositive bounds include possible penetration and always
            # require the existing native signed-distance check.
            if gap[index] > max(0.,exact)+1e-7:
                excluded += len(order)-offset
                break
            support = supports[index]
            result = query(model,data,geom,support)
            distance = result['distance_m']
            if distance is None:
                continue
            if result['kind']=='native_signed_surface_distance':
                exact = min(exact,distance)
            if (distance < best or (distance == best and support < support_id)):
                best, support_id = distance,support
    return (best if support_id>=0 else np.nan),support_id,excluded


def _actor_pairs(model, hand_geoms, object_geoms):
    hand = np.repeat(hand_geoms, len(object_geoms)).astype(int)
    objects = np.tile(object_geoms, len(hand_geoms)).astype(int)
    radii = _enclosing_radii(model, hand) + _enclosing_radii(model, objects)
    return hand, objects, radii


def _nearest_actor_pair(model, data, pairs, *, exact_only=False, invalid=None):
    """Measure possible overlaps and contenders for the nearest exact surface."""
    from .native_distance_witness import query

    hands, objects, radii = pairs
    lower = np.linalg.norm(data.geom_xpos[hands]-data.geom_xpos[objects], axis=1)-radii
    order = np.argsort(lower, kind='stable')
    best = None
    exact = np.inf
    unknown = False
    for offset, index in enumerate(order):
        if lower[index] > max(0., exact)+1e-7:
            return best, unknown, len(order)-offset
        hg, og = int(hands[index]), int(objects[index])
        result = query(model, data, hg, og)
        distance = result['distance_m']
        native = result['kind'] == 'native_signed_surface_distance'
        if native:
            exact = min(exact, distance)
        elif invalid is not None:
            invalid(hg, og, result)
        if distance is None:
            unknown = True
        elif (native or not exact_only) and (best is None or (distance, hg, og) < best[:3]):
            best = (distance, hg, og, result)
    return best, unknown, 0


def _read_geometry_cache(cache, binding):
    from agent_retarget.common import digest

    if cache is None or not (cache/'GEOMETRY.json').is_file():
        return None, {}
    try:
        receipt = json.loads((cache/'GEOMETRY.json').read_text())
        path = cache/'GEOMETRY.npz'
        if receipt['binding'] == binding and digest(path) == receipt['measurements_sha256']:
            with np.load(path, allow_pickle=False) as data:
                return {name: data[name].copy() for name in GEOMETRY_PANELS}, receipt['diagnostics']
    except (OSError, ValueError, KeyError):
        pass
    return None, {}


def _write_geometry_cache(cache, binding, arrays, diagnostics):
    from agent_retarget.storage_pressure import durable_write
    return durable_write(_commit_geometry_cache, cache, binding, arrays, diagnostics)


def _commit_geometry_cache(cache, binding, arrays, diagnostics):
    from agent_retarget.common import digest, dump

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as stream:
        partial = Path(stream.name)
        try:
            atomic_npz(np.savez_compressed, stream, **arrays)
            stream.flush()
            sha = digest(partial)
            os.replace(partial, cache/'GEOMETRY.npz')
            dump(cache/'GEOMETRY.json', dict(binding=binding, measurements_sha256=sha, diagnostics=diagnostics))
        finally:
            partial.unlink(missing_ok=True)


def audit(preview,hand,object_id,interval_s,output,*,near_band_m=.008,geometry_cache=None):
    """Scan full native reference; identify named actor changes in a given phase.

    near_band_m is a reported diagnostic band, not a new acceptance threshold.
    The operator/agent must explain genuine rolling, regrasp and release from
    original observations. Every penetration remains a signed measurement.
    """
    import mujoco
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.common import dump,digest
    preview,output=Path(preview),Path(output);output.mkdir(parents=True,exist_ok=False)
    input_sha256 = {str(preview/name):digest(preview/name) for name in ('reference.npz','model.mjb','BINDINGS.json')}
    cache = Path(geometry_cache) if geometry_cache is not None else None
    binding_key = dict(schema='dex-native-contact-geometry-panels-v1', inputs=input_sha256,
                       hand=hand, object_id=object_id)
    shared, diagnostics = _read_geometry_cache(cache, binding_key)
    with np.load(preview/'reference.npz',allow_pickle=False) as z:
        q=z['qpos'].copy();clock=z['time_s'].copy()
    if not 0<=interval_s[0]<interval_s[1]<=clock[-1] or near_band_m<=0:raise ValueError('An explicit observed source interval and positive diagnostic band required')
    model=mujoco.MjModel.from_binary_path(str(preview/'model.mjb'));data=mujoco.MjData(model)
    bound=hands(model)[hand];bindings=json.loads((preview/'BINDINGS.json').read_text());binding=next(b for b in bindings if str(b['object_id'])==object_id)
    body=int(binding['body_id']);objects=[g for g in range(model.ngeom) if int(model.geom_bodyid[g])==body and not (model.geom(g).name or '').endswith('_visual')]
    groups={a:[g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('collision_hand_'+hand+'_'+a)] for a in ACTORS}
    pairs = {actor:_actor_pairs(model, geoms, objects) for actor, geoms in groups.items()}
    other_roots={int(b['body_id']) for b in bindings if str(b['object_id'])!=object_id}
    supports=[]
    for g in range(model.ngeom):
        if g in objects or (model.geom(g).name or '').endswith('_visual'):continue
        body_id=int(model.geom_bodyid[g]);current=body_id;fixed=True
        while current:
            if model.body_jntnum[current] or model.body_mocapid[current]>=0:fixed=False;break
            current=int(model.body_parentid[current])
        if (fixed and (model.geom_contype[g] or model.geom_conaffinity[g])) or body_id in other_roots:supports.append(g)
    object_radii = _enclosing_radii(model,objects)
    support_radii = _enclosing_radii(model,supports)
    take=np.flatnonzero((clock>=interval_s[0])&(clock<=interval_s[1]));middle=int(take[len(take)//2])
    data.qpos[:]=q[middle];mujoco.mj_fwdPosition(model,data)
    witnesses={}
    for actor,geoms in groups.items():
        best, _, _ = _nearest_actor_pair(model, data, pairs[actor], exact_only=True)
        if best is not None:
            _,hg,og,result=best
            seg=np.asarray(result['witness'])
            witnesses[actor]=dict(hand_geom=hg,object_geom=og,
                hand_local_point=data.geom_xmat[hg].reshape(3,3).T@(seg[:3]-data.geom_xpos[hg]),
                object_local_point=data.xmat[body].reshape(3,3).T@(seg[3:]-data.xpos[body]))
        elif geoms:
            # Geometry-centre material tracking remains available while its
            # disputed nearest-surface measurement stays separately unknown.
            witnesses[actor]=dict(hand_geom=geoms[0],object_geom=None,hand_local_point=np.zeros(3),
                object_local_point=None,surface_anchor_unavailable=True)
    points = np.full((len(clock),6,3),np.nan)
    if shared is None:
        distances=np.full((len(clock),6),np.nan);distance_kind=np.zeros((len(clock),6),np.uint8)
        poses=np.repeat(np.eye(4)[None],len(clock),axis=0);support_distance=np.full(len(clock),np.nan);support_id=np.full(len(clock),-1,int)
        palms=np.zeros((len(clock),4,4));palms[:,3,3]=1.
    else:
        distances, distance_kind, poses, palms, support_distance, support_id = (
            shared[name] for name in GEOMETRY_PANELS)
    invalid_queries = diagnostics.get('numerical_witness_anomalies', [])
    lower_bound_count = diagnostics.get('positive_separation_lower_bounds_used', 0)
    avoided_environment_queries = diagnostics.get('provably_far_environment_pairs_skipped', 0)
    avoided_actor_queries = diagnostics.get('provably_nonwinning_actor_pairs_skipped', 0)
    for i,pose in enumerate(q):
        data.qpos[:]=pose
        if shared is None:
            mujoco.mj_fwdPosition(model,data)
            poses[i,:3,:3]=data.xmat[body].reshape(3,3);poses[i,:3,3]=data.xpos[body]
            pb=bound['palm_body'];palms[i,:3,:3]=data.xmat[pb].reshape(3,3);palms[i,:3,3]=data.xpos[pb]
            support_distance[i],support_id[i],excluded = _environment_distance(
                model,data,objects,supports,object_radii,support_radii)
            avoided_environment_queries += excluded
        else:
            mujoco.mj_kinematics(model,data)
        for k,actor in enumerate(ACTORS):
            witness=witnesses.get(actor)
            if witness is None:continue
            g=witness['hand_geom'];points[i,k]=data.geom_xmat[g].reshape(3,3)@witness['hand_local_point']+data.geom_xpos[g]
            if shared is not None:
                continue
            def record_invalid(hg, og, result):
                nonlocal lower_bound_count
                lower_bound_count += int(result['kind']=='strict_separating_axis_lower_bound')
                if len(invalid_queries)<12:
                    invalid_queries.append(dict(time_s=float(clock[i]),actor=actor,
                        hand_geom=model.geom(hg).name,object_geom=model.geom(og).name,**result))

            best, unknown, excluded = _nearest_actor_pair(model,data,pairs[actor],invalid=record_invalid)
            avoided_actor_queries += excluded
            if best is not None and not unknown:
                distances[i,k]=best[0]
                distance_kind[i,k]=1 if best[3]['kind']=='native_signed_surface_distance' else 2
    if cache is not None and shared is None:
        _write_geometry_cache(cache, binding_key, dict(zip(GEOMETRY_PANELS,
            (distances, distance_kind, poses, palms, support_distance, support_id))),
            dict(numerical_witness_anomalies=invalid_queries, positive_separation_lower_bounds_used=lower_bound_count,
                 provably_far_environment_pairs_skipped=avoided_environment_queries,
                 provably_nonwinning_actor_pairs_skipped=avoided_actor_queries))
    available=np.isfinite(points).all(axis=(0,2));measure=coordination(clock,poses,points[:,available])
    speed=np.linalg.norm(measure['material_relative_velocity_world_mps'],axis=-1)
    summaries=[]
    available_names=np.asarray(ACTORS)[available].tolist()
    for k,a in enumerate(ACTORS):
        if not available[k]:summaries.append(dict(actor=a,available=False,reason='No named native collision geometry; not zero-filled'));continue
        relative=speed[take,available_names.index(a)];d=distances[take,k];finite=np.isfinite(d)
        summaries.append(dict(actor=a,available=True,minimum_signed_surface_distance_m=float(np.min(d[finite])) if finite.any() else None,
            maximum_surface_separation_m=float(np.max(d[finite])) if finite.any() else None,maximum_penetration_m=float(max(0.,-np.min(d[finite]))) if finite.any() else None,
            unknown_surface_distance_frames=int(np.sum(~finite)),
            positive_lower_bound_frames=int(np.sum(distance_kind[take,k]==2)),
            material_relative_speed_mps_p95=float(np.quantile(relative,.95)),material_relative_speed_mps_max=float(max(relative)),
            largest_separation_time_s=float(clock[take[np.nanargmax(d)]]) if finite.any() else None))
    role_changes=[];previous=None
    for i in take:
        near=[a for k,a in enumerate(ACTORS) if available[k] and distance_kind[i,k]==1 and abs(distances[i,k])<=near_band_m]
        penetrating=[a for k,a in enumerate(ACTORS) if available[k] and distance_kind[i,k]==1 and distances[i,k]<0]
        if near!=previous:role_changes.append(dict(time_s=float(clock[i]),near_actors=near,penetrating_actors=penetrating,
            unknown_actors=[a for k,a in enumerate(ACTORS) if distance_kind[i,k]==0 or (distance_kind[i,k]==2 and distances[i,k]<=near_band_m)]))
        previous=near
    relative_position=np.einsum('tij,tj->ti',palms[:,:3,:3].transpose(0,2,1),poses[:,:3,3]-palms[:,:3,3])
    atomic_npz(np.savez_compressed, output/'MEASUREMENTS.npz',time_s=clock,actor_names=np.asarray(ACTORS),
        signed_actor_surface_distance_m=distances,distance_kind_unknown_exact_lower_bound=distance_kind,object_poses_world=poses,palm_poses_world=palms,
        material_actor_names=np.asarray(available_names),object_support_signed_distance_m=support_distance,
        object_support_geom_id=support_id,**measure)
    support_names = {str(g): model.geom(g).name or str(g) for g in supports}
    worst_environment = environment_witness(clock, support_distance, support_id, interval_s, support_names)
    result=dict(schema='dex-six-actor-contact-coordination-v1',source_preview=str(preview),
        input_sha256=input_sha256, shared_full_clock_geometry_reused=shared is not None,
        complete_native_frames=len(clock),complete_source_interval_s=[float(clock[0]),float(clock[-1])],
        diagnostic_phase_s=list(map(float,interval_s)),hand=hand,object_id=object_id,
        diagnostic_near_band_m=near_band_m,actors=summaries,role_changes=role_changes,
        numerical_witness_anomalies=invalid_queries,positive_separation_lower_bounds_used=lower_bound_count,
        provably_nonwinning_actor_pairs_skipped=avoided_actor_queries,
        distance_semantics='Signed native surface distance when scalar/witness agree; otherwise explicit strict positive separation lower bound or NaN/unknown. Lower bounds are not exact gaps and cannot prove contact.',
        object_in_palm_translation_range_m=np.ptp(relative_position[take],axis=0).tolist(),
        object_environment=dict(minimum_signed_distance_m=worst_environment['signed_distance_m'] if worst_environment else None,
            maximum_nearest_support_separation_m=float(np.nanmax(support_distance[take])) if worst_environment else None,
            support_geom_names=support_names, minimum_witness=worst_environment,
            provably_far_pairs_skipped=avoided_environment_queries,
            negative_means_environment_interpenetration=True,support_or_force_not_certified=True),
        material_points_reference_time_s=float(clock[middle]),
        semantics='Five fingers plus palm separately; signed geometry, fixed material-point relative velocity including angular transport, and actor-role transitions. Nearest distance is not support, force closure or task acceptance.',
        unobserved_sliding_or_rolling_requires_original_image_review=True,
        candidate_accepted=False,physics_steps=0,model_or_reference_modified=False)
    dump(output/'REPORT.json',result);return result
