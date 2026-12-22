"""Optional numerical workbench helpers; inputs are original sealed measured data.
No integration and no acceptance policy."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

from pathlib import Path


class _RecordedSamples(dict):
    """A materialized result, already independent of open file handles."""
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _RecordedPoses(type(Path())):
    """Existing immutable NPZ path, also indexable like draft arrays. No open descriptors."""
    def keys(self):
        if not hasattr(self,'_names'):
            with np.load(self,allow_pickle=False) as src:
                self._names=tuple(src.files)
        return self._names

    def __iter__(self):
        return iter(self.keys())

    def __getitem__(self,key):
        if key=='reference_source_time_s' and key not in self.keys():
            key='time_s'
        if key not in self.keys():raise KeyError(key)
        if not hasattr(self,'_samples'):self._samples={}
        if key not in self._samples:
            with np.load(self,allow_pickle=False) as src:
                value=src[key]
            value.setflags(write=False)
            self._samples[key]=value
        return self._samples[key]

    def get(self,key,default=None):
        return self[key] if key in self.keys() else default


def recorded_probe(result, *, window=None, relative_to=None, object_id=None, object_ids=None,
                   original_reference='/inputs/original_native_reference.npz'):
    """Use exact mounted siblings of one recorded trial. No selection or replay.

    object_id selects a different tracked body's GT/pose from this same
    physical archive; object_ids adds more tracked bodies. trace and rows
    always describe the original probe target's recorded contact/load data.
    """
    from pathlib import Path
    import mujoco
    import re
    result=Path(result)
    if not re.fullmatch(r'probe_[a-f0-9]{20}_[a-f0-9]{64}_result[.]json',result.name):
        raise ValueError('Use the same probe result.json mount, not a draft or another parent.')
    prefix=result.name.removesuffix('result.json')
    def file(name):return result.with_name(prefix+name)
    trace=load_trace(result)
    oid=trace['target'] if object_id is None else object_id
    model=mujoco.MjModel.from_binary_path(str(file('model.mjb')))
    ids=list(dict.fromkeys([oid,*(object_ids or [])]))
    gt=object_gt(model,file('poses.npz'),file('BINDINGS.json'),object_ids=ids,
                 relative_pairs=[] if relative_to is None else [(oid,relative_to)],
                 window=window,original_reference=original_reference)
    from agent_retarget.common import digest
    if digest(file('model.mjb'))!=trace['visual_state']['model_sha256'] or digest(file('poses.npz'))!=trace['visual_state']['sha256']:
        raise ValueError('Load poses and model belonging to this exact probe.')
    rows=[row for row in trace['observations'] if gt['time_s'][0]<=row['time_s']<=gt['time_s'][-1]]
    if not np.array_equal(gt['time_s'],[row['time_s'] for row in rows]):raise ValueError('Unaligned probe times')
    mechanics=trace['compiled_mechanics'].get(oid)
    if mechanics:
        body=mechanics['body']
    else:
        bindings=json.loads(file('BINDINGS.json').read_text())
        records=bindings if isinstance(bindings,list) else bindings['objects']
        body=next(row['body_name'] for row in records if row['object_id']==oid)
    poses=_RecordedPoses(file('poses.npz'))
    clock=poses['time_s'];t=gt['time_s']
    start=int(np.searchsorted(clock,t[0]));span=slice(start,start+len(t))
    if not np.array_equal(clock[span],t):
        raise ValueError('Use aligned probe state and command samples.')
    # Same top-level convenience names as recorded_draft, while preserving
    # the original full archive under poses. Views are read-only.
    return _RecordedSamples(model=model,trace=trace,body=body,rows=rows,time_s=t,
                gt=gt,object_id=oid,poses=poses,errors=gt['objects'][oid],
                qpos=poses['qpos'][span],qvel=poses['qvel'][span],ctrl=poses['ctrl'][span])


def endpoint_pose(model, data, scratch=None):
    """Return body, geom and site frames at the integrated qpos in separate MjData.

    After mj_step, read solver contacts and forces from data. Read endpoint
    x* fields from this result. Reuse scratch in a loop and copy saved views.
    Position-stage contacts in scratch carry no measured load.
    """
    import mujoco as mj
    if scratch is None:
        scratch = mj.MjData(model)
    if data is scratch or data.model is not model or scratch.model is not model:
        raise ValueError('Use separate MjData instances for the same model.')
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, state, spec)
    mj.mj_setState(model, scratch, state, spec)
    mj.mj_fwdPosition(model, scratch)
    return scratch


def sim_frame(model, archive, k, *, bodies=(), hands=(), trace=None):
    """One saved endpoint, all coordinates and selected bodies. No forward dynamics.
    Use a loaded array mapping or NPZ. For a probe supply trace to join real per-object loads.
    End-pose FK is separate from last solver-step forces. Absent effort entries are unknown.
    """
    import mujoco as mj
    from ..retarget.hand_model import inventory,joint_record
    from ..retarget.kinematic import contact_capable_geometries
    from ..rigid_load import RigidLoadScope
    from contextlib import nullcontext
    from collections.abc import Mapping
    with (nullcontext(archive) if isinstance(archive,Mapping) else np.load(archive,allow_pickle=False)) as a:
        time=a['reference_source_time_s' if 'reference_source_time_s' in a else 'time_s']
        n=len(time)
        if not isinstance(k,(int,np.integer)) or not -n<=k<n:raise ValueError('Choose a measured sample index.')
        k=int(k)%n
        def sample(key,width):
            x=a[key]
            if x.shape!=(n,width) or not np.isfinite(x[k]).all():raise ValueError('Mismatched recorded '+key)
            return x[k].copy()
        q=sample('qpos',model.nq); v=sample('qvel',model.nv); u=sample('ctrl',model.nu)
        forces={key:sample(key,model.nu if key=='actuator_force' else model.nv)
                for key in ('actuator_force','qfrc_actuator','qfrc_bias','qfrc_passive','qfrc_constraint') if key in a}
    d=mj.MjData(model);d.qpos[:]=q;d.qvel[:]=v
    # geom and site frames at the actual endpoint, no integration or reconstructed loads.
    mj.mj_fwdPosition(model,d)
    if hands=='both':hands=('left','right')
    elif isinstance(hands,str):hands=(hands,)
    if isinstance(bodies,(str,int,np.integer)):bodies=(bodies,)
    profiles={side:inventory(model,side) for side in hands}
    chosen=set()
    for b in bodies:
        if isinstance(b,str):b=model.body(b).id
        if not isinstance(b,(int,np.integer)) or not 0<int(b)<model.nbody:raise ValueError('Unknown compiled body')
        chosen.add(int(b))
    for h in profiles.values():
        chosen.add(int(h['palm_body']))
        if h['palm_site']>=0:
            h['palm_site_world']=(d.site_xpos[h['palm_site']].copy(),d.site_xmat[h['palm_site']].reshape(3,3).copy())
        for part in h['actors'].values():
            chosen.update(int(model.geom_bodyid[s['geometry_id']]) for s in part['surfaces'])
        for joint in h['wrist_coordinates']+[x for part in h['actors'].values() for x in part['joints']]:
            chosen.add(int(model.jnt_bodyid[joint['id']]))
    enabled=contact_capable_geometries(model)
    components={};geometries={};joints={}
    for b in sorted(chosen):
        scope=RigidLoadScope(model,b)
        com=scope.center(d) if scope.mass>0 else None
        inertia=np.zeros((3,3))
        if com is not None:
            for idx,mass in zip(scope.ids,scope.masses):
                R=d.ximat[idx].reshape(3,3);r=d.xipos[idx]-com
                inertia+=R@np.diag(model.body_inertia[idx])@R.T+mass*(np.eye(3)*np.dot(r,r)-np.outer(r,r))
        ids=[g for idx in scope.ids for g in range(int(model.body_geomadr[idx]),int(model.body_geomadr[idx]+model.body_geomnum[idx]))]
        components[b]=dict(body=model.body(b).name,scope=scope.describe(),position_m=d.xpos[b].copy(),
             rotation=d.xmat[b].reshape(3,3).copy(),com_world_m=com,gravity_force_N=scope.mass*model.opt.gravity,
             inertia_world_kg_m2=inertia if com is not None else None,geoms=ids)
        for g in ids:
            mid=int(model.geom_matid[g])
            geometries[g]=dict(name=model.geom(g).name,body_id=int(model.geom_bodyid[g]),
                contact_capable=g in enabled,material=model.mat(mid).name if mid>=0 else None,
                friction=model.geom_friction[g].copy(),condim=int(model.geom_condim[g]),
                solref=model.geom_solref[g].copy(),solimp=model.geom_solimp[g].copy(),
                position_m=d.geom_xpos[g].copy(),rotation=d.geom_xmat[g].reshape(3,3).copy())
        for j in range(int(model.body_jntadr[b]),int(model.body_jntadr[b]+model.body_jntnum[b])):
            rec=joint_record(model,j)
            p=int(model.jnt_qposadr[j]);s=int(model.jnt_dofadr[j])
            qs=slice(p,int(model.jnt_qposadr[j+1]) if j+1<model.njnt else model.nq)
            ds=slice(s,int(model.jnt_dofadr[j+1]) if j+1<model.njnt else model.nv)
            for drive in rec['actuators']:
                a=drive['id'];drive['ctrl']=u[a]
                if 'actuator_force' in forces:drive['actuator_force']=forces['actuator_force'][a]
            joints[j]=dict(rec,qpos=q[qs],qvel=v[ds],axis_world=d.xaxis[j].copy(),anchor_world=d.xanchor[j].copy(),
                           damping=model.dof_damping[ds].copy(),frictionloss=model.dof_frictionloss[ds].copy(),
                           **{key:x[ds] for key,x in forces.items() if key.startswith('qfrc_')})
    out=dict(time_s=float(time[k]),qpos=q,qvel=v,ctrl=u,hands=profiles,bodies=components,
             joints=joints,geoms=geometries,solver_endpoint=forces)
    if trace is not None:
        rows=trace['observations']
        if len(rows)!=n or rows[k]['time_s']!=time[k]:raise ValueError('Use the same recorded time and object trace.')
        out['measured']=rows[k]
    return out


def _draft_hand_loads(model, archive, ids, objects, count):
    # Per compiled hand body, sampled at the same control endpoints as forces.
    # Columns are normal N, world force N and world moment about object COM Nm.
    with np.load(archive, allow_pickle=False) as data:
        if 'hand_rows' not in data:
            return None
        rows, start = data['hand_rows'], int(data['hand_start'])
    if not 0 <= start <= count or rows.ndim != 2 or rows.shape[1] != 10 or not np.isfinite(rows).all():
        raise ValueError('Invalid measured hand rows.')
    frame, obj, geom = rows[:, :3].astype(np.int64).T
    if (not np.array_equal(rows[:, :3], np.column_stack((frame, obj, geom)))
            or np.any((frame < start) | (frame >= count)) or np.any((obj < 0) | (obj >= len(objects)))
            or np.any((geom < 0) | (geom >= model.ngeom)) or np.any(rows[:, 3] <= 0)):
        raise ValueError('Unbound hand contact in draft.')
    from agent_retarget.contact_observation import contact_groups
    groups = contact_groups(model)
    hand = {g: model.body(int(model.geom_bodyid[g])).name or 'body_' + str(model.geom_bodyid[g])
            for g, group in enumerate(groups) if group.startswith(('left_', 'right_'))}
    if not set(geom).issubset(hand):
        raise ValueError('Invalid hand geometry in draft.')
    blank = np.zeros((count, 7))
    blank[:start] = np.nan
    blank.setflags(write=False)
    result = {}
    for i, oid in enumerate(objects):
        if str(oid) not in ids:
            continue
        parts = dict.fromkeys(hand.values(), blank)
        mask = obj == i
        for g in np.unique(geom[mask]):
            name = hand[g]
            if parts[name] is blank:
                parts[name] = blank.copy()
            use = mask & (geom == g)
            np.add.at(parts[name], frame[use], rows[use, 3:])
        result[str(oid)] = parts
    return result


def recorded_draft(archive, *, object_ids=None, relative_pairs=(), inputs='/inputs'):
    """One measured draft. time_s indexes control edits; measured_time_s preserves exact integrator stamps."""
    import mujoco
    from pathlib import Path
    from agent_retarget.common import digest
    root=Path(inputs); path=Path(archive)
    if not path.name.endswith('execution.npz'):raise ValueError('Use the sealed diagnostic execution.npz.')
    prefix=path.name.removesuffix('execution.npz')
    def src(name):
        # The two published draft aliases use response.npz. Addressed archives
        # use the original filename. Keep the sealed digest key in both cases.
        if name=='DRAFT_RESPONSE.npz' and prefix in ('draft_','retained_draft_'):
            name='response.npz'
        return path.with_name(prefix+name)
    report=json.loads(src('EXECUTION.json').read_bytes())
    if report.get('scope')!='full_control_draft_diagnostic' or report.get('independently_replayed') is not False:
        raise ValueError('Expected diagnostic draft, not a formal replay. For a replay use probe_trace.object_gt with its actual model, execution and bindings, or replay_load_intervals for loads.')
    for key,file in (('execution.npz',path),('model.mjb',root/'compiled_model.mjb'),
                     ('protocol.json',src('protocol.json')),('DRAFT_RESPONSE.npz',src('DRAFT_RESPONSE.npz'))):
        if digest(file)!=report['input_sha256'][key]:raise ValueError('Different draft input '+key)
    expected=json.loads(src('protocol.json').read_bytes())['reference_sha256']
    clock_ref=root/'compiled_reference.npz'
    if digest(clock_ref)!=expected:
        import re
        clock_ref=src('reference.npz')
        if (not re.fullmatch(r'draft_[a-f0-9]{64}_',prefix) or not clock_ref.is_file()
                or digest(clock_ref)!=expected):
            raise ValueError('Use the explicit control_reference of this draft for recorded_draft.')
    model=mujoco.MjModel.from_binary_path(str(root/'compiled_model.mjb'))
    poses=load_arrays(path,'qpos','qvel','ctrl','reference_source_time_s','ticks')
    t=poses['reference_source_time_s']
    loads=load_arrays(src('DRAFT_RESPONSE.npz'),'source_time_s','object_ids','groups','wrench_world_com')
    if not np.array_equal(t,loads['source_time_s']):raise ValueError('Mismatched draft force and observation clocks.')
    mapping=json.loads((root/'compiled_BINDINGS.json').read_bytes())
    bodies={x['object_id']:x['body_name'] for x in mapping if x.get('body_name')}
    with np.load(root/'original_native_reference.npz',allow_pickle=False) as z:
        original={k:z[k] for k in ('qpos','time_s','object_ids','object_poses')}
    ids=list(object_ids) if object_ids is not None else [str(o) for o in original['object_ids'] if str(o) in bodies]
    gt=object_gt(model,poses,root/'compiled_BINDINGS.json',object_ids=ids,relative_pairs=relative_pairs,
                 original_reference=original,terminal_hold=True)
    forces={str(oid):{str(group):loads['wrench_world_com'][:,j,k] for k,group in enumerate(loads['groups'])}
            for j,oid in enumerate(loads['object_ids'])}
    # An integrated clock can drift a few ps across a protected decimal boundary.
    # Only map one-to-one control ticks, never resample measured states or loads.
    with np.load(clock_ref,allow_pickle=False) as compiled:
        controls=compiled['time_s'][1:]
    edit_t=t
    if (t.shape==controls.shape and np.all(np.diff(controls)>0)
            and np.allclose(t,controls,rtol=0,atol=1e-9)):
        decimal=controls.round(9)
        edit_t=np.where(np.abs(decimal-controls)<=1e-13,decimal,controls)
        if not np.all(np.diff(edit_t)>0):edit_t=controls
    hand_loads = _draft_hand_loads(model, src('DRAFT_RESPONSE.npz'), gt['objects'], loads['object_ids'], len(t))
    return _RecordedSamples(model=model,poses=poses,bodies=bodies,gt=gt,forces=forces,time_s=edit_t,
                binding_by_object={row['object_id']: row for row in mapping},
                measured_time_s=t,qpos=poses['qpos'],qvel=poses['qvel'],ctrl=poses['ctrl'],hand_loads=hand_loads)


def load_arrays(path, *fields):
    """Materialize just the requested sealed NPZ fields once per program.

    Pass the returned mapping to state_samples/object_gt or index it directly.
    This avoids decompressing an entire trajectory for every loop iteration.
    """
    if not fields:
        raise ValueError('Name the arrays to use in this computation.')
    with np.load(path, allow_pickle=False) as archive:
        from pathlib import Path
        is_probe=Path(path).name.startswith('probe_') and Path(path).name.endswith('_poses.npz')
        return {k: archive['time_s' if is_probe and k=='reference_source_time_s' and k not in archive else k]
                for k in dict.fromkeys(fields)}


def load_trace(path):
    with open(path) as f:r=json.load(f)
    if r.get('scope')!='local_control_diagnostic':raise ValueError('Expected the actual short-window trace')
    return r

def support_series(trace, object_id=None):
    observations=trace['observations']
    time=np.asarray([r['time_s'] for r in observations])
    if object_id is not None and object_id!=trace['target']:
        if any(object_id not in r.get('related_observations',{}) for r in observations):
            raise ValueError(f'Endpoint loads not recorded for {object_id}; measured objects: {trace.get("measured_load_objects",[trace["target"]])}')
        observations=[r['related_observations'][object_id] for r in observations]
    groups=sorted({g for r in observations for g in r['wrenches_world_com']})
    return time,{g:np.asarray([r['wrenches_world_com'].get(g,[0]*6) for r in observations]) for g in groups}

def _range(t, e):
    return dict(first=float(e[0]),last=float(e[-1]),peak=float(e.max()),peak_s=float(t[e.argmax()]),
                largest_rise_s=float(t[1+np.argmax(np.diff(e))]) if len(e)>1 and np.max(np.diff(e))>0 else None)

def pose_errors(t,a,g):
    xyz=np.linalg.norm(a[:,:3]-g[:,:3],axis=1)
    angle=np.degrees((Rotation.from_quat(a[:,[4,5,6,3]]).inv()*Rotation.from_quat(g[:,[4,5,6,3]])).magnitude())
    return dict(position_m=_range(t,xyz),rotation_deg=_range(t,angle))

def _relative_poses(a, b):
    rot = Rotation.from_quat(b[:, [4, 5, 6, 3]]).inv()
    return np.c_[rot.apply(a[:, :3] - b[:, :3]),
                 (rot * Rotation.from_quat(a[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]]


def relative_errors(t,a,b,g,h):
    return pose_errors(t, _relative_poses(a, b), _relative_poses(g, h))


def object_pose_tracks(model, qpos, times, bindings, original, object_ids=None, *, terminal_hold=False):
    """Shared FK and registered target interpolation for an already measured clock."""
    from ..retarget.reference import resample_targets
    from ..scene_init.bindings import component_poses

    tracked = {str(row['object_id']): row for row in bindings
               if row.get('body_id') is not None or row.get('joint_id') is not None}
    source_ids = tuple(map(str, original['object_ids']))
    source_columns = {oid: column for column, oid in enumerate(source_ids)}
    if len(source_columns) != len(source_ids) or original['object_poses'].shape != (len(original['time_s']), len(source_ids), 7):
        raise ValueError('Original GT poses do not match unique source object IDs and clock.')
    ids = tuple(oid for oid in source_ids if oid in tracked) if object_ids is None else tuple(object_ids)
    missing = [oid for oid in ids if oid not in tracked or oid not in source_columns]
    if missing:
        raise ValueError(f'No registered same-clock GT for {missing}')
    clock = original['time_s']
    if np.any(times < clock[0] - 1e-8) or (not terminal_hold and np.any(times > clock[-1] + 1e-8)):
        raise ValueError('Measured source clock is outside the original GT clock.')
    target_time = np.clip(times, clock[0], clock[-1])
    rows = [tracked[oid] for oid in ids]
    actual = component_poses(model, qpos, rows)
    if ids != source_ids:
        indices = [source_columns[oid] for oid in ids]
        original = dict(original, object_ids=ids, object_poses=original['object_poses'][:, indices])
    target = resample_targets(model, original, rows, target_time, 0)
    return ids, actual, target, target_time


def object_gt(model, archive, bindings_path, *, object_ids, relative_pairs=(), window=None,
              original_reference='/inputs/original_native_reference.npz',
              position_threshold_m=None, rotation_threshold_deg=None, minimum_s=0., terminal_hold=False):
    """Read stored probe/draft/replay qpos on its source clock. No physics steps.

    Pass model, archive and bindings from the same workbench receipt. The
    original reference is a distinct input, independent of any control parent.
    actual_xyz_wxyz and target_xyz_wxyz are released-object poses. For
    MuJoCo body/geometry operations use actual_body_xyz_wxyz and
    target_body_xyz_wxyz (BINDINGS applied once). All are world poses.
    Relative vectors use actual and target counterpart-local poses. Post-source
    replay samples compare to the final GT pose with terminal_hold=True;
    target_time_s reports the exact source time used.
    A requested probe boundary can fall up to one local sample interval beyond
    the saved endpoints. Only saved samples are returned, with their coverage.
    """
    thresholds = [v for v in (position_threshold_m, rotation_threshold_deg) if v is not None]
    if not np.isfinite([minimum_s, *thresholds]).all() or min([minimum_s, *thresholds]) < 0:
        raise ValueError('Choose finite, nonnegative diagnostic thresholds and duration.')
    pairs = tuple(tuple(pair) for pair in relative_pairs)
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
        raise ValueError('Choose two distinct registered objects per relative pair.')
    ids = tuple(dict.fromkeys([*object_ids, *(oid for pair in pairs for oid in pair)]))
    if not ids:
        raise ValueError('Choose at least one registered object.')
    times, qpos = pose_samples(archive, nq=model.nq, source_clock=True)
    requested_window = None
    if window is not None:
        lo, hi = map(float, window)
        requested_window = (lo, hi)
        head = times[1] - times[0] if len(times) > 1 else 0.
        tail = times[-1] - times[-2] if len(times) > 1 else 0.
        if (not np.isfinite(requested_window).all() or lo > hi or
                lo < times[0] - head - 1e-8 or hi > times[-1] + tail + 1e-8):
            raise ValueError(f'Window outside recorded pose coverage [{times[0]}, {times[-1]}].')
        keep = (times >= lo - 1e-9) & (times <= hi + 1e-9)
        if not keep.any():
            raise ValueError('No measured pose samples in the chosen window.')
        times, qpos = times[keep], qpos[keep]
    if isinstance(bindings_path,(list,dict)):
        table=bindings_path
    else:
        with open(bindings_path) as stream:
            table=json.load(stream)
    from contextlib import nullcontext
    with (nullcontext(original_reference) if isinstance(original_reference,dict)
          else np.load(original_reference, allow_pickle=False)) as source:
        if 'object_poses' not in source:
            raise ValueError('The original reference has no delivered object GT.')
        original = {key: source[key] for key in ('time_s', 'object_ids', 'object_poses', 'qpos') if key in source}
    bindings = table if isinstance(table, list) else table['objects']
    ids, actual, target, target_time = object_pose_tracks(
        model, qpos, times, bindings, original, ids, terminal_hold=terminal_hold)

    def correction(a, g, frame):
        dx = g[:, :3] - a[:, :3]
        ra = Rotation.from_quat(a[:, [4, 5, 6, 3]])
        rg = Rotation.from_quat(g[:, [4, 5, 6, 3]])
        dr = (rg * ra.inv()).as_rotvec(degrees=True)
        position, angle = np.linalg.norm(dx, axis=1), np.linalg.norm(dr, axis=1)
        row = dict(frame=frame, actual_xyz_wxyz=a, target_xyz_wxyz=g,
                   translation_m=dx, rotation_vector_deg=dr, position_error_m=position, rotation_error_deg=angle)
        if position_threshold_m is not None:
            row['first_position_exceedance'] = _first_run(times, position > position_threshold_m, minimum_s)
        if rotation_threshold_deg is not None:
            row['first_rotation_exceedance'] = _first_run(times, angle > rotation_threshold_deg, minimum_s)
        return row

    # Canonical GT describes released objects. For MuJoCo FK and inertia,
    # expose the corresponding body origin and axes on the same clock.
    from ..scene_init.source_frame_registration import native_pose_targets
    by_id = {str(b['object_id']): b for b in bindings
             if b.get('body_id') is not None or b.get('joint_id') is not None}
    columns = {oid: index for index, oid in enumerate(ids)}
    def body_track(poses, binding):
        # Keep in-place body edits separate from the GT used for scoring.
        if 'body_from_source_m' not in binding:
            return poses.copy()
        return native_pose_targets(poses[:, None, :], [binding])[:, 0]

    objects = {}
    for oid, j in columns.items():
        binding = by_id[oid]
        obj = correction(actual[:, j], target[:, j], 'world')
        obj['actual_body_xyz_wxyz'] = body_track(actual[:, j], binding)
        obj['target_body_xyz_wxyz'] = body_track(target[:, j], binding)
        objects[oid] = obj
    return dict(time_s=times, target_time_s=target_time, requested_window_s=requested_window,
                sampled_window_s=(float(times[0]), float(times[-1])),
                objects=objects,
                relative_pairs={(a, b): correction(_relative_poses(actual[:, columns[a]], actual[:, columns[b]]),
                    _relative_poses(target[:, columns[a]], target[:, columns[b]]), b) for a, b in pairs})

def contact_series(path):
    """Real endpoint contact events. Use sample to index time_s, group/geom IDs to select."""
    with np.load(path,allow_pickle=False) as z: result=dict(z)
    sample=result['sample']
    time=result['time_s']
    if sample.ndim!=1 or np.any(sample<0) or np.any(sample>=len(time)):
        raise ValueError('Invalid event-to-endpoint sample index')
    result['event_time_s']=time[sample]
    return result


def state_samples(path, *, nq, fields=(), window=None, times_s=None, source_clock=False):
    """Read an immutable measured archive once and select aligned endpoint states.

    qpos and time_s are always returned. Request additional time-aligned arrays
    such as qvel and ctrl only when reconstructing a measured state. For actual
    recorded loads, use contact_series or load_trace instead. An uncovered
    request is an error. Save derived full series as a Job artifact before
    issuing independent reporting queries.
    """
    from contextlib import nullcontext
    with (nullcontext(path) if isinstance(path,dict) else np.load(path, allow_pickle=False)) as archive:
        for key in ('qpos', 'reference_qpos'):
            if key in archive:
                q = archive[key]
                if q.ndim == 2 and q.shape[1] == nq:
                    break
        else:
            raise ValueError('Saved poses do not match the selected compiled model')
        clock_keys = (('reference_source_time_s', 'source_time_s', 'time_s', 'times_s') if source_clock else
                      ('time_s', 'reference_source_time_s', 'source_time_s', 'times_s'))
        for key in clock_keys:
            if key in archive:
                t = np.asarray(archive[key]).ravel()
                if t.size == len(q):
                    break
        else:
            raise ValueError('Saved poses have no strictly increasing source clock')
        if not len(t) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError('Saved poses have no strictly increasing source clock')
        if window is not None and times_s is not None:
            raise ValueError('Choose a window or individual source times')
        if window is not None:
            lo, hi = map(float, window)
            if not np.isfinite([lo, hi]).all() or lo > hi or lo < t[0]-1e-7 or hi > t[-1]+1e-7:
                raise ValueError(f'Window outside recorded poses [{t[0]}, {t[-1]}]')
            ix = np.flatnonzero((t >= lo-1e-9) & (t <= hi+1e-9))
        elif times_s is not None:
            requested = np.asarray(times_s, dtype=float).ravel()
            if not np.isfinite(requested).all() or np.any(requested<t[0]-1e-7) or np.any(requested>t[-1]+1e-7):
                raise ValueError(f'Requested times outside recorded poses [{t[0]}, {t[-1]}]')
            ix = np.asarray([np.argmin(abs(t-x)) for x in requested], dtype=int)
        else:
            ix = np.arange(len(t))
        if not len(ix):
            raise ValueError('No measured pose samples in the chosen window')
        result = dict(time_s=t[ix], qpos=q[ix])
        for name in dict.fromkeys(fields):
            if name in result:
                continue
            if name not in archive:
                raise ValueError(f'Saved states have no {name!r} array')
            values = archive[name]
            if values.ndim == 0 or len(values) != len(t):
                raise ValueError(f'Saved {name!r} is not aligned with the selected clock')
            result[name] = values[ix]
        return result


def pose_samples(path, *, nq, window=None, times_s=None, source_clock=False):
    """Select saved poses on the requested clock, without interpolating them."""
    samples = state_samples(path, nq=nq, window=window, times_s=times_s,
                            source_clock=source_clock)
    return samples['time_s'], samples['qpos']


def surface_series(model, pose_path, object_body, pads, *, window=None, times_s=None,
                   target_geoms=None, relative_body=None, cutoff_m=.15):
    """Nearest geometry and material stations at saved poses, computed by FK only.
    pads: exact compiled geom names, chosen by the agent (can include all finger segments).
    target_geoms: optionally choose exact functional collision surfaces, not visual meshes.
    Distances >= cutoff are censored; missing witness points are NaN, not zero.
    Relative body motion (e.g. palm) is returned if requested. No force or pass verdict.
    """
    import mujoco as mj
    if not np.isfinite(cutoff_m) or cutoff_m <= 0:
        raise ValueError('cutoff_m must be a positive finite distance')
    body = model.body(object_body).id
    hands = [model.geom(name).id for name in pads]
    if not hands or len(set(hands)) != len(hands):
        raise ValueError('Choose distinct, actual compiled hand geoms')
    if target_geoms is None:
        surfaces = [int(g) for g in np.flatnonzero(
            (model.geom_bodyid == body) & ((model.geom_contype | model.geom_conaffinity) != 0))]
    else:
        surfaces = [model.geom(name).id for name in target_geoms]
        if any(model.geom_bodyid[g] != body for g in surfaces):
            raise ValueError('The chosen functional geoms must belong to object_body')
    if not surfaces or set(surfaces)&set(hands):
        raise ValueError('Choose actual target collision surfaces distinct from the pads')
    t, q = pose_samples(pose_path, nq=model.nq, window=window, times_s=times_s)
    data = mj.MjData(model)
    gaps = np.empty((len(t),len(hands)))
    hit = np.full(gaps.shape,-1,dtype=int)
    points = np.full((*gaps.shape,3),np.nan)
    centers = np.empty_like(points)
    local_pos = np.empty((len(t),3)) if relative_body else None
    local_rot = np.empty((len(t),3,3)) if relative_body else None
    object_pos = np.empty((len(t),3))
    relative_id = model.body(relative_body).id if relative_body else None
    segment = np.zeros(6)
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mj.mj_fwdPosition(model,data)
        origin = data.xpos[body]
        R = data.xmat[body].reshape(3,3)
        object_pos[i] = origin
        if relative_id is not None:
            P = data.xmat[relative_id].reshape(3,3)
            local_pos[i] = P.T @ (origin - data.xpos[relative_id])
            local_rot[i] = P.T @ R
        for j, pad in enumerate(hands):
            centers[i,j] = R.T @ (data.geom_xpos[pad]-origin)
            best = cutoff_m
            for g in surfaces:
                distance = mj.mj_geomDistance(model,data,g,pad,cutoff_m,segment)
                if distance < best:
                    best = distance
                    hit[i,j] = g
                    points[i,j] = R.T @ (segment[:3]-origin)
            gaps[i,j] = best
    return dict(time_s=t, gap_m=gaps, target_geom_id=hit, point_object_m=points,
                pad_center_object_m=centers, object_position_m=object_pos,
                relative_position_m=local_pos, relative_rotation=local_rot,
                pad_names=list(pads), target_geom_names={g:model.geom(g).name for g in surfaces},
                cutoff_m=cutoff_m, scope='saved_pose_FK_only')


def summed_wrench(trace, *, groups, object_id=None, window=None):
    """Sum selected *recorded* wrench groups in world coordinates at the object CoM.
    An absent group is not evidence of zero unless the archive recorded that group.
    """
    t, values = support_series(trace, object_id=object_id)
    groups = list(groups)
    if not groups or len(set(groups)) != len(groups) or any(k not in values for k in groups):
        raise ValueError(f'Choose distinct measured groups: {list(values)}')
    mask = np.ones(len(t),dtype=bool)
    if window is not None:
        lo,hi = map(float,window)
        if not np.isfinite([lo,hi]).all() or lo>hi or lo<t[0]-1e-7 or hi>t[-1]+1e-7:
            raise ValueError(f'Window outside recorded load samples [{t[0]}, {t[-1]}]')
        mask = (t>=lo-1e-9)&(t<=hi+1e-9)
    if not np.any(mask):
        raise ValueError('No measured loads in the chosen window')
    return t[mask], np.sum([values[k][mask] for k in groups],axis=0)


def measure_support_windows(trace, queries):
    """Batch the existing signed endpoint readings; contacts are whole-probe evidence.

    queries: [{object_id, window_s:[lo,hi]}]. Unknown recorded loads remain unknown.
    Hand-contact peaks are deduplicated by object and are not window-specific peaks.
    """
    if trace.get('scope')!='local_control_diagnostic' or not queries:
        raise ValueError('Choose a measured probe and a nonempty query list.')
    def loads(row):
        gravity=np.asarray(row['gravity_force_world_n'],float)
        weight=float(np.linalg.norm(gravity))
        up=-gravity/weight if weight else np.array([0.,0.,1.])
        def project(vals):return {g:float(np.dot(v[:3],up)) for g,v in vals.items()}
        return dict(time_s=row['time_s'],position_m=row['position_m'],weight_N=weight,
                    group_upward_N=project(row['wrenches_world_com']),
                    named_partner_upward_N=project(row.get('partner_wrenches_world_com',{})))
    out=[]; peaks={}; extent=trace['window_s']
    for q in queries:
        oid=q['object_id'];lo,hi=map(float,q['window_s'])
        if not np.isfinite([lo,hi]).all() or not extent[0]-1e-8<=lo<=hi<=extent[-1]+1e-8:
            raise ValueError(f'Choose a window within measured endpoints {extent}.')
        rr=[r for r in trace['observations'] if lo-1e-8<=r['time_s']<=hi+1e-8]
        if not rr:raise ValueError(f'No measured sample in [{lo},{hi}].')
        if oid!=trace['target']:
            if any(oid not in r.get('related_observations',{}) for r in rr):
                out.append(dict(object_id=oid,window_s=[lo,hi],status='not_recorded_for_object',measured_load_objects=trace.get('measured_load_objects',[trace['target']])))
                continue
            rr=[dict(time_s=r['time_s'],**r['related_observations'][oid]) for r in rr]
        vals=[loads(r) for r in rr];extrema={}
        for g in sorted({g for r in vals for g in r['group_upward_N']}):
            value=lambda r:r['group_upward_N'].get(g,0.)
            a=min(vals,key=value);b=max(vals,key=value)
            extrema[g]=dict(min_N=value(a),min_time_s=a['time_s'],max_N=value(b),max_time_s=b['time_s'])
        peaks[oid]=trace.get('named_contact_peaks',{}).get(oid,[])[:8]
        out.append(dict(object_id=oid,window_s=[lo,hi],observed_samples=len(vals),first=vals[0],last=vals[-1],group_extrema=extrema))
    return dict(scope='measured_probe_support_windows',queries=out,probe_window_s=extent,hand_contact_peaks_by_object=peaks,
                contact_peak_scope='entire recorded probe, not individual query window')


def _first_run(t, mask, minimum_s):
    hits = np.flatnonzero(mask)
    for run in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1):
        if len(run) and t[run[-1]] - t[run[0]] >= minimum_s - 1e-9:
            return dict(start_s=float(t[run[0]]), end_s=float(t[run[-1]]), samples=len(run))
    return None


def first_load_loss(trace, *, object_id, group, threshold_N, window=None, minimum_s=0.):
    """First consecutive saved endpoints below a caller-chosen signed upward load.
    Returns sampled interval (no interpolation or inferred load from missing data)."""
    t,w=support_series(trace,object_id)
    if group not in w or not np.isfinite([threshold_N,minimum_s]).all() or minimum_s<0:
        raise ValueError('Choose a recorded wrench group and finite threshold/duration.')
    rr=trace['observations']
    if object_id!=trace['target']:rr=[r['related_observations'][object_id] for r in rr]
    g=np.asarray([x['gravity_force_world_n'] for x in rr],float)
    norms=np.linalg.norm(g,axis=1);up=np.zeros_like(g);up[:,2]=1
    m=norms>0;up[m]=-g[m]/norms[m,None]
    y=np.sum(w[group][:,:3]*up,axis=1)
    mask=np.ones(len(t),bool)
    if window is not None:
        lo,hi=map(float,window)
        if not np.isfinite([lo,hi]).all() or not t[0]-1e-8<=lo<=hi<=t[-1]+1e-8:raise ValueError('Window outside saved endpoints.')
        mask=(t>=lo-1e-8)&(t<=hi+1e-8)
    return dict(time_s=t[mask], upward_N=y[mask], first_below=_first_run(t, mask & (y < threshold_N), minimum_s),
                scope='recorded endpoints only')


def material_station_series(model, pose_path, *, stations, relative_body=None, window=None, times_s=None):
    """Track chosen body/geometry-local material points at actual saved poses.
    stations=[{geom or body: compiled name, local_m:[x,y,z]}].
    Return point positions in world or explicit counterpart body coordinates."""
    import mujoco as mj
    if not stations:raise ValueError('Choose named material stations.')
    defs=[]
    for s in stations:
        if ('geom' in s)==('body' in s):raise ValueError('Choose one body or geom frame per material station.')
        point=np.asarray(s['local_m'],float)
        if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Invalid local material station.')
        kind='geom' if 'geom' in s else 'body';idx=getattr(model,kind)(s[kind]).id
        if idx<0:raise ValueError('Unknown compiled material station.')
        defs.append((kind,idx,point))
    relative=model.body(relative_body).id if relative_body is not None else None
    t,q=pose_samples(pose_path,nq=model.nq,window=window,times_s=times_s)
    world=np.empty((len(t),len(defs),3));relative_points=np.empty_like(world) if relative is not None else None
    d=mj.MjData(model)
    for i,x in enumerate(q):
        d.qpos[:]=x;mj.mj_fwdPosition(model,d)
        for j,(kind,idx,local) in enumerate(defs):
            p,R=(d.geom_xpos[idx],d.geom_xmat[idx]) if kind=='geom' else (d.xpos[idx],d.xmat[idx])
            world[i,j]=p+R.reshape(3,3)@local
        if relative is not None:
            relative_points[i]=(world[i]-d.xpos[relative])@d.xmat[relative].reshape(3,3)
    return dict(time_s=t,world_m=world,relative_m=relative_points,scope='saved_pose_FK_only')


def native_body_goal(recorded, object_id):
    """Return xyz+wxyz native-body goals for physics/FK from a sealed draft.

    The ordinary GT fields are source-object poses. Use this accessor before
    setting qpos or transforming collision geometry. Compare source GT in its
    original frame and use the compiled binding exactly once.
    """
    from agent_retarget.scene_init.source_frame_registration import native_pose_targets
    goal = recorded['gt']['objects'][object_id]['target_xyz_wxyz']
    binding = recorded['binding_by_object'][object_id]
    return native_pose_targets(goal[:, None, :], [binding])[:, 0, :]


def probe_phase_window(trace, phase_id, window_s=None):
    """Intersect the chosen source interval with the archived trial and phase."""
    ranges=[trace['window_s']]
    if window_s is not None:ranges.append(window_s)
    phases=trace.get('phase_observations')
    if phase_id and phases is not None:
        phase=phases.get(phase_id)
        if not phase or not phase.get('samples'):
            raise ValueError('The chosen phase has no recorded endpoints in this trial.')
        ranges.append(phase['window_s'])
    if any(not isinstance(w,(tuple,list,np.ndarray)) or np.shape(w)!=(2,) or np.asarray(w).dtype.kind not in 'fiu'
           or not np.isfinite(w).all() or w[1]<w[0] for w in ranges):
        raise ValueError('Choose finite ordered source windows.')
    lo=max(w[0] for w in ranges);hi=min(w[1] for w in ranges)
    if hi<lo:raise ValueError('The selection and recorded phase do not intersect.')
    return [lo,hi]


def contact_peaks(model, events, *, object_id, window_s=None, finger_windows=False,
                  compare_to=None, minimum_N=None):
    """Measured normal loads by point, geom pair, hand link and digit.

    Group positive points within each recorded sample before taking any peak.
    finger_windows adds thumb/other digit overlaps. Set compare_to to another
    object ID in the same archive for all four ordered hand combinations.
    Optional minimum_N filters only the new windows, after summing each
    digit. Runs report [first_s,last_s,count] and break at skipped samples
    or clock gaps larger than the shortest recorded step. Missing hands and
    unresolved finger assignments give no simultaneous load estimate.
    """
    from ..retarget.hand_model import inventory
    e=events if isinstance(events,dict) else contact_series(events)
    t=np.asarray(e['time_s']);s=np.asarray(e['sample'])
    if (t.ndim!=1 or not len(t) or not np.isfinite(t).all() or (t[1:]<=t[:-1]).any()
            or s.ndim!=1 or s.dtype.kind not in 'iu' or (len(s) and (s.min()<0 or s.max()>=len(t)))
            or any(np.shape(e[k])!=s.shape for k in ('object_id','group','object_geom_id','other_geom_id','normal_force_n'))
            or any(np.asarray(e[k]).dtype.kind not in 'iu' for k in ('object_geom_id','other_geom_id'))
            or np.asarray(e['normal_force_n']).dtype.kind not in 'fiu'):
        raise ValueError('Use one measured contact archive and its ordered sample clock.')
    if not isinstance(object_id,str) or not object_id:raise ValueError('Choose one measured object ID.')
    if compare_to is not None and (not isinstance(compare_to,str) or not compare_to or object_id==compare_to):
        raise ValueError('Choose another object ID in the same measurement.')
    if minimum_N is not None:
        if (isinstance(minimum_N,bool) or not isinstance(minimum_N,(int,float,np.integer,np.floating))
                or not 0<=minimum_N<float('inf')):
            raise ValueError('Choose a nonnegative finite minimum digit load in N.')
        minimum_N=float(minimum_N)
    lo,hi=(t[0],t[-1]) if window_s is None else window_s
    if not np.isfinite([lo,hi]).all() or hi<lo:raise ValueError('Choose a finite ordered source window.')
    span=(t>=lo-1e-9)&(t<=hi+1e-9)
    times=t[span]
    step=float(np.min(np.diff(t))) if len(t)>1 else 0.
    def runs(samples,counts=False):
        a=sorted(samples);r=[]
        for j,k in enumerate(a):
            if not j or a[j-1]+1!=k or t[k]-t[a[j-1]]>step+1e-9:
                r.append([float(t[k]),float(t[k])])
                if counts:r[-1].append(1)
            else:
                r[-1][1]=float(t[k])
                if counts:r[-1][2]+=1
        return r
    def peak(loads):
        if not loads:return None
        k=min(loads,key=lambda j:(-loads[j],j))
        return dict(peak_N=loads[k],time_s=float(t[k]),last_s=float(t[max(loads)]))
    def windows(samples):
        return dict(samples=len(samples),runs_s=runs(samples,counts=True))
    def fingers(digits):
        if not digits:return None
        return {n:{k for k,v in loads.items() if minimum_N is None or v>=minimum_N} for n,loads in digits.items()}
    def active(digits):
        return {k for d in digits.values() for k in d}
    def overlap(a,b):
        if not a or not b:return None
        common=active(fingers(a))&active(fingers(b))
        def stats(loads):
            if not loads:return None
            return dict(peak(loads),loaded_samples=len(loads),mean_N=sum(loads.values())/len(common))
        def within(digits):
            total={};each={}
            for name,loads in digits.items():
                selected={k:v for k,v in loads.items() if k in common}
                if not selected:continue
                each[name]=stats(selected)
                for k,v in selected.items():total[k]=total.get(k,0.)+v
            return stats(total),each
        x,xd=within(a);y,yd=within(b)
        return dict(windows(common),primary_total=x,primary_digits=xd,other_total=y,other_digits=yd)
    maps={}
    for side in ('left','right'):
        mapping=maps[side]={}
        try:
            info=inventory(model,side)
            mapping.update({g['geometry_id']:name for name,a in info['actors'].items()for g in a['surfaces']})
            mapping.update({g:'palm'for g in info['palm_surfaces']})
        except ValueError:pass
    def measure(oid):
        ids=np.flatnonzero(span[s]&(e['object_id']==oid))
        out,by_side=_contact_groups(model,e,ids,maps,runs,peak)
        return dict(out,events=len(ids)),by_side
    primary,first=measure(object_id)
    out=dict(object_id=object_id,window_s=[float(lo),float(hi)],sampled_s=[float(times[0]),float(times[-1])] if len(times)else None,
             samples=len(times),events=primary['events'],scope='Recorded endpoints only. Positive normal N. Missing or unobserved is unknown. No stability inference.',
             hands=primary['hands'],nonhand=primary['nonhand'])
    if not finger_windows and compare_to is None and minimum_N is None:return out
    out['scope']+=(' Finger runs [first_s,last_s,count] exclude palm and break at gaps beyond the shortest'
                   ' recorded step. Missing or unmapped hands are unknown.')
    if minimum_N is not None:out['minimum_digit_N_for_windows']=minimum_N
    for side,h in out['hands'].items():
        if h is None:continue
        d=fingers(first[side])
        if d is None:
            h['finger_windows']=None
            continue
        thumb=set(d.get('thumb',()))
        rest={n:v for n,v in d.items() if n!='thumb'}
        other=active(rest)
        h['finger_windows']=dict(samples_by_digit={n:len(v) for n,v in d.items()},
            thumb_with_any=windows(thumb&other),thumb_with_each={n:windows(thumb.intersection(v)) for n,v in rest.items()},
            thumb_only_samples=len(thumb-other),other_only_samples=len(other-thumb),
            no_digit_event_samples=len(times)-len(thumb|other))
    if compare_to is not None:
        other,second=measure(compare_to)
        out['comparison']=dict(object_id=compare_to,events=other['events'],
            digits={side:h['digits'] if h else None for side,h in other['hands'].items()},
            simultaneous={a:{b:overlap(first[a],second[b]) for b in maps} for a in maps})
        out['scope']+=(' simultaneous[primary hand][other hand] uses the overlap only. Each mean_N divides'
                       ' summed positive normal loads by all shared samples. Totals exclude the palm.')
    return out


def _contact_groups(model,e,ids,maps,runs,peak):
    """Keep the same summed samples for both peak and overlap calculations."""
    from collections import defaultdict
    t=e['time_s'];s=e['sample']
    def geom(i):return model.geom(i).name or int(i)
    hand={};external=defaultdict(lambda:defaultdict(float))
    by_side=dict.fromkeys(maps)
    for side,mapping in maps.items():
        points={};pairs=defaultdict(float);segments=defaultdict(float);digits=defaultdict(lambda:defaultdict(float))
        unmapped=0
        for i in ids:
            group=str(e['group'][i]);k=int(s[i]);force=float(e['normal_force_n'][i])
            a=int(e['object_geom_id'][i]);b=int(e['other_geom_id'][i])
            if not (np.isfinite(force) and 0<=a<model.ngeom and 0<=b<model.ngeom):
                raise ValueError('Invalid measured normal or geometry ID.')
            if force<=0:continue
            if not group.startswith(('left_','right_')):
                if side=='left':external[group][k]+=force
                continue
            if not group.startswith(side+'_'):continue
            points[k,a,b,int(i)]=force
            pairs[k,a,b]+=force
            segments[k,int(model.geom_bodyid[b])]+=force
            if b in mapping:digits[mapping[b]][k]+=force
            else:unmapped+=1
        if not points:
            hand[side]=None
            continue
        result={}
        for level,values in [('point',points),('pair',pairs),('segment',segments)]:
            key=min(values,key=lambda k:(-values[k],k))
            k,a,*tail=key
            x=result[level]=dict(peak_N=values[key],time_s=float(t[k]),observations=len(values))
            if level=='segment':x['body']=model.body(a).name or a
            else:x.update(object_geom=geom(a),hand_geom=geom(tail[0]))
            if level=='point':x['event_index']=tail[1]
        others={k for n,d in digits.items() if n not in ('thumb','palm')for k in d}
        result.update(digits={n:peak(v)for n,v in digits.items()},unmapped_events=unmapped,
                      positive_s=runs({k[0]for k in pairs}),
                      thumb_with_finger_s=runs(set(digits.get('thumb',()))&others) if not unmapped else None)
        hand[side]=result
        if not unmapped:by_side[side]={n:v for n,v in digits.items() if n!='palm'}
    return dict(hands=hand,nonhand={name:dict(peak(loads),positive_s=runs(loads))for name,loads in external.items()}),by_side


def contacts_at(model, events, time_s, *, other_geom=None, object_id=None):
    """Exact recorded contacts in newtons at one endpoint. No FK estimates or nearest-time substitution.
    events is the selected probe's contact_events.npz or the result of contact_series on it.
    """
    if not isinstance(events,dict):events=contact_series(events)
    time=np.asarray(events['time_s'])
    if time.ndim!=1 or not np.isfinite(time_s):raise ValueError('Use a measured endpoint in seconds.')
    where=np.flatnonzero(np.abs(time-float(time_s))<=1e-8)
    if len(where)!=1:raise ValueError('Choose one exact covered contact endpoint, in seconds.')
    sample=int(where[0])
    index=events['sample']
    if index.ndim!=1 or index.dtype.kind not in 'iu' or (len(index) and (index.min()<0 or index.max()>=len(time))):
        raise ValueError('Contact events and clock have different sample domains.')
    data=('object_geom_id','other_geom_id','object_id','normal_force_n')
    if any(events[k].shape!=index.shape for k in data):raise ValueError('Malformed contact event fields.')
    if (any(events[k].dtype.kind not in 'iu'for k in data[:2])
            or events['normal_force_n'].dtype.kind not in 'fiu'):
        raise ValueError('Invalid recorded contact types.')
    if other_geom is not None:
        if not isinstance(other_geom,str) or not other_geom:raise ValueError('Use an exact named geometry.')
        try:other=int(model.geom(other_geom).id)
        except KeyError as e:raise ValueError('Unknown named geometry in this model.') from None
    loads={};entries={}
    for i in np.flatnonzero(index==sample):
        a=int(events['object_geom_id'][i]);b=int(events['other_geom_id'][i]);oid=str(events['object_id'][i])
        if (other_geom is not None and b!=other) or (object_id is not None and oid!=object_id):continue
        normal=float(events['normal_force_n'][i])
        if not (0<=a<model.ngeom and 0<=b<model.ngeom and np.isfinite(normal)):
            raise ValueError('Contact geometry or force does not match recorded events.')
        key=(oid,a,b)
        loads[key]=loads.get(key,0.)+normal
        entries.setdefault(key,[]).append(int(i))
    return [dict(object_id=o,object_geom=model.geom(a).name,other_geom=model.geom(b).name,
                 object_geom_id=a,other_geom_id=b,normal_force_n=value,event_indices=entries[o,a,b],time_s=float(time[sample]))
            for (o,a,b),value in loads.items()]


