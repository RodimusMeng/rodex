"""Kinematic material witnesses on the original operation clock, with no integration."""

from pathlib import Path

import numpy as np

from agent_retarget.retarget.reference_execution import replay_binding_scope
from agent_retarget.retarget.reference_geometry import full_clearance, snapshot
from .reference_acceptance import interaction_geometry



def _free_assemblies(assets):
    for rec in assets.values():
        native = (rec.get('asset_provenance') or {}).get('native') or {}
        if (native.get('floating_coordinates') and rec.get('root_component_id') in rec.get('free_joints', {})
                and (rec.get('mechanism') or {}).get('kind') == 'native_passive'):
            yield rec


def sample_source_clock(times_s, *, reference=None, model=None, motion=None, bindings=None, assets=None):
    """Sample a staged guide for FK on the original clock. Return qpos, never a new reference.

    Keep knots exactly. Between knots, use world targets for floating members of
    released assemblies. Independently interpolating two cancelling rotations
    with a parent-relative slide can manufacture motion on a stationary part.
    """
    import json
    import mujoco
    from scipy.spatial.transform import Rotation, Slerp
    from agent_retarget.scene_init.downstream import canonical_targets, _project_observed_floating_members
    from agent_retarget.scene_init.mechanisms import tracked_floating_layout
    from agent_retarget.scene_init.source_frame_registration import native_pose_targets
    from agent_retarget.scene_init.source import source_times

    inputs = Path('/inputs')
    if model is None:
        model = mujoco.MjModel.from_binary_path(str(inputs/'compiled_model.mjb'))
    if reference is None:
        with np.load(inputs/'compiled_reference.npz', allow_pickle=False) as a:
            reference = {k:a[k] for k in ('time_s','qpos','object_ids')}
    if bindings is None:
        bindings = json.loads((inputs/'compiled_BINDINGS.json').read_bytes())
    if assets is None:
        assets = json.loads((inputs/'compiled_ASSETS.json').read_bytes())
    if motion is None:
        with np.load(inputs/'source_motion.npz',allow_pickle=False) as a:
            motion = {k:a[k] for k in ('frame_ids','source_time_s','object_ids','object_transforms','world_from_source') if k in a}
    t = np.asarray(reference['time_s'],float)
    q = np.asarray(reference['qpos'])
    a = np.atleast_1d(np.asarray(times_s,float))
    src = source_times(motion)
    if (t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or not (np.diff(t)>0).all()
            or q.shape!=(len(t),model.nq) or not np.isfinite(q).all() or q.dtype.kind!='f'
            or a.ndim!=1 or not len(a) or not np.isfinite(a).all()
            or a.min()<max(src[0],t[0]) or a.max()>min(src[-1],t[-1])):
        raise ValueError('Use finite times covered by both the source and the staged reference.')
    ids = list(map(str,motion['object_ids']))
    tracked = {r['object_id']:r for r in bindings if r['object_id'] in ids}
    if (ids!=list(map(str,reference['object_ids'])) or len(set(ids))!=len(ids)
            or len(tracked)!=len(ids) or len(bindings)!=len(set(r['object_id'] for r in bindings))):
        raise ValueError('Original object tracks and compiled reference identities differ.')
    index = {obj:i for i,obj in enumerate(ids)}
    for obj,b in tracked.items():
        if 'body_name' in b and 'body_id' in b and model.body(b['body_name']).id!=b['body_id']:
            raise ValueError('Body name and index disagree for '+obj)
    right = np.searchsorted(t,a)
    out = q[right].copy()
    between = t[right]!=a
    if not between.any():
        return out
    sample=a[between]
    # Preserve hand channels, passive mechanisms and untracked context from the
    # staged guide. Quaternion signs have no geometric meaning.
    r=right[between]
    alpha=((sample-t[r-1])/(t[r]-t[r-1]))[:,None]
    y=(1-alpha)*q[r-1]+alpha*q[r]
    for j,kind in enumerate(model.jnt_type):
        if kind not in (mujoco.mjtJoint.mjJNT_BALL,mujoco.mjtJoint.mjJNT_FREE):
            continue
        start=int(model.jnt_qposadr[j])+(3 if kind==mujoco.mjtJoint.mjJNT_FREE else 0)
        span=slice(start,start+4)
        rot=Rotation.from_quat(q[:,span][:,[1,2,3,0]])
        y[:,span]=Slerp(t,rot)(sample).as_quat()[:,[3,0,1,2]]
    poses=None
    for rec in _free_assemblies(assets):
        root=rec['root_component_id']
        group=rec['component_bodies']
        if not set(group).intersection(ids):
            continue
        if any(k not in tracked or tracked[k].get('body_name')!=v for k,v in group.items()):
            raise ValueError('Floating-member registration differs from the selected bindings.')
        root_body=model.body(group[root]).id
        jid=model.joint(rec['free_joints'][root]).id
        if model.jnt_bodyid[jid]!=root_body or model.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('Expected the registered free assembly root.')
        for names in rec['asset_provenance']['native']['floating_coordinates'].values():
            layout=tracked_floating_layout(model,root_body,[rec['prefix']+name for name in names])
            if layout is None or model.body(int(layout[0])).name not in group.values():
                raise ValueError('Expected a registered, unconstrained floating member.')
        if poses is None:
            poses=native_pose_targets(canonical_targets(motion,sample),[tracked[o] for o in ids])
        start=int(model.jnt_qposadr[jid])
        y[:,start:start+7]=poses[:,index[root]]
        _project_observed_floating_members(model,y,poses,index,rec)
    out[between]=y
    return out


def inspect(prepared, operation, phase_id, object_ids, source_frames, hands,
            contact_pairs=None, *, motion=None):
    import mujoco

    root = Path(prepared)
    phase = operation.phases[phase_id]
    if not source_frames or any(not phase['start'] <= f <= phase['end'] for f in source_frames):
        raise ValueError(f'Choose source frames within {phase_id}, from {phase["start"]} through {phase["end"]}')
    if contact_pairs and len(source_frames) != 3:
        raise ValueError('For a named contact use before, during, and after source frames in that order')
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    bound, physical = replay_binding_scope(root)
    known = {row['object_id']: row for row in physical}
    missing = sorted(set(object_ids) - known.keys())
    selected = [known[oid] for oid in object_ids if oid in known]
    if not selected:
        raise ValueError('No requested object is bound. Available compiled object IDs: ' + ', '.join(known))
    with np.load(root/'reference.npz', allow_pickle=False) as file:
        time, poses = file['time_s'], file['qpos']
        registered = None
        if motion is not None and (root/'ASSETS.json').is_file():
            import json
            assets = json.loads((root/'ASSETS.json').read_bytes())
            tracked = set(map(str,motion['object_ids']))
            if any(set(rec['component_bodies']).issubset(tracked) for rec in _free_assemblies(assets)):
                # Only between-sample queries use this path. No mutation of the candidate.
                registered = sample_source_clock([operation.clock[f] for f in source_frames],
                    reference=dict(time_s=time,qpos=poses,object_ids=file['object_ids']),
                    model=model,motion=motion,bindings=bound,assets=assets)
    samples = []
    for i,frame in enumerate(source_frames):
        at = float(operation.clock[frame])
        index = int(np.argmin(abs(time-at)))
        point = poses[index] if registered is None else registered[i]
        evidence = snapshot(model, point, hands, selected, geometry_only=True)
        compact = {}
        for side, hand in evidence['hands'].items():
            compact[side] = {obj['object_id']: [] for obj in selected}
            for geometry in hand['collision_geometry']:
                for item in geometry['nearest_object_surfaces']:
                    compact[side][item['object_id']].append(dict(hand_geom=geometry['hand_geom'], **item))
        row=dict(source_frame=frame, source_time_s=at, reference_time_s=float(time[index]),
                 reference_index=index, nearest_native_geometry=compact)
        if registered is not None and time[index]!=at:
            row.update(reference_time_s=at,nearest_reference_time_s=float(time[index]),
                       sample_basis='source_world_floating_members_with_interpolated_hand')
        samples.append(row)
    applicable = set(object_ids)-set(missing)
    pairs = [row for row in contact_pairs or () if row['object_id'] in applicable and row['hand'] in hands]
    check = (interaction_geometry({'phase': 'contact', 'contact_pairs': pairs}, {'measurements': samples})
             if pairs else None)
    return dict(phase_id=phase_id, source_task_card=operation.binding, absent_compiled_object_ids=missing,
                samples=samples, contact_check=check, physics_steps=0)


def clearance(prepared, operation, phase_id, hands):
    """Use the old mask-independent full-clearance method across every dense sample of a node."""
    import mujoco

    root = Path(prepared)
    stage = operation.phases[phase_id]
    start, stop = (operation.clock[stage[key]] for key in ('start', 'end'))
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    _, physical = replay_binding_scope(root)
    with np.load(root/'reference.npz', allow_pickle=False) as file:
        time, poses = file['time_s'], file['qpos']
    lo = max(0, np.searchsorted(time, start, side='right')-1)
    hi = min(len(time), np.searchsorted(time, stop, side='left')+1)
    return dict(phase_id=phase_id, source_task_card=operation.binding,
                **full_clearance(model, poses[lo:hi], time[lo:hi], hands, physical))
