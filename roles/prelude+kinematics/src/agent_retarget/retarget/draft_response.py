"""Compact physical observations from the primary solver at control endpoints."""
from agent_retarget.storage_pressure import atomic_npz
import numpy as np

from agent_retarget.contact_observation import contact_groups, contact_wrench_world
from agent_retarget.rigid_load import RigidLoadScope


class DraftResponse:
    groups = ('left', 'right', 'fixed_environment', 'other')

    def __init__(self, model, bindings):
        self.model = model
        self.objects = {b['object_id']: RigidLoadScope(model, b['body_id']) for b in bindings if 'body_id' in b}
        self.bodies = [scope.root for scope in self.objects.values()]
        self.object_indices = {oid: i for i, oid in enumerate(self.objects)}
        self.geom_objects = [[] for _ in range(model.ngeom)]
        for i, scope in enumerate(self.objects.values()):
            for geom in np.flatnonzero(np.isin(model.geom_bodyid, scope.ids)):
                self.geom_objects[geom].append(i)
        self.scopes = list(self.objects.values())
        self.partner = [0 if g.startswith('left_') else 1 if g.startswith('right_') else
                        2 if g == 'support' else 3 for g in contact_groups(model)]
        gravity = np.asarray(model.opt.gravity)
        self.gravity = gravity.copy()
        self.up = -gravity / np.linalg.norm(gravity) if np.linalg.norm(gravity) else None
        self.forces, self.loaded = [], []

    def sample(self, data):
        import mujoco
        wrench = np.zeros((len(self.bodies), 4, 6))
        loaded = np.zeros((len(self.bodies), 4), dtype=bool)
        centers = {}
        local = np.zeros(6)
        for index, contact in enumerate(data.contact):
            a, b = map(int, (contact.geom1, contact.geom2))
            left = self.geom_objects[a] if a >= 0 else ()
            right = self.geom_objects[b] if b >= 0 else ()
            if not left and not right:
                continue
            mujoco.mj_contactForce(self.model, data, index, local)
            if local[0] <= 0:
                continue
            for members, same, other, on_second in ((left, right, b, False), (right, left, a, True)):
                for i in members:
                    if i in same:
                        continue
                    if i not in centers:
                        scope = self.scopes[i]
                        centers[i] = scope.center(data) if scope.mass > 0 else data.xipos[scope.root]
                    group = self.partner[other] if other >= 0 else 3
                    wrench[i, group] += contact_wrench_world(contact.frame, local, contact.pos, centers[i],
                                                              on_geom2=on_second)
                    loaded[i, group] = True
        self.forces.append(wrench)
        self.loaded.append(loaded)

    def save(self, path, times, poses, phases, desired, tracked):
        size = len(self.bodies)
        wrenches = np.asarray(self.forces).reshape(len(times), size, 4, 6)
        loads = np.asarray(self.loaded, dtype=bool).reshape(len(times), size, 4)
        poses = np.asarray(poses).reshape(len(times), size, 7)
        atomic_npz(np.savez_compressed, path, source_time_s=times, object_ids=list(self.objects), groups=self.groups,
                            pose_world_xyz_wxyz=poses, wrench_world_com=wrenches, contact_loaded=loads,
                            gravity_world_m_s2=self.gravity)
        from agent_retarget.scene_init.source_frame_registration import source_pose_observations
        tracked_idx = {b['object_id']: i for i, b in enumerate(tracked)}
        tracked_pose = poses[:, [self.object_indices[b['object_id']] for b in tracked]]
        source_pose = source_pose_observations(tracked_pose, tracked) if len(times) else tracked_pose
        phase_motion = {}
        for pid, (lo, hi) in phases.items():
            subset = np.flatnonzero((times >= lo) & (times <= hi))
            if not len(subset):
                phase_motion[pid] = []
                continue
            rows = []
            for oid, index in self.object_indices.items():
                points = poses[subset, index, :3]
                displacement = np.linalg.norm(points - points[0], axis=1)
                last = subset[-1]
                item = dict(object_id=oid, first_m=points[0].tolist(), last_m=points[-1].tolist(),
                            last_quat_wxyz=poses[last,index,3:].tolist(), peak_translation_m=float(displacement.max()),
                            sample_time_s=[float(times[subset[0]]), float(times[last])],
                            loaded_at_end=[s for s,flag in zip(self.groups,loads[last,index]) if flag])
                hand_present = loads[:,index,:2].any(axis=1)
                starts = subset[(subset > 0) & ~hand_present[subset] & hand_present[np.maximum(0, subset-1)]]
                if len(starts):
                    item['first_hand_contact_loss_s'] = float(times[starts[0]])
                if self.up is not None:
                    upward = wrenches[last,index,:,:3] @ self.up
                    item['last_upward_N'] = dict(zip(self.groups, upward.tolist()))
                if oid in tracked_idx:
                    i = tracked_idx[oid]
                    error = np.linalg.norm(source_pose[subset,i,:3] - desired[subset,i,:3], axis=1)
                    peak = int(error.argmax())
                    item['peak_reference_offset_m'] = float(error[peak])
                    sample = subset[peak]
                    item['peak_reference_offset_time_s'] = float(times[sample])
                    item['actual_minus_reference_world_m'] = (source_pose[sample,i,:3] - desired[sample,i,:3]).tolist()
                    alignment = abs(float(source_pose[sample,i,3:] @ desired[sample,i,3:]))
                    item['orientation_error_at_peak_rad'] = float(2*np.arccos(np.clip(alignment, 0., 1.)))
                    if self.up is not None:
                        item['upward_at_peak_N'] = dict(zip(self.groups, (wrenches[sample,index,:,:3] @ self.up).tolist()))
                rows.append(item)
            phase_motion[pid] = rows
        return phase_motion


def observe_window(path, source_phase, phase_id, object_id, window_s=None, relative_to=None):
    """Read one sealed draft window without running the solver."""
    with np.load(path, allow_pickle=False) as raw:
        return _observe_loaded_window(raw, source_phase, phase_id, object_id, window_s, relative_to)


def observe_windows(path, phases, queries):
    """Read several windows of the same draft, loading its numeric arrays once."""
    with np.load(path, allow_pickle=False) as loaded:
        raw = {key: loaded[key] for key in ('source_time_s', 'object_ids', 'groups',
            'pose_world_xyz_wxyz', 'wrench_world_com', 'contact_loaded', 'gravity_world_m_s2')}
    return [_observe_loaded_window(raw, phases[query['phase_id']], **query) for query in queries]


def _observe_loaded_window(raw, source_phase, phase_id, object_id, window_s=None, relative_to=None, sides=None):
    """Page an object and receiver from the sealed numerical draft with no further integration."""
    lo, hi = source_phase
    begin, end = (lo, hi) if window_s is None else map(float, window_s)
    submitted = [begin,end]
    from ..rua.source_clock_bounds import window
    begin,end = window(submitted,lo,hi,hi,raw['source_time_s'])
    # Read-only draft queries may extend past a phase boundary. Expose the
    # actual intersection and the requested range rather than losing valid data.
    if begin>end or end<lo or begin>hi:
        return dict(phase_id=phase_id,object_id=object_id,requested_window_s=submitted,
                    available_phase_s=[lo,hi],window_s=None,samples=0,status='no_phase_overlap')
    begin,end=max(begin,lo),min(end,hi)
    ids = list(map(str, raw['object_ids']))
    if object_id not in ids or (relative_to is not None and relative_to not in ids):
        raise ValueError('Choose a compiled object ID: '+', '.join(ids))
    clock = raw['source_time_s']
    chosen = np.flatnonzero((clock >= begin-1e-9) & (clock <= end+1e-9))
    result = dict(phase_id=phase_id, object_id=object_id, window_s=[begin, end], samples=len(chosen))
    if submitted != [begin,end]:result.update(requested_window_s=submitted,available_phase_s=[lo,hi],window_clipped_to_phase=True)
    if not len(chosen):
        return result
    idx = ids.index(object_id)
    positions = raw['pose_world_xyz_wxyz']
    pose = positions[chosen,idx]
    groups = list(map(str, raw['groups']))
    forces = raw['wrench_world_com'][chosen,idx,:,:3]
    loaded = raw['contact_loaded'][chosen,idx]
    gravity = raw['gravity_world_m_s2']
    up = -gravity/np.linalg.norm(gravity) if np.linalg.norm(gravity) else None
    partner = ids.index(relative_to) if relative_to is not None else None
    def sample(i):
        answer = dict(time_s=float(clock[chosen[i]]), position_m=pose[i,:3].tolist(),
                      loaded_by=[name for name,present in zip(groups, loaded[i]) if present])
        if up is not None:
            answer['upward_N'] = dict(zip(groups, (forces[i] @ up).tolist()))
        if partner is not None:
            answer['object_minus_receiver_world_m'] = (pose[i,:3] - positions[chosen[i],partner,:3]).tolist()
        return answer
    result.update(relative_to=relative_to, first=sample(0), last=sample(-1))
    if sides is not None and (not isinstance(sides, (list, tuple)) or not sides
                              or any(side not in ('left','right') for side in sides)):
        raise ValueError("sides selects ['left'], ['right'] or both hands.")
    hands = ('left', 'right') if sides is None else tuple(dict.fromkeys(sides))
    if sides is not None:
        result['hand_scope'] = list(hands)
    hand = loaded[:,[groups.index(side) for side in hands]].any(axis=1)
    loss = np.flatnonzero(hand[:-1] & ~hand[1:])
    if len(loss):
        result['first_hand_unload'] = sample(int(loss[0])+1)
    if len(chosen)>1 and up is not None:
        speed = (np.diff(pose[:,:3],axis=0) @ up)/np.diff(clock[chosen])
        i = int(np.argmin(speed))
        result['minimum_upward_velocity'] = dict(sample(i+1), m_s=float(speed[i]),
            interval_s=clock[chosen[i:i+2]].tolist())
    return result
