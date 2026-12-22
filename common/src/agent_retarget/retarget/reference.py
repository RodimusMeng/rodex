"""Shared source-clock interpolation, optional monotone timing, explicit objects."""
import numpy as np


def resample(model, raw, bindings, control_dt, padding, *, timing=None):
    import mujoco
    from scipy.spatial.transform import Rotation, Slerp
    t = np.asarray(raw['time_s'])
    if len(t) < 2 or t[0] != 0 or not np.all(np.diff(t) > 0): raise ValueError('Invalid original reference clock')
    if raw['qpos'].shape != (len(t), model.nq): raise ValueError('Reference/model mismatch')
    duration=t[-1] if timing is None or timing.identity else timing.duration_s
    count = int(np.ceil(duration / control_dt-1e-9))
    physical_clock = np.minimum(np.arange(count + 1) * control_dt, duration)
    physical_clock[-1]=duration
    clock = physical_clock if timing is None or timing.identity else timing.source_at(physical_clock)
    q = np.stack([np.interp(clock, t, raw['qpos'][:, j]) for j in range(model.nq)], axis=1)
    # Quaternion blocks belong to the model's free/ball joints, not object count.
    for jid,kind in enumerate(model.jnt_type):
        address=int(model.jnt_qposadr[jid])
        if kind==mujoco.mjtJoint.mjJNT_FREE:address+=3
        elif kind!=mujoco.mjtJoint.mjJNT_BALL:continue
        rotations=Rotation.from_quat(raw['qpos'][:,address:address+4][:,[1,2,3,0]])
        q[:,address:address+4]=Slerp(t,rotations)(clock).as_quat()[:,[3,0,1,2]]
    v = np.zeros((len(q), model.nv))
    for i in range(1, len(q)): mujoco.mj_differentiatePos(model, v[i], physical_clock[i] - physical_clock[i-1], q[i-1], q[i])
    v[0] = raw['qvel'][0]
    return np.r_[q, np.repeat(q[-1:], padding, axis=0)], np.r_[v, np.zeros((padding, model.nv))], clock


def human_surface_distances(source_sample, source_clock, object_points):
    """Geometry supervision from human demo; no simulated contact labels."""
    from scipy.spatial.transform import Rotation
    from scipy.spatial import cKDTree
    frames = np.searchsorted(source_sample['source_time_s'], source_clock).clip(0, len(source_sample['source_time_s']) - 1)
    # Explicitly use floor on the official clock; no RGB alignment is inferred.
    frames = np.maximum(frames - (source_sample['source_time_s'][frames] > source_clock), 0)
    hands = source_sample['hand_joints_world_m'][frames][:, :, [4, 8, 12, 16, 20], :].reshape(len(frames), 10, 3)
    result = np.full((len(frames), 10, len(object_points)), np.nan, dtype=np.float32)
    transforms = source_sample['object_transforms'][frames]
    labels=source_sample['source_interaction_labels'] if 'source_interaction_labels' in source_sample else source_sample['official_interaction_labels']
    for i, points in enumerate(object_points):
        tree = cKDTree(points)
        rotation = transforms[:, i, :3, :3]; translation = transforms[:, i, :3, 3]
        local = np.einsum('tji,tkj->tki', rotation, hands - translation[:, None])
        flat = local.reshape(-1, 3)
        valid = np.isfinite(flat).all(axis=1)
        distance = np.full(len(flat), np.nan)
        distance[valid] = tree.query(flat[valid])[0]
        distance = distance.reshape(len(frames), 10)
        for label in labels:
            if source_sample['object_ids'][i] not in (label['object_ids'] or []): continue
            active = label['frame_mask'][frames]; offset = 0 if label['hand'] == 'left' else 5
            result[active, offset:offset+5, i] = distance[active, offset:offset+5]
    return result


def resample_targets(model,raw,bindings,clock,padding):
    from scipy.spatial.transform import Rotation,Slerp
    from agent_retarget.scene_init.bindings import target_poses
    poses=target_poses(model,raw,bindings);t=raw['time_s'];out=np.empty((len(clock),len(bindings),7))
    for i in range(len(bindings)):
        for c in range(3):out[:,i,c]=np.interp(clock,t,poses[:,i,c])
        out[:,i,3:]=Slerp(t,Rotation.from_quat(poses[:,i,3:][:,[1,2,3,0]]))(clock).as_quat()[:,[3,0,1,2]]
    return np.r_[out,np.repeat(out[-1:],padding,axis=0)]
