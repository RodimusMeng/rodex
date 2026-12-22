"""Owner-requested contact/command screening on exact native control inputs, without stepping."""
from hashlib import sha256

import numpy as np


def command_witness(clock, commands, ticks, first, end):
    h = sha256()
    for value, dtype in ((clock[first+1:end+1], '<f8'), (commands[first:end], '<f8'), (ticks[first:end], '<i8')):
        item = np.ascontiguousarray(value, dtype=dtype)
        h.update(np.asarray(item.shape, dtype='<i8').tobytes())
        h.update(item.tobytes())
    return dict(sha256=h.hexdigest(), control_samples=end-first,
                source_clock_s=[float(clock[first+1]),float(clock[end])])


def preview(model, raw, clock, commands, ticks, first, end, changes, unchanged, protected, object_id, pairs, clipping):
    import mujoco
    from .control_window import PositionServoTracking

    use = np.unique(np.linspace(first, end-1, min(9, end-first), dtype=int))
    ids = [(model.geom(a).id, model.geom(b).id) for a,b in pairs]
    if any(a == b for a,b in ids):
        raise ValueError('Choose two different compiled geom names per pair.')
    if len(ids) > 8:
        raise ValueError('Select up to eight geometry pairs for this short screening.')
    rows, axes, unsupported = [], [], []
    servo = PositionServoTracking(model)
    commands_changed = {row['name'] for row in changes if row['channel'] == 'command'}
    selected_actuators = {int(x) for x in servo.actuator}
    for name in sorted(commands_changed):
        drive = model.actuator(name).id
        segment = commands[first:end,drive]
        row = dict(actuator=name, applied_target_min=float(segment.min()), applied_target_max=float(segment.max()))
        if drive not in selected_actuators:
            unsupported.append(name)
        else:
            jid = int(model.actuator_trnid[drive,0])
            adr = int(model.jnt_qposadr[jid])
            axes.append((drive,adr))
            if model.jnt_limited[jid]:
                limits = model.jnt_range[jid]
                row['joint_limit_min_margin'] = float(min(segment.min()-limits[0],limits[1]-segment.max()))
        rows.append(row)
    data = mujoco.MjData(model) if ids else None
    results = []
    for idx in use if ids else ():
        stamp = float(clock[idx+1])
        prev = int(np.clip(np.searchsorted(raw['time_s'],stamp,side='right')-1,0,len(raw['time_s'])-1))
        # Use an actual reference row, not linearly interpolated free-joint quaternions.
        data.qpos[:] = raw['qpos'][prev]
        for drive, adr in axes:
            data.qpos[adr] = commands[idx,drive]
        mujoco.mj_kinematics(model,data)
        distances = [float(mujoco.mj_geomDistance(model,data,a,b,0.15,None)) for a,b in ids]
        results.append(dict(command_time_s=stamp, reference_pose_time_s=float(raw['time_s'][prev]),
                            signed_distance_m=distances))
    return dict(status='preintegration_rehearsal', object_id=object_id, physics_steps=0,
        command_window=command_witness(clock,commands,ticks,first,end), protected_control=protected,
        position_commands=rows, clip_over_full_schedule=clipping, changes=changes, unchanged_edits=unchanged,
        unsupported_command_projection=unsupported,
        geometry=dict(pairs=pairs,samples=results,distance_capped_m=0.15,
                      basis='Reference object and candidate hand FK; unit position-servo edits projected as commanded, not as reached.'),
        interpretation=('This is command/geometry evidence only, not contact force, collision-proof swept motion or task success. '
            'Use named-support load and object/hand GT for the intended effect. You decide whether to revise here, '
            'reuse existing evidence or apply the same edits in a real short window.'))
