"""Rehearse a bounded, source-backed hand correction on a complete native episode."""
from agent_retarget.storage_pressure import atomic_npz

from copy import copy
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.retarget.execution import restore_integration_state
from agent_retarget.retarget.hand_model import inventory
from .contact_stability import _bound_artifact, _span, measure_contact_stability
from .probe_trace import endpoint_pose


def _smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def probe_native_contact_repair(request, output):
    import mujoco as mj

    diagnostic = measure_contact_stability(request)
    scope = request['repair']
    window = next((row for row in diagnostic['summary'] if row['id'] == scope['window_id']), None)
    if not window or window['kind'] not in ('carry', 'transfer'):
        raise ValueError('Select one source carry or load-transfer window.')
    if not str(scope.get('source_reason', '')).strip():
        raise ValueError('Record the observed change to restore and the intended hand/material roles.')
    response = float(scope.get('ramp_s', .10))
    scales = [float(v) for v in scope['scales']]
    if not np.isfinite(response) or response <= 0 or not 1 <= len(scales) <= 6 or not all(
            np.isfinite(v) and 0 < v <= 1.5 for v in scales):
        raise ValueError('Choose 1–6 small gain scales and a finite positive ramp.')
    receipt = json.loads(Path(request['receipt']).read_text())
    model_path, _ = _bound_artifact(request, 'model', receipt)
    episode_path, _ = _bound_artifact(request, 'execution', receipt)
    model = mj.MjModel.from_binary_path(str(model_path))
    with np.load(episode_path, allow_pickle=False) as episode:
        clock = episode['reference_source_time_s']
        ticks = episode['ticks']
        controls = episode['ctrl']
        state = episode['initial_integration_state']
        recorded_qpos = episode['qpos']
    selected = _span(clock, *window['source_time_s'])
    begin, end = map(int, np.flatnonzero(selected)[[0, -1]])
    anchor_clock = float(scope['anchor_time_s'])
    if not 0. <= anchor_clock <= clock[begin] + 1e-8:
        raise ValueError('Choose a trusted earlier original-clock grasp anchor.')
    if controls.shape != (len(clock), model.nu) or np.any(ticks < 1) or not np.isfinite(controls).all():
        raise ValueError('A complete bounded native control schedule is required.')
    actor = inventory(model, request['hand_side'])
    if actor['palm_site'] < 0 or actor['wrist_mode'] != 'six_scalar_scene_mount':
        raise ValueError('This rehearsal requires a named palm and a six-coordinate native simulation mount.')
    wrist = [row for row in actor['wrist_coordinates'] if row['scalar']]
    if len(wrist) != 6 or any(len(row['actuators']) != 1 for row in wrist):
        raise ValueError('Resolve an unambiguous named wrist transmission first.')
    wrist_ids = [row['actuators'][0]['id'] for row in wrist]
    wrist_dofs = [row['dof_adr'] for row in wrist]
    object_body = model.body(diagnostic['body_name']).id
    surface = model.geom(request['support_geometry']).id
    palm = actor['palm_site']
    upward = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    weight = diagnostic['object_weight_n']
    selection = scope['grasp_geometries']
    geometry_names = {model.geom(i).name: i for i in range(model.ngeom)}
    unknown_geometries = set(selection) - geometry_names.keys()
    if unknown_geometries:
        raise ValueError(f'Unknown grasp geometries {sorted(unknown_geometries)}. Reinspect the compiled object inventory.')
    grip_parts = {geometry_names[name] for name in selection}
    if not grip_parts or any(model.geom_bodyid[gid] != object_body
            or not (model.geom_contype[gid] or model.geom_conaffinity[gid]) for gid in grip_parts):
        raise ValueError('Supply current physical grasp geometries from the moving object.')
    anatomical = {s['geometry_id']: (name, s['link']) for name, data in actor['actors'].items()
                  for s in data['surfaces']}
    fingers = {a['name']: a['id'] for row in actor['actors'].values()
               for joint in row['joints'] for a in joint['actuators']}
    coordinated = scope.get('finger_control_deltas', {})
    if not coordinated.keys() <= fingers.keys() or any(
            not np.isfinite(value) or abs(value) > .35 for value in coordinated.values()):
        raise ValueError('Use small explicit changes on permitted named finger actuators.')
    allowed = [*wrist_ids, *(fingers[i] for i in coordinated)]
    for a in allowed:
        if (not model.actuator_ctrllimited[a] or model.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
                or model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[a] != mj.mjtBias.mjBIAS_AFFINE
                or model.actuator_biasprm[a, 1] >= 0 or model.actuator_gear[a, 0] == 0):
            raise ValueError(f'Unsupported transmission for local position repair: {model.actuator(a).name}.')
    required_actors = set(scope['intended_fingers'])
    if not required_actors or not required_actors <= actor['actors'].keys():
        raise ValueError('Name the participating fingers with the compiled anatomical inventory.')
    wrist_limit = np.asarray([.018 if row['position_unit']=='m' else .14 for row in wrist])
    rotation_scale = float(scope.get('orientation_gain', .38))
    relief = float(scope.get('upward_relief_m', .008))
    if not 0 <= rotation_scale <= 1 or not 0 <= relief <= .025:
        raise ValueError('Keep the orientation gain and support relief within the local probe range.')

    data = mj.MjData(model)
    k_anchor = np.argmin(abs(clock-anchor_clock))
    data.qpos[:] = recorded_qpos[k_anchor]
    mj.mj_fwdPosition(model, data)
    R = data.xmat[object_body].reshape(3, 3)
    relative = R.T @ (data.site_xpos[palm]-data.xpos[object_body])
    relative_R = R.T @ data.site_xmat[palm].reshape(3, 3)
    later_windows = {}
    for row in request['windows']:
        if row['id'] == window['id']:
            continue
        indices = np.flatnonzero(_span(clock, *row['time_s']) & (clock > clock[end] + 1e-8))
        if len(indices):
            later_windows[row['id']] = indices
    follow_set = {int(i) for indices in later_windows.values() for i in indices}

    def loads(d, force):
        positive = opposing = hand_up = ring_force = 0.
        participants = set()
        unintended = 0.
        for j, c in enumerate(d.contact):
            g0, g1 = int(c.geom1), int(c.geom2)
            if min(g0, g1) < 0:
                continue
            b0, b1 = model.geom_bodyid[[g0, g1]]
            if object_body not in (b0, b1):
                continue
            other, material, sign = (g0, g1, 1.) if b1 == object_body else (g1, g0, -1.)
            if other != surface and other not in anatomical:
                continue
            mj.mj_contactForce(model, d, j, force)
            vertical = sign * (c.frame.reshape(3,3).T @ force[:3]) @ upward
            if other == surface:
                positive += max(0., vertical)
                opposing -= min(0., vertical)
            else:
                hand_up += vertical
                who, _ = anatomical[other]
                if material in grip_parts and who in required_actors:
                    ring_force += force[0]
                    if force[0] >= diagnostic['criteria']['minimum_hand_normal_n']:
                        participants.add(who)
                else:
                    unintended = max(unintended, -c.dist)
        return positive, opposing, hand_up, ring_force, participants, unintended

    start_data = restore_integration_state(model, state)
    initial_ctrl = start_data.ctrl.copy()
    shared_prefix = None

    def simulate(gain):
        nonlocal shared_prefix
        if shared_prefix is None:
            d, first, furthest, worst_joint = start_data, 0, 0., 0.
        else:
            checkpoint, furthest, worst_joint = shared_prefix
            d, first = copy(checkpoint), begin
        staged = controls.copy()
        f = np.empty(6)
        J, Jrot = np.empty((3, model.nv)), np.empty((3, model.nv))
        extent = np.flatnonzero(model.jnt_limited & np.isin(model.jnt_type,
            [mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE]))
        qaddr = model.jnt_qposadr[extent]
        limits = model.jnt_range[extent]
        rows = []
        follow_poses = {}
        follow_data = mj.MjData(model) if follow_set else None
        pose = mj.MjData(model)
        for k in range(first, len(clock)):
            end_time = clock[k]
            if shared_prefix is None and k == begin:
                # All alternatives issue identical commands before this boundary.
                # Copy MjData so the previous solver contacts and warnings also survive.
                shared_prefix = copy(d), furthest, worst_joint
            if gain and begin <= k <= end:
                present = d.xmat[object_body].reshape(3, 3)
                target = d.xpos[object_body] + present @ relative
                dp = target - d.site_xpos[palm]
                a, b, hand, _, _, _ = loads(d, f)
                if window['kind'] == 'transfer':
                    progress = np.clip((a-b)/(max(.01, .80*weight)), 0., 1.)
                    # Transfer occurs when actual support arrives. Reduce tracking toward the object
                    # and relieve measured downward hand force while retaining the stated finger roles.
                    progress *= float(b <= diagnostic['criteria']['maximum_opposing_support_fraction']*weight)
                    dp *= 1.-.65*progress
                    dp += upward * relief * progress * np.clip(-hand/max(weight,.01), 0., 1.)
                dr = Rotation.from_matrix(
                    present @ relative_R @ d.site_xmat[palm].reshape(3, 3).T).as_rotvec()
                mj.mj_jacSite(model, d, J, Jrot, palm)
                jacobian = np.vstack([J[:, wrist_dofs], .10*Jrot[:, wrist_dofs]])
                delta = np.linalg.solve(jacobian.T @ jacobian + np.eye(6)*.00065,
                                        jacobian.T @ np.r_[dp*.44, .10*rotation_scale*dr])
                blend = _smooth((end_time-clock[begin])/response)*_smooth((clock[end]-end_time)/response)
                correction = np.clip(delta, -wrist_limit, wrist_limit)*model.actuator_gear[wrist_ids,0]
                staged[k,wrist_ids] += gain*blend*correction
                for name, value in coordinated.items():
                    staged[k,fingers[name]] += gain*blend*value
                staged[k,allowed] = np.clip(staged[k,allowed],
                    model.actuator_ctrlrange[allowed,0], model.actuator_ctrlrange[allowed,1])
            d.ctrl[:] = staged[k]
            for _ in range(int(ticks[k])):
                mj.mj_step(model,d)
                if d.ncon:
                    furthest = max(furthest, -min(c.dist for c in d.contact))
                if len(extent):
                    q = d.qpos[qaddr]
                    worst_joint = max(worst_joint, float(np.max(q-limits[:,1])), float(np.max(limits[:,0]-q)))
            if k in follow_set:
                follow_data.qpos[:] = d.qpos
                mj.mj_kinematics(model, follow_data)
                follow_poses[k] = (follow_data.xpos[object_body].copy(),
                                   follow_data.xquat[object_body].copy())
            # Sample the achieved endpoint separately. The last integrated
            # contacts, loads and next controller input remain on d.
            if selected[k] or k == len(clock)-1:
                endpoint_pose(model, d, pose)
            if not selected[k]:
                continue
            a, b, hand, ring, active, unexpected = loads(d, f)
            current = pose.xmat[object_body].reshape(3,3)
            delta = current.T @ (pose.site_xpos[palm]-pose.xpos[object_body])-relative
            rows.append((np.linalg.norm(delta), a, b, hand, ring,
                         float(len(required_actors & active))/len(required_actors), unexpected))
        metrics = np.asarray(rows)
        dt = np.diff(clock[selected])
        downward = np.maximum(0.,-metrics[:,3])
        summary = dict(gain=gain, max_relative_grasp_change_m=float(metrics[:,0].max()),
            peak_receiving_up_n=float(metrics[:,1].max()), peak_receiving_opposing_n=float(metrics[:,2].max()),
            sampled_hand_downward_impulse_ns=float(np.sum(.5*(downward[:-1]+downward[1:])*dt)),
            material_role_presence=float(np.mean(metrics[:,5])),
            unintended_hand_object_penetration_m=float(metrics[:,6].max()),
            max_penetration_m=float(furthest), max_joint_deviation_rad=worst_joint,
            solver_warnings=sum(int(w.number) for w in d.warning),
            terminal_object_world_m=pose.xpos[object_body].tolist())
        assert np.array_equal(staged[~selected], controls[~selected])
        return summary, staged, initial_ctrl, follow_poses

    trials=[]
    original, _, _, original_poses = simulate(0.)
    replay_error_m = replay_error_deg = 0.
    for k, (position, quaternion) in original_poses.items():
        data.qpos[:] = recorded_qpos[k]
        mj.mj_kinematics(model, data)
        replay_error_m = max(replay_error_m, float(np.linalg.norm(position-data.xpos[object_body])))
        dot = abs(quaternion @ data.xquat[object_body])
        replay_error_deg = max(replay_error_deg, float(np.degrees(2*np.arccos(np.clip(dot, 0., 1.)))))
    original['subsequent_window_baseline_reproduction'] = dict(samples=len(original_poses),
        max_object_position_error_m=replay_error_m if original_poses else None,
        max_object_rotation_error_deg=replay_error_deg if original_poses else None)
    trials.append(original)
    for i, gain in enumerate(scales, start=1):
        measured, commands, initial, poses = simulate(gain)
        downstream = []
        for event, indices in later_windows.items():
            positions = [np.linalg.norm(poses[j][0] - original_poses[j][0]) for j in indices]
            rotations = [np.degrees(2*np.arccos(np.clip(abs(poses[j][1] @ original_poses[j][1]), 0., 1.)))
                         for j in indices]
            downstream.append(dict(id=event, sample_count=len(indices),
                max_object_position_change_m=float(max(positions)),
                position_peak_source_s=float(clock[indices[np.argmax(positions)]]),
                max_object_rotation_change_deg=float(max(rotations)),
                rotation_peak_source_s=float(clock[indices[np.argmax(rotations)]])))
        terminal_offset = float(np.linalg.norm(np.asarray(measured['terminal_object_world_m']) -
                                              original['terminal_object_world_m']))
        archive = f'candidate_{i:02d}.npz'
        atomic_npz(np.savez, output/archive,time_s=clock,ticks=ticks,control=commands,initial=initial)
        trials.append(dict(measured, candidate=archive, terminal_object_offset_m=terminal_offset,
                           subsequent_source_window_changes=downstream))
    return dict(schema='native-contact-repair-preflight-v1',model_sha256=diagnostic['model_sha256'],
                base_replay_sha256=diagnostic['replay_sha256'],window=window['id'],source_time_s=window['source_time_s'],
                source_reason=scope['source_reason'],only_hand_actuators_edited=True,
                nonselected_commands_unchanged=True, trial_measurements=trials,
                shared_prefix=dict(control_frames=begin, physics_steps=int(np.sum(ticks[:begin])),
                                   repetitions_avoided=len(scales),
                                   physics_steps_avoided=int(np.sum(ticks[:begin]))*len(scales)),
                evaluation='Require current source views and an independent replay before using any candidate.')
