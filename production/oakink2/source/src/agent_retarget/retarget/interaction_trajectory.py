"""Object-relative dexterous reference programs, independent of source identity.

The agent proposes absolute palm poses and articulated finger configurations.
The physical optimizer still produces controls. Source objects remain fixed.
Default refinement preserves the frozen initial state; RUA1 may explicitly
compile a new robot seed before episode freezing, requiring native initialization
and complete physical execution. Unsuccessful proposals remain evidence.
"""
import math
import numpy as np


def joint_catalog(model):
    import mujoco
    from .robot_binding import hands
    bindings=hands(model)
    result = {side: {} for side in bindings}
    finger_sides={j:side for side,b in bindings.items() for j in b['finger_joints']}
    for actuator, jid in enumerate(model.actuator_trnid[:, 0]):
        name = model.joint(int(jid)).name or ''
        side = finger_sides.get(int(jid))
        if side is None:
            continue
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError('Dexterous trajectory requires scalar finger hinges')
        low, high = (-np.inf, np.inf)
        if model.jnt_limited[jid]:
            low, high = model.jnt_range[jid]
        if model.actuator_ctrllimited[actuator]:
            low = max(low, model.actuator_ctrlrange[actuator, 0])
            high = min(high, model.actuator_ctrlrange[actuator, 1])
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError('Finger joint needs finite compatible model limits')
        result[side][name] = dict(low_rad=float(low), high_rad=float(high),
            qpos_address=int(model.jnt_qposadr[jid]), actuator=int(actuator))
    if any(not row for row in result.values()):
        raise ValueError('Missing articulated dexterous hand joints')
    return result


def _finite_scalar(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class ReferenceProgramError(ValueError):
    """Public validation feedback for an agent-authored trajectory program."""


def validate_programs(programs, stages, duration, catalog=None):
    if not isinstance(programs, list):
        raise ReferenceProgramError('Interaction trajectories must be an array')
    known = {f'stage_{i:03d}': row for i, row in enumerate(stages)}
    occupied = {side: [] for side in ('left', 'right')}
    fields = {'stage_id', 'hand', 'anchor_object_id', 'transition_s', 'waypoints',
              'track_actual_object_pose', 'warmstart_mix'}
    waypoint_fields = {'source_s', 'phase', 'palm_position_object_m',
                       'palm_quaternion_object_wxyz', 'finger_joint_targets_rad'}
    phases = {'approach', 'acquire', 'manipulate', 'release', 'recover'}
    for action in programs:
        if not isinstance(action, dict) or set(action) != fields:
            raise ReferenceProgramError('Unknown interaction trajectory field')
        side = action['hand']
        if side not in occupied or action['stage_id'] not in known:
            raise ReferenceProgramError('Unknown official hand/stage')
        stage = known[action['stage_id']]
        objects = stage['annotation'].get('obj_list_lh' if side == 'left' else 'obj_list_rh') or []
        interval = stage.get('role_intervals_source_s', {}).get(side)
        if action['anchor_object_id'] not in objects or interval is None:
            raise ReferenceProgramError('Trajectory anchor has no official interaction role')
        if not isinstance(action['track_actual_object_pose'], bool):
            raise ReferenceProgramError('Live object reference selection must be boolean')
        mix = action['warmstart_mix']
        transition = action['transition_s']
        if not _finite_scalar(mix) or not 0 <= mix <= 1:
            raise ReferenceProgramError('Warm-start mix must be within [0,1]')
        if not _finite_scalar(transition) or transition <= 0:
            raise ReferenceProgramError('Trajectory needs a positive transition duration')
        points = action['waypoints']
        if not isinstance(points, list) or len(points) < 2:
            raise ReferenceProgramError('Trajectory needs at least two ordered waypoints')
        clock = []
        for point in points:
            if not isinstance(point, dict) or set(point) != waypoint_fields or point['phase'] not in phases:
                raise ReferenceProgramError('Unknown trajectory waypoint')
            t = point['source_s']
            if not _finite_scalar(t) or not 0 <= t <= duration:
                raise ReferenceProgramError('Waypoint outside complete source clock')
            clock.append(t)
            for name, size in [('palm_position_object_m', 3), ('palm_quaternion_object_wxyz', 4)]:
                values = point[name]
                if not isinstance(values, list) or len(values) != size or not all(_finite_scalar(v) for v in values):
                    raise ReferenceProgramError('Invalid object-relative palm pose')
            if abs(np.linalg.norm(point['palm_quaternion_object_wxyz']) - 1) > 1e-3:
                raise ReferenceProgramError('Palm quaternion must be normalized wxyz')
            fingers = point['finger_joint_targets_rad']
            if not isinstance(fingers, dict) or not fingers or not all(_finite_scalar(v) for v in fingers.values()):
                raise ReferenceProgramError('Invalid articulated finger targets')
            if catalog is not None:
                if set(fingers) != set(catalog[side]):
                    raise ReferenceProgramError('Finger targets must cover exactly this hand model')
                for name, value in fingers.items():
                    joint = catalog[side][name]
                    if not joint['low_rad'] <= value <= joint['high_rad']:
                        raise ReferenceProgramError('Finger target exceeds actual joint/actuator limits: ' + name)
        if np.any(np.diff(clock) <= 0) or 2*transition > clock[-1]-clock[0]:
            raise ReferenceProgramError('Waypoints must be increasing with space for both transitions')
        if clock[-1] <= interval[0] or clock[0] >= interval[1]:
            raise ReferenceProgramError('Trajectory does not overlap its official role interval')
        if any(clock[0] < end and start < clock[-1] for start, end in occupied[side]):
            raise ReferenceProgramError('Concurrent programs for one hand are ambiguous; use one continuous path')
        occupied[side].append((clock[0], clock[-1]))
    return programs


def refine(model, raw, stages, programs, bindings, *, initialization_open=False):
    import mujoco
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Rotation, RotationSpline
    from .kinematic import WristPoseSolver
    from agent_retarget.scene_init.bindings import target_poses

    catalog = joint_catalog(model)
    clock = np.asarray(raw['time_s'])
    validate_programs(programs, stages, float(clock[-1]), catalog)
    out = {key: np.array(value, copy=True) for key, value in raw.items()}
    anchors = target_poses(model, raw, bindings)
    ids = list(map(str, raw['object_ids']))
    solver = WristPoseSolver(model)
    reports = []
    residuals = []
    worst = None
    for action in programs:
        points = action['waypoints']
        times = np.array([point['source_s'] for point in points])
        position = PchipInterpolator(times, [p['palm_position_object_m'] for p in points])
        orientation = RotationSpline(times, Rotation.from_quat(np.array([p['palm_quaternion_object_wxyz'] for p in points])[:, [1,2,3,0]]))
        names = list(catalog[action['hand']])
        finger = PchipInterpolator(times, [[p['finger_joint_targets_rad'][name] for name in names] for p in points])
        addresses = [catalog[action['hand']][name]['qpos_address'] for name in names]
        selected = (np.flatnonzero((clock >= times[0]) & (clock <= times[-1])) if initialization_open
                    else np.flatnonzero((clock > times[0]) & (clock < times[-1]) & (np.arange(len(clock)) >= 2)))
        for frame in selected:
            t = clock[frame]
            rise = 1. if initialization_open and times[0] == clock[0] else (t-times[0])/action['transition_s']
            fall = 1. if initialization_open and times[-1] == clock[-1] else (times[-1]-t)/action['transition_s']
            weight = min(1., rise, fall)
            weight = weight**3 * (10. - 15.*weight + 6.*weight**2)
            anchor = anchors[frame, ids.index(action['anchor_object_id'])]
            ar = Rotation.from_quat(anchor[[4,5,6,3]])
            requested_position = anchor[:3] + ar.apply(position(t))
            requested_rotation = ar * orientation(t)
            base_position, base_rotation = solver.pose(out['qpos'][frame], action['hand'])
            base_r = Rotation.from_matrix(base_rotation)
            delta = (requested_rotation * base_r.inv()).as_rotvec()
            target_rotation = (Rotation.from_rotvec(weight*delta) * base_r).as_matrix()
            out['qpos'][frame], residual = solver.solve(out['qpos'][frame], action['hand'],
                base_position + weight*(requested_position-base_position), target_rotation, max_iterations=256)
            residuals.append(residual)
            if worst is None or residual > worst['residual']:
                worst = dict(stage_id=action['stage_id'], hand=action['hand'], source_s=float(t),
                    residual=residual, requested_position_world_m=requested_position.tolist(),
                    achieved_position_world_m=solver.pose(out['qpos'][frame], action['hand'])[0].tolist())
            requested_fingers = finger(t)
            out['qpos'][frame, addresses] = (1-weight)*out['qpos'][frame, addresses] + weight*requested_fingers
        reports.append(dict(action, applied_frames=int(len(selected)), source_interval_s=times[[0,-1]].tolist()))
    for frame in range(1 if initialization_open else 2, len(clock)):
        mujoco.mj_differentiatePos(model, out['qvel'][frame], clock[frame]-clock[frame-1],
            out['qpos'][frame-1], out['qpos'][frame])
    robot_addresses = set(map(int, model.jnt_qposadr[model.actuator_trnid[:,0]]))
    others = [i for i in range(model.nq) if i not in robot_addresses]
    if not np.array_equal(out['qpos'][:,others], raw['qpos'][:,others]):
        raise ValueError('Interaction trajectory changed source objects')
    if not initialization_open and (not np.array_equal(out['qpos'][:2], raw['qpos'][:2]) or not np.array_equal(out['qvel'][0], raw['qvel'][0])):
        raise ValueError('Interaction trajectory changed frozen initial conditions')
    return out, dict(version='dex-object-relative-trajectory-v1', actions=reports,
        robot='Floating dexterous hands: '+','.join(catalog),
        maximum_wrist_ik_residual=float(max(residuals, default=0.)),
        reachable_in_actual_joint_limits=bool(max(residuals, default=0.) <= 1e-4),
        worst_reachability_feedback=worst,
        object_reference_unchanged=True, initial_state_unchanged=not initialization_open,
        initialization_open=initialization_open,
        semantics='Continuous absolute object-relative palm paths and individually articulated finger targets; not actual controls, contact certification or task success')


def live_recipe(programs, stages):
    """Reuse committed-observation rebasing without altering object goals."""
    known = {f'stage_{i:03d}': row for i, row in enumerate(stages)}
    output = []
    for action in programs:
        if not action['track_actual_object_pose']:
            continue
        lo, hi = known[action['stage_id']]['role_intervals_source_s'][action['hand']]
        output.append(dict(stage_id=action['stage_id'], hand=action['hand'],
            anchor_object_id=action['anchor_object_id'], track_actual_object_pose=True,
            actual_pose_policy='robot_reachability',
            warmstart_mix=action['warmstart_mix'],
            precontact_lead_s=max(0., lo-action['waypoints'][0]['source_s']),
            release_tail_s=max(0., action['waypoints'][-1]['source_s']-hi)))
    return output
