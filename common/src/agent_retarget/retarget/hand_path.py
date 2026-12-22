"""Propose a robot-hand path around the original source object's recorded track."""

import numpy as np

from agent_retarget.retarget import interaction_trajectory
from agent_retarget.retarget.conditioning import _preserved, _robot_channels
from agent_retarget.retarget.kinematic import WristPoseSolver
from agent_retarget.scene_init.bindings import target_poses


def propose_wrist_path(model, reference, bindings, phase, hand, object_id, waypoints, transition_s):
    """Map a hand-only displacement in object coordinates to the actual target hand.

    The selected semantic phase names the real acting hand and object. Each
    waypoint adds an offset to the current wrist without changing the source
    object geometry, poses, clock or any other hand. The result is a proposal.
    """
    from scipy.spatial.transform import Rotation

    clock = reference['time_s']
    if len(waypoints) < 2:
        raise ValueError('Select at least two source-time waypoints.')
    times = np.asarray([row['source_s'] for row in waypoints],dtype=float)
    offsets = np.asarray([row['displacement_object_m'] for row in waypoints],dtype=float)
    if offsets.shape != (len(times),3) or not np.isfinite(np.r_[times,offsets.ravel()]).all():
        raise ValueError('Use source seconds and finite object-frame metres.')
    if (np.any(np.diff(times)<=0) or times[0] < phase['time_s'][0] or times[-1] > phase['time_s'][1]
            or object_id not in phase['object_ids']):
        raise ValueError('Choose the object and ordered times from the bound semantic phase.')
    catalog = interaction_trajectory.joint_catalog(model)[hand]
    object_index = list(map(str, reference['object_ids'])).index(object_id)
    selection = np.flatnonzero((clock>=times[0]) & (clock<=times[-1]))
    if len(selection) < 3:
        raise ValueError('Use an interval containing the approach and exit on this native clock.')
    solver = WristPoseSolver(model)
    poses = target_poses(model, reference, bindings)
    # Keep the native wrist and finger motion at every available sample. The
    # existing object-relative interpolator adds our change with smooth ends.
    points = []
    for frame in selection:
        t = float(clock[frame])
        origin = poses[frame,object_index]
        rotation = Rotation.from_quat(origin[[4,5,6,3]])
        position, wrist = solver.pose(reference['qpos'][frame],hand)
        shift = [np.interp(t,times,offsets[:,axis]) for axis in range(3)]
        local_wrist = rotation.inv() * Rotation.from_matrix(wrist)
        points.append(dict(source_s=t, phase='approach',
                           palm_position_object_m=(rotation.inv().apply(position-origin[:3])+shift).tolist(),
                           palm_quaternion_object_wxyz=local_wrist.as_quat()[[3,0,1,2]].tolist(),
                           finger_joint_targets_rad={name: float(np.clip(
                               reference['qpos'][frame,row['qpos_address']], row['low_rad'], row['high_rad']))
                               for name,row in catalog.items()}))
    program = dict(stage_id='stage_000',hand=hand,anchor_object_id=object_id,transition_s=transition_s,
                   waypoints=points,track_actual_object_pose=False,warmstart_mix=0.)
    selected_hand = 'lh' if hand=='left' else 'rh'
    stage = dict(annotation={f'obj_list_{selected_hand}':[object_id]}, role_intervals_source_s={hand:phase['time_s']})
    refined, details = interaction_trajectory.refine(model,reference,[stage],[program],bindings)
    # The stock refiner differentiates qpos for the whole state. Retain the
    # published velocities except at an affected hand transition.
    _, qadr, vadr = _robot_channels(model)
    movable_q = set(solver.sides[hand]['qpos']) | {row['qpos_address'] for row in catalog.values()}
    moved = [i for i,q in enumerate(qadr) if q in movable_q]
    affected = np.any(refined['qpos'] != reference['qpos'],axis=1)
    affected |= np.r_[False,affected[:-1]]
    fresh_velocity = refined['qvel']
    refined['qvel'] = reference['qvel'].copy()
    refined['qvel'][np.ix_(np.flatnonzero(affected), vadr[moved])] = (
        fresh_velocity[np.ix_(np.flatnonzero(affected), vadr[moved])])
    if 'position_command_targets' in refined:
        commands = reference['position_command_targets'].copy()
        if commands.shape != (len(clock),model.nu):
            raise ValueError('Position targets must bind the actual actuator layout.')
        commands[np.ix_(np.flatnonzero(affected),moved)] = refined['qpos'][
            np.ix_(np.flatnonzero(affected),qadr[moved])]
        refined['position_command_targets'] = commands
    immutable = {key:value for key,value in reference.items() if key!='position_command_targets'}
    _preserved(model,immutable,{key:refined[key] for key in immutable})
    other = np.setdiff1d(np.arange(model.nq),list(movable_q))
    if not np.array_equal(refined['qpos'][:,other],reference['qpos'][:,other]):
        raise ValueError('Only the selected hand may be changed.')
    details = dict(details, hand=hand, anchor_object_id=object_id, changed_frames=int(np.sum(
        np.any(refined['qpos'] != reference['qpos'],axis=1))), task_phase=phase['id'], physics_steps=0)
    return refined,details


def write_wrist_path_workbench(inputs, output, phase_id, hand, object_id, waypoints, transition_s):
    """Write an existing native edit artifact from a scoped kinematic preview."""
    import json
    from pathlib import Path

    import mujoco

    from agent_retarget.rua.native_initial_boundary import reference_commands
    from agent_retarget.rua.native_workbench_edits import write_control_edits

    inputs = Path(inputs)
    card = json.loads((inputs/'task_card.json').read_bytes())
    phase = next((row for row in card['card']['phases'] if row['id']==phase_id), None)
    if phase is None:
        raise ValueError('Choose an existing source phase ID from the task card.')
    if phase['hand'] not in (hand,'both') and not any(row['hand']==hand for row in phase.get('contacts',())):
        raise ValueError(f'The source phase does not assign a role to the {hand} hand.')
    clock = card['source']['times_s']
    intent = dict(id=phase_id, time_s=[clock[phase['start']],clock[phase['end']]], object_ids=phase['entity_ids'])
    model = mujoco.MjModel.from_binary_path(str(inputs/'compiled_model.mjb'))
    with np.load(inputs/'compiled_reference.npz',allow_pickle=False) as archive:
        original = {key:archive[key] for key in archive.files}
    by_id = {row['object_id']:row for row in json.loads((inputs/'compiled_BINDINGS.json').read_bytes())}
    bindings = [by_id[oid] for oid in original['object_ids']]
    proposed, evidence = propose_wrist_path(model,original,bindings,intent,hand,object_id,waypoints,transition_s)
    _, channels, _ = _robot_channels(model)
    commands = reference_commands(model,original,inputs/'compiled_INITIALIZATION.npz')
    changed = original['qpos'][:,channels] != proposed['qpos'][:,channels]
    commands[changed] = proposed['qpos'][:,channels][changed]
    artifact = write_control_edits(inputs, output, [phase_id], commands[1:], original['time_s'][1:])
    return dict(artifact=artifact, anchor_object_id=object_id, hand=hand, phase_id=phase_id,
                samples=evidence['changed_frames'], passive_positions_and_velocities_preserved=True,
                original_source_clock_preserved=True, physics_steps=0)
