"""Bound event-local native motion and control changes on an immutable scene."""
from agent_retarget.storage_pressure import atomic_npz
import json
from pathlib import Path

import numpy as np

from agent_retarget.common import digest, dump


def verify_acting_hands(model, bundle, phases, edits):
    """Check the declared actor and edited native coordinates against the retained hand tracks."""
    from ..retarget.hand_model import inventory

    if not bundle:
        return
    location = Path(bundle)
    manifest = location if location.name == 'BUNDLE.json' else location/'BUNDLE.json'
    if not manifest.is_file():
        return
    sides = json.loads(manifest.read_text()).get('active_hands')
    if sides is None:
        return
    if (not isinstance(sides, list) or not sides or any(side not in ('left', 'right') for side in sides)
            or len(sides) != len(set(sides))):
        raise ValueError('The Prelude bundle must identify its participating hand tracks. Inspect BUNDLE.json.')
    for phase in phases:
        if phase['side'] not in sides:
            raise ValueError(f'{phase["phase_id"]}: requested acting hand {phase["side"]} is outside '
                             f'the source bundle participants {sides}. Reopen the source node and '
                             'inspect the corresponding native hand before planning. '
                             'Other hands may still be observed for interference.')
    if len(sides) == 2 or not edits:
        return
    hand = inventory(model, sides[0])
    joints = [*hand['wrist_coordinates'],
              *(joint for actor in hand['actors'].values() for joint in actor['joints'])]
    channels = {'position': {joint['name'] for joint in joints},
                'command': {drive['name'] for joint in joints for drive in joint['actuators']}}
    for edit in edits:
        names = channels.get(edit['channel'])
        if names is not None and edit['name'] not in names:
            raise ValueError(f'{edit["channel"]} {edit["name"]} is outside the source acting hand '
                             f'{sides[0]} on this compiled {hand["family"]} model. Inspect that hand’s '
                             'native joints and drive names, then revise the edit.')


def sample_waypoint_delta(parent_clock, delta_waypoints):
    """Return the host's position offsets and slopes on the full parent source clock, including initialization."""
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

    clock = np.asarray(parent_clock, dtype=float)
    knots = np.asarray(delta_waypoints, dtype=float)
    if (clock.ndim != 1 or not len(clock) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)
            or knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0)):
        raise ValueError('Supply the complete ordered parent source clock and increasing finite [time, delta] waypoints.')
    start, end = knots[[0, -1], 0]
    # Use the blend endpoint tolerance before interpolation, keeping protected commands exact.
    knots = knots.copy()
    for index in (0, -1):
        if abs(knots[index, 1]) <= 1e-12:
            knots[index, 1] = 0.
    slopes = PchipInterpolator(knots[:, 0], knots[:, 1]).derivative()(knots[:, 0])
    slopes[0] = 0.
    if end < clock[-1]-1e-9:
        slopes[-1] = 0.
    blend = CubicHermiteSpline(knots[:, 0], knots[:, 1], slopes)
    active = (clock >= start) & (clock <= end) & (clock > clock[0])
    offset = np.zeros_like(clock)
    velocity = np.zeros_like(clock)
    offset[active] = blend(clock[active])
    velocity[active] = blend.derivative()(clock[active])
    return offset, velocity


def edited_reference(parent, model, bindings, arrays, edits, intervals, *, exploratory=False, skipped=None):
    """Apply the same reviewed deltas for an in-memory probe or a full candidate."""
    import mujoco as mj
    from .contact_iteration import _under

    object_bodies = [int(row['body_id']) for row in bindings]
    clock = arrays['time_s']
    writes_pose = any(edit['channel'] == 'position' for edit in edits)
    qpos = arrays['qpos'].copy() if writes_pose else arrays['qpos']
    qvel = arrays['qvel'].copy() if writes_pose else arrays['qvel']
    changes = []
    commands = arrays.get('position_command_targets')
    if commands is not None:
        commands = commands.copy()
    elif any('sampled_command_targets' in edit for edit in edits):
        from .native_initial_boundary import reference_commands
        commands = reference_commands(model, arrays, Path(parent)/'INITIALIZATION.npz')
    # A coordinated gesture can span adjacent source events with evidence
    # for both. A gap between the reviewed phases remains outside its scope.
    reviewed_windows = []
    for start, end in sorted(intervals):
        if reviewed_windows and start <= reviewed_windows[-1][1] + 1e-9:
            reviewed_windows[-1][1] = max(end, reviewed_windows[-1][1])
        else:
            reviewed_windows.append([start, end])
    touched = {}
    for edit in edits:
        name, channel = edit['name'], edit['channel']
        kind = mj.mjtObj.mjOBJ_JOINT if channel == 'position' else mj.mjtObj.mjOBJ_ACTUATOR
        index = mj.mj_name2id(model, kind, name)
        if channel not in ('position', 'command') or index < 0:
            other = 'command' if channel == 'position' else 'position'
            alternate = f'; {name!r} exists as {other}' if channel in ('position','command') and mj.mj_name2id(
                model, mj.mjtObj.mjOBJ_ACTUATOR if other == 'command' else mj.mjtObj.mjOBJ_JOINT, name) >= 0 else ''
            raise ValueError(f'Unknown {channel} channel {name!r}{alternate}. Use inspect_operation_trial_model for this hand’s exact names.')
        if channel == 'position':
            joint = index
            candidates = np.flatnonzero((model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                                        & (model.actuator_trnid[:, 0] == joint))
            if not len(candidates):
                raise ValueError('Position edits require a mapped robot actuator')
        else:
            candidates = np.array([index])
            if model.actuator_trntype[index] != mj.mjtTrn.mjTRN_JOINT:
                raise ValueError('Command edits require a mapped scalar joint drive')
            joint = int(model.actuator_trnid[index, 0])
        if model.jnt_type[joint] not in (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE):
            raise ValueError('Edit native scalar wrist or finger coordinates')
        if any(_under(model, int(model.jnt_bodyid[joint]), body) for body in object_bodies):
            raise ValueError('Operation adjustments cannot modify passive object coordinates or drives')
        column = int(model.jnt_qposadr[joint])
        dof = int(model.jnt_dofadr[joint])
        knots = np.asarray(edit['delta_waypoints'], dtype=float)
        if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
                or not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0)):
            raise ValueError('Waypoint rows must be increasing finite [source_time_s, delta] pairs')
        start, end = knots[[0, -1], 0]
        if exploratory:
            if start < clock[0]-1e-9 or end > clock[-1]+1e-9:
                raise ValueError(f'{channel} {name}: use the native source clock [{clock[0]}, {clock[-1]}] s.')
        elif (not any(a-1e-9 <= start < end <= b+1e-9 for a, b in reviewed_windows)
                or abs(knots[0, 1]) > 1e-12 or (end < clock[-1]-1e-9 and abs(knots[-1, 1]) > 1e-12)):
            raise ValueError(f'{channel} {name}: [{start}, {end}] s must blend to the parent inside {reviewed_windows}. '
                             'Use a diagnostic to test a nonzero boundary without first blending it.')
        windows = touched.setdefault((channel, name), [])
        if any(start < prior_end and prior_start < end for prior_start, prior_end in windows):
            raise ValueError(f'Overlapping source windows on {channel} {name}: merge those waypoints into one edit')
        windows.append((start, end))
        active = (clock >= start) & (clock <= end) & (clock > clock[0])
        exact = None
        if 'sampled_command_targets' in edit:
            if commands is None or len(candidates) != 1:
                raise ValueError('Exact sampled commands require one mapped native drive on the parent.')
            sample_ids = np.flatnonzero((clock >= start) & (clock <= end))
            values = np.asarray(edit['sampled_command_targets'], dtype=float)
            if (values.shape != (len(sample_ids),) or not np.isfinite(values).all()
                    or not np.array_equal(knots[:, 0], clock[sample_ids])
                    or not np.array_equal(values - commands[sample_ids, candidates[0]], knots[:, 1])):
                raise ValueError('Bind every exact setpoint to its parent sample, source timestamp and reviewed delta.')
            exact = values[sample_ids > 0]
        offsets, velocities = sample_waypoint_delta(clock, knots)
        delta = offsets[active] if exact is None else exact - commands[active, candidates[0]]
        if not np.any(delta):
            if skipped is not None:
                skipped.append(dict(channel=channel, name=name, window_s=[float(start),float(end)],
                                    reason='unchanged_on_source_clock' if active.any() else 'no_source_samples'))
            continue
        if channel == 'position':
            previous = qpos[active, column].copy()
            actual = (previous + delta) - previous
            if not np.any(actual) and exact is None:
                if skipped is not None:
                    skipped.append(dict(channel=channel, name=name, window_s=[float(start),float(end)],
                                        reason='below_channel_precision'))
                continue
            qpos[active, column] += delta
            qvel[active, dof] += velocities[active]
            if commands is not None:
                for drive in candidates:
                    if (model.actuator_biastype[drive] != mj.mjtBias.mjBIAS_AFFINE
                            or not np.isclose(model.actuator_gear[drive, 0], 1.)
                            or not np.isclose(model.actuator_biasprm[drive, 1], -model.actuator_gainprm[drive, 0])):
                        raise ValueError('Use explicit command edits for a non-unit position drive')
                    if exact is None:
                        commands[active, drive] += delta
                    else:
                        commands[active, drive] = exact
            actual = qpos[active, column] - previous
            if exact is not None and not np.any(actual):
                actual = delta
        else:
            if commands is None:
                from .native_initial_boundary import command_targets
                from ..scene_init.pipeline import restore

                _, initial = restore(parent)
                commands = command_targets(model, arrays['qpos'], initial.ctrl)
                commands += qpos[:, model.jnt_qposadr[model.actuator_trnid[:, 0]]] - arrays['qpos'][
                    :, model.jnt_qposadr[model.actuator_trnid[:, 0]]]
            previous = commands[active, index].copy()
            if exact is None:
                commands[active, index] += delta
            else:
                commands[active, index] = exact
            actual = commands[active, index] - previous
        if not np.any(actual):
            if skipped is not None:
                skipped.append(dict(channel=channel, name=name, window_s=[float(start),float(end)],
                                    reason='below_channel_precision'))
            continue
        changes.append(dict(channel=channel, name=name, qpos_column=column,
                            changed_samples=int(np.count_nonzero(actual)),
                            sample_window_s=[float(clock[active][0]), float(clock[active][-1])],
                            max_abs_delta=float(np.max(abs(actual)))))
    revised = dict(arrays, qpos=qpos, qvel=qvel)
    if commands is not None:
        revised['position_command_targets'] = commands
    return revised, changes


def stage_revision(parent, proposal, edits, intervals, *, exploratory=False, skipped=None):
    """Publish a full compatibility reference exactly once for a reviewed trial."""
    import fcntl
    from tempfile import TemporaryDirectory
    import mujoco
    from .operation_task import digest as identity
    from .perception import digest as verified_digest

    parent = Path(parent)
    if not edits:
        return parent, []
    request = identity(dict(parent=str(parent.resolve()), edits=edits, intervals=intervals, exploratory=exploratory,
                            implementation=verified_digest(__file__), mujoco=mujoco.__version__,
                            inputs={name:verified_digest(parent/name) for name in
                                    ('reference.npz','model.mjb','BINDINGS.json','INITIALIZATION.npz',
                                     'INITIALIZATION.json','protocol.json') if (parent/name).is_file()}))
    with (proposal.parent/(proposal.name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_name = 'CONTROL_EDIT_RECEIPT.json'
        if proposal.exists():
            receipt = proposal/receipt_name
            if not receipt.is_file():
                raise ValueError('An existing candidate has no sealed control edit receipt; inspect the original attempt.')
            saved = json.loads(receipt.read_bytes())
            if saved['request'] != request or any(verified_digest(proposal/k) != v for k,v in saved['outputs'].items()):
                raise ValueError('Existing candidate differs from the requested parent, control edits or sealed output.')
            if skipped is not None:
                skipped.extend(saved.get('unchanged_channels', []))
            return proposal, saved['changes']
        model = mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        bindings = json.loads((parent/'BINDINGS.json').read_bytes())
        with np.load(parent/'reference.npz', allow_pickle=False) as archive:
            original = {key: archive[key] for key in archive.files}
        ignored = []
        arrays, changes = edited_reference(parent, model, bindings, original, edits, intervals,
                                           exploratory=exploratory, skipped=ignored)
        if skipped is not None:
            skipped.extend(ignored)
        if not changes:
            return parent, []
        with TemporaryDirectory(dir=proposal.parent, prefix='.stage-') as scratch:
            staged = Path(scratch)/'prepared'
            staged.mkdir()
            for entry in parent.iterdir():
                if entry.name not in ('reference.npz', 'protocol.json', receipt_name):
                    (staged/entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
            atomic_npz(np.savez, staged/'reference.npz', **arrays)
            outputs = {'reference.npz': digest(staged/'reference.npz')}
            if (parent/'protocol.json').is_file():
                protocol = json.loads((parent/'protocol.json').read_bytes())
                protocol['reference_sha256'] = outputs['reference.npz']
                dump(staged/'protocol.json', protocol)
                outputs['protocol.json'] = digest(staged/'protocol.json')
            dump(staged/receipt_name, dict(request=request, changes=changes, unchanged_channels=ignored, outputs=outputs))
            staged.rename(proposal)
        return proposal, changes


def prepare_motion_reference(parent, model, current, parent_inputs):
    _, previous, _, hashes = parent_inputs
    original_sha = None
    if (Path(parent)/'TRAJECTORY_LINEAGE.json').is_file():
        from .trajectory_lineage import from_prepared

        lineage = from_prepared(parent)
        original_sha = lineage.inspect()['reference_sha256']
        with np.load(lineage.root/'original_reference.npz', allow_pickle=False) as archive:
            if np.array_equal(archive['time_s'], current['time_s']):
                guide = archive['qpos']
                if guide.shape[1] < model.nq:
                    # The checked lineage permits only appended untracked free bodies.
                    # Keep them in their current initial poses while comparing the old hand and task poses.
                    appended = current['qpos'][0, guide.shape[1]:]
                    guide = np.column_stack((guide, np.broadcast_to(appended, (len(guide),len(appended)))))
                previous = dict(time_s=archive['time_s'], qpos=guide)
    return previous, original_sha, hashes[str(Path(parent)/'reference.npz')]


def source_motion_measurement(parent, candidate, sides, window, object_id, *, _inputs=None, _motion_reference=None):
    """Measure what the actual edit did to coarse approach, palm pose and joints."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    from .contact_iteration import _body, _prepared
    from ..retarget.hand_model import inventory

    model, current, bindings, _ = _prepared(dict(prepared=str(candidate))) if _inputs is None else _inputs
    object_body = _body(bindings, object_id)
    if _motion_reference is None:
        parent_inputs = _prepared(dict(prepared=str(parent)))
        _motion_reference = prepare_motion_reference(parent, model, current, parent_inputs)
    previous, original_sha, parent_sha = _motion_reference
    time = current['time_s']
    indices = np.flatnonzero((time >= window[0]) & (time <= window[1]))
    if not len(indices):
        return {}
    measurement = dict(original_coarse_sha256=original_sha,
        compared_reference='first_coarse' if original_sha and 'qvel' not in previous else 'current_parent',
        parent_reference_sha256=parent_sha, hands={})
    data = mj.MjData(model)
    for side in sides:
        hand = inventory(model, side)
        def path(poses):
            result = []
            for i in indices:
                data.qpos[:] = poses[i]
                mj.mj_kinematics(model, data)
                site = hand['palm_site']
                if site >= 0:
                    palm, rotation = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
                else:
                    body = hand['palm_body']
                    palm, rotation = data.xpos[body], data.xmat[body].reshape(3, 3)
                relative = data.xmat[object_body].reshape(3, 3).T @ (palm - data.xpos[object_body])
                result.append((palm.copy(), rotation.copy(), relative))
            return tuple(np.array([row[i] for row in result]) for i in range(3))
        orig_pos, orig_rot, orig_rel = path(previous['qpos'])
        new_pos, new_rot, new_rel = path(current['qpos'])
        entry = dict(peak_position_change_m=float(np.linalg.norm(new_pos-orig_pos, axis=-1).max()),
                     initial_position_change_m=float(np.linalg.norm(new_pos[0]-orig_pos[0])),
                     peak_object_relative_position_change_m=float(np.linalg.norm(new_rel-orig_rel, axis=-1).max()),
                     peak_rotation_change_rad=float(Rotation.from_matrix(
                         new_rot @ np.swapaxes(orig_rot, 1, 2)).magnitude().max()))
        if len(indices) > 1:
            dt = np.diff(time[indices])
            baseline_speed = np.linalg.norm(np.diff(orig_pos, axis=0), axis=-1)/dt
            candidate_speed = np.linalg.norm(np.diff(new_pos, axis=0), axis=-1)/dt
            entry.update(peak_speed_m_s=float(candidate_speed.max()),
                         prior_peak_speed_m_s=float(baseline_speed.max()),
                         displacement_world_m=(new_pos[-1]-new_pos[0]).tolist(),
                         prior_displacement_world_m=(orig_pos[-1]-orig_pos[0]).tolist(),
                         displacement_object_m=(new_rel[-1]-new_rel[0]).tolist(),
                         prior_displacement_object_m=(orig_rel[-1]-orig_rel[0]).tolist())
        measurement['hands'][side] = entry
    return measurement


def prepare_control_inputs(prepared, inputs=None):
    """Check proposed issued setpoints before replay or solver clipping."""
    import mujoco as mj
    from .contact_iteration import _prepared

    prepared = Path(prepared)
    model, ref, _, _ = _prepared(dict(prepared=str(prepared))) if inputs is None else inputs
    with np.load(prepared/'reference.npz', allow_pickle=False) as archive:
        if 'position_command_targets' in archive:
            commands = archive['position_command_targets']
        else:
            joints = model.actuator_trnid[:, 0]
            if np.any(model.actuator_trntype != mj.mjtTrn.mjTRN_JOINT) or np.any(model.jnt_type[joints] < 2):
                raise ValueError('Missing explicit commands for this compiled actuation model')
            commands = ref['qpos'][:, model.jnt_qposadr[joints]]
    clock = ref['time_s']
    if commands.shape != (len(clock), model.nu) or not np.isfinite(commands).all():
        raise ValueError('Proposed setpoint array does not match the full native command clock')
    return model, clock, commands


def control_limit_measurement(prepared, window, *, _control_inputs=None):
    model, clock, commands = prepare_control_inputs(prepared) if _control_inputs is None else _control_inputs
    indices = np.flatnonzero((clock >= window[0]) & (clock <= window[1]))
    violations = []
    for drive in np.flatnonzero(model.actuator_ctrllimited) if len(indices) else []:
        lower, upper = model.actuator_ctrlrange[drive]
        values = commands[indices, drive]
        excess = np.maximum(lower - values, values - upper)
        k = int(np.argmax(excess))
        if excess[k] > 1e-7:
            violations.append(dict(actuator=model.actuator(drive).name, value=float(values[k]),
                compiled_range=[float(lower), float(upper)], excess=float(excess[k]),
                source_time_s=float(clock[indices[k]])))
    return dict(samples=len(indices), outside_control_range=violations)
