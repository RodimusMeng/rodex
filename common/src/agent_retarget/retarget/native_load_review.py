"""Review full, independently replayed native execution by actor and load.

This reports original simulator states and contact wrenches. It is not a grasp
certificate, a new controller, or a replacement for actual physical execution.
"""
from pathlib import Path
import json
import numpy as np

from ..contact_observation import contact_groups, read_contact_row
from ..rigid_load import RigidLoadScope


def read(path):
    return json.loads(Path(path).read_text())


def summarize(parent, output, request):
    import mujoco
    model = mujoco.MjModel.from_binary_path(str(parent / 'model.mjb'))
    data = mujoco.MjData(model)
    with np.load(output / 'execution.npz', allow_pickle=False) as z:
        actual = {k: z[k].copy() for k in z.files}
    with np.load(parent / 'reference.npz', allow_pickle=False) as z:
        reference = {k: z[k].copy() for k in z.files}
    clock = actual['reference_source_time_s']
    from .contact_evidence import ReplayContacts
    receipt = read(output / 'EXECUTION.json')
    contacts = ReplayContacts(output / 'CONTACTS.json', receipt['input_sha256'].get('CONTACTS.json'))
    contacts.validate_clock(clock)
    if np.any(np.diff(clock) < 0):
        raise ValueError('Independent replay contact records and clock differ')
    binding = next(b for b in read(parent / 'BINDINGS.json') if b['object_id'] == request['object_id'])
    body = int(binding['body_id'])
    gravity = np.asarray(model.opt.gravity)
    magnitude = float(np.linalg.norm(gravity))
    up = -gravity / magnitude if magnitude else np.zeros(3)
    scope = RigidLoadScope(model, body)
    scope.require_whole_rigid_object()
    weight = scope.mass * magnitude
    groups = contact_groups(model)
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, request['hand'] + '_palm')
    if palm >= 0:
        palm_xyz, palm_rot = data.site_xpos, data.site_xmat
    else:
        from .hand_model import inventory
        palm = inventory(model, request['hand'])['palm_body']
        palm_xyz, palm_rot = data.xpos, data.xmat
    positions, com, palm_positions, rotations, relative = [], [], [], [], []
    for q in actual['qpos']:
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        positions.append(data.xpos[body].copy())
        com.append(scope.center(data))
        palm_positions.append(palm_xyz[palm].copy())
        rotations.append(data.xmat[body].reshape(3, 3).copy())
        relative.append(palm_rot[palm].reshape(3, 3).T @ (com[-1] - palm_xyz[palm]))
    positions, com, palm_positions, relative = map(np.asarray, (positions, com, palm_positions, relative))
    target_positions, target_relative = [], []
    for t in clock:
        idx = int(np.argmin(abs(reference['time_s'] - t)))
        data.qpos[:] = reference['qpos'][idx]
        mujoco.mj_fwdPosition(model, data)
        target_positions.append(data.xpos[body].copy())
        target_relative.append(palm_rot[palm].reshape(3, 3).T @ (scope.center(data) - palm_xyz[palm]))
    target_positions, target_relative = map(np.asarray, (target_positions, target_relative))
    source_rows = []
    for name, interval in request['events'].items():
        ix = np.flatnonzero((clock >= interval[0] - 1e-8) & (clock <= interval[1] + 1e-8))
        if not len(ix):
            source_rows.append(dict(event=name, requested_interval_s=interval, sampled=False))
            continue
        per_actor = {}
        vertical = {k: [] for k in ('acting_hand', 'other_hand', 'environment', 'other')}
        active_count = []
        witnessed = contacts.rows(int(ix[0]), int(ix[-1]))
        for i, frame_contacts in zip(ix, witnessed, strict=True):
            row = frame_contacts[request['object_id']]
            force = {k: np.zeros(3) for k in vertical}
            named = set()
            patches, coverage = read_contact_row(model, row, scope, groups)
            if patches is None:
                raise ValueError(f"{request['object_id']} at {clock[i]:.6f} s: {coverage}; replay archived controls to recover load")
            for c in patches:
                actor = c['other_geom']
                category = ('acting_hand' if c['group'].startswith(request['hand'] + '_') else
                            'other_hand' if c['group'].startswith(('left_', 'right_')) else
                            'environment' if c['group'] == 'support' else 'other')
                force[category] += np.asarray(c['wrench_world_com'])[:3]
                stats = per_actor.setdefault(actor, dict(contact_samples=0, force_samples=0, maximum_normal_force_N=0., maximum_torque_Nm=0.))
                stats['contact_samples'] += 1
                stats['force_samples'] += int(c['normal_force_n'] > 1e-9)
                stats['maximum_normal_force_N'] = max(stats['maximum_normal_force_N'], c['normal_force_n'])
                stats['maximum_torque_Nm'] = max(stats['maximum_torque_Nm'], float(np.linalg.norm(c['wrench_world_com'][3:])))
                if category == 'acting_hand' and c['normal_force_n'] > 1e-9:
                    named.add(actor)
            active_count.append(len(named))
            for k, f in force.items():
                vertical[k].append(float(f @ up))
        error = np.linalg.norm(positions[ix] - target_positions[ix], axis=1)
        relative_error = np.linalg.norm(relative[ix] - target_relative[ix], axis=1)
        source_rows.append(dict(event=name, requested_interval_s=interval,
            actual_interval_s=[float(clock[ix[0]]), float(clock[ix[-1]])], sampled=True,
            source_reference_position_error_m=dict(mean=float(error.mean()), maximum=float(error.max()), final=float(error[-1])),
            object_in_palm_reference_difference_m=dict(mean=float(relative_error.mean()), maximum=float(relative_error.max())),
            object_height_change_m=float((com[ix[-1]] - com[ix[0]]) @ up),
            object_displacement_m=float(np.linalg.norm(com[ix[-1]] - com[ix[0]])),
            palm_displacement_m=float(np.linalg.norm(palm_positions[ix[-1]] - palm_positions[ix[0]])),
            force_bearing_acting_hand_patch_count=dict(minimum=min(active_count), maximum=max(active_count), mean=float(np.mean(active_count))),
            measured_simulation_force_against_gravity_N={k: dict(mean=float(np.mean(v)), minimum=float(min(v)), maximum=float(max(v))) for k, v in vertical.items()},
            actors=per_actor))
    return dict(schema='dex-native-load-replay-review-v1', object_id=request['object_id'],
        reference_version=request['reference_version'], model_mass_kg=scope.mass, load_scope=scope.describe(),
        gravity_world_mps2=gravity.tolist(), weight_N=weight, events=source_rows,
        observed_from='Original-model independent dynamic replay contacts and states; no future GT',
        interpretation='Actual forces of this simulator. Near-surface geometry alone is not force. Poor tracking can indicate grasp, actuator mapping or open-loop-control limits; inspect the earliest failure.',
        task_success=None, RUA2_search_performed=False, acceptance_thresholds_changed=False)

