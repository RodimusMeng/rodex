"""Kinematic material witnesses on the original operation clock, with no integration."""

from pathlib import Path

import numpy as np

from agent_retarget.retarget.reference_execution import replay_binding_scope
from agent_retarget.retarget.reference_geometry import full_clearance, snapshot
from .reference_acceptance import interaction_geometry


def inspect(prepared, operation, phase_id, object_ids, source_frames, hands,
            contact_pairs=None):
    import mujoco

    root = Path(prepared)
    phase = operation.phases[phase_id]
    if not source_frames or any(not phase['start'] <= f <= phase['end'] for f in source_frames):
        raise ValueError(f'Choose source frames within {phase_id}, from {phase["start"]} through {phase["end"]}')
    if contact_pairs and len(source_frames) != 3:
        raise ValueError('For a named contact use before, during, and after source frames in that order')
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    _, physical = replay_binding_scope(root)
    known = {row['object_id']: row for row in physical}
    missing = sorted(set(object_ids) - known.keys())
    selected = [known[oid] for oid in object_ids if oid in known]
    if not selected:
        raise ValueError('No requested object is bound. Available compiled object IDs: ' + ', '.join(known))
    with np.load(root/'reference.npz', allow_pickle=False) as file:
        time, poses = file['time_s'], file['qpos']
    samples = []
    for frame in source_frames:
        at = float(operation.clock[frame])
        index = int(np.argmin(abs(time-at)))
        evidence = snapshot(model, poses[index], hands, selected, geometry_only=True)
        compact = {}
        for side, hand in evidence['hands'].items():
            compact[side] = {obj['object_id']: [] for obj in selected}
            for geometry in hand['collision_geometry']:
                for item in geometry['nearest_object_surfaces']:
                    compact[side][item['object_id']].append(dict(hand_geom=geometry['hand_geom'], **item))
        samples.append(dict(source_frame=frame, source_time_s=at, reference_time_s=float(time[index]),
                           reference_index=index, nearest_native_geometry=compact))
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
