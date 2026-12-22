"""Compare an actual short probe with the same portion of the released source."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import verified_digest
from agent_retarget.scene_init.source import points_to_world, source_times, world_from_source


@lru_cache(maxsize=3)
def _source_tracks(motion_path, motion_sha, geometry_path, geometry_sha):
    if verified_digest(motion_path) != motion_sha or verified_digest(geometry_path) != geometry_sha:
        raise ValueError('Original motion or hand evidence changed')
    with np.load(motion_path, allow_pickle=False) as data:
        required = ('object_ids', 'object_transforms')
        clock_keys = ('source_time_s', 'frame_ids', 'world_from_source')
        wrist_keys = tuple(key for side in ('left', 'right') for key in (
            side+'_wrist_rotations', {'left': 'lh', 'right': 'rh'}[side]+'__pose_coeffs'))
        motion = {key: data[key] for key in (*required, *clock_keys, *wrist_keys) if key in data}
    clock = source_times(motion)
    world = world_from_source(motion)
    with np.load(geometry_path, allow_pickle=False) as data:
        if 'frame_ids' in motion and not np.array_equal(motion['frame_ids'], data['frame_ids']):
            raise ValueError('Source wrist and object clocks differ')
        wrists = {side: points_to_world(motion, data[side+'_joints'][:, 0])
                  for side in ('left', 'right') if side+'_joints' in data}
    return clock, list(map(str, motion['object_ids'])), world @ motion['object_transforms'], world, motion, wrists


def _wrist_axes(motion, world, side, rows):
    field = side+'_wrist_rotations'
    if field in motion:
        return world[:3, :3] @ motion[field][rows]
    field = {'left': 'lh', 'right': 'rh'}[side]+'__pose_coeffs'
    if field not in motion:
        return None
    return world[:3, :3] @ Rotation.from_quat(motion[field][rows,0][:, [1, 2, 3, 0]]).as_matrix()


def observe(source, operation, phase_id, object_id, observations, received):
    """Attach a small source/solver comparison without rendering or replaying."""
    if source.get('source_kind') != 'provided_human_reference' or not observations or operation is None:
        return None
    reference = source.get('reference_artifact', {})
    if reference.get('human_or_object_gt_modified') is not False or not all(reference.get(k) for k in (
            'source_motion', 'source_motion_sha256', 'source_geometry', 'source_geometry_sha256')):
        return None
    clock, ids, objects, world, motion, wrists = _source_tracks(
        reference['source_motion'], reference['source_motion_sha256'],
        reference['source_geometry'], reference['source_geometry_sha256'])
    if object_id not in ids:
        return None
    actual_clock = np.asarray([row['time_s'] for row in observations])
    actual_positions = np.asarray([row['position_m'] for row in observations])
    if actual_clock[0] < clock[0]-1e-8 or actual_clock[-1] > clock[-1]+1e-8:
        raise ValueError('Short-window probe is outside the original GT clock')
    j = ids.index(object_id)
    start = int(np.searchsorted(clock, actual_clock[0], side='left'))
    end = int(np.searchsorted(clock, actual_clock[-1], side='right'))
    indices = np.arange(max(0, start-1), min(len(clock), end+1))
    obj = objects[indices,j]
    source_xyz = obj[:, :3, 3]
    sides = {}
    for side, wrist in wrists.items():
        axes = _wrist_axes(motion, world, side, indices)
        if axes is None:
            continue
        tool_in_wrist = np.einsum('tji,tj->ti', axes, source_xyz - wrist[indices])
        relative = np.swapaxes(axes, 1, 2) @ obj[:, :3, :3]
        angle = np.degrees(Rotation.from_matrix(relative @ relative[0].T).magnitude())
        force = np.array([sum(v[2] for key, v in row['wrenches_world_com'].items() if key.startswith(side))
                         for row in observations])
        i = int(np.argmin(force))
        sides[side] = dict(
            source_object_max_translation_from_window_start_in_wrist_m=float(
                np.linalg.norm(tool_in_wrist - tool_in_wrist[0], axis=1).max()),
            source_object_max_rotation_from_window_start_in_wrist_deg=float(angle.max()),
            simulated_lowest_upward_force_N=float(force[i]), simulated_lowest_force_time_s=float(actual_clock[i]))
    rgb_times = np.asarray(operation.clock)
    frames = sorted({int(np.argmin(abs(rgb_times - time))) for time in (actual_clock[0], actual_clock[-1],
                     *(row['simulated_lowest_force_time_s'] for row in sides.values()))})
    return dict(phase_id=phase_id, object_id=object_id, actual_window_s=[float(actual_clock[0]),float(actual_clock[-1])],
                source_gt=dict(row_interval=[int(indices[0]), int(indices[-1])],
                               world_object_origin_height_range_m=[float(source_xyz[:,2].min()),float(source_xyz[:,2].max())]),
                actual_world_object_origin_height_range_m=[float(actual_positions[:,2].min()),float(actual_positions[:,2].max())],
                right_or_left=sides,
                nearby_original_rgb_frames=[dict(ordinal_index=i, time_s=float(rgb_times[i])) for i in frames],
                original_rgb_already_received=received,
                method='Same source clock. Source measures tracked object and wrist; forces are from the actual simulation. '
                       'Compare each origin within its own convention. Image frame ordinals differ from source GT row indices.')
