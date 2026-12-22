"""Explicit source-frame values for reference-edit programs, distinct from render world."""
import json
from pathlib import Path

import numpy as np
from agent_retarget.scene_init.source import source_times,world_from_source
from .program import ToolFeedbackError


def rectified_mapping(adapter):
    """Resolve the observed stream, grid and pose chain shared with RGB fitting."""
    binding = adapter.record.get('camera_trajectory')
    manifest = adapter.record.get('source_manifest')
    if not binding or not manifest:
        return None
    from agent_retarget.common import digest
    from agent_retarget.rgbd.moving_camera import relative_camera_poses
    from agent_retarget.rgbd.visual_support import RGBMap

    receipt = Path(binding['receipt'])
    if digest(receipt) != binding['receipt_sha256']:
        raise ToolFeedbackError('Current camera-trajectory receipt changed')
    if json.loads(receipt.read_text()).get('schema') != 'dex-visual-sparse-map-v1':
        return None
    mapping = RGBMap(manifest, receipt)
    relative = relative_camera_poses(binding, manifest, mapping.raw['frames'])
    return mapping, relative


def _rectified_camera_window(adapter, sample_times):
    resolved = rectified_mapping(adapter)
    if resolved is None:
        return None
    mapping, relative = resolved
    reference_from_world = np.linalg.inv(world_from_source(adapter.motion))
    by_time = {time: index for index, time in enumerate(mapping.times)}
    frames = []
    for time in sample_times:
        index = by_time.get(time)
        if index is None:
            frames.append(dict(reference_time_s=float(time), source_frame_index=None))
            continue
        camera_from_reference = np.linalg.inv(relative[index])
        mapping.image(index)  # Verify the captured rectified pixels before returning their identity.
        frames.append(dict(source_frame_index=index, source_time_s=float(time),
            rectified_image_sha256=mapping.record['rectified_rgb_hashes'][index],
            T_rectified_camera_reference=camera_from_reference.tolist(),
            T_rectified_camera_world=(camera_from_reference @ reference_from_world).tolist()))
    return dict(camera_map_sha256=adapter.record['camera_trajectory']['receipt_sha256'], pixel_grid='rectified_rgb',
                intrinsics_px=mapping.K.tolist(), size_px=mapping.size.tolist(), frames=frames,
                use='Request inspect_rectified_rgb for these frame indices before marking image points. '
                    'Use native calibration only with its original pixel grid.')


def object_window(adapter,indices,object_ids):
    clock=source_times(adapter.motion);ids=list(map(str,adapter.motion['object_ids']))
    if (not isinstance(indices,list) or not indices or len(indices)>8
            or any(type(i)is not int or not 0<=i<len(clock) for i in indices)
            or not object_ids or not set(object_ids)<=set(ids)):
        raise ToolFeedbackError('Choose up to eight actual reference indices and known object identities')
    world=world_from_source(adapter.motion)
    relation=np.asarray(adapter.record.get('observation_source_from_reference_source',np.eye(4)),float)
    result = dict(coordinates='reference_source',units='metres; rotations are 3x3 matrices',
        world_from_reference_source=world.tolist(),calibration_source_from_reference_source=relation.tolist(),
        samples=[dict(index=i,time_s=float(clock[i]),objects={oid:dict(
            T_reference_object=adapter.motion['object_transforms'][i,ids.index(oid)].tolist(),
            T_world_object=(world@adapter.motion['object_transforms'][i,ids.index(oid)]).tolist()) for oid in object_ids}) for i in indices],
        hand_arrays_omitted=True,reference_modified=False,ground_truth_after_initial_used=False)
    camera = _rectified_camera_window(adapter, clock[indices])
    if camera is not None:
        result['rectified_camera'] = camera
    return result


def object_continuity(adapter, interval_s=None):
    """Find actual adjacent object pose jumps on the original video clock."""
    from scipy.spatial.transform import Rotation
    from agent_retarget.common import digest

    times = source_times(adapter.motion)
    poses = np.asarray(adapter.motion['object_transforms'])
    start, stop = interval_s if interval_s is not None else (times[0], times[-1])
    indices = np.flatnonzero((times[:-1] >= start) & (times[1:] <= stop))
    if not len(indices):
        raise ToolFeedbackError('Use an original-clock interval containing at least two consecutive frames')
    elapsed = np.diff(times)
    result = {}
    for index, identity in enumerate(adapter.motion['object_ids']):
        transforms = poses[:,index]
        displacement = np.linalg.norm(np.diff(transforms[:,:3,3],axis=0),axis=1)
        rotation = Rotation.from_matrix(transforms[:,:3,:3])
        degrees = np.rad2deg((rotation[1:]*rotation[:-1].inv()).magnitude())

        def strongest(values):
            order = indices[np.argsort(-values[indices],kind='stable')][:6]
            return [dict(frames=[int(i),int(i+1)],source_times_s=[float(times[i]),float(times[i+1])],
                         translation_m=float(displacement[i]),rotation_deg=float(degrees[i]),
                         linear_speed_mps=float(displacement[i]/elapsed[i]),
                         angular_speed_deg_s=float(degrees[i]/elapsed[i])) for i in order]

        result[str(identity)] = dict(by_translation=strongest(displacement),
                                     by_rotation=strongest(degrees))
    return dict(objects=result, reference_motion_sha256=digest(adapter.motion_path),
                interval_s=[float(start),float(stop)], reference_modified=False,
                next='Compare these original frame pairs with the reviewed action. A moving object can drive a native wrist jump while the source hand estimate remains smooth.')


def source_window(adapter,indices):
    clock=source_times(adapter.motion)
    if (not isinstance(indices,list) or not indices or len(indices)>8
            or any(type(i)is not int or not 0<=i<len(clock) for i in indices)):
        raise ToolFeedbackError('Choose one to eight actual complete-reference frame indices')
    ids=list(map(str,adapter.motion['object_ids']))
    return dict(coordinates='reference_source',units='metres',world_from_source=world_from_source(adapter.motion).tolist(),
        samples=[dict(index=i,time_s=float(clock[i]),
            hands={s:np.asarray(adapter.geometry[s+'_joints'])[i].tolist() for s in adapter.active_hands},
            object_transforms={oid:np.asarray(adapter.motion['object_transforms'])[i,j].tolist() for j,oid in enumerate(ids)}) for i in indices])
