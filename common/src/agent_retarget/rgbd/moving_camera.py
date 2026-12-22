"""Bind one attributed camera transform to each original video timestamp."""
import json
from pathlib import Path

import numpy as np

from agent_retarget.common import digest
from .rgbd_contract import InputError, rigid_transform


def relative_camera_poses(binding, source_manifest, frames):
    """Return transforms from each optical frame to the first optical frame."""
    trajectory = Path(binding['path']).resolve()
    receipt = Path(binding['receipt']).resolve()
    if digest(trajectory) != binding['sha256'] or digest(receipt) != binding['receipt_sha256']:
        raise InputError('Bound moving-camera evidence changed')
    provenance = json.loads(receipt.read_text())
    if (provenance.get('source_manifest_sha256') != digest(source_manifest)
            or provenance.get('depth_published') is not False):
        raise InputError('Use the attributed camera-only estimates for this original RGB stream')
    with np.load(trajectory, allow_pickle=False) as data:
        times, poses = data['source_time_s'], data['world_from_camera']
    if not np.array_equal(times,[frame['source_time_s'] for frame in frames]) or poses.shape != (len(frames),4,4):
        raise InputError('Moving-camera estimates must cover the exact sensor clock')
    return np.linalg.inv(rigid_transform(poses[0])) @ np.asarray([rigid_transform(pose) for pose in poses])


def to_first_camera(points, poses):
    return np.asarray(points) @ poses[..., :3, :3].swapaxes(-1,-2) + poses[..., None, :3, 3]
