"""Sample authorized hand landmarks on the object GT's existing source clock."""
from functools import lru_cache

import numpy as np

from agent_retarget.common import verified_digest
from agent_retarget.scene_init.source import points_to_world

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
LANDMARKS = ('proximal', 'intermediate', 'distal', 'tip')


@lru_cache(maxsize=2)
def _bound_geometry(motion_path, motion_sha, geometry_path, geometry_sha):
    if verified_digest(motion_path) != motion_sha or verified_digest(geometry_path) != geometry_sha:
        return None
    with np.load(motion_path, allow_pickle=False) as motion, \
            np.load(geometry_path, allow_pickle=False) as geometry:
        if ('frame_ids' not in geometry or 'frame_ids' not in motion
                or not np.array_equal(motion['frame_ids'], geometry['frame_ids'])):
            return None
        frame_count = len(geometry['frame_ids'])
        hands = {}
        for side in ('left', 'right'):
            key = side + '_joints'
            if key in geometry and geometry[key].shape == (frame_count, 21, 3):
                hands[side] = points_to_world(motion, geometry[key])
    return hands


def samples(descriptor, object_motion):
    """Use the already-verified object frame indices to select named hand joints."""
    motion = descriptor['motion']
    geometry = descriptor.get('geometry')
    hashes = descriptor['input_sha256']
    if not geometry or not hashes.get(geometry):
        return None
    hands = _bound_geometry(motion, hashes[motion], geometry, hashes[geometry])
    if not hands:
        return None
    rows = []
    for source in object_motion['samples']:
        row = {name: source[name] for name in ('rgb_frame', 'rgb_time_s', 'gt_row', 'gt_time_s')}
        snapshot = {}
        for side, points in hands.items():
            joints = points[source['gt_row']]
            if not np.isfinite(joints).all():
                continue
            world = np.round(joints, 4).tolist()
            snapshot[side] = dict(wrist=world[0], digits={
                finger: world[1+4*index:5+4*index] for index, finger in enumerate(FINGERS)
            })
        if snapshot:
            rows.append(dict(row, hands=snapshot))
    return dict(basis='Released human skeletal landmarks on the same world frame and time as object targets. '
                      'Use them for finger shape, relative direction and coordination. RGB and neighboring frames '
                      'support the visible material-facet and function claims. Loads belong to simulated validation.',
                geometry_sha256=hashes[geometry], units='metres', digit_landmark_order=LANDMARKS, samples=rows)
