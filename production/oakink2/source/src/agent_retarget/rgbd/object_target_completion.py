"""Materialize explicit, low-confidence targets through source-occluded frames."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rgbd_contract import InputError


def complete(clock, poses, object_ids, windows):
    """Fill only the declared absent cells, in a common optical coordinate frame."""
    result = poses.copy()
    occupied = np.isfinite(poses).all(axis=(2, 3))
    accounted = np.zeros(occupied.shape, dtype=bool)
    for row in windows:
        try:
            column = object_ids.index(row['object_id'])
            first, last = row['first_frame'], row['last_frame']
            given = row['anchors']
        except (KeyError, ValueError) as exc:
            raise InputError('Occlusion window needs a known object, bounds and source anchors') from exc
        if not (type(first) is int and type(last) is int and 0 <= first <= last < len(clock)):
            raise InputError('Occlusion window bounds must be on the original source clock')
        expected = [i for i in (first - 1, last + 1) if 0 <= i < len(clock)]
        if (not expected or given != expected or not occupied[expected, column].all()
                or occupied[first:last + 1, column].any() or accounted[first:last + 1, column].any()
                or row.get('confidence') != 'low' or not row.get('reason', '').strip()):
            raise InputError('Occlusion completion needs adjacent observed anchors and exactly the missing original window')
        if len(expected) == 1:
            result[first:last + 1, column] = poses[expected[0], column]
        else:
            support = poses[expected, column]
            span = clock[expected]
            times = clock[first:last + 1]
            u = (times - span[0]) / (span[1] - span[0])
            result[first:last + 1, column, :3, :3] = Slerp(span, Rotation.from_matrix(support[:, :3, :3]))(times).as_matrix()
            result[first:last + 1, column, :3, 3] = support[0, :3, 3] + u[:, None] * (support[1, :3, 3] - support[0, :3, 3])
            result[first:last + 1, column, 3] = [0., 0., 0., 1.]
        accounted[first:last + 1, column] = True
    if not (occupied | accounted).all():
        unfilled = np.argwhere(~(occupied | accounted))
        i, j = unfilled[0]
        raise InputError(f'Unresolved object coverage for {object_ids[j]} at source frame {i}. '
                         'Use a source-supported recovery or declare a witnessed occlusion window.')
    return result
