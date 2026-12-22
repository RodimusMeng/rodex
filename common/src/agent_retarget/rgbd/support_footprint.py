"""Check complete metric support footprints from the actual selected boundary."""
import numpy as np


def matches_outline(support, outline):
    vertices = np.asarray(support.get('vertices_camera_m', []), dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        return False
    edges = np.roll(vertices, -1, axis=0) - vertices
    if outline == 'rectangle':
        if len(edges) != 4:
            return False
        lengths = np.linalg.norm(edges, axis=1)
        if np.min(lengths) < .001:
            return False
        directions = edges / lengths[:, None]
        return bool(np.max(abs(np.sum(directions * np.roll(directions, 1, axis=0), axis=1))) < .03
                    and np.allclose(directions[:2], -directions[2:], atol=.03)
                    and np.allclose(lengths[:2], lengths[2:], rtol=.03))
    if outline == 'circle':
        profile = support.get('round_profile', {})
        center = np.asarray(profile.get('center', []), float)
        radius = profile.get('radius_m', 0.)
        normal = np.asarray(support.get('normal_camera', []), float)
        if (len(vertices) < 16 or center.shape != (3,) or normal.shape != (3,)
                or not np.isfinite(radius) or radius <= .001):
            return False
        offsets = vertices - center
        if (not np.allclose(np.linalg.norm(offsets, axis=1), radius, rtol=.015)
                or np.max(abs(offsets @ normal)) > .015 * radius):
            return False
        axes = np.linalg.svd(normal[None], full_matrices=True)[2][1:]
        projected = offsets @ axes.T
        angles = np.unwrap(np.arctan2(projected[:, 1], projected[:, 0]))
        closing = angles[0] + np.copysign(2 * np.pi, angles[-1] - angles[0])
        gaps = np.diff(np.r_[angles, closing])
        return bool(np.max(abs(gaps)) <= np.pi / 8 and (np.all(gaps > 0) or np.all(gaps < 0)))
    raise ValueError(f'No metric outline check for {outline}')
