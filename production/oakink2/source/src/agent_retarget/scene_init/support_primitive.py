"""Install a calibrated rectangular support using the simulator's box geom."""

import itertools

import numpy as np
import trimesh


def explicit_support_box(visual, collision_paths):
    """Compress an already measured static cuboid with identical visible and collision extent."""
    if len(collision_paths) != 1:
        return None
    bounds = []
    for path in (visual, collision_paths[0]):
        mesh = trimesh.load(path, force='mesh', process=True, skip_materials=True)
        vertices = np.asarray(mesh.vertices)
        if len(vertices) != 8 or not mesh.is_watertight or not mesh.is_convex:
            return None
        limits = np.asarray(mesh.bounds)
        size = limits[1] - limits[0]
        if not np.isfinite(limits).all() or np.any(size <= 0):
            return None
        corners = np.array(list(itertools.product(*limits.T)))
        distances = np.linalg.norm(vertices[:, None, :] - corners[None, :, :], axis=-1)
        if distances.min(axis=0).max() > 1e-8:
            return None
        bounds.append(limits)
    if not np.allclose(*bounds, rtol=0, atol=1e-8):
        return None
    return dict(center_m=bounds[0].mean(axis=0).tolist(), half_size_m=(size / 2).tolist())
