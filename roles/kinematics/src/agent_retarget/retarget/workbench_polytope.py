"""Read-only fallback for a native zero on two compiled convex boxes/meshes.

An actual pair of points bounds the true gap from above. Support planes on
their common normal bound it from below. Neither bound alone is a distance.
"""
from itertools import combinations, product

import numpy as np
import mujoco

_BOX_SIGNS = np.asarray(tuple(product((-1., 1.), repeat=3)))
_TYPES = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH)


def _vertices(model, data, index):
    if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_BOX:
        local = model.geom_size[index] * _BOX_SIGNS
        graph = None
    else:
        mesh = int(model.geom_dataid[index])
        first = int(model.mesh_vertadr[mesh])
        local = model.mesh_vert[first:first + int(model.mesh_vertnum[mesh])]
        # Use only vertices present in the compiled collision hull for points.
        # Check the final separating planes against every vertex, including
        # any skipped when compiling a simplified hull.
        start = int(model.mesh_graphadr[mesh])
        if start < 0:
            return None
        n = int(model.mesh_graph[start])
        lo = start + 2 + n
        graph = model.mesh_graph[lo:lo+n]
        if n < 4 or n > len(local) or len(graph) != n or graph.min() < 0 or graph.max() >= len(local):
            return None
    points = local @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index]
    return (points if graph is None else points[graph]), points


def _closest(vectors):
    # Project the origin on each face of the current simplex, including
    # its edges and vertices. Keep only convex combinations. An interior
    # tetrahedron containing the origin cannot certify a positive gap.
    best = np.inf
    result = None
    for size in range(1, min(len(vectors), 3) + 1):
        for group in combinations(range(len(vectors)), size):
            idx = list(group)
            v = vectors[idx]
            if size == 1:
                weights = np.ones(1)
            elif size == 2:
                edge = v[1]-v[0]
                length2 = edge @ edge
                if not length2:
                    continue
                t = -(edge @ v[0]) / length2
                if not 0. < t < 1.:
                    continue
                weights = np.array([1.-t, t])
            else:
                e, f = v[1:] - v[0]
                n = np.cross(e, f)
                n2 = n @ n
                if not n2:
                    continue
                t = np.cross(f, v[0]) @ n / n2
                u = np.cross(v[0], e) @ n / n2
                if min(t, u, 1.-t-u) <= 0.:
                    continue
                weights = np.array([1.-t-u, t, u])
            point = weights @ v
            sq = point @ point
            if sq < best:
                best = sq
                result = (idx, weights, point)
    return result


def certified_positive(model, data, a, b):
    """Closest points on two separated compiled polytopes, or no claim."""
    if any(model.geom_type[g] not in _TYPES for g in (a, b)):
        return None
    one, two = (_vertices(model, data, g) for g in (a, b))
    if one is None or two is None:
        return None
    A, full_a = one
    B, full_b = two
    axis = data.geom_xpos[b] - data.geom_xpos[a]
    ids = []
    seen = set()
    for _ in range(64):
        pair = (int((A @ axis).argmax()), int((B @ axis).argmin()))
        step = (tuple(sorted(ids)), pair)
        if step in seen:
            break
        seen.add(step)
        ids.append(pair)
        ii, jj = np.asarray(ids).T
        result = _closest(B[jj]-A[ii])
        if result is None:
            break
        indices, weights, axis = result
        ids = [ids[k] for k in indices]
        span = np.linalg.norm(axis)
        if not span > 1.e-10:
            break
        projected = (B @ axis).min() - (A @ axis).max()
        if projected < (span - 1.e-11)*span:
            continue
        # Re-form the endpoints on the original surfaces before certifying.
        p = weights @ A[ii[indices]]
        q = weights @ B[jj[indices]]
        length = float(np.linalg.norm(q-p))
        if length <= 1.e-10:
            break
        normal = (q-p)/length
        support = float((full_b @ normal).min() - (full_a @ normal).max())
        if support > 0. and abs(length - support) <= 1.e-11:
            return length, p, q
    return None


def _valid_touch(model, data, a, b, segment):
    """Keep a real native zero when a common point and support plane agree."""
    tol = 1.e-12
    if not np.isfinite(segment).all() or np.linalg.norm(segment[:3] - segment[3:]) > tol:
        return False
    p = (segment[:3] + segment[3:]) / 2.
    directions = []
    shapes = []
    for g in (a, b):
        pair = _vertices(model, data, g)
        if pair is None:
            return False
        hull, full = pair
        shapes.append(full)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            rotation = data.geom_xmat[g].reshape(3, 3)
            local = (p - data.geom_xpos[g]) @ rotation
            if np.any(np.abs(local) > model.geom_size[g] + tol):
                return False
            directions.extend(rotation.T)
        else:
            try:
                from scipy.spatial import ConvexHull, QhullError
            except ImportError:
                return False
            try:
                planes = ConvexHull(hull).equations
            except (ValueError, QhullError):
                return False
            slack = planes[:, :3] @ p + planes[:, 3]
            if np.any(slack > tol):
                return False
            directions.extend(planes[slack >= -tol, :3])
    if not directions:
        return False
    axes = np.asarray(directions)
    v, w = ((points - p) @ axes.T for points in shapes)
    return bool(np.any((v.max(axis=0) <= tol) & (w.min(axis=0) >= -tol)) or
                np.any((w.max(axis=0) <= tol) & (v.min(axis=0) >= -tol)))


class UnresolvedZero(ValueError):
    """No scalar or nearest points were established for an ambiguous zero."""
    def __init__(self, model, data, a, b, segment):
        from ..rua.native_distance_witness import _strict_separation
        lo = _strict_separation(model, data, a, b, segment)
        points = [_vertices(model, data, g) for g in (a, b)]
        hi = None
        if all(x is not None for x in points):
            one, two = (x[0].mean(axis=0) for x in points)
            hi = float(np.linalg.norm(two - one))
        scale = max(1., *(abs(x) for g in (a, b) for x in data.geom_xpos[g]),
                    float(model.geom_rbound[a]), float(model.geom_rbound[b]))
        guard = 64.*np.spacing(scale)
        self.lower_m = float(lo-guard) if lo is not None and lo > guard else None
        self.upper_m = float(hi+guard) if hi is not None and np.isfinite(hi) else None
        if self.lower_m is not None and self.upper_m is not None and self.lower_m > self.upper_m:
            self.lower_m = self.upper_m = None
        self.pair = tuple(model.geom(int(g)).name or f'geom#{int(g)}' for g in (a, b))
        super().__init__(f'Unresolved native zero for {self.pair}. Bounds only: '
                         f'lower_m={self.lower_m}, upper_m={self.upper_m}. No measured distance.')


def _outside_cap(cap, segment):
    # Match mj_geomDistance's out-of-range sentinel and its unused point buffer.
    if segment is not None:
        segment.fill(0.)
    return float(cap)


def resolve_zero(model, data, a, b, cap, segment):
    """Called only for a zero strictly below the native distance cutoff."""
    if cap <= 0. or any(model.geom_type[g] not in _TYPES for g in (a, b)):
        return 0.
    nearest = certified_positive(model, data, a, b)
    if nearest is not None:
        gap, p, q = nearest
        if gap >= cap:
            return _outside_cap(cap, segment)
        if segment is not None:
            segment.reshape(2, 3)[:] = (p, q)
        return gap
    # A pair-specific consumer cannot rank by an unproved scalar.
    if segment is None:
        segment = np.full(6, np.nan)
        mujoco.mj_geomDistance(model, data, a, b, cap, segment)
    segment = segment.reshape(6)
    if _valid_touch(model, data, a, b, segment):
        return 0.
    issue = UnresolvedZero(model, data, a, b, segment)
    if issue.lower_m is not None and issue.lower_m >= cap:
        return _outside_cap(cap, segment)
    raise issue


def measured_geom_distance(m, d, geom1, geom2, distmax, fromto):
    """Retain the original positional and keyword arguments and nonzero path."""
    value = mujoco.mj_geomDistance(m, d, geom1, geom2, distmax, fromto)
    if value != 0. or distmax <= 0.:
        return value
    return resolve_zero(m, d, geom1, geom2, distmax, fromto)


def workbench_clearance(model, qpos, time_s, active_hands, bindings):
    """Rank the original candidate set. Never let an interval replace a row."""
    from .reference_geometry import _full_clearance
    uncertain = []

    def checked(m, d, i, j, cap, segment):
        try:
            return resolve_zero(m, d, i, j, cap, segment)
        except UnresolvedZero as issue:
            if issue.lower_m is None:
                raise
            # A strictly separated pair cannot be a gross interference.
            # It can still matter for a positive minimum, so defer that test.
            uncertain.append(issue)
            return None

    report = _full_clearance(model, qpos, time_s, active_hands, bindings, zero_check=checked)
    if uncertain:
        first = min(uncertain, key=lambda x: x.lower_m)
        worst = report['worst']
        if worst is None or first.lower_m <= worst['signed_distance_m']:
            raise first
    return report
