"""Measure local visible-surface depth relationships on a registered RGB grid.

This module has only a NumPy dependency. Camera depths and geometry are in
metres, with positive Z away from the camera. The host supplies observations,
semantic surface identities, and attribution independently of this module.
"""
import numpy as np


def sample_interiors(hand, body, *, edge_pixels=1, max_samples=96):
    """Return deterministic image pixels (u, v), excluding overlap and edges."""
    hand, body = [np.asarray(mask, dtype=bool) for mask in (hand, body)]
    if hand.ndim != 2 or hand.shape != body.shape or not hand.size:
        raise ValueError('Surface masks must share one nonempty image grid')
    if type(edge_pixels) is not int or not 0 <= edge_pixels <= 8 or max_samples < 1:
        raise ValueError('Invalid edge or sampling budget')
    overlap = hand & body
    groups = []
    for mask in (hand, body):
        valid = mask & ~overlap
        for _ in range(edge_pixels):
            p = np.pad(valid, 1)
            valid = valid & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        y, x = np.where(valid)
        count = len(x)
        subset = np.linspace(0, count - 1, min(count, max_samples), dtype=int)
        groups.append((np.column_stack((x[subset], y[subset])), count))
    return groups


def surface_z(mesh, intrinsics, pixels):
    """Nearest triangle intersection per sampled pixel. Rays have camera Z=1."""
    result = np.full(len(pixels), np.nan)
    if mesh is None or not len(pixels):
        return result
    vertices, faces = map(np.asarray, mesh)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
            or np.any((faces < 0) | (faces >= len(vertices)))):
        raise ValueError('Use finite camera-space vertices and valid triangular faces')
    rays = np.linalg.solve(intrinsics, np.column_stack((pixels, np.ones(len(pixels)))).T).T
    rays = rays / rays[:, 2:3]
    best = np.full(len(pixels), np.inf)
    for start in range(0, len(faces), 2048):
        a, b, c = vertices[faces[start:start + 2048]].transpose(1, 0, 2)
        e1, e2 = b - a, c - a
        q = np.cross(-a, e1)
        for offset in range(0, len(rays), 16):
            r = rays[offset:offset + 16]
            p = np.cross(r[:, None, :], e2)
            det = np.einsum('ft,rft->rf', e1, p)
            inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
            u = np.einsum('ft,rft->rf', -a, p) * inv
            v = (r @ q.T) * inv
            z = np.einsum('ft,ft->f', e2, q) * inv
            hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > 0)
            window = best[offset:offset + len(r)]
            window[:] = np.minimum(window, np.where(hit, z, np.inf).min(axis=1))
    result[np.isfinite(best)] = best[np.isfinite(best)]
    return result


def _numbers(values):
    return [float(v) if np.isfinite(v) and v > 0 else None for v in values]


def measure(depth_m, intrinsics, hand_mask, object_mask, hand_mesh, object_mesh, *,
            edge_pixels=1):
    """Return raw samples for comparisons on exactly the same original pixels."""
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2 or np.shape(hand_mask) != depth.shape or np.shape(object_mask) != depth.shape:
        raise ValueError('Depth and surface masks must share the original RGB grid')
    groups = sample_interiors(hand_mask, object_mask, edge_pixels=edge_pixels)
    result = {}
    meshes = hand_mesh, object_mesh
    for index, ((pixels, interior), name) in enumerate(zip(groups, ('hand', 'object'), strict=True)):
        observed = depth[pixels[:, 1], pixels[:, 0]]
        predicted = surface_z(meshes[index], intrinsics, pixels)
        competing = surface_z(meshes[1-index], intrinsics, pixels)
        occluded = np.isfinite(predicted) & np.isfinite(competing) & (competing < predicted - 1e-6)
        predicted[occluded] = np.nan
        result[name] = dict(interior_pixels=interior, pixels=pixels.tolist(),
                            observed_z_m=_numbers(observed), estimate_z_m=_numbers(predicted),
                            competing_surface_in_front=int(occluded.sum()))
    return result


def summarize(samples, *, minimum_samples=5):
    """Report coverage, signed gaps, robust patch spread and residuals."""
    surfaces = {}
    for name, row in samples.items():
        source = np.asarray(row['observed_z_m'], dtype=float)
        predicted = np.asarray(row['estimate_z_m'], dtype=float)
        valid = np.isfinite(source)
        both = valid & np.isfinite(predicted)
        residual = predicted[both] - source[both]
        surfaces[name] = dict(interior_pixels=row['interior_pixels'], sampled=len(source),
            observed=int(valid.sum()), matched=int(both.sum()),
            competing_surface_in_front=row['competing_surface_in_front'],
            observed_q10_q50_q90_m=np.quantile(source[valid], [.1, .5, .9]).tolist() if valid.any() else None,
            matched_observed_z_m=float(np.median(source[both])) if len(residual) >= minimum_samples else None,
            matched_estimate_z_m=float(np.median(predicted[both])) if len(residual) >= minimum_samples else None,
            median_signed_residual_m=float(np.median(residual)) if len(residual) >= minimum_samples else None,
            p90_abs_residual_m=float(np.quantile(abs(residual), .9)) if len(residual) >= minimum_samples else None)
    hand, body = surfaces['hand'], surfaces['object']

    def gap(a, b):
        return a - b if a is not None and b is not None else None

    observed = [s['observed_q10_q50_q90_m'][1] if s['observed'] >= minimum_samples else None
                for s in (hand, body)]
    observed_gap = gap(*observed)
    observed_matched = gap(hand['matched_observed_z_m'], body['matched_observed_z_m'])
    estimated_matched = gap(hand['matched_estimate_z_m'], body['matched_estimate_z_m'])
    return dict(surfaces=surfaces, observed_gap_m=observed_gap,
                matched_observed_gap_m=observed_matched, matched_estimate_gap_m=estimated_matched,
                signed_gap_residual_m=gap(estimated_matched, observed_matched),
                state='measured' if estimated_matched is not None else 'inconclusive')


def compare(before, after):
    """Recompute both versions on common valid rays; preserve all coverage counters."""
    reviews = [{}, {}]
    source_reviews = [{}, {}]
    common_counts = {}
    common_source = {}
    reference_changed = False
    for name in ('hand', 'object'):
        rows = before[name], after[name]
        if rows[0]['pixels'] != rows[1]['pixels']:
            raise ValueError('Use identical source regions and sampled pixel coordinates')
        shared = [i for i, values in enumerate(zip(*(row['observed_z_m'] for row in rows), strict=True))
                  if None not in values]
        common = [i for i in shared if all(row['estimate_z_m'][i] is not None for row in rows)]
        common_source[name] = len(shared)
        common_counts[name] = len(common)
        for out, row in zip(reviews, rows, strict=True):
            out[name] = dict(row, **{key: [row[key][i] for i in common]
                                     for key in ('observed_z_m', 'estimate_z_m', 'pixels')})
        for out, row in zip(source_reviews, rows, strict=True):
            out[name] = dict(row, observed_z_m=[row['observed_z_m'][i] for i in shared],
                             estimate_z_m=[None]*len(shared))
        reference_changed |= source_reviews[0][name]['observed_z_m'] != source_reviews[1][name]['observed_z_m']
    return dict(before=summarize(reviews[0]), after=summarize(reviews[1]),
                source_gap_before_m=summarize(source_reviews[0])['observed_gap_m'],
                source_gap_after_m=summarize(source_reviews[1])['observed_gap_m'],
                original_coverage_before=summarize(before)['surfaces'],
                original_coverage_after=summarize(after)['surfaces'],
                common_samples=common_counts, common_source_samples=common_source,
                observed_depth_changed=reference_changed)
