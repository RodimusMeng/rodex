"""Metric surface comparison on a registered geometry and source clock."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from agent_retarget.common import digest
from agent_retarget.evaluation import quaternion_matrix

METRIC_NAMES = ('f_5', 'f_10', 'cd_x100')
SURFACE_SAMPLES = 1024
CONTRACT = dict(f_5_threshold=.05, f_10_threshold=.10, f_score_range=[0, 100], f_score_units='percent',
                normalization='same reference mesh bounding box diagonal for both surfaces',
                cd='100 times the mean of both directional mean squared normalized Euclidean distances',
                cd_display_unit='10^-2', cd_mm='diagnostic: mean of both directional mean Euclidean distances in mm',
                alignment='registered world frame and source clock; no alignment to the answer',
                sampling='area weighted, with fixed seed 0',
                convention='RUA implementation of the published thresholds and display scale',
                external_protocol_equivalence='unverified')


def _distances(forward, backward, distance_scale_m):
    if not np.isfinite(distance_scale_m) or distance_scale_m <= 0:
        raise ValueError('A nondegenerate reference surface scale in metres is required')
    result = {}
    result['cd_mm'] = 500 * (np.mean(forward, axis=-1) + np.mean(backward, axis=-1))
    forward, backward = forward / distance_scale_m, backward / distance_scale_m
    for name, tolerance in zip(METRIC_NAMES[:2], (CONTRACT['f_5_threshold'], CONTRACT['f_10_threshold'])):
        precision, recall = np.mean(forward <= tolerance, axis=-1), np.mean(backward <= tolerance, axis=-1)
        result[name] = np.divide(200 * precision * recall, precision + recall,
                                 out=np.zeros_like(precision), where=(precision + recall) > 0)
    result['cd_x100'] = 50 * (np.mean(forward**2, axis=-1) + np.mean(backward**2, axis=-1))
    return result


def _points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Use finite, nonempty Nx3 surface samples in metres')
    return points


def compare_surfaces(candidate, reference, *, distance_scale_m=None):
    """Compare two registered point sets, including independently reconstructed geometry."""
    candidate, reference = _points(candidate), _points(reference)
    if distance_scale_m is None:
        distance_scale_m = np.linalg.norm(np.ptp(reference, axis=0))
    scores = _distances(cKDTree(reference).query(candidate)[0], cKDTree(candidate).query(reference)[0],
                        distance_scale_m)
    return {name: float(value) for name, value in scores.items()}


def pose_track_metrics(points, candidate, reference, *, distance_scale_m=None):
    """Compare one immutable asset at candidate and reference SE(3) poses per time."""
    points = _points(points)
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    if (candidate.shape != reference.shape or candidate.ndim != 2 or candidate.shape[1] != 7
            or not len(candidate) or not np.isfinite(candidate).all() or not np.isfinite(reference).all()
            or not all(np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)
                       for poses in (candidate, reference))):
        raise ValueError('Use matching finite XYZ + unit WXYZ poses on the same clock')
    actual_rotation = quaternion_matrix(candidate[:, 3:])
    target_rotation = quaternion_matrix(reference[:, 3:])
    delta = candidate[:, :3] - reference[:, :3]
    target_from_actual = np.swapaxes(target_rotation, 1, 2) @ actual_rotation
    target_offset = np.einsum('tji,tj->ti', target_rotation, delta)
    actual_offset = np.einsum('tji,tj->ti', actual_rotation, -delta)
    tree = cKDTree(points)
    # A single object-frame index serves every frame in both directions.
    forward, backward = [], []
    for rotation, translation, inverse_translation in zip(target_from_actual, target_offset, actual_offset):
        forward.append(tree.query(points @ rotation.T + translation)[0])
        backward.append(tree.query(points @ rotation + inverse_translation)[0])
    if distance_scale_m is None:
        distance_scale_m = np.linalg.norm(np.ptp(points, axis=0))
    return _distances(np.asarray(forward), np.asarray(backward), distance_scale_m)


@lru_cache(maxsize=32)
def _sample(path, signature):
    import trimesh

    if digest(path) != signature:
        raise ValueError(f'Object mesh changed at {path}. Restore the bound asset before scoring.')
    mesh = trimesh.load(path, force='mesh')
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError(f'No sampleable object surface in {path}')
    points, _ = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES, seed=0)
    return points, float(np.linalg.norm(mesh.extents))


def tracking_metrics(model, bindings, qpos, reference_poses, source_clock, objects, reference_kind):
    """Score actual solver endpoints on the canonical object channel, by instance."""
    from agent_retarget.scene_init.bindings import component_poses

    if not bindings or not objects or reference_poses is None:
        return None
    clock = np.asarray(source_clock)
    actual = component_poses(model, qpos, bindings)
    if (clock.shape != (len(actual),) or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0) or actual.shape != reference_poses.shape):
        raise ValueError('Object surface scoring requires matching explicit source times and target poses')
    result = dict(contract=CONTRACT, geometry='shared bound metric asset, posed on both trajectories',
                  reference_kind=reference_kind, sampling_count=SURFACE_SAMPLES,
                  source_time_s=clock.tolist(), tracked={}, unavailable={})
    for i, row in enumerate(bindings):
        name = row['object_id']
        asset = objects.get(name) if isinstance(objects, dict) else None
        if not asset or not asset.get('source_mesh') or not asset.get('source_sha256'):
            result['unavailable'][name] = 'No bound source surface for this tracked instance'
            continue
        path, signature = Path(asset['source_mesh']), asset['source_sha256']
        if not path.is_absolute() or not path.is_file() or digest(path) != signature:
            raise ValueError(f'{name}: reopen the current metric source mesh before measuring its motion')
        points, distance_scale_m = _sample(path, signature)
        scores = pose_track_metrics(points, actual[:, i], reference_poses[:, i], distance_scale_m=distance_scale_m)
        reference_sha = sha256(np.ascontiguousarray(np.c_[clock, reference_poses[:, i]], dtype='<f8').tobytes())
        result['tracked'][name] = dict(mesh_sha256=signature, target_sha256=reference_sha.hexdigest(),
                                      distance_scale_m=distance_scale_m,
                                      **{key: values.tolist() for key, values in scores.items()})
    return result


def window_scores(report, object_id, interval):
    """Summarize a semantic window, including terminal and worst CD timestamps."""
    if report is None or object_id not in report['tracked']:
        return None
    clock = np.asarray(report['source_time_s'])
    indices = np.flatnonzero((clock >= interval[0] - 1e-8) & (clock <= interval[1] + 1e-8))
    if not len(indices):
        return None
    row = report['tracked'][object_id]
    values = {key: np.asarray(row[key])[indices] for key in (*METRIC_NAMES, 'cd_mm')}
    worst = int(np.argmax(values['cd_x100']))
    return dict(object_id=object_id, mesh_sha256=row['mesh_sha256'], target_sha256=row['target_sha256'], reference_kind=report['reference_kind'],
                distance_scale_m=row['distance_scale_m'],
                samples=len(indices), source_interval_s=list(interval),
                mean={key: float(series.mean()) for key, series in values.items()},
                terminal=dict(source_time_s=float(clock[indices[-1]]),
                              **{key: float(series[-1]) for key, series in values.items()}),
                worst_cd=dict(source_time_s=float(clock[indices[worst]]),
                              cd_x100=float(values['cd_x100'][worst]), cd_mm=float(values['cd_mm'][worst])))
