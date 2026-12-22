"""Verify finite scene supports from synchronized calibrated image pairs."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from agent_retarget.common import digest, dump
from .moving_camera import relative_camera_poses
from .visual_support import CHECK, SCHEMA, passes


def _points(poses, inverse_k, views, samples):
    out = []
    for row in samples:
        frame = row['frame_index']
        view = views[frame]
        pixels = np.asarray([row['rgb_xy'], row['stereo_xy']], dtype=float)
        if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
            raise ValueError('Stereo support needs two finite, observed image points')
        if np.any(pixels < 0) or np.any(pixels >= view['size_px']):
            raise ValueError('Stereo support observation falls outside a calibrated image')
        rays = np.c_[pixels, np.ones(2)] @ inverse_k.T
        separation = np.asarray(view['side_center_rgb_m'], dtype=float)
        depths, _, rank, _ = np.linalg.lstsq(np.c_[rays[0], -rays[1]], separation, rcond=None)
        p, q = rays[0]*depths[0], separation+rays[1]*depths[1]
        if rank != 2 or min(depths) <= 0 or np.linalg.norm(p-q) > .005:
            raise ValueError('Stereo support observations disagree in range or epipolar geometry')
        center = (p+q)/2
        transform = poses[frame]
        out.append(transform[:3, :3] @ center + transform[:3, 3])
    return np.asarray(out)


def solve(source, recipe):
    """Keep an entire source frame out of each per-support verification."""
    manifest = json.loads(Path(source).read_text())
    source_frames = manifest['frames']
    poses = relative_camera_poses(recipe['camera_trajectory'], source, source_frames)
    inverse_k = np.linalg.inv(recipe['virtual_intrinsics'])
    up = np.asarray(recipe['up_first_camera'], dtype=float)
    if not np.isfinite(up).all() or abs(np.linalg.norm(up)-1) > .001:
        raise ValueError('Stereo support requires an attributed unit gravity direction')
    views = {}
    for pair in recipe['image_pairs']:
        frame = pair['frame_index']
        if (type(frame) is not int or not 0 <= frame < len(poses) or frame in views
                or pair['source_time_s'] != source_frames[frame]['source_time_s']
                or abs(pair['timestamp_difference_s']) > .02
                or np.linalg.norm(pair['side_center_rgb_m']) < .02):
            raise ValueError('Stereo pairs must bind unique source frames and a synchronized calibrated baseline')
        for label in ('rgb', 'stereo'):
            image = pair[label]
            if digest(image['path']) != image['sha256']:
                raise ValueError('A calibrated stereo image changed after evidence selection')
        views[frame] = pair
    supports, checks = [], []
    for part in recipe['supports']:
        samples = part['samples']
        frames = np.asarray([row['frame_index'] for row in samples])
        if len(set(frames)) < 2:
            raise ValueError('Each support requires at least two independent observation frames')
        points = _points(poses, inverse_k, views, samples)
        levels = points @ up
        heldout = []
        for frame in sorted(set(frames)):
            observed = levels[frames == frame]
            fit = levels[frames != frame]
            errors = abs(observed - np.median(fit))
            heldout.append(dict(frame_index=int(frame), independent_points=len(observed),
                                holdout_p75_m=float(np.quantile(errors, .75))))
        level = float(np.median(levels))
        outline = []
        for row in part['outline']:
            frame = row['frame_index']
            pixels = np.asarray(row['polygon_xy'], dtype=float)
            size = views[frame]['size_px']
            if (pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 3
                    or not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels >= size)):
                raise ValueError('Provide the visible support outline in calibrated RGB pixels')
            camera = poses[frame]
            center = camera[:3, 3]
            rays = np.c_[pixels, np.ones(len(pixels))] @ inverse_k.T @ camera[:3, :3].T
            vertical = rays @ up
            if np.any(abs(vertical) < .02):
                raise ValueError('A support outline is too close to the plane horizon')
            depths = (level - center @ up) / vertical
            if np.any(depths <= 0):
                raise ValueError('A support outline must project in front of its source camera')
            outline.extend(center + depths[:, None]*rays)
        outline = np.asarray(outline)
        axes = np.linalg.svd(up[None], full_matrices=True)[2][1:]
        hull = outline[ConvexHull(outline @ axes.T).vertices]
        supports.append(dict(component_id=part['component_id'], vertices_camera_m=hull.tolist(),
            normal_camera=up.tolist(), scene_role='finite_calibrated_rgb_support_hypothesis',
            load_bearing_top_established=False, evidence=part['description']))
        checks.append(dict(fit_points=len(points), fit_inlier_fraction=float(np.mean(abs(levels-level) <= .012)),
            independent_points=min(item['independent_points'] for item in heldout),
            holdout_p75_m=max(item['holdout_p75_m'] for item in heldout), heldout_frames=heldout))
    world = np.eye(4)
    horizontal = np.eye(3)[int(np.argmin(abs(up)))]
    horizontal -= (horizontal @ up)*up
    horizontal /= np.linalg.norm(horizontal)
    world[:3, :3] = np.stack((horizontal, np.cross(up, horizontal), up))
    world[:3, 3] = -world[:3, :3] @ np.mean(supports[0]['vertices_camera_m'], axis=0)
    return supports, checks, world.tolist()


def build(source, metric, recipe_path, output):
    source, metric, recipe_path, output = map(lambda value: Path(value).resolve(),
                                              (source, metric, recipe_path, output))
    recipe = json.loads(recipe_path.read_text())
    supports, checks, world = solve(source, recipe)
    frames = json.loads(source.read_text())['frames']
    consistent = passes(checks)
    evidence = dict(path=str(recipe_path), sha256=digest(recipe_path))
    camera = recipe['camera_trajectory']
    scene = dict(schema=SCHEMA, state='proposed' if consistent else 'inconsistent', supports=supports,
        T_world_camera_estimated=world, settings=dict(surface_thickness_m=.01),
        input_sha256={str(path): digest(path) for path in (source, metric, recipe_path)},
        source_frames=len(frames), source_duration_s=frames[-1]['source_time_s'],
        camera_trajectory=camera, camera_source_manifest=str(source),
        object_trajectory_used=False, ground_truth_loaded=False, simulation_result_used=False,
        physical_admission=False, geometry_is_estimated=True, hidden_completion_used=False,
        world_gravity_authority=recipe['gravity_authority'],
        geometry_input_sources=dict(support='synchronized_calibrated_images', depth_used_for_support_fit=False))
    output.mkdir(parents=True)
    scene_path = output/'SCENE.json'
    dump(scene_path, scene)
    check = dict(scene_sha256=digest(scene_path), visual_consistent=consistent,
                 source_frames=len(frames), patch_checks=checks, calibrated_stereo_evidence=evidence)
    dump(output/CHECK, check)
    return check
