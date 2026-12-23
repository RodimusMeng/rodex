"""Agent-selected measured planar patches, without a prescribed support shape.

Reuse the existing metric plane estimator and SciPy's convex hull. Surface
orientation is measured, not classified as a table/wall by a task rule. The
existing collider thickness and full-source depth tolerances are unchanged.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from .rgbd_contract import intrinsics_at, geometry_sources
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from .rgbd_contract import load_manifest, read_frame, relative_file
from .support_factors import fit_plane, region_depth_points
from .visual_evidence import digest, write


def ray_convex_depth(rays, vertices):
    equations = ConvexHull(vertices).equations
    direction = np.asarray(rays) @ equations[:, :3].T
    offset = equations[:, 3]
    parallel = np.abs(direction) < 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        crossing = -offset / direction
    near = np.max(np.where(direction < -1e-12, crossing, -np.inf), axis=1)
    far = np.min(np.where(direction > 1e-12, crossing, np.inf), axis=1)
    entry = np.maximum(near, 0.)
    outside = np.any(parallel & (offset > 0), axis=1)
    return entry, (~outside) & (far >= entry) & (entry > 0) & np.isfinite(entry)


def _first_camera_up(inherited_scene, manifest, gravity, camera_trajectory, source_manifest, g):
    """Admit the verified first-camera up already used by a published RGB support scene."""
    path=Path(inherited_scene).resolve()
    scene=json.loads(path.read_text())
    sources=scene['input_sha256']
    source=Path(source_manifest).resolve()
    required=(manifest,gravity,source,Path(camera_trajectory['path']).resolve(),
              Path(camera_trajectory['receipt']).resolve())
    if (scene.get('world_gravity_frame') != 'source gravity direction'
            or scene.get('camera_trajectory') != camera_trajectory
            or Path(scene['camera_source_manifest']).resolve() != source
            or any(sources.get(str(p)) != digest(p) for p in required)):
        raise ValueError('The inherited first-camera gravity needs its original metric, RGB and camera bindings')
    up=np.asarray(g['direction_camera'],dtype=float)
    if not np.allclose(np.asarray(scene['T_world_camera_estimated'])[2,:3],up,atol=1e-8,rtol=0):
        raise ValueError('The same-camera gravity must agree with the retained scene transform')
    return up,path


def fit_surfaces(manifest, gravity, patches, output, *, camera_trajectory=None, source_manifest=None,
                 inherited_scene=None):
    manifest, gravity, output = map(lambda p: Path(p).resolve(), (manifest, gravity, output))
    m = load_manifest(manifest)
    from .gravity_evidence import load as load_gravity
    g = load_gravity(gravity,manifest)
    poses = None
    up_receipt = None
    if camera_trajectory:
        from .monocular_geometry import assert_same_rgb
        from .moving_camera import relative_camera_poses, to_first_camera

        assert_same_rgb(source_manifest,manifest)
        poses=relative_camera_poses(camera_trajectory,source_manifest,m['frames'])
        rows=g.get('per_frame',[])
        if rows:
            up=np.mean([poses[row['frame_index'],:3,:3]@row['direction_camera'] for row in rows],axis=0)
        elif inherited_scene:
            up,up_receipt=_first_camera_up(inherited_scene,manifest,gravity,camera_trajectory,source_manifest,g)
        else:
            raise ValueError('Moving-camera support needs attributed frame-indexed gravity')
    else:
        up=np.asarray(g['direction_camera'])
    if not patches:
        raise ValueError('At least one observed planar patch is required')
    output.mkdir(parents=True, exist_ok=False)
    w, h = m['camera']['width'], m['camera']['height']
    yy, xx = np.mgrid[:h:4, :w:4]
    supports, measurements, counts, fit_errors, source_indices = [], {}, [], [], set()
    for index, patch in enumerate(patches):
        samples = []
        for region in patch['regions']:
            points=region_depth_points(manifest, m, region)
            frame_index=region['frame_index']
            samples.append(to_first_camera(points,poses[frame_index]) if poses is not None else points)
            source_indices.add(frame_index)
        if not samples or sum(len(x) for x in samples) < 60:
            count = sum(len(x) for x in samples)
            raise ValueError(f'Patch {index}: {count} valid measured pixels; at least 60 required')
        xyz = np.concatenate(samples)
        fit = fit_plane(xyz)
        points, normal = fit['points'], fit['normal']
        center = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - center, full_matrices=False)
        xy = (points - center) @ axes[:2].T
        hull = ConvexHull(xy)
        polygon = xy[hull.vertices] @ axes[:2] + center
        # Projection onto the fitted plane; no extrapolation beyond the
        # measured inlier hull. The back face is only the existing 1 cm skin.
        polygon -= (polygon @ normal + fit['offset'])[:, None] * normal
        solid = np.r_[polygon, polygon - .01 * normal]
        supports.append(dict(component_id=f'support_{index}', vertices_camera_m=polygon.tolist(),
            solid_vertices_camera_m=solid.tolist(), normal_camera=normal.tolist(),
            scene_role='observed_static_boundary', load_bearing_top_established=False,
            measured_geometry='Convex hull of agent-selected metric planar inliers',
            interpolation_assumption='Convex planar interior; holes and occluded gaps are not directly observed',
            hidden_geometry='Existing one-centimetre collider thickness, no inferred rear extent',
            evidence=patch['evidence'], inlier_fraction=fit['inlier_fraction'],
            p95_fit_error_m=fit['p95_fit_error_m']))
        measurements[f'patch_{index}_points_camera_m'] = xyz
        counts.append((len(xyz), len(points)))
        fit_errors.append(fit['p95_fit_error_m'])
    rows, positive, leaves = [], [], []
    previous_K=None
    for i, frame in enumerate(m['frames']):
        K=intrinsics_at(m,i)
        if poses is not None or previous_K is None or not np.array_equal(K,previous_K):
            rays=np.linalg.solve(K,np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)])).T
            entries = []
            for component in supports:
                vertices=component['solid_vertices_camera_m']
                if poses is not None:
                    vertices=to_first_camera(vertices,np.linalg.inv(poses[i]))
                depth, hit = ray_convex_depth(rays, vertices)
                entries.append(np.where(hit, depth, np.inf))
            entry = np.min(entries, axis=0)
            hits = np.isfinite(entry)
            previous_K=K.copy()
        _, depth = read_frame(manifest, m, i)
        measured = depth[::4, ::4].ravel()
        valid = hits & np.isfinite(measured) & (measured > 0)
        delta = np.maximum(measured[valid] - entry[valid], 0)
        rows.append(dict(frame_index=i, source_time_s=frame['source_time_s'], rays=int(valid.sum()),
            free_space_conflicts=int(np.count_nonzero(delta > .008)),
            p95_positive_error_m=float(np.quantile(delta, .95)) if len(delta) else None))
        positive.extend(delta.tolist())
        leaves.append(dict(rgb_sha256=digest(relative_file(manifest.parent, frame['rgb'])),
                           depth_sha256=digest(relative_file(manifest.parent, frame['depth']))))
    if not positive:
        raise ValueError('Candidate has no measured depth comparisons')
    total = sum(r['rays'] for r in rows)
    conflicts = sum(r['free_space_conflicts'] for r in rows)
    allowance = 1 - sum(n for _, n in counts) / sum(n for n, _ in counts)
    p95, fit_error = float(np.quantile(positive, .95)), max(fit_errors)
    consistent = bool(p95 <= .008 and fit_error <= .008 and conflicts / total <= allowance)
    up = up / np.linalg.norm(up)
    x = np.eye(3)[int(np.argmin(np.abs(up)))]; x -= up * (x @ up); x /= np.linalg.norm(x)
    rotation = np.stack([x, np.cross(up, x), up])
    world = np.eye(4); world[:3, :3] = rotation
    world[:3, 3] = -rotation @ np.mean(supports[0]['vertices_camera_m'], axis=0)
    scene = dict(schema='dex-observation-scene-v3', geometry_family='measured_planar_patches',
        state='proposed' if consistent else 'inconsistent', supports=supports,
        T_world_camera_estimated=world.tolist(), settings=dict(surface_thickness_m=.01),
        input_sha256={str(manifest): digest(manifest), str(gravity): digest(gravity)},
        source_frames=len(rows), source_duration_s=m['frames'][-1]['source_time_s'],
        object_trajectory_used=False, ground_truth_loaded=False, simulation_result_used=False,
        physical_admission=False, geometry_is_estimated=True, hidden_completion_used=False,
        geometry_input_sources=geometry_sources(m),
        world_gravity_authority=g.get('authority','Independent RGB GeoCalib; no robot extrinsic calibration'))
    if poses is not None:
        scene.update(camera_trajectory=camera_trajectory,camera_source_manifest=str(source_manifest))
        for filename in (source_manifest,camera_trajectory['path'],camera_trajectory['receipt']):
            path=Path(filename).resolve()
            scene['input_sha256'][str(path)]=digest(path)
    if up_receipt is not None:
        scene['input_sha256'][str(up_receipt)]=digest(up_receipt)
        scene['world_gravity_frame']='source gravity direction'
    write(output / 'SCENE.json', scene)
    write(output / 'DEPTH_CHECK.json', dict(schema='dex-scene-depth-check-v3', scene_sha256=digest(output/'SCENE.json'),
        sensor_consistent=consistent, source_frames=len(rows), checked_rays=total, conflicting_rays=conflicts,
        conflict_fraction=conflicts/total, p95_positive_error_m=p95, depth_tolerance_m=.008,
        allowed_outlier_fraction=allowance, face_inlier_fraction=1-allowance,
        top_edge_p95_error_m=fit_error, fit_statistic='Measured plane fit; no imposed top edge',
        all_frame_checks=rows, source_leaf_hashes=leaves, physical_feasibility_established=False,
        geometry_input_sources=geometry_sources(m)))
    write(output/'REQUEST.json', dict(patches=patches))
    atomic_npz(np.savez_compressed, output/'MEASURED_FACTORS.npz', **measurements)
    overlays = []
    for index in sorted(source_indices):
        rgb, _ = read_frame(manifest, m, index)
        K=intrinsics_at(m,index)
        image = Image.fromarray(rgb); draw = ImageDraw.Draw(image)
        for component in supports:
            vertices = np.asarray(component['vertices_camera_m'])
            if poses is not None:
                vertices=to_first_camera(vertices,np.linalg.inv(poses[index]))
                if np.any(vertices[:,2]<=0):
                    continue
            vertices=vertices@K.T
            pixels = vertices[:, :2] / vertices[:, 2, None]
            draw.line([tuple(p) for p in np.r_[pixels, pixels[:1]]], fill=(255, 180, 20), width=2)
        draw.text((8, 8), 'Fitted surfaces from '+ '/'.join(geometry_sources(m)['depth_sources'])+' depth; execution unverified', fill='white')
        path = output/f'overlay_{index:06d}.jpg'; image.save(path, quality=93)
        overlays.append(dict(frame_index=index, path=path.name, sha256=digest(path)))
    write(output/'OVERLAYS.json', overlays)
    return dict(sensor_consistent=consistent, components=len(supports), checked_frames=len(rows),
        conflict_fraction=conflicts/total, allowed_outlier_fraction=allowance,
        p95_positive_error_m=p95, plane_fit_p95_error_m=fit_error,
        geometry_family='measured_planar_patches', physical_reference_complete=False)
