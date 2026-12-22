"""Complete observed support faces with explicit, agent-proposed hidden planes.

SciPy HiGHS finds a strict interior; Qhull intersects the halfspaces. Neither
operation infers hidden geometry. That hypothesis belongs to the observing RUA.
Measured faces stay fixed, separate solids preserve gaps, and the original full
Depth check remains authoritative. This module never reads task trajectories.
"""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, ConvexHull

from .rgbd_contract import load_manifest, read_frame, relative_file
from .scene_geometry import validate_scene
from .scene_surfaces import ray_convex_depth
from .visual_evidence import digest, write


def intersect_planes(planes):
    """Bounded, nonempty convex solid; no artificial enclosing box or jitter."""
    a = np.asarray(planes, dtype=float)
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 4 or not np.isfinite(a).all():
        raise ValueError('At least four finite oriented planes are required')
    lengths = np.linalg.norm(a[:, :3], axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError('A plane needs a nonzero normal')
    a = a / lengths[:, None]
    # SciPy's documented Chebyshev-center construction, with unbounded XYZ.
    center = linprog([0., 0., 0., -1.],
        A_ub=np.c_[a[:, :3], np.ones(len(a))], b_ub=-a[:, 3],
        bounds=[(None, None)] * 3 + [(0, None)], method='highs')
    if not center.success or center.x[3] <= 1e-9:
        raise ValueError('Planes have no strictly interior solid')
    for direction in np.r_[np.eye(3), -np.eye(3)]:
        bound = linprog(direction, A_ub=a[:, :3], b_ub=-a[:, 3],
                        bounds=[(None, None)] * 3, method='highs')
        if not bound.success:
            raise ValueError('Missing closing boundary: solid is unbounded')
    vertices = HalfspaceIntersection(a, center.x[:3]).intersections
    if not np.isfinite(vertices).all() or ConvexHull(vertices).volume <= 0:
        raise ValueError('Degenerate completed solid')
    return vertices, a


def complete_surfaces(scene_path, solids, output):
    """Keep measured planes fixed; close their unseen extent using attributed planes."""
    scene_path, output = Path(scene_path).resolve(), Path(output).resolve()
    parent = validate_scene(scene_path, require_consistent=False)
    if parent.get('geometry_family') != 'measured_planar_patches':
        raise ValueError('Completion requires measured faces, not a previous completion')
    if not 1 <= len(solids) <= 4:
        raise ValueError('One to four explicit convex components are supported')
    source_paths = [Path(p) for p in parent['input_sha256']
                    if json.loads(Path(p).read_text()).get('schema_version') == 'dex-rgbd-input-v1']
    manifest = source_paths[0]
    m = load_manifest(manifest)
    patches = {p['component_id']: p for p in parent['supports']}
    components = []
    for index, request in enumerate(solids):
        selected = request['measured_faces']
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= patches.keys():
            raise ValueError('Select distinct measured face IDs from the source scene')
        if request['surface_face'] not in selected or not request['evidence'].strip():
            raise ValueError('An observed surface and visual completion evidence are required')
        planes, records = [], []
        for name in selected:
            patch = patches[name]
            n = np.asarray(patch['normal_camera'], dtype=float)
            n /= np.linalg.norm(n)
            point = np.mean(patch['vertices_camera_m'], axis=0)
            planes.append(np.r_[n, -n @ point])
            records.append(dict(kind='measured_plane', patch_id=name))
        for plane in request['hidden_planes']:
            n, point = np.asarray(plane['outward_normal_camera'], dtype=float), np.asarray(plane['point_camera_m'], dtype=float)
            if (n.shape != (3,) or point.shape != (3,) or not np.isfinite([n, point]).all()
                    or np.linalg.norm(n) < 1e-12 or not plane['evidence'].strip()):
                raise ValueError('A hidden plane needs metric geometry and a visual rationale')
            n /= np.linalg.norm(n)
            planes.append(np.r_[n, -n @ point])
            records.append(dict(kind='inferred_plane', **plane))
        vertices, equations = intersect_planes(planes)
        # Completion cannot erase the observed patch to obtain a convenient fit.
        for name in selected:
            points = np.asarray(patches[name]['vertices_camera_m'])
            if np.max(points @ equations[:, :3].T + equations[:, 3]) > .008:
                raise ValueError('Completed solid excludes measured face evidence beyond the original 8 mm bound')
        surface = patches[request['surface_face']]
        components.append(dict(component_id=f'support_{index}',
            vertices_camera_m=surface['vertices_camera_m'], normal_camera=surface['normal_camera'],
            solid_vertices_camera_m=vertices.tolist(), halfspaces_camera=equations.tolist(),
            scene_role='completed_static_support_hypothesis', load_bearing_top_established=False,
            measured_geometry='Unchanged planes fitted to registered sensor depth',
            hidden_geometry='Explicit inferred closing planes; not measured dimensions',
            boundary_provenance=records, evidence=request['evidence']))

    # The same complete-frame sampling, 8 mm tolerance and original measured
    # inlier allowance as scene_surfaces. Do not tune these using simulation.
    h, w = m['camera']['height'], m['camera']['width']
    yy, xx = np.mgrid[:h:4, :w:4]
    rows, positive, leaves = [], [], []
    previous_K=None
    for i, frame in enumerate(m['frames']):
        K=intrinsics_at(m,i)
        if previous_K is None or not np.array_equal(K,previous_K):
            rays=np.linalg.solve(K,np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)])).T
            entries = []
            for component in components:
                depth, hit = ray_convex_depth(rays, component['solid_vertices_camera_m'])
                entries.append(np.where(hit, depth, np.inf))
            entry = np.min(entries, axis=0)
            previous_K=K.copy()
        _, depth = read_frame(manifest, m, i)
        measured = depth[::4, ::4].ravel()
        valid = np.isfinite(entry) & np.isfinite(measured) & (measured > 0)
        delta = np.maximum(measured[valid] - entry[valid], 0)
        positive.extend(delta.tolist())
        rows.append(dict(frame_index=i, source_time_s=frame['source_time_s'], rays=int(valid.sum()),
            free_space_conflicts=int(np.count_nonzero(delta > .008)),
            p95_positive_error_m=float(np.quantile(delta, .95)) if len(delta) else None))
        leaves.append(dict(rgb_sha256=digest(relative_file(manifest.parent, frame['rgb'])),
                           depth_sha256=digest(relative_file(manifest.parent, frame['depth']))))
    if not positive:
        raise ValueError('No measured source depth rays intersect the completed solid')
    check = json.loads((scene_path.parent / 'DEPTH_CHECK.json').read_text())
    total = sum(r['rays'] for r in rows)
    conflicts = sum(r['free_space_conflicts'] for r in rows)
    p95 = float(np.quantile(positive, .95))
    consistent = bool(p95 <= .008 and check['top_edge_p95_error_m'] <= .008
                      and conflicts / total <= check['allowed_outlier_fraction'])
    output.mkdir(parents=True, exist_ok=False)
    scene = dict(parent, geometry_family='completed_convex_components', supports=components,
        state='proposed' if consistent else 'inconsistent', hidden_completion_used=True,
        input_sha256=dict(parent['input_sha256'], **{str(scene_path): digest(scene_path)}))
    write(output / 'SCENE.json', scene)
    write(output / 'DEPTH_CHECK.json', dict(check, scene_sha256=digest(output / 'SCENE.json'),
        sensor_consistent=consistent, checked_rays=total, conflicting_rays=conflicts,
        conflict_fraction=conflicts / total, p95_positive_error_m=p95,
        all_frame_checks=rows, source_leaf_hashes=leaves, physical_feasibility_established=False))
    write(output / 'REQUEST.json', dict(source_scene_sha256=digest(scene_path), solids=solids))
    overlays = []
    for row in json.loads((scene_path.parent / 'OVERLAYS.json').read_text()):
        index = row['frame_index']
        rgb, _ = read_frame(manifest, m, index)
        K=intrinsics_at(m,index)
        image = Image.fromarray(rgb); draw = ImageDraw.Draw(image)
        for component in components:
            vertices = np.asarray(component['solid_vertices_camera_m'])
            projected = vertices @ K.T
            uv = projected[:, :2] / projected[:, 2, None]
            for triangle in ConvexHull(vertices).simplices:
                if np.all(projected[triangle, 2] > 0):
                    draw.line([tuple(p) for p in uv[np.r_[triangle, triangle[:1]]]], fill=(255, 180, 20), width=2)
        draw.text((8, 8), 'Completed support: measured faces + inferred hidden extent; NOT GT', fill='white')
        path = output / f'overlay_{index:06d}.jpg'; image.save(path, quality=93)
        overlays.append(dict(frame_index=index, path=path.name, sha256=digest(path)))
    write(output / 'OVERLAYS.json', overlays)
    return dict(sensor_consistent=consistent, components=len(components), checked_frames=len(rows),
        conflict_fraction=conflicts / total, allowed_outlier_fraction=check['allowed_outlier_fraction'],
        p95_positive_error_m=p95, hidden_completion_used=True, physical_reference_complete=False)
