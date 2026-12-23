"""Measured admission for the existing metric surface-patch provider.

Both surface directions and sampled source voids use the provider's unchanged
metric error bound. These finite measurements are not a Hausdorff, watertight
material, cavity-function or complete-scene certificate. No motion is consulted.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import time

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from agent_retarget.common import digest, dump
from agent_retarget.retarget.physics_scene import source_surface_query
from .interaction_geometry import source_void_probes, sampled_surface
from .multiview_registration import attach_collision_geometry
from .collision_migration import production_collision_audit


PROTOCOL = 'union_boundary_material_and_profile_void_v3'
LEGACY_VOID_CLEARANCE_M = .001
RAY_ROTATIONS = ((0., 0., 0.), (.7, .3, 1.1), (-.4, .9, .2))


def _valid_surface(mesh):
    if not np.isfinite(mesh.vertices).all():
        raise ValueError('Nonfinite collision audit geometry')
    valid = np.isfinite(mesh.area_faces) & (mesh.area_faces > 1e-14)
    if not valid.any():
        raise ValueError('Collision audit requires a nondegenerate triangle surface')
    # Same discarded zero-area faces as the provider, never rewrite the asset.
    return trimesh.Trimesh(mesh.vertices, mesh.faces[valid], process=False)


def _distances(query, points):
    return np.concatenate([query(block) for block in np.array_split(
        points, max(1, int(np.ceil(len(points) / 1024))))])


def _source_regions(mesh, probes, distance, bound):
    """Three-ray agreement outside source material, beyond the profile bound.

    Closed oriented components use their signed winding contribution: shared
    seams must not turn solid wall points into void by whole-mesh ray parity,
    and an oppositely wound inner shell must remain a cavity. Open scans retain
    the original three-ray heuristic and its explicitly uncertain material sign.
    """
    trusted = np.zeros(len(probes), bool)
    material = np.zeros(len(probes), bool)
    eligible = distance > bound
    if eligible.any():
        closed = bool(mesh.is_watertight and mesh.is_winding_consistent)
        components = mesh.split(only_watertight=False, repair=False) if closed else [mesh]
        outside = np.ones(int(eligible.sum()), bool)
        inside = outside.copy()
        for angles in RAY_ROTATIONS:
            rotation = Rotation.from_euler('xyz', angles).as_matrix()
            winding = np.zeros(len(outside), int)
            for component in components:
                rotated = trimesh.Trimesh(component.vertices @ rotation.T, component.faces, process=False)
                sign = (-1 if component.volume < 0 else 1) if closed else 1
                winding += sign * rotated.contains(probes[eligible] @ rotation.T)
            outside &= winding == 0
            inside &= winding != 0
        trusted[eligible] = outside
        if closed:
            material[eligible] = inside
    return trusted, material


def _trusted_void(mesh, probes, distance, bound):
    return _source_regions(mesh, probes, distance, bound)[0]


def _source_topology(mesh):
    """Weld only exactly duplicate coordinates, never move a source triangle."""
    if mesh.is_watertight and mesh.is_winding_consistent:
        return mesh, False
    vertices, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    welded = trimesh.Trimesh(vertices, inverse[mesh.faces], process=False)
    if not np.array_equal(mesh.triangles, welded.triangles):
        raise ValueError('Exact source topology normalization moved geometry')
    return welded, len(vertices) != len(mesh.vertices)


def _boolean_boundary(parts, subtract=()):
    """Mature Manifold Boolean, with its float64 API in the original frame.

    Use Mesh64 rather than trimesh's float32 wrapper so an asset's coordinate
    magnitude does not silently change the unchanged metric acceptance bound.
    This constructs measurement geometry only, never installed collision parts.
    """
    from manifold3d import Manifold, Mesh64, OpType, Error
    def convert(part):
        value = Manifold(Mesh64(np.ascontiguousarray(part.vertices, dtype=np.float64),
                              np.ascontiguousarray(part.faces, dtype=np.uint64)))
        if value.status() != Error.NoError:
            raise ValueError('Boolean boundary requires valid closed component geometry')
        return value
    value = Manifold.batch_boolean([convert(p) for p in parts], OpType.Add)
    if subtract:
        value = Manifold.batch_boolean([value] + [convert(p) for p in subtract], OpType.Subtract)
    if value.status() != Error.NoError or value.is_empty():
        raise ValueError('Collision Boolean union boundary unavailable')
    result = value.to_mesh64()
    return trimesh.Trimesh(result.vert_properties[:, :3], result.tri_verts, process=False)


def _source_boundary(mesh):
    if not (mesh.is_watertight and mesh.is_winding_consistent):
        return mesh
    positive, negative = [], []
    orientation = -1 if mesh.volume < 0 else 1
    for component in mesh.split(only_watertight=False, repair=False):
        if component.volume * orientation > 0:
            if component.volume < 0:
                component.invert()
            positive.append(component)
        else:
            if component.volume < 0:
                component.invert()
            negative.append(component)
    return _boolean_boundary(positive, negative)


def _occupancy(parts, probes, *, exact_cells=False):
    """Actual convex-component material, rather than a global convex envelope."""
    tree = cKDTree(probes)
    inside = np.zeros(len(probes), bool)
    depth = np.zeros(len(probes))
    for part in parts:
        lo, hi = part.bounds
        indices = np.asarray(tree.query_ball_point((lo + hi) / 2,
                             np.linalg.norm(hi - lo) / 2), int)
        if not len(indices):
            continue
        indices = indices[np.all((probes[indices] >= lo) & (probes[indices] <= hi), axis=1)]
        if not len(indices):
            continue
        if exact_cells:
            # Outward unit face normals of the same positive tetrahedron
            # represent its convex halfspaces without QHull losing a sliver.
            triangles=np.asarray(part.triangles)
            normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            lengths=np.linalg.norm(normals,axis=1)
            if np.any(lengths<=0) or not np.isfinite(lengths).all():
                raise ValueError('An installed cell has a degenerate actual face')
            normals/=lengths[:,None]
            equations=np.c_[normals,-np.einsum('ij,ij->i',normals,triangles[:,0])]
        else:
            equations = ConvexHull(part.vertices).equations
        distances = probes[indices] @ equations[:, :3].T + equations[:, 3]
        inside[indices] |= np.all(distances <= 1e-12, axis=1)
        depth[indices] = np.maximum(depth[indices], np.maximum(0., -distances.max(axis=1)))
    return inside, depth


def exact_tetrahedron(vertices):
    """Build the exact convex envelope of four finite distinct noncoplanar points.

    A numerically thin but positive tetrahedron still has four oriented faces.
    General convex-hull surface cleanup can drop one of those faces in metric
    coordinates. No original or imported coordinate is changed here.
    """
    vertices=np.asarray(vertices,dtype=float)
    if vertices.shape!=(4,3) or not np.isfinite(vertices).all() or len(np.unique(vertices,axis=0))!=4:
        raise ValueError('An exact cell requires four distinct finite vertices')
    determinant=float(np.linalg.det(vertices[1:]-vertices[0]))
    if not np.isfinite(determinant) or determinant==0:
        raise ValueError('An exact cell requires nonzero tetrahedron volume')
    faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=int)
    if determinant<0:
        faces=faces[:,::-1]
    part=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not part.is_watertight or not part.is_winding_consistent:
        raise ValueError('Invalid exact tetrahedron orientation')
    return part


def _actual_convex_component(part):
    """Preserve an already convex boundary; convexify arbitrary OBJ surfaces.

    MuJoCo consumes the convex vertex envelope. A closed convex component
    already represents that envelope; retriangulating it can create different
    floating-point Boolean seams without changing even one input coordinate.
    """
    part, _ = _source_topology(_valid_surface(part))
    hull = trimesh.convex.convex_hull(part.vertices)
    numerical_volume = 64 * np.finfo(float).eps * max(float(part.scale), np.finfo(float).tiny)**3
    if (part.is_watertight and part.is_winding_consistent and part.is_convex
            and abs(float(hull.volume) - abs(float(part.volume))) <= numerical_volume):
        if part.volume < 0:
            part = part.copy(); part.invert()
        return part
    return hull


def _cell_complex_boundary(source, parts, ref, output, identity, bound):
    """Extract the actual conforming tetrahedral partition's exterior facets.

    Exact common nodes and opposite shared facets avoid floating CSG creating
    fictitious internal surfaces. Every installed convex component is checked
    against its cell; the source is only an independent PLC comparison.
    """
    path = Path(ref['path'])
    if not path.is_file() or digest(path) != ref['sha256']:
        raise ValueError('Cell complex changed')
    with np.load(path, allow_pickle=False) as data:
        points, cells = data['points'], data['elements']
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or cells.shape != (len(parts), 4) or cells.dtype.kind not in 'iu'
            or not len(parts) or cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError('Invalid installed tetrahedral cell complex')
    lookup = {tuple(v): i for i, v in enumerate(points)}
    if (len(lookup) != len(points)
            or len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells)):
        raise ValueError('Duplicate cell complex nodes or cells')
    signed = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) / 6
    if not np.isfinite(signed).all() or np.any(signed == 0):
        raise ValueError('Cell complex contains zero-volume material')
    binding_ref = ref.get('compiled_binding')
    binding = None
    indices_by_component = np.arange(len(parts))
    if binding_ref:
        binding_path = Path(binding_ref['path'])
        if not binding_path.is_file() or digest(binding_path) != binding_ref['sha256']:
            raise ValueError('Compiled cell binding changed')
        binding = json.loads(binding_path.read_text())
        if (binding.get('schema') != 'dex-compiled-cell-binding-v1'
                or not identity.get('compiled_model_sha256')
                or binding.get('compiled_model_sha256') != identity['compiled_model_sha256']):
            raise ValueError('Compiled cell binding model identity mismatch')
        rows = sorted(binding['components'], key=lambda row: row['component_index'])
        if [row['component_index'] for row in rows] != list(range(len(parts))):
            raise ValueError('Compiled cell binding has missing or repeated components')
        indices_by_component = np.array([row['cell_index'] for row in rows])
        if sorted(indices_by_component.tolist()) != list(range(len(cells))):
            raise ValueError('Compiled cell binding has missing or repeated cells')
        tolerance = float(binding['coordinate_tolerance_m'])
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Existing compiled-coordinate tolerance required')
        tolerance = min(tolerance, bound)
    all_faces, actual_triangles, vertex_errors = [], [], []
    for part, cell in zip(parts, cells[indices_by_component]):
        if len(part.vertices) != 4 or len(part.faces) != 4:
            raise ValueError('Installed cell component is not a tetrahedron')
        if binding:
            from scipy.optimize import linear_sum_assignment
            distances = np.linalg.norm(part.vertices[:, None] - points[cell][None], axis=-1)
            row, col = linear_sum_assignment(distances)
            if len(row) != 4 or distances[row, col].max() > tolerance:
                raise ValueError('Actual compiled tetrahedron exceeds the bound coordinate tolerance')
            indices = np.empty(4, dtype=int); indices[row] = cell[col]
            vertex_errors.extend(distances[row, col])
        else:
            try:
                indices = np.array([lookup[tuple(v)] for v in part.vertices])
            except KeyError as exc:
                raise ValueError('Installed component does not exactly match cell nodes') from exc
        if (len(indices) != 4 or set(indices) != set(cell) or len(part.faces) != 4
                or not part.is_watertight or not part.is_winding_consistent or part.volume <= 0):
            raise ValueError('Installed component does not match its positive tetrahedron')
        all_faces.extend(indices[part.faces])
        actual_triangles.extend(part.triangles)
    faces = np.asarray(all_faces)
    keys = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if not np.all((counts == 1) | (counts == 2)):
        raise ValueError('Nonconforming cell facet incidence')
    order = np.argsort(inverse)
    starts = np.r_[0, np.cumsum(counts)]
    parity = lambda face: sum(int(face[i] > face[j]) for i in range(3) for j in range(i + 1, 3)) % 2
    for k in np.flatnonzero(counts == 2):
        a, b = faces[order[starts[k]:starts[k + 1]]]
        if parity(a) == parity(b):
            raise ValueError('Shared cell facets do not have opposite orientation')
    boundary_faces = faces[counts[inverse] == 1]
    boundary = trimesh.Trimesh(points, boundary_faces, process=False)
    if not boundary.is_watertight or not boundary.is_winding_consistent:
        raise ValueError('Installed cell boundary is not a closed oriented surface')
    try:
        for vertex in source.vertices:
            lookup[tuple(vertex)]
        source_keys = np.sort([[lookup[tuple(v)] for v in triangle]
                               for triangle in source.triangles], axis=1)
    except KeyError as exc:
        raise ValueError('Installed cell boundary does not preserve original PLC nodes') from exc
    boundary_keys = np.sort(boundary_faces, axis=1)
    canonical = lambda rows: rows[np.lexsort(rows.T[::-1])]
    same_facets = np.array_equal(canonical(source_keys), canonical(boundary_keys))
    actual_boundary_triangles = np.asarray(actual_triangles)[counts[inverse] == 1]
    atomic_npz(np.savez_compressed, output / 'CELL_BOUNDARY.npz', points=points, boundary_faces=boundary_faces,
                        actual_boundary_triangles=actual_boundary_triangles)
    paths = identity.get('collision_component_paths')
    if paths is None and identity.get('collision_sha256'):
        paths = sorted(identity['collision_sha256'], key=lambda value: int(Path(value).stem))
    mappings = []
    for i, cell_index in enumerate(indices_by_component):
        component_path = (rows[i].get('source_component_path') if binding else
                          paths[i] if paths else None)
        mappings.append(dict(component_index=i, cell_index=int(cell_index),
            source_component_path=component_path,
            source_component_sha256=identity.get('collision_sha256', {}).get(component_path)))
    certificate = dict(identity, schema='dex-installed-cell-boundary-certificate-v1',
        cell_complex=dict(path=str(path), sha256=digest(path)),
        cell_count=len(cells), positive_volume_cell_count=len(cells),
        minimum_cell_volume_m3=float(np.abs(signed).min()),
        installed_components_exact_cell_nodes=binding is None, all_cells_present_once=True,
        compiled_binding=binding_ref,
        components=mappings,
        compiled_coordinate_tolerance_m=tolerance if binding else 0.,
        maximum_compiled_vertex_error_m=float(np.max(vertex_errors)) if vertex_errors else 0.,
        rms_compiled_vertex_error_m=float(np.sqrt(np.mean(np.square(vertex_errors)))) if vertex_errors else 0.,
        actual_boundary_triangles_from_installed_components=True,
        opposite_internal_facet_pairs=int(np.sum(counts == 2)),
        boundary_facet_count=len(boundary_faces), bad_internal_orientation_pairs=0,
        boundary_watertight=True, boundary_winding_consistent=True,
        original_source_vertices_preserved=True,
        source_boundary_facet_indices_equal=same_facets,
        actual_boundary_facets_equal_source_plc=bool(same_facets and not vertex_errors),
        boundary_record=dict(path=str(output / 'CELL_BOUNDARY.npz'),
                             sha256=digest(output / 'CELL_BOUNDARY.npz')),
        source_volume_m3=float(source.volume), boundary_volume_m3=float(boundary.volume),
        cell_volume_sum_m3=float(np.abs(signed).sum()),
        scope='Exterior extracted from actual installed convex cells, never substituted from source faces; exact shared-facet cancellation for the conforming PLC partition')
    dump(output / 'CELL_COMPLEX_CERTIFICATE.json', certificate)
    # Keep the actual outer-facet coordinates even in a compiled model. The
    # canonical node IDs supply incidence only; no compiled coordinate is snapped.
    actual_boundary = trimesh.Trimesh(actual_boundary_triangles.reshape(-1, 3),
        np.arange(len(actual_boundary_triangles) * 3).reshape(-1, 3), process=False)
    return actual_boundary, dict(path=str(output / 'CELL_COMPLEX_CERTIFICATE.json'),
                                 sha256=digest(output / 'CELL_COMPLEX_CERTIFICATE.json'))


def measure_geometry(mesh, parts, output, *, profile, cached_collision_error_m, identity, cell_complex=None, report_identity=None):
    """Measure immutable provider components in their original metric frame."""
    output = Path(output)
    bound = float(profile['maximum_surface_error_m'])
    cached = None if cached_collision_error_m is None else float(cached_collision_error_m)
    if (not np.isfinite(bound) or bound <= 0
            or (cached is not None and (not np.isfinite(cached) or cached < 0))):
        raise ValueError('Finite positive source-profile surface bound required')
    source, exact_weld = _source_topology(_valid_surface(mesh))
    if not parts:
        raise ValueError('Collision audit requires nonempty components')
    # MuJoCo mesh collision consumes the convex hull of each component's
    # vertices. Measuring arbitrary OBJ faces could hide a filled opening.
    hulls = ([exact_tetrahedron(np.unique(part.vertices,axis=0)) for part in parts]
             if cell_complex is not None else [_actual_convex_component(part) for part in parts])
    boundary = _source_boundary(source)
    source_void_probes(boundary, output / 'GEOMETRY_PROBES.npz')
    with np.load(output / 'GEOMETRY_PROBES.npz', allow_pickle=False) as data:
        probes = data['probes']
        legacy_trusted = data['trusted_source_void']
        area_samples = data['source_samples']
    # Cover every retained source triangle and vertex as well as the original
    # area samples; a small disconnected component must not disappear by chance.
    source_vertices = boundary.vertices[np.unique(boundary.faces)]
    source_points = np.concatenate([source_vertices, boundary.triangles_center, area_samples])
    certificate = None
    if cell_complex is None:
        combined = _boolean_boundary(hulls)
    else:
        combined, certificate = _cell_complex_boundary(source, hulls, cell_complex, output, identity, bound)
    collision_points = np.concatenate([combined.vertices, combined.triangles_center,
                                      sampled_surface(combined, 6000)])
    source_query = source_surface_query(boundary)
    forward = _distances(source_query, collision_points)
    collision_query = source_surface_query(combined)
    reverse = _distances(collision_query, source_points)
    if not np.isfinite(np.r_[forward, reverse]).all():
        raise ValueError('Nonfinite measured surface distance')
    surface_pass = bool(forward.max() <= bound and reverse.max() <= bound)
    report_identity = identity if report_identity is None else report_identity
    surface = dict(report_identity, schema='dex-collision-surface-measurement-v3',
        measurement_protocol=PROTOCOL, passed=surface_pass,
        source_sample_count=len(source_points), collision_sample_count=len(collision_points),
        source_vertex_count=len(source_vertices), source_triangle_centroid_count=len(boundary.faces),
        source_area_sample_count=len(area_samples), collision_area_sample_count=6000,
        maximum_source_to_collision_distance_m=float(reverse.max()),
        p95_source_to_collision_distance_m=float(np.percentile(reverse, 95)),
        maximum_collision_to_source_distance_m=float(forward.max()),
        p95_collision_to_source_distance_m=float(np.percentile(forward, 95)),
        maximum_cached_collision_to_source_sampled_error_m=cached,
        cached_surface_metric_available=cached is not None,
        geometry_error_bound_m=bound, bidirectional_within_original_bound=surface_pass,
        acceptance_direction='Both independently measured union boundary directions under the unchanged source profile; cached algorithm diagnostics do not decide acceptance',
        coordinate_scope='Original source asset metric local frame; no registration or rescaling',
        collision_interpretation='Convex hull of each installed component vertex set; material occupancy uses their union',
        component_surface_scope='Actual Boolean-union exterior boundary including cavity walls; internal component faces excluded',
        boundary_engine=('Exact installed-cell shared-facet exterior' if certificate else
                         'manifold3d Mesh64 batch_boolean; original metric coordinates'),
        cell_complex_certificate=certificate,
        source_watertight=bool(source.is_watertight),
        source_winding_consistent=bool(source.is_winding_consistent),
        exact_duplicate_vertex_weld=exact_weld, source_triangle_coordinates_identical=True,
        discarded_zero_area_source_faces=int(len(mesh.faces) - len(source.faces)),
        scope='All retained face centroids/vertices plus deterministic area samples; not a continuous Hausdorff certificate')

    distance = _distances(source_query, probes)
    trusted, material = _source_regions(source, probes, distance, bound)
    inside, depth = _occupancy(hulls, probes,exact_cells=cell_complex is not None)
    occupied = int(np.sum(trusted & inside))
    def violation_details(mask):
        indices = np.flatnonzero(mask)
        if not len(indices):
            return dict(minimum_source_clearance_m=None,
                        maximum_union_boundary_distance_m=None, examples=[])
        union_distance = _distances(collision_query, probes[indices])
        return dict(minimum_source_clearance_m=float(distance[indices].min()),
            maximum_union_boundary_distance_m=float(union_distance.max()),
            examples=[dict(point_m=probes[i].tolist(), source_boundary_distance_m=float(distance[i]),
                           union_boundary_distance_m=float(d))
                      for i, d in zip(indices[:10], union_distance[:10])])
    # Retain the old coarse diagnostic without allowing its 1-mm blind band to
    # decide acceptance. Any sampled material in the profile-clear void fails.
    legacy_deep = int(np.sum(legacy_trusted & (depth > LEGACY_VOID_CLEARANCE_M)))
    atomic_npz(np.savez_compressed, output / 'GEOMETRY_PROBES.npz', source_samples=source_points,
        probes=probes, trusted_source_void=trusted, legacy_trusted_source_void=legacy_trusted,
        trusted_source_material=material,
        source_surface_distance_m=distance, inside_any_collision_hull=inside,
        collision_hull_interior_depth_m=depth)
    void = dict(report_identity, schema='dex-collision-free-space-measurement-v3',
        measurement_protocol=PROTOCOL, passed=occupied == 0,
        probe_source=str(output / 'GEOMETRY_PROBES.npz'),
        probe_source_sha256=digest(output / 'GEOMETRY_PROBES.npz'), probe_count=len(probes),
        geometry_error_bound_m=bound, source_void_clearance_m=bound,
        trusted_source_void_count=int(trusted.sum()),
        trusted_void_inside_any_hull_count=occupied, trusted_void_occupied_count=occupied,
        violation_details=violation_details(trusted & inside),
        maximum_trusted_void_hull_depth_m=float(depth[trusted].max()) if trusted.any() else None,
        legacy_trusted_source_void_count=int(legacy_trusted.sum()),
        trusted_void_filled_over_1mm_count=legacy_deep, diagnostic_depth_m=LEGACY_VOID_CLEARANCE_M,
        sampled_void_available=bool(trusted.any()), source_watertight=bool(source.is_watertight),
        material_classification_reliable=bool(source.is_watertight and source.is_winding_consistent),
        classification='Three fixed ray rotations agree outside; oriented closed-component winding when available; unsigned source distance exceeds the profile bound',
        scope='Fixed 10k source-bounds probes; sampled emptiness only, not a cavity or watertight-material certificate; open-scan ray ambiguity remains')
    reliable = bool(source.is_watertight and source.is_winding_consistent)
    missing = int(np.sum(material & ~inside))
    material_result = dict(report_identity, schema='dex-collision-material-measurement-v3',
        measurement_protocol=PROTOCOL, passed=reliable and missing == 0,
        probe_source=str(output / 'GEOMETRY_PROBES.npz'),
        probe_source_sha256=digest(output / 'GEOMETRY_PROBES.npz'), probe_count=len(probes),
        geometry_error_bound_m=bound, source_material_clearance_m=bound,
        material_classification_reliable=reliable,
        trusted_source_material_count=int(material.sum()), missing_trusted_material_count=missing,
        violation_details=violation_details(material & ~inside),
        material_coverage_fraction=float(inside[material].mean()) if material.any() else None,
        source_watertight=bool(source.is_watertight),
        source_winding_consistent=bool(source.is_winding_consistent),
        exact_duplicate_vertex_weld=exact_weld, source_triangle_coordinates_identical=True,
        classification='Three fixed rotations agree inside oriented closed-component material; boundary clearance exceeds the original profile bound',
        scope='Fixed 10k metric source-bounds probes. Nonclosed source material is unavailable and cannot authorize production; finite samples are not continuous volume equality')
    dump(output / 'SURFACE.json', surface)
    dump(output / 'FREE_SPACE.json', void)
    dump(output / 'MATERIAL.json', material_result)
    return surface, void


def registered_asset(record, cache, output, *, read_only_caches=()):
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = attach_collision_geometry(record, cache, read_only_caches=read_only_caches)
    path = Path(result['mesh_path'])
    folder = Path(result['collision_provider']['record']).parent.resolve()
    raw = json.loads((folder / 'COLLISION.json').read_text())
    result['collision_provider']['method'] = raw.get('construction', result['collision_provider']['method'])
    if raw.get('cell_complex'):
        result['collision_provider']['cell_complex'] = raw['cell_complex']
    parts, hashes = [], {}
    for i in range(raw['hulls']):
        part = folder / f'{i}.obj'
        signature = digest(part)
        if signature != raw['files_sha256'][part.name]:
            raise ValueError('Collision cache changed')
        parts.append(trimesh.load(part, force='mesh', process=False))
        hashes[str(part)] = signature
    identity = dict(source_sha256=digest(path), collision_sha256=hashes,
                    collision_component_paths=list(hashes))
    surface, void = measure_geometry(
        trimesh.load(path, force='mesh', process=False, skip_materials=True), parts, output,
        profile=raw['profile'], cached_collision_error_m=raw.get('maximum_sampled_surface_error_m'),
        identity=identity, cell_complex=raw.get('cell_complex'))
    if digest(path) != identity['source_sha256'] or any(digest(p) != h for p, h in hashes.items()):
        raise ValueError('Source or collision geometry changed during audit')
    audit = dict(schema='dex-surface-asset-production-audit-v1', measurement_protocol=PROTOCOL,
        object_id=result['asset_id'], status='audited_candidate', source_mesh=str(path),
        source_sha256=identity['source_sha256'], cache_folder=str(folder), hulls=raw['hulls'],
        cache_record=str(folder / 'COLLISION.json'), cache_record_sha256=digest(folder / 'COLLISION.json'),
        provider=raw.get('construction', 'Existing source surface patches'), algorithm_sha256=raw['algorithm_sha256'],
        profile=raw['profile'], environment_accepted=surface['passed'] and void['passed']
            and json.loads((output / 'MATERIAL.json').read_text())['passed'],
        acceptance_scope='Measured local collider approximation only; scene coverage, calibration and functional geometry remain separate',
        surface_evidence=dict(path=str(output / 'SURFACE.json'), sha256=digest(output / 'SURFACE.json')),
        free_space_evidence=dict(path=str(output / 'FREE_SPACE.json'), sha256=digest(output / 'FREE_SPACE.json')),
        material_evidence=dict(path=str(output / 'MATERIAL.json'), sha256=digest(output / 'MATERIAL.json')),
        wall_s=time.monotonic() - started, task_results_consulted=False, physical_parameters_changed=False)
    if raw.get('cell_complex'):
        audit['cell_complex'] = raw['cell_complex']
    dump(output / 'RESULT.json', audit)
    result['collision_provider']['production_admission'] = production_collision_audit(
        dict(audit, production_audit=dict(path=str(output / 'RESULT.json'),
                                         sha256=digest(output / 'RESULT.json'))), path)
    return result
