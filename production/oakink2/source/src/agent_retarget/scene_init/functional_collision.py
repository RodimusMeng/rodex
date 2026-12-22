"""Scene acceptance for a single rigid solid using its reviewed operation to scope approximation."""
from pathlib import Path
import hashlib
import json

import numpy as np


PROFILE = 'dex-prelude-rigid-solid-v1'
MAX_DEVIATION_M = .003
MAX_THICKNESS_FRACTION = .05
MAX_FILLED_VOLUME_FRACTION = .04


def rigid_solid_members(operation):
    """Use the reviewed functional description, never object names or reviewer guesses."""
    if operation is None:
        return {}
    card = operation.card
    scene = card.get('scene_setup') or {}
    needs_interface = {'opening', 'containment', 'attachment', 'other'}
    excluded = {row[key] for row in scene.get('relations', ())
                if row['kind'] in needs_interface for key in ('subject', 'reference')}
    excluded.update(row['reference'] for row in scene.get('relations', ())
                    if row['kind'] in ('support', 'height_difference', 'clearance', 'alignment'))
    excluded.update(row[key] for row in scene.get('attachment_sites', ())
                    for key in ('subject', 'reference'))
    excluded.update(row['entity_id'] for row in card.get('parts', ()) if row['mobility'] != 'fixed')
    roles = {row['entity_id']: row['relevance'] for row in scene.get('inclusion_audit', ())}
    members = {}
    for entity in card['entities']:
        uid = entity['id']
        if (roles.get(uid) not in ('tracked_target', 'passive_dynamic', 'fixed_physical')
                or entity['disposition'] != 'reuse'):
            continue
        phases = [phase for phase in card['phases'] if uid in phase.get('entity_ids', ())]
        if phases:
            members[uid] = dict(
                nodes=[dict(id=phase['id'], start=phase['start'], end=phase['end']) for phase in phases],
                approximate=(uid not in excluded
                             and set(entity['roles']) <= {'manipulated', 'tool', 'target', 'passive_prop'}))
    return members


def _solid(path):
    import trimesh

    source = trimesh.load(path, force='mesh', process=False)
    if not len(source.faces) or not np.isfinite(source.vertices).all():
        return None
    # Remove export seams without rounding or moving source triangle vertices.
    vertices, indices = np.unique(source.vertices, axis=0, return_inverse=True)
    faces = indices[source.faces]
    faces = faces[source.area_faces > 1e-14]
    solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    solid.remove_unreferenced_vertices()
    if (not solid.is_watertight or not solid.is_winding_consistent or solid.euler_number != 2
            or not len(solid.faces) or not np.isfinite(solid.volume) or solid.volume <= 1e-12):
        return None
    # Euler characteristic also admits a disconnected union in special cases.
    if len(trimesh.graph.connected_components(solid.face_adjacency, nodes=np.arange(len(solid.faces)))) != 1:
        return None
    return solid


def source_envelope(path):
    """Determine whether a convex proxy can preserve this source rigid-solid boundary."""
    from trimesh.convex import convex_hull
    from agent_retarget.retarget.physics_scene import source_surface_query

    source = _solid(path)
    if source is None:
        return None
    hull = convex_hull(source.vertices)
    thickness = float(np.min(source.extents))
    bound = min(MAX_DEVIATION_M, MAX_THICKNESS_FRACTION * thickness)
    fill = max(0., float((hull.volume - source.volume) / hull.volume))
    if fill > MAX_FILLED_VOLUME_FRACTION:
        return None
    exact = bool(source.is_convex and fill <= 1e-10)
    if exact:
        error = 0.
    else:
        # Both directions prevent a hollowed face or groove from qualifying
        # solely because the unchanged outer outline is the same.
        import trimesh
        hull_points = np.r_[hull.vertices, hull.triangles_center,
                            trimesh.sample.sample_surface(hull, 512, seed=0)[0]]
        source_points = np.r_[source.vertices, source.triangles_center]
        error = max(float(source_surface_query(hull)(source_points).max()),
                    float(source_surface_query(source)(hull_points).max()))
    if not np.isfinite(error) or error > bound:
        return None
    return hull, dict(thinnest_extent_m=thickness, allowed_deviation_m=bound,
                      source_to_convex_max_sampled_m=error, filled_volume_fraction=fill, exact_convex_source=exact)


def cached_convex(source_path, cache, *, approximate):
    """Build one content-addressed hull when supported. Cache the decision under the source hash."""
    import fcntl
    import os
    from agent_retarget.common import dump, verified_digest as digest

    source_path = Path(source_path).resolve()
    signature = digest(source_path)
    cache_key = hashlib.sha256(json.dumps([PROFILE, signature, digest(__file__)]).encode()).hexdigest()
    folder = Path(cache)/'prelude_rigid_solids'/cache_key
    folder.mkdir(parents=True, exist_ok=True)
    report = folder/'RESULT.json'
    hull_file = folder/'0.obj'
    with (folder/'claim.lock').open('a') as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        if report.is_file():
            record = json.loads(report.read_bytes())
            if record['source_sha256'] != signature or record['policy'] != PROFILE:
                raise ValueError('Rigid solid cache has another source or policy')
            if record['passed'] is False:
                return None
            if digest(hull_file) != record['collision_sha256']:
                raise ValueError('Cached rigid solid collider changed')
        else:
            envelope = source_envelope(source_path)
            if envelope is None:
                dump(report, dict(source_sha256=signature, policy=PROFILE, passed=False))
                return None
            hull, measurements = envelope
            temporary = folder/'0.obj.pending'
            hull.export(temporary, file_type='obj', digits=17)
            os.replace(temporary, hull_file)
            dump(report, dict(source_sha256=signature, collision_sha256=digest(hull_file), policy=PROFILE,
                              passed=True, **measurements))
            record = json.loads(report.read_bytes())
        if not approximate and not record.get('exact_convex_source'):
            return None
    return dict(source_asset=str(source_path), source_sha256=signature, physical_mesh=str(source_path),
                collision_paths=[str(hull_file)], hulls=1, provider=PROFILE, metric_geometry_preserved=True,
                rigid_solid_report=dict(path=str(report), sha256=digest(report)),
                functional_affordance_proven=False)


def verify_installed_solid(path, parts, record, expected_collision_bytes):
    """Bind the actual installed hull to the certified source envelope."""
    import trimesh
    from scipy.spatial import cKDTree
    from agent_retarget.common import verified_digest as digest

    if len(parts) != 1 or record.get('provider') != PROFILE:
        return None
    binding = record['rigid_solid_report']
    proof = json.loads(Path(binding['path']).read_bytes())
    collider, = record['collision_paths']
    if (digest(binding['path']) != binding['sha256'] or digest(path) != proof['source_sha256']
            or proof.get('collision_sha256') != digest(collider)
            or expected_collision_bytes != {collider: proof['collision_sha256']}
            or not valid_measurement(proof)):
        return None
    expected = np.asarray(trimesh.load(collider, force='mesh', process=False).vertices)
    actual = np.asarray(parts[0].vertices)
    max_error = max(float(cKDTree(expected).query(actual)[0].max()),
                    float(cKDTree(actual).query(expected)[0].max()))
    float_import_bound = 32*np.finfo(np.float32).eps*max(np.abs(expected).max(), np.abs(actual).max())
    if not np.isfinite(max_error) or max_error > float_import_bound:
        return None
    return dict(proof, hull_import_error_m=max_error, hull_import_bound_m=float(float_import_bound))


def valid_measurement(proof):
    if proof.get('policy') != PROFILE or proof.get('passed') is not True:
        return False
    try:
        width, allowed, error, fill = (float(proof[key]) for key in
            ('thinnest_extent_m', 'allowed_deviation_m', 'source_to_convex_max_sampled_m',
             'filled_volume_fraction'))
        return (np.isfinite([width, allowed, error, fill]).all()
                and 0 < allowed <= min(MAX_DEVIATION_M, MAX_THICKNESS_FRACTION * width)
                and 0 <= error <= allowed and 0 <= fill <= MAX_FILLED_VOLUME_FRACTION
                and (proof.get('exact_convex_source') is False or
                     (proof.get('exact_convex_source') is True and error == 0 and fill <= 1e-10)))
    except (KeyError, TypeError, ValueError):
        return False


def valid_audit_row(row):
    proof = row.get('rigid_solid')
    if not isinstance(proof, dict) or row.get('collision_components') != 1:
        return False
    try:
        error = proof['hull_import_error_m']
        bound = proof['hull_import_bound_m']
        return (valid_measurement(proof) and np.isfinite([error, bound]).all()
                and 0 <= error <= bound and bool(row['retarget_nodes']))
    except (KeyError, TypeError, ValueError):
        return False

