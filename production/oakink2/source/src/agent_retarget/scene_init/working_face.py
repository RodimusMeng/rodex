"""Measure the demonstrated working patch of a rigid surface in the installed collider.

Coordinates are local to the released source mesh. Only source-backed rays on the
working face take part. A result is evidence for that face, never for an opening
or for the action that a hand will perform later.
"""
import numpy as np
import trimesh

from .dexagent.scene_assert_geometry import signed_distance


def surface_role(operation, uid):
    card = operation.card
    entity = next((e for e in card['entities'] if e['id'] == uid), None)
    if not entity or entity['disposition'] != 'reuse' or 'fixture' not in entity['roles']:
        return False
    parts = [p for p in card.get('parts', ()) if p['entity_id'] == uid]
    if not parts or any(p['mobility'] != 'fixed' for p in parts):
        return False
    setup = card.get('scene_setup') or {}
    if any(s['subject'] != s['reference'] and uid in (s['subject'], s['reference'])
           for s in setup.get('attachment_sites', ())):
        return False
    relations = [r for r in setup.get('relations', ()) if uid in (r['subject'], r['reference'])]
    return bool(relations) and all(r['kind'] in ('alignment', 'support', 'clearance', 'initial_placement',
                                                 'height_difference') for r in relations)


def measure_contact_face(mesh, points, source_distance, frame_numbers, to_world, model, data, geoms, margin):
    near = source_distance <= margin
    if not near.any():
        return None
    closest, _, triangles = trimesh.proximity.closest_point(mesh, points[near])
    normals = mesh.face_normals[triangles]
    # Use the face touched in the demonstration. Opposite parallel faces are
    # distinguished by both their outward normal and their plane offset.
    cosine = np.cos(np.deg2rad(12.))
    # A fixed number of representative normals keeps work linear in the number of source nodes.
    _, groups, counts = np.unique(np.round(normals,1),axis=0,return_index=True,return_counts=True)
    seeds = groups[np.argsort(counts)[-16:]]
    seed = max(seeds, key=lambda i: np.count_nonzero(normals @ normals[i] >= cosine))
    normal = normals[seed]
    plane = (normals @ normal >= cosine) & (np.abs((closest - closest[seed]) @ normal) <= margin)
    if plane.sum() < 3:
        return None
    samples = closest[plane]
    center = np.mean(samples, axis=0)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent, np.cross(normal, tangent)))
    xy = (samples-center) @ basis.T
    # Inspect the touched region plus a margin on each side of the tool marks.
    lo = xy.min(axis=0) - margin
    hi = xy.max(axis=0) + margin
    xy_grid = np.stack(np.meshgrid(np.linspace(lo[0],hi[0],5), np.linspace(lo[1],hi[1],5)),axis=-1).reshape(-1,2)
    grid = center + xy_grid @ basis
    origins = grid + 2*margin*normal
    hits, rays, tris = mesh.ray.intersects_location(origins, np.tile(-normal,(len(origins),1)),multiple_hits=False)
    valid = ((np.abs((hits-center) @ normal) <= margin) & (mesh.face_normals[tris] @ normal >= cosine))
    # Do not attribute an irregular edge, an occluding part or a different face
    # to a rectangular working patch. The owner can measure the actual feature.
    if valid.sum() != len(grid):
        return None
    face = hits[np.argsort(rays)]
    probes = to_world(np.vstack((face, face + 2*margin*normal)))
    actual = np.minimum.reduce([signed_distance(model, data, g, probes) for g in geoms])
    surface, outside = np.split(actual, 2)
    if not np.isfinite(actual).all():
        raise ValueError('Nonfinite distance in the installed working face')
    errors = np.maximum(np.abs(surface), 2*margin - outside)
    worst = int(errors.argmax())
    return dict(ok=bool(errors[worst] <= margin), sampled_points=len(face), tolerance_m=margin,
                working_span_m=(hi-lo).tolist(), source_point_m=face[worst].tolist(),
                outward_normal_source=normal.tolist(), maximum_error_m=float(errors[worst]),
                signed_surface_distance_m=float(surface[worst]), approach_clearance_m=float(outside[worst]),
                source_frames=sorted(set(frame_numbers[near][plane].tolist())),
                scope='Availability and access to the demonstrated local rigid working face.')

