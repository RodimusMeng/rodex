"""Read-only geometry clues for reasoning about grasp position and load.

The returned witnesses are geometric nearest points, not measured contact
forces, force closure, or evidence that a grasp must be at the centre of mass.
"""
import numpy as np


def inspect(model, data, *, object_visual_geom, object_collision_geoms,
            actor_geoms, max_distance=1.0, object_body=None):
    import mujoco
    def geom_id(name):
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if i < 0:
            raise ValueError('Unknown native geometry: '+name)
        return i
    visual = geom_id(object_visual_geom)
    if model.geom_type[visual] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError('A current object visual mesh is required for axis analysis')
    mesh = int(model.geom_dataid[visual])
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    verts = np.asarray(model.mesh_vert[start:start+count], float)
    if len(verts) < 4:
        raise ValueError('Object mesh has insufficient vertices')
    mean = verts.mean(axis=0)
    _, singular, axes = np.linalg.svd(verts-mean, full_matrices=False)
    axis = axes[0]
    projected = (verts-mean) @ axis
    lo, hi = float(projected.min()), float(projected.max())
    if hi-lo < 1e-9:
        raise ValueError('Degenerate object axis')
    rotation = data.geom_xmat[visual].reshape(3,3)
    origin = data.geom_xpos[visual] + rotation @ mean
    world_axis = rotation @ axis
    def fraction(point):
        return float(((point-origin) @ world_axis-lo)/(hi-lo))
    from ..rigid_load import RigidLoadScope
    owner = int(model.geom_bodyid[visual])
    # A moving weld root is unambiguous; fixed world siblings need an explicit binding.
    body = int(model.body_weldid[owner]) or owner
    if object_body is not None:
        body = model.body(object_body).id
    scope = RigidLoadScope(model, body)
    if owner not in scope.members:
        raise ValueError('Select the compiled root owning the named visual geometry')
    center = scope.center(data)
    collisions = [(n, geom_id(n)) for n in object_collision_geoms]
    if not collisions or not actor_geoms or not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError('Name actors, object collision geometries and positive query range')
    if any(int(model.geom_bodyid[g]) not in scope.members for _, g in collisions):
        raise ValueError('Choose collision surfaces on the same rigid component as the visual mesh')
    actor_rows = []
    for name in actor_geoms:
        actor = geom_id(name)
        candidates, invalid = [], []
        for other_name, other in collisions:
            points = np.full(6, np.nan)
            distance = float(mujoco.mj_geomDistance(model, data, actor, other, max_distance, points))
            separation = float(np.linalg.norm(points[:3]-points[3:])) if np.isfinite(points).all() else None
            valid = separation is not None and abs(separation-abs(distance)) < 1e-5
            row = dict(object_geometry=other_name, signed_distance_m=distance,
                       point_pair_separation_m=separation, witness_consistent=bool(valid),
                       object_witness_axis_fraction=fraction(points[3:]) if valid else None)
            (candidates if valid else invalid).append(row)
        actor_rows.append(dict(actor=name, center_axis_fraction=fraction(data.geom_xpos[actor]),
                               nearest=min(candidates,key=lambda r:r['signed_distance_m']) if candidates else None,
                               inconsistent_witnesses=invalid))
    return dict(object_body=model.body(body).name, object_visual_geom=object_visual_geom,
        mesh_major_axis_extent_m=hi-lo, major_axis_anisotropy=float(singular[0]/max(singular[1],1e-12)),
        axis_sign_arbitrary=True, object_com_axis_fraction=fraction(center),
        object_com_world_m=center.tolist(), object_mass_kg=scope.mass, load_scope=scope.describe(),
        gravity_world_mps2=model.opt.gravity.tolist(), actors=actor_rows,
        limitations='Nearest mesh witnesses are not measured contacts or forces; PCA axis is ambiguous for non-elongated objects; analyse support and torque with event and visual context.',
        physics_steps=0)
