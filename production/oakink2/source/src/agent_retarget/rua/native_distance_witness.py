"""Validate native distance witnesses; unknown is never contact or zero."""
import numpy as np


def _projection_intervals(model, data, geom, axes):
    from mujoco import mjtGeom

    kind=model.geom_type[geom]
    position=data.geom_xpos[geom]
    rotation=data.geom_xmat[geom].reshape(3,3)
    local=axes@rotation
    size=model.geom_size[geom]
    center=axes@position
    if kind==mjtGeom.mjGEOM_MESH:
        mesh=int(model.geom_dataid[geom])
        start=int(model.mesh_vertadr[mesh])
        vertices=model.mesh_vert[start:start+int(model.mesh_vertnum[mesh])]
        projection=vertices@local.T+center
        return projection.min(axis=0),projection.max(axis=0)
    if kind==mjtGeom.mjGEOM_BOX:
        radius=np.abs(local)@size
    elif kind==mjtGeom.mjGEOM_CAPSULE:
        radius=size[0]+size[1]*np.abs(local[:,2])
    elif kind==mjtGeom.mjGEOM_SPHERE:
        radius=size[0]
    elif kind==mjtGeom.mjGEOM_CYLINDER:
        radius=size[0]*np.linalg.norm(local[:,:2],axis=1)+size[1]*np.abs(local[:,2])
    elif kind==mjtGeom.mjGEOM_ELLIPSOID:
        radius=np.linalg.norm(local*size,axis=1)
    else:
        return None
    return center-radius,center+radius


def _strict_separation(model,data,a,b,segment):
    # Every tested axis uses the support interval of the compiled shapes.
    # A valid positive gap is proof of separation even if the solver's
    # reported nearest points are inconsistent.
    axes=np.vstack([data.geom_xmat[g].reshape(3,3).T for g in (a,b)]+[
        data.geom_xpos[a]-data.geom_xpos[b],segment[:3]-segment[3:]])
    norms=np.linalg.norm(axes,axis=1)
    usable=np.isfinite(norms)&(norms>1e-8)
    axes=axes[usable]/norms[usable,None]
    first,second=(_projection_intervals(model,data,g,axes) for g in (a,b))
    if first is None or second is None:
        return None
    gap=float(np.maximum(first[0]-second[1],second[0]-first[1]).max(initial=0.))
    return gap if gap>1e-8 else None


def certified_separation_band(model, data, a, b, result, minimum, maximum):
    """Certify a clearance range without assigning an exact gap or positive contact."""
    from mujoco import mjtGeom

    if result['kind'] != 'strict_separating_axis_lower_bound':
        return None
    lower = result['distance_m']
    if lower < minimum or lower > maximum:
        return None
    if not np.isfinite(maximum):
        return dict(lower_m=lower, upper_m=None)
    # Any two points inside the respective convex collision shapes provide an
    # upper bound. Mesh vertex averages lie in their compiled convex hulls even
    # when the asset's original mesh origin is outside the material.
    samples = []
    for g in (a, b):
        kind = model.geom_type[g]
        if kind == mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g])
            start = model.mesh_vertadr[mesh]
            local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            points = local @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g]
            samples.append(np.vstack([points, points.mean(axis=0)]))
        elif kind in (mjtGeom.mjGEOM_BOX, mjtGeom.mjGEOM_SPHERE, mjtGeom.mjGEOM_CYLINDER,
                      mjtGeom.mjGEOM_CAPSULE, mjtGeom.mjGEOM_ELLIPSOID):
            samples.append(data.geom_xpos[g][None, :])
        else:
            return None
    first, second = samples
    # Use inexpensive point pairs when a loose release bound already suffices.
    point_a = first[np.argmin(np.linalg.norm(first-second[-1], axis=1))]
    upper = float(np.linalg.norm(second-point_a, axis=1).min())
    if lower <= upper <= maximum:
        return dict(lower_m=lower, upper_m=upper)
    return None


def query(model,data,a,b,cap=2.):
    import mujoco
    segment=np.full(6,np.nan)
    distance=float(mujoco.mj_geomDistance(model,data,int(a),int(b),float(cap),segment))
    span=float(np.linalg.norm(segment[:3]-segment[3:]))
    if np.isfinite(segment).all() and np.isfinite(distance) and distance<cap and abs(abs(distance)-span)<=1e-6+1e-5*span:
        # A native failure can return zero and two coincident, bogus points.
        # Check that near-zero witness against actual compiled shape bounds.
        lower=_strict_separation(model,data,a,b,segment) if abs(distance)<=1e-8 else None
        if lower is None:
            return dict(distance_m=distance,kind='native_signed_surface_distance',witness=segment.tolist(),native_witness_consistent=True)
    else:
        lower=_strict_separation(model,data,a,b,segment)
    return dict(distance_m=lower,kind='strict_separating_axis_lower_bound' if lower is not None else 'unavailable',
        native_witness_consistent=False,invalid_native_distance_m=distance,invalid_witness_span_m=span,
        unknown_is_not_zero=True,geometry_changed=False,
        reason='Native scalar and witness disagree or the claimed zero conflicts with proven separation. Use only the proven positive lower bound, otherwise mark the distance unknown.')
