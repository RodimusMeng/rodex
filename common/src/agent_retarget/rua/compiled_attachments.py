"""Inspect local joins on the actual compiled visual surface."""
import numpy as np


def _surface(model, data, name):
    import mujoco
    import trimesh

    geom = model.geom(name)
    gid = geom.id
    size = model.geom_size[gid]
    shape = model.geom_type[gid]
    kind = mujoco.mjtGeom
    if shape == kind.mjGEOM_MESH:
        mesh = model.geom_dataid[gid]
        v, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        f, m = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        vertices = model.mesh_vert[v:v+n]
        faces = model.mesh_face[f:f+m]
    else:
        if shape == kind.mjGEOM_BOX:
            primitive = trimesh.creation.box(2*size)
        elif shape == kind.mjGEOM_CYLINDER:
            primitive = trimesh.creation.cylinder(size[0], height=2*size[1], sections=48)
        elif shape == kind.mjGEOM_CAPSULE:
            primitive = trimesh.creation.capsule(height=2*size[1], radius=size[0], count=(24, 24))
            primitive.apply_translation(-primitive.bounds.mean(axis=0))
        elif shape in (kind.mjGEOM_SPHERE, kind.mjGEOM_ELLIPSOID):
            primitive = trimesh.creation.icosphere(subdivisions=3)
            primitive.apply_scale(size[0] if shape == kind.mjGEOM_SPHERE else size)
        else:
            raise ValueError('Use actual finite compiled components at the join')
        vertices, faces = primitive.vertices, primitive.faces
    world = vertices @ data.geom_xmat[gid].reshape(3,3).T + data.geom_xpos[gid]
    return world[faces]


def _patch(triangles, anchor, scope, radius):
    """Keep the actual triangles that are nearby, including large faces."""
    from trimesh.triangles import closest_point

    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    mask = np.linalg.norm(np.maximum(lo-scope, np.maximum(scope-hi, 0)), axis=1) <= radius
    indices = np.flatnonzero(mask)
    if not len(indices):
        return indices, np.empty((0, 3))
    nearest = closest_point(triangles[indices], np.broadcast_to(anchor,(len(indices),3)))
    keep = np.linalg.norm(nearest-scope, axis=1) <= radius
    return indices[keep], nearest[keep]


def _crossing(first, second, center, radius):
    """Find an actual segment/triangle intersection in the local seam."""
    a, b = first.reshape(-1,3), np.roll(first,1,axis=1).reshape(-1,3)
    lo, hi = second.min(axis=1), second.max(axis=1)
    for start in range(0,len(a),64):
        left, right = a[start:start+64],b[start:start+64]
        overlap = (np.minimum(left,right)[:,None,:] <= hi+1e-9).all(axis=2)
        overlap &= (np.maximum(left,right)[:,None,:] >= lo-1e-9).all(axis=2)
        i,j = np.nonzero(overlap)
        origin = left[i]
        direction = right[i]-origin
        triangle = second[j]
        edge1,edge2 = triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]
        normal = np.cross(direction,edge2)
        determinant = np.einsum('ij,ij->i',edge1,normal)
        valid = np.abs(determinant)>1e-15
        denominator = np.where(valid,determinant,1.)
        relative = origin-triangle[:,0]
        u = np.einsum('ij,ij->i',relative,normal)/denominator
        tangent = np.cross(relative,edge1)
        v = np.einsum('ij,ij->i',direction,tangent)/denominator
        t = np.einsum('ij,ij->i',edge2,tangent)/denominator
        points = origin + t[:,None]*direction
        valid &= (u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>=-1e-8)&(t<=1+1e-8)
        inside = np.flatnonzero(valid & (np.linalg.norm(points-center,axis=1)<=radius))
        if len(inside):
            return points[inside[0]].tolist()
    return None


def measure_attachment(model, data, site):
    """Measure one named joint; another joint on the same parts cannot satisfy it.

    Positive sampled separation is evidence to investigate with close-up views.
    Exact closest points on the selected triangles witness a sufficiently close
    attachment. Collision geometry has its own optional interface inspection.
    """
    from scipy.spatial import cKDTree
    from trimesh.triangles import closest_point

    first, second = site['first_geometry'], site['second_geometry']
    center = np.asarray(site['center_world_m'],dtype=float)
    radius, tolerance = site['radius_m'], site['tolerance_m']
    if (center.shape != (3,) or not np.isfinite(center).all()
            or not 0 < tolerance <= .003 or not tolerance < radius <= .25):
        raise ValueError('Select a finite local joint region and a positive tolerance up to 3 mm')
    geometry = [_surface(model,data,name) for name in (first,second)]
    patches = [_patch(surface,center,center,radius) for surface in geometry]
    if any(not len(rows[0]) for rows in patches):
        return dict(site_id=site['site_id'],status='unresolved',gap_m=None,
                    reason='An expected component has no rendered surface in this region')
    if first == second:
        # STL/OBJ assembly may export multiple parts as one geom. For a merged
        # mesh use the distinct observed material regions on either side.
        anchors = np.asarray(site.get('side_points_world_m'),dtype=float)
        if anchors.shape != (2,3) or not np.isfinite(anchors).all():
            raise ValueError('For a merged visual mesh name a separate observed material point on each side')
        if np.any(np.linalg.norm(anchors-center,axis=1) > radius) or np.linalg.norm(anchors[0]-anchors[1]) <= 2*tolerance:
            raise ValueError('Choose distinct side points inside the local joint region')
        triangles = geometry[0][patches[0][0]]
        nearest = [closest_point(triangles,np.broadcast_to(point,(len(triangles),3))) for point in anchors]
        distance = np.stack([np.linalg.norm(points-anchor,axis=1) for points,anchor in zip(nearest,anchors)])
        if distance.min(axis=1).max() > 2*tolerance:
            return dict(site_id=site['site_id'],status='unresolved',gap_m=None,
                        reason='A side point does not identify the current actual visual surface')
        # Group actual triangles by shared edges, in this local patch only.
        import trimesh
        local = trimesh.Trimesh(vertices=triangles.reshape(-1,3),
                                faces=np.arange(3*len(triangles)).reshape(-1,3),process=False)
        local.merge_vertices()
        edges = local.face_adjacency
        labels = trimesh.graph.connected_component_labels(edges,node_count=len(triangles))
        components = labels[distance.argmin(axis=1)]
        if components[0] == components[1]:
            return dict(site_id=site['site_id'],status='joined',gap_m=0.,
                        witness_world_m=[nearest[i][distance[i].argmin()].tolist() for i in range(2)],
                        method='local_actual_triangle_connectivity')
        patches = [(patches[0][0][labels==group], nearest[i][labels==group])
                   for i,group in enumerate(components)]
    best = (np.inf,None)
    first_patch,second_patch = [surface[patch[0]] for surface,patch in zip(geometry,patches)]
    crossing = _crossing(first_patch,second_patch,center,radius) or _crossing(second_patch,first_patch,center,radius)
    if crossing is not None:
        return dict(site_id=site['site_id'],status='joined',gap_m=0.,witness_world_m=[crossing,crossing],
                    geometries=[first,second],method='local_actual_triangle_intersection')
    for order in (0,1):
        indices, witnesses = patches[order]
        mesh = geometry[order][indices]
        samples = np.concatenate([witnesses,mesh.mean(axis=1),mesh.reshape(-1,3),
                                  ((mesh+np.roll(mesh,1,axis=1))*.5).reshape(-1,3)])
        samples = np.unique(samples[np.linalg.norm(samples-center,axis=1)<=radius],axis=0)
        other = geometry[1-order][patches[1-order][0]]
        # Query nearby triangles, then evaluate their actual surface points.
        # Include the closest-to-center witness of long, sparsely meshed faces.
        controls = np.concatenate([other.mean(axis=1),patches[1-order][1]])
        tree = cKDTree(controls)
        for start in range(0,len(samples),128):
            batch = samples[start:start+128]
            count = min(16,len(controls))
            _, candidates = tree.query(batch,k=range(1,count+1))
            triangles = other[candidates.reshape(-1)%len(other)]
            actual = closest_point(triangles,np.repeat(batch,count,axis=0))
            distances = np.linalg.norm(actual-np.repeat(batch,count,axis=0),axis=1)
            distances[np.linalg.norm(actual-center,axis=1)>radius] = np.inf
            i = int(distances.argmin())
            if distances[i] < best[0]:
                points = [batch[i//count].tolist(),actual[i].tolist()]
                best = (float(distances[i]),points if order == 0 else points[::-1])
    gap,witnesses = best
    if not np.isfinite(gap):
        return dict(site_id=site['site_id'],status='unresolved',gap_m=None,
                    reason='No valid pair of local rendered triangle witnesses')
    return dict(site_id=site['site_id'],status='joined' if gap<=tolerance else 'gap',
                gap_m=gap,tolerance_m=tolerance,witness_world_m=witnesses,
                geometries=[first,second],method='local_actual_triangle_proximity')
