"""Geometry proposal for a source-observed rigid object resting on a finite support."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def mesh_vertices(model, data, geom):
    import mujoco

    if model.geom_type[geom]!=mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError('Stationary support registration requires a compiled mesh')
    mesh=int(model.geom_dataid[geom])
    first=int(model.mesh_vertadr[mesh])
    count=int(model.mesh_vertnum[mesh])
    return model.mesh_vert[first:first+count]@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]


def propose(model, data, support, base, origin, *, gap_m=.0007):
    """Align a visible rest relation. Mesh, gravity and evaluation stay unchanged."""
    from agent_retarget.retarget.kinematic import collision_enabled_pairs

    if not collision_enabled_pairs(model,[support],[base]):
        raise ValueError('The compiled object base has no collision path to this support')
    slab=mesh_vertices(model,data,support)
    vertices=mesh_vertices(model,data,base)
    _, _, axes=np.linalg.svd(slab-slab.mean(axis=0),full_matrices=False)
    normal=axes[-1].copy()
    if normal@model.opt.gravity>0:
        normal*=-1
    thickness=float(np.ptp(slab@normal))
    if thickness>=.25*min(np.ptp(slab@axes[0]),np.ptp(slab@axes[1])):
        raise ValueError('The selected fixed mesh is not a planar support slab')
    hull=ConvexHull(vertices)
    triangles=vertices[hull.simplices]
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    face_normals=hull.equations[:,:3]
    near_support=face_normals@normal < -np.cos(np.deg2rad(25))
    if not near_support.any():
        raise ValueError('No object face is close to the source-observed support orientation')
    underside=int(np.argmax(np.where(near_support,areas,0)))
    delta,_=Rotation.align_vectors(normal[None],-face_normals[underside:underside+1])
    angle_deg=float(np.degrees(delta.magnitude()))
    aligned=delta.apply(vertices-origin)+origin
    footprint=ConvexHull(slab@axes[:2].T).equations
    base_height=(aligned@normal).min()
    contact=aligned[aligned@normal<=base_height+.001]
    footprint_residual=float(np.max((contact@axes[:2].T)@footprint[:,:2].T+footprint[:,2]))
    if footprint_residual>0:
        raise ValueError('The proposed rest face extends beyond the observed support footprint')
    offset=float((slab@normal).max()-base_height+gap_m)
    return dict(rotation_delta_world=delta.as_matrix().tolist(),translation_delta_world_m=(offset*normal).tolist(),
                rotation_correction_deg=angle_deg,base_footprint_clearance_m=-footprint_residual,
                candidate_gap_m=gap_m,support_geom=model.geom(support).name,object_geom=model.geom(base).name)
