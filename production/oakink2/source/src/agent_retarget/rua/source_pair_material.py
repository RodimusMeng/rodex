"""Finite witnesses of common material in the two released meshes, in object coordinates."""
import numpy as np


def solids(source, pair):
    import open3d as o3d
    import trimesh
    from agent_retarget.scene_init.collision_audit import _source_topology

    result = []
    for uid in (pair['parent_component_id'], pair['child_component_id']):
        mesh, _ = _source_topology(trimesh.load(source.meshes[uid], force='mesh', process=False))
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            return None
        scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces,np.uint32)))
        result.append((scene, np.array(trimesh.bounds.corners(mesh.bounds)), np.asarray(mesh.triangles_center)))
    return result


def measure(surfaces, relative, surface_error):
    if surfaces is None:
        return dict(status='unknown_open_source_surface')
    (parent, corners, pc), (child, transformed, cc) = surfaces
    R, t = relative[:3,:3], relative[:3,3]
    transformed = transformed@R.T+t
    low = np.maximum(corners.min(axis=0), transformed.min(axis=0))
    high = np.minimum(corners.max(axis=0), transformed.max(axis=0))
    if np.any(high <= low):
        return dict(status='source_bounds_disjoint', sample_count=0)
    from scipy.stats import qmc
    # Include near-interface samples as well as the interior of the overlapping bounds.
    from scipy.spatial import cKDTree
    cc = cc@R.T+t
    pc = pc[np.all((pc >= low-surface_error) & (pc <= high+surface_error),axis=1)]
    cc = cc[np.all((cc >= low-surface_error) & (cc <= high+surface_error),axis=1)]
    grid = low + qmc.Sobol(3,scramble=False).random_base2(13)*(high-low)
    if len(pc) and len(cc):
        cc = cc[::max(1,(len(cc)+2047)//2048)]
        nearest = pc[cKDTree(pc).query(cc)[1]]
        grid = np.concatenate([grid, (nearest+cc)*.5])
    child_local = (grid-t)@R
    # Raycasting uses metres, positive outside; retain a reproducible deepest witness.
    a = -parent.compute_signed_distance(np.asarray(grid,np.float32),nthreads=1,nsamples=3).numpy()
    b = -child.compute_signed_distance(np.asarray(child_local,np.float32),nthreads=1,nsamples=3).numpy()
    depths = np.minimum(a,b)
    i = int(np.argmax(depths))
    count = int(np.count_nonzero(depths > surface_error))
    return dict(status='common_source_material' if count else 'no_witness_in_samples',
                sample_count=len(grid),common_material_points=count,surface_error_m=surface_error,
                witness=(dict(parent_local_m=grid[i].tolist(),child_local_m=child_local[i].tolist(),
                              inside_parent_m=float(a[i]),inside_child_m=float(b[i])) if count else None))
