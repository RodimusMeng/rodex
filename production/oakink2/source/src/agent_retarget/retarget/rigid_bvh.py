"""Rigid-local BVHs for native MuJoCo Warp broadphase, with original filters.

Each rigid body's local collision geometry is constant, so its BVH needs no
per-step refit. Queries transform an original geom's bounding sphere into each
other body's frame. All accepted pairs still use the installed native pair
mask, broadphase filters and pair writer. This module never changes a geom,
physical parameter, contact model, solver, or integration timestep.

This is an isolated development backend until full-window validation passes.
"""
import numpy as np
import warp as wp
from mujoco_warp._src import collision_driver as native
from mujoco_warp._src.math import upper_tri_index
from mujoco_warp._src.types import BroadphaseFilter
from mujoco_warp._src.types import BroadphaseType
from mujoco_warp._src.warp_util import cache_kernel


class UnsupportedRigidBVH(ValueError):
    pass


@wp.kernel
def _invert_order(order: wp.array2d[int], rank: wp.array2d[int]):
    world, index = wp.tid()
    rank[world, order[world,index]] = index


@cache_kernel
def _query_kernel(filters: int, naabb: int, nrbound: int, nmargin: int):
    @wp.kernel(module='unique', enable_backward=False)
    def query(
        ngeom: int, nbody: int,
        geom_type: wp.array[int], body_of_geom: wp.array[int],
        aabb: wp.array3d[wp.vec3], rbound: wp.array2d[float], margin: wp.array2d[float],
        pairids: wp.array[wp.vec2i],
        geom_pos: wp.array2d[wp.vec3], geom_mat: wp.array2d[wp.mat33], rank: wp.array2d[int],
        body_pos: wp.array2d[wp.vec3], body_mat: wp.array2d[wp.mat33],
        bvh_ids: wp.array[wp.uint64], body_offsets: wp.array[int], geom_ids: wp.array[int],
        capacity: int, ncollision: wp.array[int],
        pairs: wp.array[wp.vec2i], ids: wp.array[wp.vec2i], worlds: wp.array[int],
    ):
        world, g1 = wp.tid()
        radius = rbound[0, g1]
        if radius <= 0.0:
            return
        radius += wp.max(margin[0, g1], 0.0)
        # Padding makes the extra BVH test conservative at float32 boundaries.
        # Native acceptance uses its original bounds/margins unchanged.
        radius += 1.0e-5 * (1.0 + radius)
        half = wp.vec3(radius, radius, radius)
        own_body = body_of_geom[g1]
        for other_body in range(nbody):
            if other_body == own_body or bvh_ids[other_body] == wp.uint64(0):
                continue
            center = wp.transpose(body_mat[world, other_body]) @ (
                geom_pos[world, g1] - body_pos[world, other_body])
            search = wp.bvh_query_aabb(bvh_ids[other_body], center-half, center+half)
            leaf = int(0)
            while wp.bvh_query_next(search, leaf):
                g2 = geom_ids[body_offsets[other_body] + leaf]
                if g2 <= g1:
                    continue
                index = upper_tri_index(ngeom, g1, g2)
                pairid = pairids[index]
                # Sensor overrides are emitted once through the special list.
                if pairid[1] >= 0 or pairid[0] < -1:
                    continue
                first, second = g1, g2
                if rank[world,second] < rank[world,first]:
                    first, second = second, first
                if wp.static(native._broadphase_filter(filters, naabb, nrbound, nmargin))(
                    aabb, rbound, margin, geom_pos, geom_mat, first, second, world
                ):
                    native._add_geom_pair(geom_type, pairids, capacity, first, second, world, index,
                                          ncollision, pairs, ids, worlds)
    return query


@cache_kernel
def _special_kernel(filters: int, naabb: int, nrbound: int, nmargin: int):
    @wp.kernel(module='unique', enable_backward=False)
    def special(
        ngeom: int, geom_type: wp.array[int],
        aabb: wp.array3d[wp.vec3], rbound: wp.array2d[float], margin: wp.array2d[float],
        pairids: wp.array[wp.vec2i], geom_pos: wp.array2d[wp.vec3], geom_mat: wp.array2d[wp.mat33], rank: wp.array2d[int],
        special_pairs: wp.array[wp.vec2i], capacity: int, ncollision: wp.array[int],
        pairs: wp.array[wp.vec2i], ids: wp.array[wp.vec2i], worlds: wp.array[int],
    ):
        world, item = wp.tid()
        pair = special_pairs[item]
        g1, g2 = pair[0], pair[1]
        index = upper_tri_index(ngeom, g1, g2)
        pairid = pairids[index]
        first, second = g1, g2
        if rank[world,second] < rank[world,first]:
            first, second = second, first
        if pairid[0] >= -1 or pairid[1] >= 0:
            if pairid[1] >= 0 or wp.static(native._broadphase_filter(filters, naabb, nrbound, nmargin))(
                aabb, rbound, margin, geom_pos, geom_mat, first, second, world
            ):
                native._add_geom_pair(geom_type, pairids, capacity, first, second, world, index,
                                      ncollision, pairs, ids, worlds)
    return special


class RigidLocalBVH:
    """Own every BVH and buffer for as long as a capturing graph uses it."""
    def __init__(self, cpu_model, model, data):
        if any(x.shape[0] != 1 for x in [model.geom_rbound, model.geom_margin, model.geom_aabb]):
            raise UnsupportedRigidBVH('Rigid BVH requires fixed geometry across speculative worlds')
        if model.nflex or not model.opt.broadphase_filter & BroadphaseFilter.SPHERE:
            raise UnsupportedRigidBVH('Rigid BVH requires rigid geoms and the native sphere filter')
        if model.opt.broadphase not in (BroadphaseType.SAP_TILE,BroadphaseType.SAP_SEGMENTED):
            raise UnsupportedRigidBVH('Rigid BVH replaces native SAP only; retain the native NXN path')
        self.model, self.data = model, data
        self.owners = []
        bodyids = np.asarray(cpu_model.geom_bodyid, dtype=np.int32)
        radii = model.geom_rbound.numpy()[0]
        margins = model.geom_margin.numpy()[0]
        finite = radii > 0
        bvhids = np.zeros(cpu_model.nbody, dtype=np.uint64)
        offsets = np.zeros(cpu_model.nbody, dtype=np.int32)
        ordered = []
        # The native geom_xpos is the transformed compiled geom_pos. Geometry
        # radii and margins are the identical native bounding-sphere quantities.
        for body in range(cpu_model.nbody):
            geoms = np.flatnonzero((bodyids == body) & finite)
            offsets[body] = len(ordered)
            if not len(geoms):
                continue
            ordered.extend(geoms.tolist())
            centers = np.asarray(cpu_model.geom_pos[geoms], dtype=np.float32)
            extent = radii[geoms] + np.maximum(margins[geoms], 0.)
            extent += 1.e-5 * (1. + np.abs(centers).max(axis=1) + extent)
            low = wp.array(centers-extent[:,None], dtype=wp.vec3, device=data.qpos.device)
            high = wp.array(centers+extent[:,None], dtype=wp.vec3, device=data.qpos.device)
            tree = wp.Bvh(low, high)
            self.owners.append((tree, low, high))
            bvhids[body] = tree.id
        self.bvh_ids = wp.array(bvhids, dtype=wp.uint64, device=data.qpos.device)
        self.offsets = wp.array(offsets, dtype=int, device=data.qpos.device)
        self.geom_ids = wp.array(np.array(ordered,dtype=np.int32), dtype=int, device=data.qpos.device)
        self.body_ids = wp.array(bodyids, dtype=int, device=data.qpos.device)
        special = set()
        for first, second in zip(cpu_model.pair_geom1, cpu_model.pair_geom2):
            if bodyids[first] == bodyids[second]:
                special.add((min(int(first),int(second)),max(int(first),int(second))))
        for g1 in np.flatnonzero(~finite):
            for g2 in range(cpu_model.ngeom):
                if g1 != g2:
                    special.add((min(int(g1),g2), max(int(g1),g2)))
        # Sensor collision pairs bypass spatial filtering in the native path.
        # Materialize only those indices, not a second full geom-pair table.
        import torch
        sensor_indices = torch.nonzero(wp.to_torch(model.nxn_pairid)[:,1] >= 0).flatten()
        if sensor_indices.numel():
            raise UnsupportedRigidBVH('Collision-distance sensor overrides must retain native SAP')
        pairs = np.asarray(sorted(special),dtype=np.int32).reshape(-1,2)
        self.special_pairs = wp.array(pairs,dtype=wp.vec2i,device=data.qpos.device)
        self.model_geoms = int(cpu_model.ngeom)
        self.model_bodies = int(cpu_model.nbody)
        self.projection_lower = wp.empty((data.nworld,model.ngeom,2),dtype=float,device=data.qpos.device)
        self.projection_upper = wp.empty((data.nworld,model.ngeom),dtype=float,device=data.qpos.device)
        self.sort_index = wp.empty((data.nworld,model.ngeom,2),dtype=int,device=data.qpos.device)
        self.segmented_index = wp.empty(data.nworld+1 if model.opt.broadphase==BroadphaseType.SAP_SEGMENTED else 0,
                                        dtype=int,device=data.qpos.device)
        self.rank = wp.empty((data.nworld,model.ngeom),dtype=int,device=data.qpos.device)
        self.project_kernel = native._sap_project(model.opt.broadphase)

    def __call__(self, model, data, ctx):
        if model is not self.model or data is not self.data:
            raise ValueError('Collision backend called with a different environment')
        # Preserve native SAP's ordering of equal-type narrowphase inputs.
        # Only its expensive all-sweep enumeration is replaced by rigid BVHs.
        direction=wp.normalize(wp.vec3(0.5935,0.7790,0.1235))
        lower=self.projection_lower.reshape((-1,model.ngeom))
        order=self.sort_index.reshape((-1,model.ngeom))
        wp.launch(self.project_kernel,dim=(data.nworld,model.ngeom),
                  inputs=[model.ngeom,model.geom_rbound,model.geom_margin,data.geom_xpos,data.nworld,direction],
                  outputs=[lower,self.projection_upper,order,self.segmented_index])
        if model.opt.broadphase==BroadphaseType.SAP_TILE:
            wp.launch_tiled(native._segmented_sort(model.ngeom),dim=data.nworld,
                            inputs=[lower,order],outputs=[lower,order],block_dim=model.block_dim.segmented_sort)
        else:
            wp.utils.segmented_sort_pairs(lower,order,data.nworld*model.ngeom,self.segmented_index)
        wp.launch(_invert_order,dim=(data.nworld,model.ngeom),inputs=[order],outputs=[self.rank])
        common = [model.geom_type, model.geom_aabb, model.geom_rbound, model.geom_margin,
                  model.nxn_pairid, data.geom_xpos, data.geom_xmat,self.rank]
        outputs = [data.ncollision, ctx.collision_pair, ctx.collision_pairid, ctx.collision_worldid]
        key = (int(model.opt.broadphase_filter),model.geom_aabb.shape[0],
               model.geom_rbound.shape[0],model.geom_margin.shape[0])
        wp.launch(_query_kernel(*key), dim=(data.nworld,self.model_geoms), inputs=[
            self.model_geoms,self.model_bodies,common[0],self.body_ids,*common[1:],
            data.xpos,data.xmat,self.bvh_ids,self.offsets,self.geom_ids,data.naconmax], outputs=outputs)
        if self.special_pairs.shape[0]:
            wp.launch(_special_kernel(*key), dim=(data.nworld,self.special_pairs.shape[0]),
                      inputs=[self.model_geoms,*common,self.special_pairs,data.naconmax],outputs=outputs)


def install(cpu_model,model,data):
    """Route this environment only; other native environments retain SAP/NXN.

    Buffers live on their owning Data, so retiring an environment/graph releases
    its BVHs without a global owner registry. Only declared unsupported model
    capabilities use native SAP; compiler/runtime errors are never suppressed.
    """
    try:
        owner=RigidLocalBVH(cpu_model,model,data)
    except UnsupportedRigidBVH as exc:
        return dict(enabled=False,reason=str(exc),native_broadphase_retained=True)
    if not hasattr(native,'_dex_original_sap_broadphase'):
        native._dex_original_sap_broadphase=native.sap_broadphase
        def dispatch(m,d,ctx):
            active=getattr(d,'_dex_rigid_local_bvh',None)
            if active is None:
                return native._dex_original_sap_broadphase(m,d,ctx)
            return active(m,d,ctx)
        native.sap_broadphase=dispatch
    data._dex_rigid_local_bvh=owner
    return dict(enabled=True,kind='rigid-local BVH with native SAP pair orientation and filters',
                local_trees=len(owner.owners),special_pairs=owner.special_pairs.shape[0],
                physical_geometry_or_parameters_changed=False)
