"""Probe the SAME collision surfaces used by the region-grasp mutation tool."""
from pathlib import Path
import json
import numpy as np

def inspect(prepared, execution, object_id, hand, version, time_s, state, rays):
    import mujoco
    from compiled_collision_surfaces import CompiledCollisionSurfaces
    from agent_retarget.common import digest
    from agent_retarget.retarget.robot_binding import hands
    from scipy.spatial import ConvexHull
    from agent_retarget.retarget.rigid_object import component
    if state not in ('target','actual'):raise ValueError('state must be target or actual')
    if not isinstance(rays,list) or len(rays)>24:raise ValueError('Use up to 24 purposeful rays')
    p=Path(prepared);e=Path(execution);m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));d=mujoco.MjData(m)
    bindings=json.loads((p/'BINDINGS.json').read_text());matches=[b for b in bindings if b['object_id']==object_id]
    if len(matches)!=1:raise ValueError('Use exact unambiguous current object identity')
    body=int(matches[0]['body_id']);z=dict(np.load(p/'reference.npz' if state=='target' else e/'execution.npz'))
    ts=z['time_s' if state=='target' else 'reference_source_time_s'];idx=int(np.argmin(abs(ts-time_s)))
    d.qpos[:]=z['qpos'][idx]
    if 'qvel'in z:d.qvel[:]=z['qvel'][idx]
    mujoco.mj_forward(m,d);surfaces=CompiledCollisionSurfaces(m,d,body)
    R=d.xmat[body].reshape(3,3);origin=d.xpos[body];rigid=component(m,d,body);com=rigid['com_world_m']
    hits=[]
    for row in rays:
        s=np.asarray(row['origin_object_m'],float);direction=np.asarray(row['direction_object'],float)
        if s.shape!=(3,)or direction.shape!=(3,)or not np.isfinite([s,direction]).all()or np.linalg.norm(direction)<1e-10:
            raise ValueError('Each ray needs finite 3D origin and nonzero direction')
        try:
            hit=surfaces.ray(s,direction);gid=hit['geometry_id'];point=np.asarray(hit['point']);normal=np.asarray(hit['normal'])
            hits.append(dict(label=str(row.get('label','')),hit=True,point_object_m=point.tolist(),outward_normal_object=normal.tolist(),
                             point_world_m=(origin+R@point).tolist(),outward_normal_world=(R@normal).tolist(),
                             lever_world_from_COM_m=(origin+R@point-com).tolist(),object_geom=m.geom(gid).name,
                             mesh_id=hit['mesh_id'],friction_of_object_geom=m.geom_friction[gid].tolist(),distance_m=hit['distance_m']))
        except ValueError as exc:hits.append(dict(label=str(row.get('label','')),hit=False,reason=str(exc)))
    geoms=[]
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) not in surfaces.body_ids:continue
        rec=dict(name=m.geom(gid).name,type=int(m.geom_type[gid]),collision_enabled=bool(m.geom_contype[gid]or m.geom_conaffinity[gid]),size=m.geom_size[gid].tolist(),friction=m.geom_friction[gid].tolist(),position_world_m=d.geom_xpos[gid].tolist(),rotation_world=d.geom_xmat[gid].reshape(3,3).tolist())
        if m.geom_type[gid]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=int(m.geom_dataid[gid]);a=int(m.mesh_vertadr[mid]);v=np.asarray(m.mesh_vert[a:a+int(m.mesh_vertnum[mid])],float)
            rec.update(mesh_id=mid,vertex_count=len(v),convex_hull_volume_m3=None)
            if not rec['collision_enabled']:
                rec['volume_authority']='Visual mesh only; no physical convex-piece volume inferred'
            elif len(v)<4 or np.linalg.matrix_rank(v-v.mean(0))<3:
                rec['volume_authority']='Degenerate mesh; volume unavailable, never substituted as zero'
            else:
                rec.update(convex_hull_volume_m3=float(ConvexHull(v).volume),volume_authority='One compiled convex piece; overlaps/cavities mean sums are NOT object material volume')
        geoms.append(rec)
    robot=hands(m)[hand];joints=robot['wrist_joints']+robot['finger_joints']
    return dict(reference_version=version,state=state,requested_time_s=float(time_s),actual_sample_time_s=float(ts[idx]),
                mass_kg=rigid['mass_kg'],mass_scope=rigid['authority'],
                COM_object_m=rigid['COM_object_m'].tolist(),COM_world_m=com.tolist(),inertia_world_kg_m2=rigid['inertia_world_kg_m2'].tolist(),
                gravity_world_m_s2=m.opt.gravity.tolist(),collision_authority=surfaces.description(),mesh_probes=hits,object_geometries=geoms,
                joints=[dict(name=m.joint(j).name,qpos=float(d.qpos[m.jnt_qposadr[j]]),axis=m.jnt_axis[j].tolist(),range=m.jnt_range[j].tolist())for j in joints],
                material_authority='Compiled coefficients; material identity/density cannot be inferred from RGB or convex-hull volume alone',
                input_sha256={str(q):digest(q)for q in [p/'model.mjb',p/'BINDINGS.json',p/'reference.npz',e/'execution.npz']},accepted=False)
