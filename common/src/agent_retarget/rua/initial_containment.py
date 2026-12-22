"""Read-only initial source-object / compiled-container diagnostics.

Samples original metric surfaces in the actual compiled initial body frames.
Envelope membership and material sign are proxies, never a cavity certificate.
"""
from pathlib import Path
import numpy as np
from agent_retarget.common import digest


def inspect(model,data,container_body,container_mesh,container_sha256,objects,*,samples=300):
    import mujoco,trimesh
    from scipy.spatial import cKDTree
    from agent_retarget.scene_init.interaction_geometry import sampled_surface,material_and_envelope
    p=Path(container_mesh).resolve()
    if digest(p)!=container_sha256:raise ValueError('Bound container source mesh changed')
    cb=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,container_body)
    if cb<0:raise ValueError('Unknown actual compiled container body')
    mujoco.mj_forward(model,data)
    mesh=trimesh.load(p,force='mesh',process=False)
    if not len(mesh.vertices) or not len(mesh.faces):raise ValueError('Empty container geometry')
    def visual_error(body,source):
        source_vertices=np.asarray(source.vertices);errors=[]
        for g in np.flatnonzero(model.geom_bodyid==body):
            if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH or model.geom_contype[g] or model.geom_conaffinity[g]:continue
            mid=int(model.geom_dataid[g]);start=int(model.mesh_vertadr[mid]);count=int(model.mesh_vertnum[mid])
            verts=np.asarray(model.mesh_vert[start:start+count],dtype=float)
            rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,model.geom_quat[g]);transformed=verts@rotation.reshape(3,3).T+model.geom_pos[g]
            if len(transformed)==0:continue
            a=cKDTree(source_vertices).query(transformed)[0].max();b=cKDTree(transformed).query(source_vertices)[0].max()
            errors.append(float(max(a,b)))
        return min(errors) if errors else None
    rotation=np.asarray(data.xmat[cb]).reshape(3,3);position=np.asarray(data.xpos[cb]);rows=[]
    for item in objects:
        path=Path(item['mesh']).resolve()
        if digest(path)!=item['sha256']:raise ValueError('Bound manipulated source mesh changed')
        body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,item['body'])
        if body<0:raise ValueError('Unknown compiled manipulated body')
        source=trimesh.load(path,force='mesh',process=False);points=sampled_surface(source,samples)
        world=points@np.asarray(data.xmat[body]).reshape(3,3).T+data.xpos[body]
        local=(world-position)@rotation;signed,envelope=material_and_envelope(mesh,local)
        contacts=[float(c.dist) for c in data.contact if {int(model.geom_bodyid[c.geom1]),int(model.geom_bodyid[c.geom2])}=={cb,body}]
        rows.append(dict(object_id=item['object_id'],body=item['body'],source_mesh_sha256=item['sha256'],
            source_compiled_visual_bidirectional_max_error_m=visual_error(body,source),
            sampled_surface_points=samples,local_bounds_m=[local.min(0).tolist(),local.max(0).tolist()],
            inside_envelope_outside_material_fraction=float((envelope & (signed<0)).mean()),
            sampled_maximum_material_penetration_m=float(np.maximum(signed,0).max()),
            compiled_contact_count=len(contacts),minimum_compiled_contact_distance_m=min(contacts) if contacts else None))
    return dict(container_body=container_body,container_mesh_sha256=container_sha256,
        container_watertight=bool(mesh.is_watertight),container_local_bounds_m=mesh.bounds.tolist(),
        container_world_position_m=position.tolist(),container_world_rotation=rotation.tolist(),
        container_compiled_visual_bidirectional_max_error_m=visual_error(cb,mesh),objects=rows,
        scope='Original sampled surfaces in actual compiled initial body frames; convex-envelope void may include exterior concavities, not a functional-cavity certificate. Contact distances are kinematic, not forces. Sign reliability depends on watertight container. Compare source-calibrated views and actual opening separately; no physics step or GT change.')
