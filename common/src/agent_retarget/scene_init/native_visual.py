"""Read-only visual mesh export from a compiled passive native MJCF asset.

Use MuJoCo's compiled transforms (including nested frames and mesh centering).
The mesh is a perception input only; execution imports the original native
model with the existing scene asset adapter, retaining its collision topology.
"""
from pathlib import Path
import json
import numpy as np

from .assets import sha


def export(model_path, output, object_id, *, evidence, input_sha256):
    import mujoco
    import trimesh
    model_path, output = Path(model_path).resolve(), Path(output).resolve()
    for path, signature in input_sha256.items():
        if sha(path) != signature:
            raise ValueError('Native asset dependency changed')
    if input_sha256.get(str(model_path)) != sha(model_path) or not evidence:
        raise ValueError('Bind native model and dependency provenance before export')
    model = mujoco.MjModel.from_xml_path(str(model_path))
    roots = [i for i in range(1, model.nbody) if model.body_parentid[i] == 0]
    if model.nu or len(roots) != 1:
        raise ValueError('A passive single-root object asset is required')
    root = roots[0]
    free = [j for j in range(model.njnt) if model.jnt_bodyid[j] == root
            and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError('Tracked native asset requires its declared root free joint')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    root_R = data.xmat[root].reshape(3,3); root_p = data.xpos[root]
    parts = []; included = []
    for i in range(model.ngeom):
        if model.geom_bodyid[i] == 0:
            raise ValueError('An object asset may not provide a hidden world support')
        material = model.geom_matid[i]
        rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[i]
        if rgba[3] <= 0 or model.geom_rgba[i,3] <= 0:
            continue
        kind = model.geom_type[i]; size = model.geom_size[i]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[i]
            va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            mesh = trimesh.Trimesh(vertices=model.mesh_vert[va:va+vn].copy(),
                faces=model.mesh_face[fa:fa+fn].copy(), process=False)
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=2*size)
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            mesh = trimesh.creation.cylinder(radius=size[0], height=2*size[1], sections=64)
        elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            mesh = trimesh.creation.icosphere(subdivisions=3)
            mesh.apply_scale(size[0] if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size)
        else:
            raise ValueError('Native visible primitive has no registered visual exporter: '+str(int(kind)))
        mesh.vertices = ((mesh.vertices @ data.geom_xmat[i].reshape(3,3).T
            + data.geom_xpos[i] - root_p) @ root_R)
        mesh.visual.vertex_colors = np.tile(np.rint(np.clip(rgba,0,1)*255).astype(np.uint8),(len(mesh.vertices),1))
        parts.append(mesh); included.append(model.geom(i).name)
    if not parts:
        raise ValueError('No visible geometry in native asset')
    output.mkdir(parents=True, exist_ok=False)
    mesh = trimesh.util.concatenate(parts); path = output/'visual.obj'; mesh.export(path)
    record = dict(kind='native_mechanism', component_ids=[object_id], root_component_id=object_id,
        model_path=str(model_path), model_sha256=sha(model_path),
        body_mapping={object_id:model.body(root).name},
        mechanism=dict(kind='native_passive',free_joints={object_id:model.joint(free[0]).name}),
        evidence=evidence, input_sha256=input_sha256,
        visual_mesh=str(path), visual_mesh_sha256=sha(path))
    (output/'ASSET.json').write_text(json.dumps(record, indent=2))
    (output/'VISUAL_EXPORT.json').write_text(json.dumps(dict(
        object_id=object_id, coordinate_frame='Native root-body local frame at declared default passive joints',
        model_sha256=sha(model_path), included_geoms=included, vertices=len(mesh.vertices), faces=len(mesh.faces),
        primitive_tessellation=dict(cylinder_sections=64, sphere_subdivisions=3),
        appearance='Native RGBA; texture images are not exported',
        physical_model_modified=False, perception_mesh_only=True), indent=2))
    return record
