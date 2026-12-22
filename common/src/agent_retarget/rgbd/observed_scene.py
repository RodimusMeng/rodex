"""Assemble finite sensor-grounded collision geometry into a fresh scene.

The scene producer lives in scene.py. No implicit horizontal-plane or
trajectory-supported fallback is generated here. Frozen old runtimes retain
all their original code; this assembler never edits an active model.
"""
from pathlib import Path
import json
import numpy as np
from .rgbd_contract import InputError
from .visual_evidence import digest


def inspect_compiled_supports(source, prepared):
    """Compare visible source support boundaries to the current native collider."""
    import mujoco
    from agent_retarget.scene_init.source import world_from_source

    prepared = Path(prepared)
    scene = getattr(source, 'observed_scene', None)
    binding_path = prepared/'OBSERVED_SCENE_BINDING.json'
    supports_path = prepared/'SUPPORTS.json'
    if not scene or not binding_path.is_file() or not supports_path.is_file():
        return None
    saved = json.loads(supports_path.read_text())
    mesh_rows = saved.get('surface_meshes')
    if not mesh_rows:
        return None
    scene_sha = digest(scene)
    binding = json.loads(binding_path.read_text())
    if scene_sha != binding['observed_scene_sha256'] or scene_sha != saved['observed_scene_sha256']:
        raise InputError('Current support collider uses another observed scene; rebuild the same candidate with the selected scene')
    model_path = prepared/'model.mjb'
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    transform = world_from_source(source.motion)
    supports = json.loads(scene.read_text())['supports']
    result = compiled_support_measurements(model,data,supports,mesh_rows,transform)
    return dict(observed_scene_sha256=scene_sha, compiled_model_sha256=digest(model_path), components=result,
                scope='Compiled support registration. Source-image fit, hand clearance and physical support require separate checks.')


def compiled_support_measurements(model, data, supports, mesh_rows, transform):
    """Measure current collision surfaces and their rendered appearance on the same model."""
    import mujoco

    if len(supports) != len(mesh_rows):
        raise InputError('Current support collider inventory differs from the selected observed scene')
    result = []
    for index, (support, mesh_row) in enumerate(zip(supports, mesh_rows)):
        if mesh_row['component_id'] != support['component_id']:
            raise InputError('Current support collider order differs from the selected observed scene')
        name = f'support_observed_{index:03d}'
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0 or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            raise InputError(f'Current model does not contain the observed support mesh {name}')
        mesh_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh_id]
        stop = start + model.mesh_vertnum[mesh_id]
        vertices = (model.mesh_vert[start:stop] @ data.geom_xmat[geom_id].reshape(3, 3).T
                    + data.geom_xpos[geom_id])
        expected = np.asarray(support['vertices_camera_m']) @ transform[:3, :3].T + transform[:3, 3]
        normal = transform[:3, :3] @ np.asarray(support['normal_camera'])
        separation = np.linalg.norm(expected[:, None, :] - vertices[None, :, :], axis=2)
        plane_distances = (vertices - expected[0]) @ normal
        visual_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name+'_visual')
        shown=visual_id if visual_id>=0 else geom_id
        appearance=support.get('appearance') or {}
        appearance_report=dict(rgba=model.geom_rgba[shown].tolist(),
            source_rgb=appearance.get('rgb'),style=appearance.get('finish'),
            texture_bound=bool(appearance.get('texture') and model.geom_matid[shown]>=0))
        result.append(dict(component_id=support['component_id'], geom=name,
            outline=mesh_row.get('outline'), top_center_world_m=expected.mean(axis=0).tolist(),
            collision_extent_world_xyz_m=np.ptp(vertices,axis=0).tolist(),appearance=appearance_report,
            contact_masks=[int(model.geom_contype[geom_id]), int(model.geom_conaffinity[geom_id])],
            outward_normal_world=normal.tolist(),
            observed_boundary_world_m=expected.tolist(),
            maximum_distance_from_boundary_vertex_to_compiled_vertex_m=float(separation.min(axis=1).max()),
            compiled_extents_along_observed_normal_m=[float(plane_distances.min()), float(plane_distances.max())]))
    return result


def add_supports(spec, record_path, world, folder, cfg, *, diagnostic=False):
    """Bind finite sensor surfaces to a fresh scene; no fallback floor/disks."""
    import mujoco
    import trimesh
    record_path=Path(record_path);record=json.loads(record_path.read_text())
    allowed=('proposed','inconsistent') if diagnostic else ('proposed',)
    if record.get('state') not in allowed or not record.get('supports'):
        raise InputError('Observed support geometry remains unresolved')
    if record.get('object_trajectory_used') is not False or record.get('ground_truth_loaded') is not False:
        raise InputError('Supports must be derived from the declared sensor branch')
    if record.get('schema')=='dex-measured-boundaries-v2':
        from .scene_proposal import validate
        validate(record_path)
    elif record.get('schema') in ('dex-observation-scene-v3','dex-rgb-support-scene-v1'):
        from .scene_geometry import validate_scene
        validate_scene(record_path,require_consistent=not diagnostic)
    else:
        raise InputError('Unknown scene provenance; no unverified geometry fallback')
    for path,expected in record['input_sha256'].items():
        if digest(path)!=expected:raise InputError('Observed scene input changed: '+path)
    T=np.asarray(world);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    from .support_footprint import matches_outline
    files=[]
    for index,component in enumerate(record['supports']):
        polygon=np.asarray(component['vertices_camera_m']);normal=np.asarray(component['normal_camera'])
        thickness=record['settings']['surface_thickness_m']
        vertices=(np.asarray(component['solid_vertices_camera_m']) if 'solid_vertices_camera_m' in component
                  else np.r_[polygon,polygon-thickness*normal])
        vertices=vertices@T[:3,:3].T+T[:3,3]
        mesh=trimesh.convex.convex_hull(vertices)
        path=folder/f'support_{index:03d}.obj';mesh.export(path)
        name=f'support_observed_{index:03d}';spec.add_mesh(name=name,file=str(path.resolve()))
        profile = component.get('round_profile', {})
        outline = ('circle' if profile else 'rectangle'
                   if component.get('shape_fit')=='calibrated_orthogonal_edges' else None)
        if outline and not matches_outline(component,outline):
            raise InputError(f'Observed support {component["component_id"]} has an incomplete {outline} footprint')
        concentric = profile.get('visual_style') == 'light_concentric'
        from .work_surface_appearance import surface_color, texture_mesh
        appearance = component.get('appearance')
        textured = bool(appearance and appearance.get('texture'))
        color = surface_color(appearance,[.85,.74,.57,1] if concentric else [.55,.6,.64,1])
        spec.worldbody.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=name,
            contype=1,conaffinity=3,friction=[cfg.support_friction,.002,0],condim=4,
            rgba=[0.,0.,0.,0.] if textured else color)
        if textured:
            material, _ = texture_mesh(spec,folder,name,mesh,T[:3,:3]@normal,appearance)
            spec.worldbody.add_geom(name=name+'_visual',type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name+'_textured',material=material,contype=0,conaffinity=0,group=0)
        row=dict(component_id=component['component_id'],mesh=str(path.resolve()),sha256=digest(path),
                 geom_names=[name])
        if outline:
            row['outline'] = outline
        if lip := profile.get('physical_rim'):
            row['geom_names'].extend(_add_round_rim(spec,folder,name,profile,lip,normal,T,cfg))
        if concentric:
            _add_concentric_trim(spec, folder, name, profile, normal, T)
        files.append(row)
    for geom in spec.geoms:
        if geom.name=='floor':
            # The robot asset's display grid is not measured environment geometry.
            geom.contype=0;geom.conaffinity=0
            # Do not display an inherited infinite plane as if it were the
            # finite measured environment. This changes appearance only.
            geom.rgba[3]=0
    visual=record['schema']=='dex-rgb-support-scene-v1'
    return dict(provider='Calibrated RGB tracks / finite estimated scene geometry' if visual else 'Registered depth / finite estimated scene geometry',
        geometry_schema=record.get('schema'),hidden_completion_used=record.get('hidden_completion_used',False),
        diagnostic_candidate=diagnostic,sensor_consistent=None if visual else record.get('state')=='proposed',
        observed_scene_sha256=digest(record_path),surface_meshes=files,
        trajectory_supports_used=False,infinite_floor_collision=False,
        inherited_display_floor_visible=False,
        estimated_geometry=True,physical_admission=False)


def _add_concentric_trim(spec, folder, name, profile, normal, world):
    """Show observed concentric markings without adding support contacts."""
    import mujoco
    import trimesh

    radius = profile['radius_m']
    up = world[:3, :3] @ normal
    transform = trimesh.geometry.align_vectors([0., 0., 1.], up)
    transform[:3, 3] = np.asarray(profile['center']) @ world[:3, :3].T + world[:3, 3] + .00005 * up
    for index, fraction in enumerate((.77, .83, .89, .94, .98)):
        trim = f'{name}_visual_trim_{index}'
        path = folder/f'{trim}.obj'
        mesh = trimesh.creation.annulus(radius*(fraction-.007), radius*fraction,
                                        height=.0002, sections=96)
        mesh.apply_transform(transform)
        mesh.export(path)
        spec.add_mesh(name=trim, file=str(path.resolve()))
        spec.worldbody.add_geom(name=trim, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=trim,
                                contype=0, conaffinity=0, rgba=[.73, .62, .46, 1.])



def _add_round_rim(spec, folder, name, profile, lip, normal, world, cfg):
    """Compile a shallow raised rim as convex sloped segments around an open interior."""
    import mujoco
    import trimesh

    radius=float(profile['radius_m'])
    width=float(lip['width_m'])
    height=float(lip['height_m'])
    if not (0 < width < radius and 0 < height <= width):
        raise InputError('Invalid physical rim width or height for '+name)
    if not str(lip.get('authority','')).strip():
        raise InputError('Document the physical rim geometry authority for '+name)
    transform=trimesh.geometry.align_vectors([0.,0.,1.],world[:3,:3]@normal)
    transform[:3,3]=np.asarray(profile['center'])@world[:3,:3].T+world[:3,3]
    names=[]
    angles=np.linspace(0,2*np.pi,33)
    for index,(left,right) in enumerate(zip(angles[:-1],angles[1:])):
        directions=np.array([[np.cos(a),np.sin(a)] for a in (left,right)])
        vertices=np.concatenate([np.c_[directions*r,np.full(2,z)] for r,z in
            ((radius-width,-.001),(radius-width,0.),(radius,-.001),(radius,height))])
        mesh=trimesh.convex.convex_hull(vertices)
        mesh.apply_transform(transform)
        segment=f'{name}_rim_{index:02d}'
        path=folder/f'{segment}.obj'
        mesh.export(path)
        spec.add_mesh(name=segment,file=str(path.resolve()))
        spec.worldbody.add_geom(name=segment,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=segment,
            contype=1,conaffinity=3,friction=[cfg.support_friction,.002,0],condim=4,
            rgba=[.85,.74,.57,1])
        names.append(segment)
    return names


def verify_support_colliders(model, report):
    """Check the actual compiled geoms, including independently compiled support levels and lips."""
    import mujoco

    verified=[]
    seen=set()
    for row in report.get('surface_meshes',()):
        key=row['component_id']
        if key in seen:
            raise InputError('Duplicate compiled support component '+key)
        seen.add(key)
        names=row['geom_names']
        for name in names:
            geom=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
            if geom<0 or model.geom_bodyid[geom]!=0 or not (model.geom_contype[geom] and model.geom_conaffinity[geom]):
                raise InputError(f'Support {key} is missing an enabled world collider {name}')
        verified.append(dict(component_id=key,geom_names=names,collision_enabled=True))
    return verified
