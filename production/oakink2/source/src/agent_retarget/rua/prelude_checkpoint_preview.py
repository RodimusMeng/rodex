"""Compile an inexpensive visual preview of the selected coarse Prelude scene."""
from pathlib import Path
import sys

import numpy as np

from agent_retarget.rgbd import observations
from agent_retarget.rgbd.rgbd_contract import relative_file
from .prelude_delivery import bind, read


def measure_fixed_joins(model, data, groups, relations):
    """Measure only explicitly declared assembly edges between fixed parts."""
    import mujoco

    findings=[]
    for row in relations:
        if row['kind']!='attachment':
            continue
        subject,reference=row['subject'],row['reference']
        distances=[(mujoco.mj_geomDistance(model,data,model.geom(a).id,model.geom(b).id,.25,None),a,b)
                   for a in groups.get(subject,[]) for b in groups.get(reference,[]) if a!=b]
        pair=min(distances) if distances else None
        findings.append(dict(scene_relation=row['id'],subject=subject,reference=reference,
                      signed_clearance_m=float(pair[0]) if pair else None,
                      closest_compiled_pair=list(pair[1:]) if pair else None,
                      source_check=row['check']))
    return findings


def preview_model_receipt(model, output, *, reusable=False):
    # Reusable attachment diagnostics may need to open the exact MJB later.
    # A render-only preview is a completed in-memory observation, not a
    # scene handoff. Its receipt carries the exact serialized model digest.
    import hashlib
    import mujoco
    if reusable:
        path = Path(output) / 'PREVIEW_MODEL.mjb'
        mujoco.mj_saveModel(model, str(path), None)
        return bind(path)
    size = mujoco.mj_sizeModel(model)
    payload = np.empty(size, dtype=np.uint8)
    mujoco.mj_saveModel(model, None, payload)
    return dict(storage='render_only', sha256=hashlib.sha256(payload).hexdigest(), bytes=int(size))


def render_preview(request, output):
    import mujoco
    import trimesh
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from agent_retarget.common import dump
    from agent_retarget.retarget.demo_media import PANEL_WIDTH, PANEL_HEIGHT, comparison_frame
    from agent_retarget.retarget.media_scene import (configure_oakink_scene_display, readable_display,
                                                     render_readable_frame)
    from agent_retarget.rgbd.estimate_inspection import hand_binding
    from agent_retarget.rgbd.moving_camera import relative_camera_poses
    from agent_retarget.rgbd.object_tracks import load as load_tracks
    from agent_retarget.rgbd.observed_scene import add_supports, compiled_support_measurements
    from agent_retarget.rgbd.scene_geometry import validate_scene
    from agent_retarget.rgbd.visual_object import clearance_over_support
    from agent_retarget.rgbd.work_surface_appearance import surface_color
    from agent_retarget.scene_init.background import load_prelude_assembly
    from agent_retarget.scene_init.pipeline import Settings, add_passive_body

    inputs = request['inputs']
    source_path, metric_path, scene_path = (Path(inputs[key]['path']) for key in ('source','metric','scene'))
    source, metric = [observations.load(path) for path in (source_path, metric_path)]
    scene = validate_scene(scene_path)
    world = np.asarray(scene['T_world_camera_estimated'])
    times = [row['source_time_s'] for row in source['frames']]
    if [row['source_time_s'] for row in metric['frames']]!=times:
        raise ValueError('Assembled preview inputs must use the same original frame clock')
    camera = scene.get('camera_trajectory')
    poses = world @ (relative_camera_poses(camera,source_path,source['frames']) if camera
                      else np.repeat(np.eye(4)[None],len(times),axis=0))
    if canonical := request.get('canonical'):
        from .prelude_checkpoint import read_motion_draft
        from agent_retarget.scene_init.source import world_from_source

        read_motion_draft(canonical,request)
        with np.load(canonical['MOTION.npz']['path'],allow_pickle=False) as archive:
            object_ids=list(map(str,archive['object_ids']))
            transforms=archive['object_transforms']
            canonical_clock=archive['source_time_s']
            canonical_world=world_from_source(archive)
        with np.load(canonical['GEOMETRY.npz']['path'],allow_pickle=False) as archive:
            hand_tracks={side:archive[side+'_joints'] for side in request['active_hands']}
        canonical_indices=np.searchsorted(canonical_clock,times)
        if (np.any(canonical_indices>=len(canonical_clock))
                or not np.array_equal(canonical_clock[canonical_indices],times)
                or object_ids!=[row['object_id'] for row in metric['object_assets']]
                or not np.allclose(canonical_world,world,atol=1e-10,rtol=0)):
            raise ValueError('Canonical coarse poses and hand joints must bind the same scene, object IDs and clock')

        def samples(index):
            index=canonical_indices[index]
            return (world, dict(zip(object_ids,transforms[index],strict=True)),
                    {side:values[index] for side,values in hand_tracks.items()})
    else:
        hands = read(inputs['hands'])
        objects, _ = load_tracks(inputs['objects']['path'],metric_path)
        hand_binding(metric_path,metric,Path(inputs['hands']['path']),hands)
        if any([row['source_time_s'] for row in stream['frames']]!=times for stream in (hands,objects)):
            raise ValueError('Source estimates must bind the original frame clock')

        def samples(index):
            return (poses[index],{row['object_id']:np.asarray(row['T_camera_object'])
                for row in objects['frames'][index]['object_estimates']},
                {row['side_estimate']:np.asarray(row['joints_camera_m'])
                for row in hands['frames'][index]['hands'] if row['wrist_valid']})
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name='floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.1],
                            rgba=[0,0,0,0],contype=0,conaffinity=0)
    supports = add_supports(spec,scene_path,world,output/'supports',Settings())
    appearance = scene.get('tracked_asset_appearance',{})
    assets, report, part_groups = {}, {}, {}
    for i,row in enumerate(metric['object_assets']):
        identity = row['object_id']
        mesh = relative_file(metric_path.parent,row['mesh'])
        geometry = trimesh.load(mesh,force='mesh',process=False,skip_materials=True)
        if (not len(geometry.vertices) or not np.isfinite(geometry.vertices).all()
                or np.any(geometry.extents<=0)):
            raise ValueError(f'{identity} has invalid or degenerate tracking geometry')
        name = f'preview_asset_{i}'
        spec.add_mesh(name=name,file=str(mesh))
        node = spec.worldbody.add_body(name=name,mocap=True)
        node.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=name,contype=0,conaffinity=0,
                      rgba=surface_color(appearance.get(identity),[.72,.75,.81,1]))
        assets[identity]=(name,geometry)
        part_groups[identity]=[name]
        report[identity] = dict(mesh=bind(mesh),bounds_m=geometry.bounds.tolist(),
                                extents_m=geometry.extents.tolist(),appearance=appearance.get(identity))
    fixed_geometries={}
    if assembly := request.get('fixture_assembly'):
        assembly_parts = load_prelude_assembly(assembly,source_path,scene_path)
        for i,row in enumerate(assembly_parts,len(assets)):
            identity = row['object_id']
            pose=np.asarray(row['initial_transform_world'])
            binding,_=add_passive_body(spec,identity,i,pose,row['mesh_path'],row['collision_paths'],Settings(),
                             fixed_environment=row['environment_stationary'],
                             visual_rgba=row.get('visual_rgba'),native_appearance=row.get('native_appearance'))
            if row['environment_stationary']:
                fixed_geometries[identity]=[g.name for g in spec.body(binding['body_name']).geoms if g.contype]
            part_groups[identity]=[g.name for g in spec.body(binding['body_name']).geoms]
            geometry=trimesh.load(row['mesh_path'],force='mesh',process=False,skip_materials=True)
            report[identity]=dict(mesh=bind(row['mesh_path']),extents_m=geometry.extents.tolist(),
                position_world_m=pose[:3,3].tolist(),stationary=row['environment_stationary'],
                appearance=row.get('native_appearance') or row.get('visual_rgba'))
    hand_names = {}
    for side in request['active_hands']:
        names = [f'preview_{side}_{i}' for i in range(21)]
        hand_names[side]=names
        color=[.22,.80,.60,1.] if side=='left' else [.32,.56,.93,1.]
        for i,name in enumerate(names):
            body=spec.worldbody.add_body(name=name,mocap=True)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[.007 if i==0 else .004],
                          contype=0,conaffinity=0,rgba=color)
    world_supports=[]
    for component in scene['supports']:
        vertices=np.asarray(component['vertices_camera_m'])@world[:3,:3].T+world[:3,3]
        world_supports.append(dict(vertices_camera_m=vertices,
                                     normal_camera=world[:3,:3]@component['normal_camera']))
    useful=np.concatenate([row['vertices_camera_m'] for row in world_supports])
    defaults=configure_oakink_scene_display(spec,useful)
    model=spec.compile()
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    support_checks=compiled_support_measurements(model,data,scene['supports'],supports['surface_meshes'],world)
    joins, attachment_sites = [], []
    if inputs.get('source_task_card') and inputs.get('scene_plan'):
        compiled={row['component_id']:row['geom_names'] for row in supports['surface_meshes']}
        for row in read(inputs['scene_plan'])['entities']:
            components=row.get('support_component_ids',[])
            if components:
                fixed_geometries[row['entity']]=[g for key in components for g in compiled.get(key,[])]
                names=fixed_geometries[row['entity']]
                part_groups[row['entity']]=names+[name+'_visual' for name in names
                    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name+'_visual')>=0]
        card=read(inputs['source_task_card'])['card']
        setup=card.get('scene_setup') or {}
        joins=measure_fixed_joins(model,data,fixed_geometries,setup.get('relations',[]))
        attachment_sites=setup.get('attachment_sites', [])
    model_receipt=preview_model_receipt(model,output,reusable=bool(attachment_sites))
    view,display=readable_display(model,useful,envelope=useful,
        envelope_policy=dict(authority='selected finite task supports'),
        source_camera_transform=poses[0] if camera else source['camera'].get('T_model_camera'))
    frames=[]
    with mujoco.Renderer(model,height=PANEL_HEIGHT,width=PANEL_WIDTH) as renderer:
        for index in request['frames']:
            timestamp=times[index]
            transform,object_rows,hand_rows=samples(index)
            data.mocap_pos[:]=[0,0,-5]
            data.mocap_quat[:]=[1,0,0,0]
            measured={}
            for identity,coordinates in object_rows.items():
                name,geometry=assets[identity]
                pose=transform@coordinates
                mid=model.body(name).mocapid[0]
                data.mocap_pos[mid]=pose[:3,3]
                data.mocap_quat[mid]=Rotation.from_matrix(pose[:3,:3]).as_quat(scalar_first=True)
                points=geometry.vertices@pose[:3,:3].T+pose[:3,3]
                measured[identity]=dict(position_world_m=pose[:3,3].tolist(),
                    clearances_m={c['component_id']:clearance_over_support(points,s)
                                  for c,s in zip(scene['supports'],world_supports,strict=True)})
            hand_status={}
            for side,joints in hand_rows.items():
                if side not in hand_names:
                    continue
                if joints.shape!=(21,3) or not np.isfinite(joints).all():
                    continue
                for name,point in zip(hand_names[side],joints@transform[:3,:3].T+transform[:3,3],strict=True):
                    data.mocap_pos[model.body(name).mocapid[0]]=point
                hand_status[side]=dict(wrist_world_m=data.mocap_pos[model.body(hand_names[side][0]).mocapid[0]].tolist())
            mujoco.mj_forward(model,data)
            image=render_readable_frame(renderer,data,view,display['background_rgb'])
            with Image.open(relative_file(source_path.parent,source['frames'][index]['rgb'])) as original:
                rgb=np.asarray(original.convert('RGB'))
            panel=comparison_frame(rgb,[('COMPILED COARSE SCENE',image)],timestamp,
                                   footer=('Prelude preview | Sealed canonical coarse arrays' if canonical
                                           else 'Diagnostic | Unreconciled source estimates'))
            path=output/f'frame_{index:06d}.jpg'
            Image.fromarray(panel).save(path,quality=90)
            frames.append(dict(frame_index=index,source_time_s=timestamp,image=bind(path),
                               object_poses=measured,observed_hands=hand_status))
            if attachment_sites:
                frames[-1]['attachment_state'] = dict(
                    qpos=data.qpos.tolist(),mocap_pos=data.mocap_pos.tolist(),mocap_quat=data.mocap_quat.tolist())
    attachment_entities={row[key] for row in attachment_sites for key in ('subject','reference')}
    interface_geometry={}
    for ident in sorted(attachment_entities):
        rows=[]
        for name in part_groups.get(ident,[]):
            gid=model.geom(name).id
            rows.append(dict(name=name,body=model.body(int(model.geom_bodyid[gid])).name,
                             rgba=model.geom_rgba[gid].tolist(),collision=bool(
                                 model.geom_contype[gid] or model.geom_conaffinity[gid])))
        interface_geometry[ident]=rows
    dump(output/'PREVIEW.json',dict(request=request,model=model_receipt,assets=report,frames=frames,
         supports=supports,compiled_support_checks=support_checks,attachment_checks=joins,display=display,build_display=defaults,physics_steps=0,
         attachment_sites=attachment_sites,interface_geometry=interface_geometry,
         motion_authority='sealed_coarse_arrays' if canonical else 'unreconciled_source_estimates'))


if __name__ == '__main__':
    request,output=map(Path,sys.argv[1:])
    import json
    render_preview(json.loads(request.read_text()),output)
