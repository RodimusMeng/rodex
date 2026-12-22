"""Original dataset RGB for observing a provided reference, without inference.

Reuse the existing audited archive/calibration reader. Motion and image clocks
remain distinct: no synthetic endpoint image or resampled human reference is
created to make the two sampling rates look identical.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from PIL import Image

from agent_retarget.common import digest, dump
from agent_retarget.oakink2_dataset import OakInk2InteractionDataset


def _camera_inputs(source):
    record = getattr(source, 'record', {})
    inputs = {**record.get('additional_original_inputs', {}),
              **getattr(source, 'additional_original_inputs', {})}
    if handoff := record.get('calibrated_camera_handoff'):
        path = Path(handoff['path']).resolve(strict=True)
        if digest(path) != handoff['sha256']:
            raise ValueError('The verified calibrated camera handoff changed')
        inputs['remote_camera_binding.json'] = str(path)
    return inputs


def _multiview_index(source):
    """Only use the caller-bound source receipt, never guess another dataset root."""
    direct=_camera_inputs(source).get('calibrated_observation_index.json')
    record=getattr(source,'record',{})
    manifest=record.get('source_manifest')
    if direct:return Path(direct)
    if manifest:
        proof=Path(manifest).parent/'SOURCE_RGB.json'
        if proof.is_file():
            value=json.loads(proof.read_text())
            item=value.get('calibrated_observation_index')
            if item:
                path=Path(item['path'])
                if digest(path)!=item['sha256']:raise ValueError('Bound calibrated observation index changed')
                return path
    return None


def _original_package(source):
    package=_camera_inputs(source).get('source_package.json')
    if package is None:
        candidate=getattr(source,'manifest',None)
        if candidate is not None and Path(candidate).is_file():
            value=json.loads(Path(candidate).read_text())
            if value.get('schema')=='dex-oakink1-source-package-v1':package=candidate
    return Path(package) if package is not None else None


def calibrated_camera_inventory(source):
    bound=_camera_inputs(source).get('calibrated_observation_source.json')
    if bound:
        from .oakink2_observations import inventory
        return inventory(bound)
    index=_multiview_index(source)
    if index is None:
        package=_original_package(source)
        if package is None:return dict(kind='primary_only',additional_camera_status='not_indexed',not_cached_is_not_absent=True)
        from .oakink1 import observation_index
        value=observation_index(package)
    else:value=json.loads(index.read_text())
    counts=dict(present_unverified=0,not_cached=0)
    for row in value['frames']:
        for camera in row['cameras']:
            cached=Path(camera['local_image']).is_file()
            if not cached and value.get('image_store'):cached=(Path(value['image_store']['cache'])/camera['archive_member']).is_file()
            counts['present_unverified' if cached else 'not_cached']+=1
    return dict(kind='indexed_original_release',source_id=value['source_id'],frames=len(value['frames']),
        cameras=sorted({c['view_id'] for r in value['frames'] for c in r['cameras']}),
        released_view_counts=[len(r['cameras']) for r in value['frames']],
        cache_state_counts=counts,cache_status_scope='Current readable path presence only; tool returns verified/error per requested view',
        on_demand_original_fetch_configured=value.get('image_store') is not None,depth_available=False,
        scope='Release availability and cache inventory are distinct; each requested frame/camera is verified before delivery')


def calibrated_view_kind(source):
    """Inspect available calibration fields, without inferring a camera."""
    if _camera_inputs(source).get('remote_camera_binding.json'):
        return 'bound_remote_oakink2_cameras'
    if _camera_inputs(source).get('calibrated_observation_source.json'):
        return 'bound_original_archive_cameras'
    if _multiview_index(source) is not None:return 'indexed_original_archive_cameras'
    if _original_package(source) is not None:return 'unindexed_original_archive_cameras'
    extra=_camera_inputs(source);camera=Path(extra['camera.npz']) if extra.get('camera.npz') else None
    if camera is not None and camera.is_file():
        with np.load(camera,allow_pickle=False) as z:
            if {'source_time_s','frame_ids','camera_ids','intrinsics','world_to_camera'}<=set(z.files):return 'per_frame_original_camera'
    folder=source.motion_path.parent
    if camera is not None and camera.parent==folder and hasattr(source,'storage') and all((folder/n).is_file() for n in ('camera.npz','camera.json','rgb_archive_index.json')):
        return 'simultaneous_original_archive_cameras'
    return None


def compiled_asset_geometry(source,prepared,*,include_component_bindings=False,measure_collision_shapes=True):
    """Measure actual source/compiled import equivalence; no pose fitting."""
    import mujoco,trimesh
    from scipy.spatial import cKDTree
    from .object_surface_metrics import CONTRACT, compare_surfaces
    model=mujoco.MjModel.from_binary_path(str(Path(prepared)/'model.mjb'))
    bindings=json.loads((Path(prepared)/'BINDINGS.json').read_text());rows={};parts={}
    mesh_files={}
    xml=Path(prepared)/'scene.xml'
    if include_component_bindings and xml.is_file():
        import os,xml.etree.ElementTree as ET
        tree=ET.parse(xml).getroot();compiler=tree.find('compiler')
        directory='' if compiler is None else compiler.get('meshdir',compiler.get('assetdir',''))
        for item in tree.findall('./asset/mesh'):
            if item.get('file'):
                path=Path(item.get('file'))
                mesh_files[item.get('name')]=str(path if path.is_absolute() else Path(os.path.abspath(xml.parent/directory/path)))
    for uid,path in source.meshes.items():
        bound=[b for b in bindings if b['object_id']==uid]
        if len(bound)!=1:raise ValueError('Source object requires one explicit compiled body binding: '+str(uid))
        body=int(bound[0]['body_id']);visual=[];colliders=[];component_bindings=[]; collision_count=0
        frame=bound[0].get('body_from_source_m')
        source_from_body=np.linalg.inv(np.asarray(frame)) if frame is not None else None
        for g in np.flatnonzero(model.geom_bodyid==body):
            collision=bool(model.geom_contype[g] or model.geom_conaffinity[g])
            if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
            if collision:
                collision_count += 1
                if not measure_collision_shapes and not include_component_bindings:
                    continue
            mid=int(model.geom_dataid[g]);a=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid]);rot=np.empty(9)
            mujoco.mju_quat2Mat(rot,model.geom_quat[g]);vertices=model.mesh_vert[a:a+n]@rot.reshape(3,3).T+model.geom_pos[g]
            if source_from_body is not None:
                vertices=vertices@source_from_body[:3,:3].T+source_from_body[:3,3]
            if collision:
                if include_component_bindings:
                    component_bindings.append(dict(component_index=len(colliders),geom_id=int(g),geom_name=model.geom(int(g)).name,
                        mesh_name=model.mesh(mid).name,source_component_file=mesh_files.get(model.mesh(mid).name)))
                if vertices.shape==(4,3):
                    from agent_retarget.scene_init.collision_audit import exact_tetrahedron
                    colliders.append(exact_tetrahedron(vertices))
                else:
                    colliders.append(trimesh.convex.convex_hull(vertices))
            elif model.geom_group[g]!=3 and model.geom_rgba[g,3]>0:
                start=int(model.mesh_faceadr[mid]);count=int(model.mesh_facenum[mid])
                visual.append(trimesh.Trimesh(vertices=vertices,faces=model.mesh_face[start:start+count],process=False))
        mesh=trimesh.load(path,force='mesh',process=False);error=None
        # The compiler stores mesh vertices as float32. This 32-epsilon guard
        # covers rigid centering/principal-axis import, not shape fidelity.
        tolerance=float(32*np.finfo(np.float32).eps*max(float(np.abs(mesh.vertices).max()),np.finfo(np.float32).tiny))
        score = None
        if visual:
            compiled = trimesh.util.concatenate(visual)
            v=compiled.vertices;error=max(float(cKDTree(v).query(mesh.vertices)[0].max()),float(cKDTree(mesh.vertices).query(v)[0].max()))
            if mesh.area > 0 and compiled.area > 0:
                count = 4096
                source_points, _ = trimesh.sample.sample_surface(mesh, count, seed=0)
                compiled_points, _ = trimesh.sample.sample_surface(compiled, count, seed=0)
                distance_scale_m = float(np.linalg.norm(mesh.extents))
                score = dict(compare_surfaces(compiled_points, source_points, distance_scale_m=distance_scale_m),
                    distance_scale_m=distance_scale_m,samples_per_surface=count,
                    contract={**CONTRACT, 'alignment':'bound released metric source frame without fit'},
                    scope='Compiled visible triangle surfaces versus registered metric asset geometry')
        rows[str(uid)]=dict(body=bound[0]['body_name'],body_id=body,compiled_visual_source_bidirectional_max_nn_m=error,
            source_import_numerical_tolerance_m=tolerance,source_import_equivalent=error is not None and error<=tolerance,
            compiled_visual_surface_scores=score,
            import_scope='Actual compiled mesh vertices through geom pos/quat and the declared body-to-source map; compared against unchanged metric source vertices. No ICP or scale fit.',
            collision_components=collision_count,collision_fidelity_status='requires_bound_surface_and_void_measurements')
        parts[str(uid)]=colliders
        if include_component_bindings:rows[str(uid)]['collision_component_bindings']=component_bindings
    return rows,parts


def unresolved_support_inventory(source,prepared):
    """An inferred contact surface is not an observed scene reconstruction."""
    context=getattr(source,'context',{}).get('support_geometry',{})
    path=Path(prepared)/'SUPPORTS.json'
    supports=json.loads(path.read_text()) if path.is_file() else {}
    if context.get('available') is False and supports.get('estimated_geometry') is True and supports.get('disks'):
        return dict(status='observation_inventory_required',role='support',
            original_support_geometry_supplied=False,inferred_contact_surface_count=len(supports['disks']),
            prepared_primitive=supports.get('primitive'),
            explanation='Source explicitly supplies no support asset; inferred thin contact surfaces do not certify the visible support shape or whole-scene completeness',
            required_change='Inspect original observations/calibration, identify actual supports and register any missing geometry before scene delivery')
    return None


def source_geometry_inventory(source,prepared=None):
    """Bound input facts for reconstruction audit, not a new quality verdict."""
    import trimesh
    from .stage_source import inspect_source_reference
    from agent_retarget.scene_init.source import world_from_source,source_times
    assets=[]
    files=[source.manifest,source.motion_path,source.geometry_path]
    if hasattr(source,'context_path'):files.append(source.context_path)
    for uid,path in source.meshes.items():
        mesh=trimesh.load(path,force='mesh',process=False)
        vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
        if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():raise ValueError('Invalid bound source asset geometry')
        assets.append(dict(object_id=str(uid),mesh_sha256=digest(path),local_bounds_m=mesh.bounds.tolist(),
            extents_m=mesh.extents.tolist(),vertices=len(vertices),faces=len(faces),watertight=bool(mesh.is_watertight),
            provenance='Actual metric source asset; watertightness is reported, not assumed or an automatic GT rejection'))
        files.append(path)
    extra=_camera_inputs(source)
    for name in ('camera.npz','asset_frame.json'):
        if name in extra:files.append(Path(extra[name]))
    clock=source_times(source.motion)
    compiled=None
    if prepared is not None:
        compiled,_=compiled_asset_geometry(source,prepared,measure_collision_shapes=False);files.extend([Path(prepared)/'model.mjb',Path(prepared)/'BINDINGS.json'])
    return dict(source_id=source.original_source_id,source_dataset=source.dataset,assets=assets,compiled_asset_measurements=compiled,
        source_clock=dict(frames=len(clock),start_s=float(clock[0]),end_s=float(clock[-1])),
        world_from_source=world_from_source(source.motion).tolist(),calibration_kind=calibrated_view_kind(source),
        camera_inventory=calibrated_camera_inventory(source),
        original_scene_availability=getattr(source,'context',{}).get('support_geometry'),
        unresolved_support_inventory=unresolved_support_inventory(source,prepared) if prepared is not None else None,
        exact_initial_source_observation=inspect_source_reference(source,[0]),
        inventory_scope='Tracked source assets plus their original frame/calibration. Whole-scene contents/supports/obstacles still require inventory from original observations.',
        reconstruction_and_reference_are_independent=True,input_sha256={str(Path(p).resolve()):digest(p) for p in files})


def _export_frame_camera(source,output,frame_index,camera_names):
    from agent_retarget.scene_init.source import world_from_source,source_times
    from agent_retarget.rgbd.observations import load
    record=getattr(source,'record',{})
    if not record.get('source_manifest'):raise ValueError('A bound original image manifest is required for per-frame calibration')
    manifest=Path(record['source_manifest']);sensor=load(manifest)
    camera=Path(_camera_inputs(source)['camera.npz'])
    with np.load(camera,allow_pickle=False) as z:cal={k:z[k].copy() for k in z.files}
    clock=source_times(source.motion)
    if (not np.array_equal(cal['source_time_s'],clock) or not np.array_equal(cal['frame_ids'],source.motion['frame_ids'])
            or cal['intrinsics'].shape!=(len(clock),3,3) or cal['world_to_camera'].shape!=(len(clock),4,4)):
        raise ValueError('Original image calibration clock/frame/shape differs from the source')
    if type(frame_index) is not int or not 0<=frame_index<len(sensor['frames']):raise ValueError('Original image index outside source')
    frame=sensor['frames'][frame_index];matches=np.flatnonzero(np.isclose(clock,float(frame['source_time_s']),atol=1e-8,rtol=0))
    if len(matches)!=1:raise ValueError('An original image requires one exact calibration row; no camera interpolation')
    i=int(matches[0]);name='camera_'+str(int(cal['camera_ids'][i]))
    if camera_names is not None and camera_names!=[name]:raise ValueError('Only the actually supplied camera is available at this frame')
    image=manifest.parent/frame['rgb'];signature=digest(image)
    provenance=manifest.parent/'SOURCE_RGB.json'
    if provenance.is_file():
        proof=json.loads(provenance.read_text());evidence=proof.get('image_evidence',[])
        if (not proof.get('original_rgb') or proof.get('manifest_sha256')!=digest(manifest)
                or len(evidence)!=len(sensor['frames']) or evidence[frame_index].get('rgb_sha256')!=signature
                or evidence[frame_index].get('frame_id')!=int(cal['frame_ids'][i])
                or evidence[frame_index].get('camera_id')!=int(cal['camera_ids'][i])):
            raise ValueError('Original calibrated image differs from its source-byte/frame/camera provenance')
    elif record.get('input_sha256',{}).get(str(image.resolve()))!=signature:
        raise ValueError('Original image bytes must be bound by source provenance, not merely readable')
    fixed={str(p.resolve()):digest(p) for p in (source.manifest,source.motion_path,manifest,camera,image)}
    if provenance.is_file():fixed[str(provenance.resolve())]=digest(provenance)
    world=world_from_source(source.motion);extrinsic=np.asarray(cal['world_to_camera'][i],float);k=np.asarray(cal['intrinsics'][i],float)
    from agent_retarget.scene_init.multiview_registration import rigid
    rigid(extrinsic,'Original camera_from_source')
    if not np.isfinite(k).all() or abs(np.linalg.det(k))<1e-12:raise ValueError('Finite original camera required')
    with Image.open(image) as pixels:size=list(pixels.size)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    view=dict(view_id=name,image=str(image.resolve()),image_sha256=digest(image),image_size=size,intrinsics=k.tolist(),
        camera_from_source=extrinsic.tolist(),camera_from_world=(extrinsic@np.linalg.inv(world)).tolist(),
        source_frame_id=int(cal['frame_ids'][i]),source_frame_index=frame_index,source_time_s=float(clock[i]),original_rgb=True)
    dump(output/'VIEWS.json',dict(schema='dex-calibrated-multiview-source-v1',source_id=source.original_source_id,
        source_dataset=source.dataset,views=[view],world_from_source=world.tolist(),
        coordinate_policy='Original per-frame camera_from_source composed once with inverse explicit world_from_source',
        available_view_count=1,simultaneous_multiview_available=False,depth_available=False,estimated_camera=False,
        source_clock_unchanged=True,input_sha256=fixed,
        scope='One actually supplied original camera; no extra view or metric background geometry inferred'))
    return output/'VIEWS.json'


def export_calibrated_views(source,output,frame_index,*,camera_names=None,image_store=None):
    """Export actually available simultaneous source views, without inference.

    Format adaptation is explicit; a dataset name alone does not establish
    calibration/Depth availability. Other providers may supply the same
    calibrated-view contract without impersonating this archive format.
    """
    from agent_retarget.scene_init.source import world_from_source
    kind=calibrated_view_kind(source)
    if kind=='bound_remote_oakink2_cameras':
        from .oakink2_remote_views import export
        return export(source,_camera_inputs(source)['remote_camera_binding.json'],output,frame_index,camera_names)
    if kind=='bound_original_archive_cameras':
        from .oakink2_observations import export
        return export(source,_camera_inputs(source)['calibrated_observation_source.json'],output,frame_index,camera_names)
    if kind in ('indexed_original_archive_cameras','unindexed_original_archive_cameras'):
        from agent_retarget.rgbd.observations import load
        primary=Path(getattr(source,'record',{})['source_manifest']);sensor=load(primary)
        if type(frame_index) is not int or not 0<=frame_index<len(sensor['frames']):raise ValueError('Original frame index outside source')
        proof=json.loads((primary.parent/'SOURCE_RGB.json').read_text())
        if digest(primary.parent/sensor['frames'][frame_index]['rgb'])!=proof['image_evidence'][frame_index]['rgb_sha256']:
            raise ValueError('Primary image differs from original source-byte provenance')
        from .oakink1 import read_calibrated_observations,observation_index
        index=_multiview_index(source)
        if index is None or image_store is not None:
            packet=json.loads(index.read_text()) if index is not None else {}
            index=observation_index(_original_package(source),Path(output).parent/(Path(output).name+'_SOURCE_INDEX.json'),image_store=image_store or packet.get('image_store'),rgb_verification=packet.get('rgb_verification') or primary.parent/'SOURCE_RGB.json')
        value=json.loads(index.read_text())
        from agent_retarget.scene_init.source import source_times,world_from_source
        if (value['source_id']!=source.original_source_id or
                not np.array_equal([r['source_frame_id'] for r in value['frames']],source.motion['frame_ids']) or
                not np.array_equal([r['source_time_s'] for r in value['frames']],source_times(source.motion)) or
                not np.array_equal(value['world_from_source'],world_from_source(source.motion))):
            raise ValueError('Calibrated observation index differs from the actual source identity/frame/clock/world')
        return read_calibrated_observations(index,output,frame_index,camera_names=camera_names)
    if kind=='per_frame_original_camera':return _export_frame_camera(source,output,frame_index,camera_names)
    if kind is None:raise ValueError('Source has no explicit original per-frame or archive calibration adapter')
    output=Path(output).resolve();folder=source.motion_path.parent
    required=[folder/n for n in ('camera.npz','camera.json','rgb_archive_index.json')]
    if not all(p.is_file() for p in required):raise ValueError('Source has no complete explicit camera/archive input')
    data=OakInk2InteractionDataset(source.storage/'data/oakink2',source.split,source_ids=[source.original_source_id],scope='full_release',allow_partial=True)
    camera=data.get_camera_sequence(source.original_source_id)
    if type(frame_index) is not int or not 0<=frame_index<len(camera['image_frame_ids']):raise ValueError('Original image frame index outside source')
    names=list(map(str,camera['camera_names'])) if camera_names is None else camera_names
    if len(set(names))!=len(names) or not set(names)<=set(map(str,camera['camera_names'])):raise ValueError('Requested camera is not supplied by this source')
    index=json.loads(required[-1].read_text());frame_id=int(camera['image_frame_ids'][frame_index]);world=world_from_source(source.motion)
    archive=source.storage/'data/oakink2/raw/data'/(source.original_source_id+'.tar')
    frozen={str(p.resolve()):digest(p) for p in [source.manifest,source.motion_path,*required]}
    output.mkdir(parents=True,exist_ok=False);views=[]
    with archive.open('rb') as stream:
        for name in names:
            value=data.get_rgb_image(source.original_source_id,frame_id,name);member=index['frames'][str(frame_id)]['views'][name]
            stream.seek(member['offset_data']);encoded=stream.read(member['bytes'])
            if hashlib.sha256(encoded).hexdigest()!=value['encoded_image_sha256']:raise ValueError('Original archive member identity changed')
            image=output/(name+Path(member['archive_member']).suffix);image.write_bytes(encoded)
            with Image.open(image) as pixels:size=list(pixels.size)
            extrinsic=np.asarray(value['extrinsics']);extrinsic=np.r_[extrinsic,[[0,0,0,1]]] if extrinsic.shape==(3,4) else extrinsic
            views.append(dict(view_id=name,image=str(image),image_sha256=digest(image),image_size=size,
                intrinsics=value['intrinsics'].tolist(),camera_from_source=extrinsic.tolist(),camera_from_world=(extrinsic@np.linalg.inv(world)).tolist(),
                source_frame_id=frame_id,source_frame_index=frame_index,source_time_s=value['source_time_s'],original_rgb=True,
                archive_member=member['archive_member'],archive_encoded_sha256=value['encoded_image_sha256']))
    if any(digest(p)!=s for p,s in frozen.items()):raise ValueError('Source calibration changed during export')
    dump(output/'VIEWS.json',dict(schema='dex-calibrated-multiview-source-v1',source_id=source.original_source_id,source_dataset=source.dataset,views=views,
        world_from_source=world.tolist(),coordinate_policy='Original camera_from_source composed once with inverse declared world_from_source',
        depth_available=False,estimated_camera=False,source_clock_unchanged=True,input_sha256=frozen))
    return output/'VIEWS.json'


def export_asset_catalogue(source,output):
    """Expose only published metric CAD descriptions and content identities."""
    root=Path(source.storage)/'data/oakink2/release_objects/object_repair/object_repair' if hasattr(source,'storage') else None
    path=root/'obj_desc.json' if root is not None else None
    if path is None or not path.is_file():
        rows=[dict(asset_id=str(uid),asset_source_dataset=source.dataset,asset_namespace='bound_source_assets',
            description=dict(obj_name=str(uid)),mesh_path=str(Path(mesh).resolve()),mesh_sha256=digest(mesh),units_to_m=1.,
            units_origin='Existing metric source mesh/frame contract',known_current_instance_identity=True)
            for uid,mesh in source.meshes.items()]
        output=Path(output);dump(output,dict(schema='dex-scene-cad-catalogue-v1',rows=rows,current_source_dataset=source.dataset,
            current_source_id=source.original_source_id,source_catalogue=None,known_current_instance_identity=True,
            scope='Only actual bound source assets; no broader category catalogue or background instance identity inferred'))
        return output
    raw=json.loads(path.read_text());rows=[]
    for identity,description in raw.items():
        mesh=root/'align_ds'/identity/'model.obj'
        if mesh.is_file():rows.append(dict(asset_id=identity,asset_source_dataset='OakInk2',asset_namespace='object_repair/align_ds',description=description,mesh_path=str(mesh.resolve()),mesh_sha256=digest(mesh),units_to_m=1.,units_origin='Existing OakInk2 metric repair-asset contract'))
    output=Path(output);dump(output,dict(schema='dex-scene-cad-catalogue-v1',rows=rows,current_source_dataset=source.dataset,current_source_id=source.original_source_id,source_catalogue=str(path),source_catalogue_sha256=digest(path),known_current_instance_identity=False))
    return output


def export_oakink1(source, dataset_root, output, *, rgb_verification, image_store=None):
    """Bind the original per-frame camera PNGs to an annotated source.

    The annotation provider chooses an actually available camera per frame.
    Reuse that choice, its original K/extrinsics and source clock, including
    gaps. The host's download receipt binds the bytes to archive members;
    neither an IK render nor a reconstructed hand is a sensor observation.
    """
    from .oakink1 import CAMERAS
    from agent_retarget.rgbd.observations import load, read_frame
    if source.dataset != 'OakInk1-Image-v2.1':
        raise ValueError('Original OakInk-Image source required')
    dataset_root, output = Path(dataset_root).resolve(), Path(output).resolve()
    verification_path = Path(rgb_verification).resolve()
    if output.is_relative_to(dataset_root):
        raise ValueError('Original dataset is read-only')
    verification = json.loads(verification_path.read_text())
    if (verification.get('schema') != 'oakink1-original-rgb-transfer-verification-v1'
            or verification.get('complete') is not True or verification.get('errors')
            or verification.get('original_pngs_only') is not True
            or verification.get('generated_or_interpolated_frames') is not False):
        raise ValueError('Verified original RGB archive members required')
    members = {r['member']: r for r in verification['records']}
    if len(members) != len(verification['records']):
        raise ValueError('Duplicated original RGB member identity')
    camera_path = Path(source.additional_original_inputs['camera.npz'])
    with np.load(camera_path, allow_pickle=False) as z:
        camera = {k:z[k] for k in z.files}
    frame_ids = source.motion['frame_ids']
    clock = source.motion['source_time_s']
    if (not np.array_equal(camera['frame_ids'], frame_ids)
            or not np.array_equal(camera['source_time_s'], clock)
            or camera['camera_ids'].shape != frame_ids.shape):
        raise ValueError('Original RGB camera and motion indexing differ')
    started = time.monotonic()
    fixed = {str(p.resolve()): digest(p) for p in
             (source.manifest, source.motion_path, source.context_path, camera_path, verification_path)}
    evidence, rows, images = [], [], []
    dimensions = set()
    for i, (frame_id, camera_id, source_s) in enumerate(zip(frame_ids, camera['camera_ids'], clock)):
        if int(camera_id) not in range(len(CAMERAS)):
            raise ValueError('Unknown original camera ID')
        member = f'stream_release_v2/{source.original_source_id}/{CAMERAS[int(camera_id)]}_{int(frame_id)}.png'
        path = dataset_root/'image'/member
        signature = digest(path)
        if member not in members or members[member]['sha256'] != signature:
            raise ValueError('Original RGB differs from verified archive member: '+member)
        with Image.open(path) as image:
            size = image.size
        if list(size) != members[member]['dimensions']:
            raise ValueError('Original RGB dimensions changed')
        dimensions.add(size); fixed[str(path)] = signature
        filename = f'rgb/{int(frame_id):06d}_{int(camera_id)}.png'
        rows.append(dict(rgb=filename, source_time_s=float(source_s),
            intrinsics=camera['intrinsics'][i].tolist(), calibration_source='measured'))
        evidence.append(dict(frame_id=int(frame_id), camera_id=int(camera_id),
            camera_name=CAMERAS[int(camera_id)], source_time_s=float(source_s),
            archive_member=member, rgb_sha256=signature,
            original_camera_extrinsics=camera['world_to_camera'][i].tolist()))
        images.append((path, filename))
    if len(dimensions) != 1 or len(rows) != len(frame_ids):
        raise ValueError('Complete original RGB with a consistent image size required')
    width, height = dimensions.pop()
    output.mkdir(parents=True, exist_ok=False); (output/'rgb').mkdir()
    import shutil
    for path, filename in images:
        shutil.copyfile(path, output/filename)
    manifest = dict(schema_version='dex-visual-input-v1', sequence_id=source.key,
        prompt=source.context['task_target'], camera=dict(width=width, height=height),
        frames=rows, source_interval_s=[0., source.duration])
    dump(output/'INPUT.json', manifest); loaded = load(output/'INPUT.json')
    for i, (path, filename) in enumerate(images):
        read_frame(output/'INPUT.json', loaded, i)
        if digest(output/filename) != fixed[str(path)]:
            raise ValueError('Exported sensor bytes changed')
    if any(digest(p) != signature for p, signature in fixed.items()):
        raise ValueError('Original source or RGB changed during export')
    observation_index=None
    package=_camera_inputs(source).get('source_package.json') or source.manifest
    if json.loads(Path(package).read_text()).get('schema')=='dex-oakink1-source-package-v1':
        from .oakink1 import observation_index as index_original_observations
        index_path=index_original_observations(package,output/'SOURCE_VIEWS.json',image_store=image_store,rgb_verification=verification_path)
        index_value=json.loads(index_path.read_text());fixed.update(index_value['input_sha256']);fixed[str(index_path)]=digest(index_path)
        observation_index=dict(path=str(index_path),sha256=digest(index_path))
    dump(output/'SOURCE_RGB.json', dict(schema='dex-original-dataset-observations-v1',
        dataset=source.dataset, source_id=source.original_source_id,
        camera_name='Original annotation camera per frame', original_rgb=True,
        perception_rerun=False, estimated_camera=False,
        source_motion_frames=len(frame_ids), original_rgb_frames=len(rows),
        source_duration_s=source.duration, observed_rgb_interval_s=[rows[0]['source_time_s'],rows[-1]['source_time_s']],
        source_clock_preserved=True, endpoint_images_synthesized=False,
        depth_available=False, depth_scope='No Depth supplied by this explicit RGB export',
        intrinsics_and_extrinsics_origin='Original OakInk-Image camera annotations; unchanged values',
        source_revision=verification['source_revision'], image_evidence=evidence,calibrated_observation_index=observation_index,
        input_sha256=fixed, manifest_sha256=digest(output/'INPUT.json'), wall_s=time.monotonic()-started))
    return output/'INPUT.json'


def export_oakink2(source, output, *, camera_name='egocentric'):
    if source.dataset != 'OakInk2':
        raise ValueError('This exporter consumes the original OakInk2 archive format')
    output = Path(output).resolve()
    if output.is_relative_to(source.storage.resolve()):
        raise ValueError('Keep the source dataset and v2 outputs read-only')
    started = time.monotonic()
    dataset = OakInk2InteractionDataset(source.storage/'data/oakink2', source.split,
        source_ids=[source.original_source_id], scope='full_release', allow_partial=True)
    camera = dataset.get_camera_sequence(source.original_source_id)
    if camera_name not in camera['camera_names']:
        raise ValueError('Requested original camera is unavailable')
    folder = source.motion_path.parent
    index_path = folder/'rgb_archive_index.json'
    index = json.loads(index_path.read_text())
    archive = source.storage/'data/oakink2/raw/data'/(source.original_source_id+'.tar')
    if digest(archive) != index['archive_sha256']:
        raise ValueError('Original RGB archive content changed')
    inputs = [source.motion_path, folder/'camera.npz', folder/'camera.json', index_path, archive]
    fixed = {str(p.resolve()): digest(p) for p in inputs}
    output.mkdir(parents=True, exist_ok=False)
    (output/'rgb').mkdir()
    rows, evidence = [], []
    with archive.open('rb') as stream:
        for frame_id in camera['image_frame_ids']:
            original = dataset.get_rgb_image(source.original_source_id, int(frame_id), camera_name)
            member = index['frames'][str(int(frame_id))]['views'][camera_name]
            stream.seek(member['offset_data']); encoded = stream.read(member['bytes'])
            if hashlib.sha256(encoded).hexdigest() != original['encoded_image_sha256']:
                raise ValueError('Archive member differs from audited source reader')
            filename = 'rgb/'+str(int(frame_id)).zfill(6)+Path(member['archive_member']).suffix
            path = output/filename; path.write_bytes(encoded)
            pixels = np.asarray(Image.open(path).convert('RGB'))
            np.testing.assert_array_equal(pixels, original['image_rgb'])
            rows.append(dict(rgb=filename, source_time_s=original['source_time_s'],
                intrinsics=original['intrinsics'].tolist(), calibration_source='measured'))
            evidence.append(dict(frame_id=int(frame_id), source_time_s=original['source_time_s'],
                archive_member=original['archive_member'], rgb_sha256=digest(path),
                original_camera_extrinsics=original['extrinsics'].tolist()))
    dimensions = pixels.shape
    manifest = dict(schema_version='dex-visual-input-v1', sequence_id=source.key,
        prompt=source.context.get('task_target') or 'Reproduce the original demonstrated interaction.',
        camera=dict(width=int(dimensions[1]), height=int(dimensions[0])), frames=rows,
        source_interval_s=[0., source.duration])
    from agent_retarget.rgbd.observations import load
    dump(output/'INPUT.json', manifest); load(output/'INPUT.json')
    if any(digest(p) != signature for p, signature in fixed.items()):
        raise ValueError('Source data changed while exporting original observations')
    record = dict(schema='dex-original-dataset-observations-v1', dataset=source.dataset,
        source_id=source.original_source_id, camera_name=camera_name,
        original_rgb=True, perception_rerun=False, estimated_camera=False,
        source_motion_frames=len(source.motion['frame_ids']), original_rgb_frames=len(rows),
        source_duration_s=source.duration, observed_rgb_interval_s=[rows[0]['source_time_s'], rows[-1]['source_time_s']],
        source_clock_preserved=True, endpoint_images_synthesized=False,
        intrinsics_and_extrinsics_origin='Original dataset camera.npz; unchanged values',
        image_evidence=evidence, input_sha256=fixed, manifest_sha256=digest(output/'INPUT.json'),
        wall_s=time.monotonic()-started)
    dump(output/'SOURCE_RGB.json', record)
    return output/'INPUT.json'
