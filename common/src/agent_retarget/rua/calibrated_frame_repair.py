"""Rebuild an estimated scene frame from an explicitly declared calibration up.

This repairs the world-frame authority, not hand/object observations. A visual
gravity estimate remains diagnostic evidence. Unknown calibration conventions
must be resolved before calling this operation; there is no default axis.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import copy,hashlib,json,shutil
import numpy as np
from agent_retarget.common import digest,dump


def workspace_frame(previous_world_from_reference,calibration_from_reference,declared_up_calibration):
    from agent_retarget.rgbd.rgbd_contract import rigid_transform
    old=rigid_transform(previous_world_from_reference)
    relation=rigid_transform(calibration_from_reference)
    up=np.asarray(declared_up_calibration,dtype=float)
    if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-9:
        raise ValueError('An explicit finite calibration-frame up direction is required')
    up=up/np.linalg.norm(up);z=relation[:3,:3].T@up
    x=old[0,:3]-z*(old[0,:3]@z)
    if np.linalg.norm(x)<1e-8:
        x=np.eye(3)[int(np.argmin(np.abs(z)))];x=x-z*(x@z)
    x/=np.linalg.norm(x);y=np.cross(z,x)
    origin=-old[:3,:3].T@old[:3,3]
    new=np.eye(4);new[:3,:3]=np.stack([x,y,z]);new[:3,3]=-new[:3,:3]@origin
    rigid_transform(new)
    return new,dict(workspace_anchor_reference_m=origin.tolist(),declared_up_calibration=up.tolist(),
        up_reference=z.tolist(),previous_up_reference=old[2,:3].tolist(),
        previous_disagreement_deg=float(np.rad2deg(np.arccos(np.clip(old[2,:3]@z,-1,1)))),
        source_geometry_or_motion_fitted=False)


def reuse_prepared_assets(parent,output):
    """Reuse exact old collider bytes across reference-directory revisions."""
    from agent_retarget.rgbd.prepare_physical_assets import PARAMETERS
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    provider=parent.scene/'COLLISION_PROVIDER.json'
    records=json.loads(provider.read_text())['objects'];rows=[]
    for oid,mesh in parent.record['object_assets'].items():
        if oid in parent.record.get('physical_assets',{}):continue
        record=records[oid]
        if digest(mesh)!=record.get('source_sha256') or record.get('collision_parameters')!=PARAMETERS:
            raise ValueError('Parent collider is not the same asset/profile: '+oid)
        folder=Path(record['physical_mesh']).resolve().parent;asset=folder/'ASSET.json'
        data=json.loads(asset.read_text())
        if record.get('reused_asset_receipt_sha256') and digest(asset)!=record['reused_asset_receipt_sha256']:
            raise ValueError('Prepared asset receipt changed: '+oid)
        if data.get('source_sha256')!=record['source_sha256'] or data.get('collision_parameters')!=PARAMETERS:
            raise ValueError('Prepared source or fixed decomposition settings changed: '+oid)
        for name,sha in data['files'].items():
            if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Prepared collider bytes changed: '+oid)
        key=hashlib.sha256((record['source_sha256']+json.dumps(PARAMETERS,sort_keys=True)).encode()).hexdigest()
        destination=output/key
        if destination.exists():
            if destination.resolve()!=folder:raise ValueError('Ambiguous content-addressed collider cache')
        else:destination.symlink_to(folder,target_is_directory=True)
        rows.append(dict(object_id=oid,source_sha256=record['source_sha256'],asset_receipt=str(asset),asset_receipt_sha256=digest(asset),cache_key=key,collider_recomputed=False))
    dump(output/'ASSET_REUSE.json',dict(parent_provider_sha256=digest(provider),objects=rows,new_decomposition_calls=0))
    return output


def reframe(bundle,declaration,output,*,compile_scene=False):
    """Make a new diagnostic revision; preserve failed checks and all raw arrays."""
    from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
    from agent_retarget.rgbd.ground import ArenaGround
    from agent_retarget.rgbd.scene_geometry import validate_scene
    bundle,declaration,output=map(lambda p:Path(p).resolve(),(bundle,declaration,output))
    if output.exists():raise FileExistsError('Use a new immutable frame repair revision')
    spec=json.loads(declaration.read_text())
    if (spec.get('schema')!='dex-calibration-frame-convention-v1'
            or spec.get('authority')!='declared_coordinate_convention'
            or not str(spec.get('coordinate_definition','')).strip()
            or spec.get('GT_motion_pose_contact_used') is not False):
        raise ValueError('Explicit coordinate convention without motion/pose/contact GT required')
    parent=EstimatedSimSource(bundle);record=copy.deepcopy(parent.record)
    if record.get('estimated_only') is not True or record.get('evaluation_truth_loaded') is not False:
        raise ValueError('Only estimated-input references may be reframed')
    relation=record.get('observation_source_from_reference_source')
    if relation is None:raise ValueError('Measured calibration/reference frame binding is absent')
    visual=json.loads(Path(record['source_manifest']).read_text());camera=visual['camera']
    if camera.get('extrinsic_source')!='measured' or not np.allclose(camera['T_world_camera'],relation,atol=1e-10,rtol=0):
        raise ValueError('Declared reference-to-calibration transform must match supplied measured extrinsics')
    old_scene=Path(record['observed_scene']);scene=validate_scene(old_scene,require_consistent=False)
    old=np.asarray(parent.motion['world_from_source'])
    if not np.allclose(scene['T_world_camera_estimated'],old,atol=1e-10,rtol=0):
        raise ValueError('Scene and reference frames already disagree; resolve that owner first')
    new,geometry=workspace_frame(old,relation,spec['up_vector_calibration'])
    fixed={str(p):digest(p) for p in [bundle/'BUNDLE.json',parent.motion_path,parent.geometry_path,parent.context_path,old_scene,old_scene.parent/'DEPTH_CHECK.json',declaration]}
    output.mkdir(parents=True);candidate=output/'inputs';candidate.mkdir();geometry_path=output/'geometry';geometry_path.mkdir()
    revised=copy.deepcopy(scene);revised['T_world_camera_estimated']=new.tolist()
    revised['world_gravity_authority']='Supplied measured extrinsics + explicit calibration coordinate convention; former visual gravity retained as diagnostic'
    revised['frame_repair']=dict(declaration=str(declaration),declaration_sha256=digest(declaration),**geometry)
    revised['input_sha256'].update({str(old_scene):digest(old_scene),str(declaration):digest(declaration),str(Path(record['source_manifest']).resolve()):digest(record['source_manifest'])})
    # The full camera-space depth test is invariant to a world-frame change.
    # All old numerical failures remain failures; no sensor-consistent flag is set.
    dump(geometry_path/'SCENE.json',revised)
    check=json.loads((old_scene.parent/'DEPTH_CHECK.json').read_text());previous_classification=check['sensor_consistent']
    check['scene_sha256']=digest(geometry_path/'SCENE.json')
    check['frame_only_revision']=dict(parent_scene_sha256=digest(old_scene),camera_space_geometry_unchanged=True,raw_depth_checks_unchanged=True,old_failure_not_waived=True)
    dump(geometry_path/'DEPTH_CHECK.json',check)
    motion={k:v.copy() for k,v in parent.motion.items()};motion['world_from_source']=new
    atomic_npz(np.savez_compressed, candidate/'MOTION.npz',**motion)
    shutil.copy2(parent.geometry_path,candidate/'GEOMETRY.npz');shutil.copy2(parent.context_path,candidate/'CONTEXT.json')
    record['observed_scene']=str(geometry_path/'SCENE.json');record['observed_scene_sha256']=digest(geometry_path/'SCENE.json')
    # The parent was fully checked above; the unchanged camera-space geometry
    # is checked again by its actual native consumer. Avoid rereading all depth
    # bytes just to serialize this already-validated rigid transform.
    record['arena_ground']=dict(workspace_point_camera_m=geometry['workspace_anchor_reference_m'],
        up_camera=geometry['up_reference'],evidence='Supplied measured calibration and explicit coordinate convention '+digest(declaration)+
        '; original observed workspace anchor retained, original arena clearance prior retained. New scene '+digest(geometry_path/'SCENE.json'))
    ArenaGround.from_record(record['arena_ground'])
    if parent.record.get('arena_ground',{}).get('measured_clearance_m') is not None:
        record['arena_ground']['measured_clearance_m']=parent.record['arena_ground']['measured_clearance_m']
    record['frame_repair']=dict(parent_bundle=str(bundle),parent_sha256=digest(bundle/'BUNDLE.json'),declaration=str(declaration),declaration_sha256=digest(declaration),previous_visual_up_diagnostic=geometry['previous_up_reference'],current_reviews_invalidated=True,RUA1_accepted=False)
    record['world_alignment']='Supplied measured extrinsics + explicit calibration coordinate convention; original observed workspace anchor'
    if compile_scene:
        cache=reuse_prepared_assets(parent,output/'asset_cache')
        record['prepared_asset_cache']=dict(path=str(cache),receipt=str(cache/'ASSET_REUSE.json'),sha256=digest(cache/'ASSET_REUSE.json'))
        record['input_sha256'][str(cache/'ASSET_REUSE.json')]=digest(cache/'ASSET_REUSE.json')
    record['input_sha256'].update({str(geometry_path/'SCENE.json'):digest(geometry_path/'SCENE.json'),str(declaration):digest(declaration)})
    dump(candidate/'BUNDLE.json',record)
    updated=EstimatedSimSource(candidate)
    if compile_scene:
        updated.prepare_scene()
    if any(digest(p)!=h for p,h in fixed.items()):raise ValueError('Original immutable input changed')
    if digest(candidate/'GEOMETRY.npz')!=digest(parent.geometry_path):raise ValueError('Hand estimates changed')
    for key,value in parent.motion.items():
        if key!='world_from_source' and not np.array_equal(value,updated.motion[key],equal_nan=value.dtype.kind in 'fc'):
            raise ValueError('Motion field changed: '+key)
    receipt=dict(schema='dex-calibrated-frame-repair-v1',input_sha256=fixed,new_bundle=str(candidate),
        new_world_from_reference=new.tolist(),scene=str(geometry_path/'SCENE.json'),native_scene_compiled=compile_scene,
        old_depth_classification=previous_classification,new_depth_classification=check['sensor_consistent'],
        hand_geometry_bytes_preserved=True,source_motion_arrays_preserved_except_explicit_world_frame=True,
        source_clock_preserved=True,object_assets_preserved=True,GT_motion_pose_contact_loaded=False,
        new_neural_perception=False,new_RUA2_search=False,current_agent_review_required=True,
        current_Sharpa_preview_required=True,RUA1_accepted=False,**geometry)
    dump(output/'FRAME_REPAIR.json',receipt);return updated,receipt
