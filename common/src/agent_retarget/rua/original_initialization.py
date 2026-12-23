"""Supplied original world and native start state, without its task trajectory.

The user explicitly supplies the original initialization as the environment
input. This is a provided-scene condition, not RGB-only scene reconstruction.
Only whitelisted static files and three native initialization states cross the
boundary. Original reference/control trajectories never become capabilities.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from agent_retarget.common import dump,digest

STATIC_FILES=('model.mjb','scene.xml','BINDINGS.json','ASSETS.json','SUPPORTS.json',
    'COLLISION_PROVIDER.json','BACKGROUND_BINDINGS.json','RECONSTRUCTED_BACKGROUND.json',
    'ASSET_CAPABILITIES.json','ARENA_GROUND.json')
STATES=('source_initial_state','settled_state','episode_initial_state')


def array_hash(value):
    value=np.asarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes(order='C')).hexdigest()


def export(preparation,output):
    """Host-side whitelist extraction; never open reference.npz or GT motion."""
    preparation,output=Path(preparation).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Original initialization input is immutable')
    source=json.loads(preparation.read_text());parent=Path(source['kinematic_parent']).resolve()
    if digest(parent/'model.mjb')!=digest(Path(source['scene'])/'model.mjb'):
        raise ValueError('Original scene and initialization use different models')
    output.mkdir(parents=True);files={};private={str(preparation):digest(preparation)}
    for name in STATIC_FILES:
        path=parent/name
        if path.exists():
            shutil.copy2(path,output/name);files[name]=digest(output/name);private[str(path)]=digest(path)
    if not {'model.mjb','BINDINGS.json','ASSETS.json','SUPPORTS.json'}<=set(files):
        raise ValueError('Original physical environment is incomplete')
    initial=parent/'INITIALIZATION.npz'
    with np.load(initial,allow_pickle=False) as z:
        states={k:z[k].copy() for k in STATES}
    if any(v.ndim!=1 or not np.isfinite(v).all() for v in states.values()):raise ValueError('Invalid original native initialization')
    # Keep exactly the actual native states. Drop preparation time-series too:
    # no ctrl/qpos/qvel sequence or original reference trajectory is copied.
    atomic_npz(np.savez_compressed, output/'INITIALIZATION.npz',**states);files['INITIALIZATION.npz']=digest(output/'INITIALIZATION.npz')
    initial_record=json.loads((parent/'INITIALIZATION.json').read_text())
    initial_record.update(initialization_sha256=files['INITIALIZATION.npz'],
        given_original_native_initialization=True,original_initialization_archive_sha256=digest(initial),
        native_states_preserved_bitwise=True,preparation_time_series_not_exported=True)
    dump(output/'INITIALIZATION.json',initial_record);files['INITIALIZATION.json']=digest(output/'INITIALIZATION.json')
    bindings=json.loads((output/'BINDINGS.json').read_text())
    value=dict(schema='dex-given-original-native-initialization-v1',
        authority='User-supplied original initialized physical environment and start state',
        object_ids=[b['object_id'] for b in bindings if b.get('reference_scope','released_motion_track')=='released_motion_track'],
        files=files,state_sha256={k:array_hash(v) for k,v in states.items()},
        initialization_is_given=True,static_supports_are_given=True,
        environment_provenance='Legacy prepared scene supplied as input; its historical support construction is not claimed to be RGB-only inference',
        reference_trajectory_loaded=False,post_initial_GT_trajectory_loaded=False,old_solved_controls_loaded=False,
        preparation_time_series_exported=False,physics_reexecuted=False,reference_accepted=False)
    dump(output/'GIVEN_INITIALIZATION.json',value)
    private.update({str(initial):digest(initial),str(parent/'INITIALIZATION.json'):digest(parent/'INITIALIZATION.json')})
    dump(output/'PRIVATE_SOURCE.json',dict(source_preparation=str(preparation),original_parent=str(parent),input_sha256=private,
        whitelist=list(files),forbidden_files_not_opened=['reference.npz','ROBOT_REFERENCE.npz','CANONICAL_SOURCE.npz','motion.npz','hand_geometry.npz']))
    verify(output/'GIVEN_INITIALIZATION.json');return output/'GIVEN_INITIALIZATION.json'


def verify(path):
    path=Path(path).resolve();value=json.loads(path.read_text())
    if (value.get('schema')!='dex-given-original-native-initialization-v1' or value.get('initialization_is_given') is not True
            or value.get('reference_trajectory_loaded') is not False or value.get('old_solved_controls_loaded') is not False):
        raise ValueError('Explicit provided initialization without trajectory/control history required')
    allowed=set(STATIC_FILES)|{'INITIALIZATION.npz','INITIALIZATION.json'}
    for name,sha in value['files'].items():
        if name not in allowed or digest(path.parent/name)!=sha:raise ValueError('Provided environment changed or contains an unapproved file')
    with np.load(path.parent/'INITIALIZATION.npz',allow_pickle=False) as z:
        if set(z.files)!=set(STATES):raise ValueError('Initialization must contain only native start/probe states')
        for key in STATES:
            if array_hash(z[key])!=value['state_sha256'][key]:raise ValueError('Provided native state changed')
    return value


def copy_scene(bundle):
    bundle=Path(bundle);record=json.loads((bundle/'BUNDLE.json').read_text());given=record['given_original_initialization']
    path=Path(given['path']);value=verify(path)
    if digest(path)!=given['sha256']:raise ValueError('Given initialization receipt changed')
    scene=bundle/'scene';scene.mkdir(exist_ok=False)
    for name in value['files']:shutil.copy2(path.parent/name,scene/name)
    dump(scene/'GIVEN_INITIALIZATION_BINDING.json',dict(path=str(path),sha256=digest(path),
        model_sha256=value['files']['model.mjb'],initialization_sha256=value['files']['INITIALIZATION.npz'],
        state_sha256=value['state_sha256'],geometry_or_initialization_recomputed=False))
    # Existing current-reference hand revisions refresh this source binding;
    # the native model and checkpoint stay exactly the supplied inputs.
    dump(scene/'OBSERVED_SCENE_BINDING.json',dict(source_bundle_sha256=digest(bundle/'BUNDLE.json'),
        model_sha256=digest(scene/'model.mjb'),observed_scene_sha256=digest(record['observed_scene']),
        arena_ground_request=None,authority='given_original_native_initialization'))
    return scene


def bind(estimated_bundle,initial_state,given_initialization,output):
    """Use the old world/start state with video-derived future proposals only."""
    from .initial_conditions import bind_bundle as bind_initial
    estimated_bundle,initial_state,given_initialization,output=map(lambda p:Path(p).resolve(),
        (estimated_bundle,initial_state,given_initialization,output))
    value=verify(given_initialization)
    if output.exists():raise FileExistsError('Create a new supplied-initialization revision')
    output.mkdir(parents=True)
    record=json.loads((estimated_bundle/'BUNDLE.json').read_text())
    for n in ('MOTION.npz','GEOMETRY.npz','CONTEXT.json'):shutil.copy2(estimated_bundle/n,output/n)
    with np.load(output/'MOTION.npz',allow_pickle=False) as z:motion={k:z[k].copy() for k in z.files}
    if set(map(str,motion['object_ids']))!=set(value['object_ids']):raise ValueError('Given scene must retain the complete current object set')
    relation=np.asarray(record['observation_source_from_reference_source'],float)
    canonical=np.array([[1.,0,0,0],[0,0,-1.,0],[0,1.,0,0],[0,0,0,1.]])
    motion['world_from_source']=canonical@relation
    atomic_npz(np.savez_compressed, output/'MOTION.npz',**motion)
    scene=output/'PROVIDED_SCENE.json'
    dump(scene,dict(schema='dex-provided-initial-native-scene-v1',state='provided',
        given_initialization=str(given_initialization),given_initialization_sha256=digest(given_initialization),
        T_world_camera_estimated=motion['world_from_source'].tolist(),
        actual_scene_authority='Given original compiled geometry; no estimated support replacement',
        static_supports_reused=True,post_initial_motion_GT_used=False))
    record.update(given_original_initialization=dict(path=str(given_initialization),sha256=digest(given_initialization)),
        given_world_from_reference=motion['world_from_source'].tolist(),observed_scene=str(scene),observed_scene_sha256=digest(scene),
        world_alignment='Original canonical world composed once with supplied measured camera extrinsics',
        input_condition='given_original_initialization_assets_calibration__video_motion_only')
    record.pop('arena_ground',None);record.pop('frame_repair',None)
    record['input_sha256'].update({str(scene):digest(scene),str(given_initialization):digest(given_initialization)})
    dump(output/'BUNDLE.json',record)
    bind_initial(output,dict(given_initial_state=str(initial_state),input_sha256={str(initial_state):digest(initial_state)}))
    record=json.loads((output/'BUNDLE.json').read_text())
    record['input_condition']='given_original_initialization_assets_calibration__video_motion_only'
    record.pop('initial_velocity_estimate',None)
    record['initial_velocity_authority']='Exact given native initialization checkpoint, not estimated motion differences'
    dump(output/'BUNDLE.json',record);copy_scene(output)
    return output
