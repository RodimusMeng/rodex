"""Explicit initial-only hand/object GT input, with later trajectories masked.

Extraction belongs to the host. The generation tool receives INITIAL_STATE.json,
never an annotation archive or an object exposing its subsequent frames.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json,zipfile
import numpy as np
from agent_retarget.common import digest,dump


def first_value(path,name,*,static=False):
    import numpy.lib.format as fmt
    if static and name!='object_ids':raise ValueError('Only immutable object identity axes are static input')
    with zipfile.ZipFile(path) as z, z.open(name+'.npy') as stream:
        version=fmt.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=fmt.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=fmt.read_array_header_2_0(stream)
        else:raise ValueError('Unsupported annotation storage header; do not load the full array')
        if fortran or dtype.hasobject or not shape or shape[0]<1:raise ValueError('Initial-only extraction requires finite C-order numeric/string rows')
        out_shape=shape if static else shape[1:]
        count=int(np.prod(out_shape,dtype=np.int64));size=count*dtype.itemsize
        payload=stream.read(size)
        if len(payload)!=size:raise ValueError('Truncated initial annotation')
        value=np.frombuffer(payload,dtype=dtype).reshape(out_shape).copy()
        return value,dict(array=name,stored_shape=list(shape),decoded_rows=(shape[0] if static else 1),
            payload_bytes_read=size,post_initial_temporal_rows_decoded=0,static_identity_axis=static)


def export(sequence,source_id,assets,output):
    sequence,output=Path(sequence),Path(output)
    if output.exists():raise FileExistsError('Initial conditions are immutable versioned inputs')
    output.mkdir(parents=True)
    audit=[]
    def take(file,name,static=False):
        value,record=first_value(sequence/file,name,static=static);audit.append(dict(file=file,**record));return value
    frame=int(take('motion.npz','frame_ids'));clock=float(take('motion.npz','relative_time_s'))
    if clock!=0:raise ValueError('Initial annotation must be the declared source origin')
    if int(take('hand_geometry.npz','frame_ids'))!=frame:raise ValueError('Hand and object initial frames differ')
    ids=list(map(str,take('motion.npz','object_ids',True)));poses=take('motion.npz','object_transforms')
    if set(ids)!=set(assets):raise ValueError('Supply design assets for ALL declared objects; do not drop a missing asset')
    from agent_retarget.scene_init.source import source_rigid_transforms_valid
    if poses.shape!=(len(ids),4,4) or not source_rigid_transforms_valid(poses):raise ValueError('Invalid initial object transforms')
    hands={}
    for side,prefix in [('left','lh'),('right','rh')]:
        joints=take('hand_geometry.npz',side+'_joints');pose=take('motion.npz',prefix+'__pose_coeffs')
        translation=take('motion.npz',prefix+'__tsl');betas=take('motion.npz',prefix+'__betas')
        if joints.shape!=(21,3) or pose.shape!=(16,4) or not all(np.isfinite(x).all() for x in (joints,pose,translation,betas)):
            raise ValueError('Initial complete human-hand geometry is unavailable')
        hands[side]=dict(joints_calibration_m=joints.tolist(),mano_pose_wxyz=pose.tolist(),mano_translation_calibration_m=translation.tolist(),
            mano_shape_betas=betas.tolist(),wrist_definition='Joint0 of supplied initial hand geometry; MANO model translation remains separate')
    public=dict(schema='dex-given-initial-hand-object-state-v1',source_id=source_id,source_time_s=0.,source_frame_id=frame,
        coordinate_frame='Original measured calibration source coordinates, metres; existing declared +Y up convention',
        condition='given_initial_state_assets_calibration__video_motion_only',authority='User-authorized initial GT only',
        object_ids=ids,object_transforms_calibration=poses.tolist(),hands=hands,
        assets={oid:dict(path=str(Path(mesh).resolve()),sha256=digest(mesh)) for oid,mesh in assets.items()},
        hand_object_GT_initial_only=True,post_initial_motion_GT_available=False,interaction_or_stage_GT_available=False,
        initial_velocity_authority='Not supplied: infer only from allowed video/estimates; no GT finite differences',
        static_environment='Supplied robot-only environment and measured calibration reused; missing task supports remain attributed reconstruction')
    dump(output/'INITIAL_STATE.json',public)
    dump(output/'PRIVATE_EXTRACTION_RECEIPT.json',dict(source_sequence=str(sequence),decoded=audit,
        public_sha256=digest(output/'INITIAL_STATE.json'),temporal_GT_rows_decoded_per_channel=1,
        later_GT_trajectory_exported=False,stage_or_contact_annotations_opened=False,annotation_archives_exposed_to_agent=False))
    return output/'INITIAL_STATE.json'


def load(path,*,source_id=None):
    value=json.loads(Path(path).read_text())
    if (value.get('schema')!='dex-given-initial-hand-object-state-v1' or value.get('source_time_s')!=0.
            or value.get('hand_object_GT_initial_only') is not True or value.get('post_initial_motion_GT_available') is not False
            or value.get('interaction_or_stage_GT_available') is not False):raise ValueError('Only explicitly authorized initial conditions may be consumed')
    if source_id is not None and value['source_id']!=source_id:raise ValueError('Initial state belongs to another source')
    for asset in value['assets'].values():
        if digest(asset['path'])!=asset['sha256']:raise ValueError('Supplied design asset changed')
    return value


def constrain(motion,geometry,value,calibration_from_reference,active_hands):
    """Set the exact authorized endpoint; later estimates remain proposals."""
    from agent_retarget.rgbd.rgbd_contract import rigid_transform
    from scipy.spatial.transform import Rotation
    if float(motion['source_time_s'][0])!=0:raise ValueError('Full source clock must start at0')
    relation=rigid_transform(calibration_from_reference);inverse=np.linalg.inv(relation)
    ids=list(map(str,motion['object_ids']))
    if set(ids)!=set(value['object_ids']):raise ValueError('Initial objects must match the complete reference')
    source_poses=np.asarray(value['object_transforms_calibration']);lookup={oid:i for i,oid in enumerate(value['object_ids'])}
    for i,oid in enumerate(ids):motion['object_transforms'][0,i]=inverse@source_poses[lookup[oid]]
    for side in active_hands:
        hand=value['hands'][side];joints=np.asarray(hand['joints_calibration_m'])@inverse[:3,:3].T+inverse[:3,3]
        geometry[side+'_joints'][0]=joints;motion[side+'_wrist_positions'][0]=joints[0]
        q=np.asarray(hand['mano_pose_wxyz'][0]);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        motion[side+'_wrist_rotations'][0]=inverse[:3,:3]@R
    return dict(authority='Given initial state only',fixed_source_time_s=0.,later_estimates_modified=False,
        continuity_not_yet_certified=True,full_video_recheck_required=True)


def velocity_proposal(motion):
    """Differentiate visual estimates, never a GT-anchor/estimate jump."""
    from agent_retarget.scene_init.pipeline import Settings,estimate_initial_velocities
    times=np.asarray(motion['source_time_s']);keep=times>0
    if int(keep.sum())<2:raise ValueError('Two positive-time visual pose estimates are needed for an initial velocity proposal')
    linear,angular=estimate_initial_velocities(times[keep],motion['object_transforms'][keep],Settings().velocity_sigma_frames)
    return dict(authority='Visual motion estimates only, excluding the fixed initial anchor',object_ids=list(map(str,motion['object_ids'])),
        linear_reference_mps=linear.tolist(),angular_reference_radps=angular.tolist(),initial_GT_finite_differences_used=False,
        source_times_used_s=times[keep].tolist(),unchanged_velocity_sigma_frames=Settings().velocity_sigma_frames,
        physically_validated=False)


def bind_bundle(bundle,plan):
    bundle=Path(bundle);state=Path(plan['given_initial_state']).resolve()
    if plan['input_sha256'].get(str(state))!=digest(state):raise ValueError('Initial condition must be bound to this input version')
    path=bundle/'BUNDLE.json';record=json.loads(path.read_text());value=load(state,source_id=record['sequence_id'])
    with np.load(bundle/'MOTION.npz',allow_pickle=False) as z:m={k:z[k].copy() for k in z.files}
    with np.load(bundle/'GEOMETRY.npz',allow_pickle=False) as z:g={k:z[k].copy() for k in z.files}
    velocity=None if record.get('given_original_initialization') else velocity_proposal(m)
    report=constrain(m,g,value,record['observation_source_from_reference_source'],record['active_hands'])
    atomic_npz(np.savez_compressed, bundle/'MOTION.npz',**m);atomic_npz(np.savez_compressed, bundle/'GEOMETRY.npz',**g)
    # A writable candidate may already bind its own program output. Reasserting
    # the supplied endpoint creates a new version of that SAME local artifact;
    # refresh only its self-binding, never a prior input's immutable hash.
    for name in ('MOTION.npz','GEOMETRY.npz'):
        key=str((bundle/name).resolve())
        if key in record['input_sha256']:record['input_sha256'][key]=digest(bundle/name)
    record.update(given_initial_state=str(state),given_initial_state_sha256=digest(state),input_condition=value['condition'],
        initial_constraint=report,post_initial_generation_reference_is_GT=False)
    if velocity is not None:record['initial_velocity_estimate']=velocity
    record['input_sha256'][str(state)]=digest(state)
    record.setdefault('reference_authority',{}).setdefault('fields',{})['initial_state']=dict(origin='provided_initial_GT',source_read_only=True,source_time_s=0.,source=str(state),sha256=digest(state))
    dump(path,record);dump(bundle/'INITIAL_CONSTRAINT.json',report)
    return record
