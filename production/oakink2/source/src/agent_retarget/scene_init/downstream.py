"""One admitted scene/model/state, with canonical targets independent of topology."""
import json,shutil
from pathlib import Path
import numpy as np
from .assets import sha
from .pipeline import write,restore
from .bindings import component_poses
from .source_frame_registration import native_pose_targets


def canonical_targets(motion,clock):
    from scipy.spatial.transform import Rotation,Slerp
    from .pipeline import transform_source
    source,transforms=transform_source(motion);out=np.empty((len(clock),len(motion['object_ids']),7))
    for i in range(len(motion['object_ids'])):
        T=transforms[:,i]
        out[:,i,:3]=np.stack([np.interp(clock,source,T[:,c,3]) for c in range(3)],axis=1)
        out[:,i,3:]=Slerp(source,Rotation.from_matrix(T[:,:3,:3]))(clock).as_quat()[:,[3,0,1,2]]
    return out



def _project_observed_passive_joints(model, seed, output, poses, index, record):
    """Project identifiable scalar joints between tracked native body frames."""
    import mujoco
    from scipy.spatial.transform import Rotation

    bodies = {model.body(name).id: index[oid] for oid, name in record['component_bodies'].items() if oid in index}
    if len(bodies) < 2:
        return
    rest = mujoco.MjData(model)
    rest.qpos[:] = seed
    mujoco.mj_kinematics(model, rest)
    samples = {}
    for child, child_track in bodies.items():
        current = child
        joints = []
        while current:
            joints.extend(range(model.body_jntadr[current], model.body_jntadr[current] + model.body_jntnum[current]))
            current = model.body_parentid[current]
            if current in bodies:
                break
        if current not in bodies or len(joints) != 1:
            # With no unique observed coordinate, keep the passive seed. GT stays independent.
            continue
        joint = joints[0]
        kind = model.jnt_type[joint]
        if kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        address = model.jnt_qposadr[joint]
        parent_rest = Rotation.from_matrix(rest.xmat[current].reshape(3, 3))
        axis = parent_rest.inv().apply(rest.xaxis[joint])
        parent_target = poses[:, bodies[current]]
        child_target = poses[:, child_track]
        parent_rotation = Rotation.from_quat(parent_target[:, [4, 5, 6, 3]])
        if kind == mujoco.mjtJoint.mjJNT_SLIDE:
            target = parent_rotation.inv().apply(child_target[:, :3] - parent_target[:, :3])
            offset = parent_rest.inv().apply(rest.xpos[child] - rest.xpos[current])
            values = seed[address] + (target - offset) @ axis
        else:
            child_rest = Rotation.from_matrix(rest.xmat[child].reshape(3, 3))
            child_rotation = Rotation.from_quat(child_target[:, [4, 5, 6, 3]])
            twist = (parent_rotation.inv() * child_rotation * (parent_rest.inv() * child_rest).inv()).as_quat()
            delta = 2 * np.arctan2(twist[:, :3] @ axis, twist[:, 3])
            delta = np.unwrap((delta + np.pi) % (2 * np.pi) - np.pi)
            values = seed[address] + delta
        samples.setdefault(joint, []).append(values)
    for joint, estimates in samples.items():
        values = np.mean(estimates, axis=0)
        if model.jnt_limited[joint]:
            values = np.clip(values, *model.jnt_range[joint])
        output[:, model.jnt_qposadr[joint]] = values


def _project_observed_floating_members(model,output,poses,index,record):
    from scipy.spatial.transform import Rotation
    import mujoco
    from .mechanisms import tracked_floating_layout, floating_coordinates_from_relative

    native=(record.get('asset_provenance') or {}).get('native') or {}
    declared=native.get('floating_coordinates',{})
    if not declared:
        return
    root_id=record['root_component_id']
    root_body=model.body(record['component_bodies'][root_id]).id
    root_pose=poses[:,index[root_id]]
    root_rotation=Rotation.from_quat(root_pose[:,[4,5,6,3]])
    rest=mujoco.MjData(model)
    mujoco.mj_kinematics(model,rest)
    child_tracks={model.body(name).id:index[object_id] for object_id,name in record['component_bodies'].items()}
    for native_names in declared.values():
        names=[record['prefix']+name for name in native_names]
        layout=tracked_floating_layout(model,root_body,names)
        if layout is None:
            continue
        child,slide_addresses,ball_address,_=layout
        if child not in child_tracks:
            continue
        child_pose=poses[:,child_tracks[child]]
        child_rotation=Rotation.from_quat(child_pose[:,[4,5,6,3]])
        translation=root_rotation.inv().apply(child_pose[:,:3]-root_pose[:,:3])
        orientation=(root_rotation.inv()*child_rotation).as_matrix()
        slides,ball=floating_coordinates_from_relative(model,rest,root_body,layout,translation,orientation)
        output[:,slide_addresses]=slides
        output[:,ball_address:ball_address+4]=ball


def project_configuration(model,seed,robot_qpos,poses,bindings,assets,*,actuator_order=False):
    """Kinematic projection is an optimizer aid; never a replacement task target."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.conditioning import _robot_channels

    poses=native_pose_targets(poses,bindings)
    _, robot_addresses, _ = _robot_channels(model)
    robot_qpos = np.asarray(robot_qpos)
    expected_width = model.nu if actuator_order else model.nq
    if robot_qpos.shape != (len(poses), expected_width):
        raise ValueError('Robot reference coordinates differ from the declared model or actuator order')
    robot_targets = robot_qpos if actuator_order else robot_qpos[:, robot_addresses]
    output = np.repeat(seed[None], len(robot_qpos), axis=0)
    output[:, robot_addresses] = robot_targets
    index={b['object_id']:i for i,b in enumerate(bindings)};data=mujoco.MjData(model)
    for i,b in enumerate(bindings):
        if b['kind']=='free_component':output[:,b['qpos_address']:b['qpos_address']+7]=poses[:,i]
    for record in assets.values():
        if not record.get('root_component_id'):continue
        prefix=record['prefix'];m=record['mechanism'];root=index[record['root_component_id']]
        for oid,name in record.get('free_joints',{}).items():
            address=int(model.jnt_qposadr[model.joint(name).id]);output[:,address:address+7]=poses[:,index[oid]]
        if not m:continue
        if m['kind']=='native_passive':
            _project_observed_passive_joints(model,seed,output,poses,index,record)
            _project_observed_floating_members(model,output,poses,index,record)
            continue
        child=index[m['child_component_id']]
        parent_body_name=m.get('nested_parent_body')
        if parent_body_name is None:
            address=int(model.jnt_qposadr[model.joint(prefix+'root_free').id]);output[:,address:address+7]=poses[:,root]
        else:
            parent=m['parent_component_id']
            registered=record['component_bodies'][parent]
            child_body=model.body(record['component_bodies'][m['child_component_id']]).id
            actual=model.body(registered).id
            if (m['kind']!='threaded_cap' or registered!=parent_body_name
                    or int(model.body_parentid[child_body])!=actual
                    or int(model.body_rootid[actual])==actual):
                raise ValueError('Nested passive thread does not bind its installed moving parent')
        if m['kind']=='flexible_connector':
            from .flexible_connector import flexible_seed
            pa=poses[:,root];ca=poses[:,child]
            for t,q in enumerate(output):
                ar=Rotation.from_quat(pa[t,3:][[1,2,3,0]]).as_matrix();br=Rotation.from_quat(ca[t,3:][[1,2,3,0]]).as_matrix()
                relative=np.eye(4);relative[:3,:3]=ar.T@br;relative[:3,3]=ar.T@(ca[t,:3]-pa[t,:3])
                for name,value in flexible_seed(m,relative).items():
                    a=model.jnt_qposadr[model.joint(prefix+name).id];q[a:a+4]=value
            continue
        if m['kind']=='detachable_connection':
            from .detachable import carrier_seed,DetachableRuntime
            for oid,name in m['free_joints'].items():
                address=int(model.jnt_qposadr[model.joint(prefix+name).id]);output[:,address:address+7]=poses[:,index[oid]]
            pa=int(model.jnt_qposadr[model.joint(prefix+m['free_joints'][m['parent_component_id']]).id])
            ca=int(model.jnt_qposadr[model.joint(prefix+m['free_joints'][m['child_component_id']]).id])
            for q in output:
                for name,value in carrier_seed(m,DetachableRuntime.relative(q,pa,ca)).items():
                    q[model.jnt_qposadr[model.joint(prefix+name).id]]=value
            continue
        T=np.asarray(m['zero_relative_transform'])
        if parent_body_name is None:
            parent_R=Rotation.from_quat(poses[:,root,3:][:,[1,2,3,0]]).as_matrix()
        else:
            parent_R=np.empty((len(output),3,3))
            for t,q in enumerate(output):
                data.qpos[:]=q
                mujoco.mj_kinematics(model,data)
                parent_R[t]=data.xmat[actual].reshape(3,3)
        child_R=Rotation.from_quat(poses[:,child,3:][:,[1,2,3,0]]).as_matrix();relative=np.swapaxes(parent_R,1,2)@child_R
        if m['kind']=='hinge':
            values=Rotation.from_matrix(relative@T[:3,:3].T).as_rotvec()@np.asarray(m['axis_parent'])
            output[:,model.jnt_qposadr[model.joint(prefix+m.get('joint_name','hinge')).id]]=values
        elif m['kind']=='slide':
            xyz=np.einsum('tji,tj->ti',parent_R,poses[:,child,:3]-poses[:,root,:3])
            values=(xyz-T[:3,3])@np.asarray(m['axis_parent'])
            output[:,model.jnt_qposadr[model.joint(prefix+m.get('joint_name','slide')).id]]=values
        elif m['kind']=='threaded_cap':
            angles=Rotation.from_matrix(T[:3,:3].T@relative).as_euler('ZYX')
            if parent_body_name is not None:
                angles[:,0]=np.unwrap(angles[:,0])
            for j,name in enumerate(('yaw','tilt_y','tilt_x')):output[:,model.jnt_qposadr[model.joint(prefix+name).id]]=angles[:,j]
            for name in ('x','y','z'):output[:,model.jnt_qposadr[model.joint(prefix+name).id]]=0.
            bid=model.body(record['component_bodies'][m['child_component_id']]).id
            for t,q in enumerate(output):
                data.qpos[:]=q;mujoco.mj_kinematics(model,data)
                correction=T[:3,:3].T@parent_R[t].T@(poses[t,child,:3]-data.xpos[bid])
                for j,name in enumerate(('x','y','z')):q[model.jnt_qposadr[model.joint(prefix+name).id]]=correction[j]
        else:raise ValueError('Unsupported native mechanism projection')
    if not np.array_equal(output[:, robot_addresses], robot_targets):
        raise ValueError('Passive object projection overlaps a driven robot joint')
    return output


def prepare_parent(root,source,scene,folder,through_segment=None):
    """Consume immutable preparation; legacy free-body scene builders are bypassed."""
    import mujoco
    root=Path(root);scene=Path(scene).resolve();folder=Path(folder)
    if (scene.parents[1]/'INVALIDATED.json').exists():raise ValueError('This asset scene batch was invalidated')
    admission=json.loads((scene/'INPUT_ADMISSION.json').read_text())
    if admission['source_sequence']!=source:raise ValueError('Admission belongs to another source')
    if admission['physical_model_sha256']!=sha(scene/'model.mjb') or admission['initial_state_sha256']!=sha(scene/'INITIALIZATION.npz'):
        raise ValueError('Scene changed after input screening')
    for field,name in [('bindings_sha256','BINDINGS.json'),('assets_sha256','ASSETS.json'),('supports_sha256','SUPPORTS.json')]:
        if admission[field]!=sha(scene/name):raise ValueError('Scene metadata changed after screening')
    data_folder=root/'data/oakink2/sequences'/source
    with np.load(data_folder/'motion.npz',allow_pickle=False) as z:motion={k:z[k] for k in z.files}
    if sha(data_folder/'motion.npz')!=admission['source_motion_sha256']:raise ValueError('Source changed after screening')
    context=json.loads((data_folder/'release_task_context.json').read_text())
    from agent_retarget.retarget.scope import source_scope,scoped_stages
    scope=source_scope(context,motion['frame_ids'],through_segment)
    model,data=restore(scene);all_bindings=json.loads((scene/'BINDINGS.json').read_text())
    mapping={b['object_id']:b for b in all_bindings};bindings=[mapping[str(oid)] for oid in motion['object_ids']]
    from agent_retarget.retarget.conditioning import robot_reference_array
    metadata_path = scene/'ROBOT_REFERENCE.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    with np.load(scene/'ROBOT_REFERENCE.npz',allow_pickle=False) as z:
        full_clock = z['time_s']
        clock = np.r_[full_clock[full_clock < scope['end_s']-1e-9], scope['end_s']]
        samples = robot_reference_array(model, z['qpos'],
            actuator_order=metadata.get('coordinate_layout') == 'actuator_order')
        robot = np.stack([np.interp(clock, full_clock, channel) for channel in samples.T], axis=1)
    poses=canonical_targets(motion,clock);assets=json.loads((scene/'ASSETS.json').read_text())
    from agent_retarget.retarget.reference_candidates import choose
    robot,reference_selection=choose(root,source,model,clock,robot,poses,bindings,assets,data.qpos.copy())
    q=project_configuration(model,data.qpos.copy(),robot,poses,bindings,assets,actuator_order=True)
    v=np.zeros((len(q),model.nv))
    for i in range(1,len(q)):mujoco.mj_differentiatePos(model,v[i],clock[i]-clock[i-1],q[i-1],q[i])
    v[0]=v[1]
    folder.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json','ASSETS.json','ASSET_CAPABILITIES.json','SUPPORTS.json','INPUT_ADMISSION.json','RECONSTRUCTED_BACKGROUND.json','COLLISION_PROVIDER.json'):
        if (scene/name).exists():shutil.copyfile(scene/name,folder/name)
    np.savez_compressed(folder/'reference.npz',time_s=clock,qpos=q,qvel=v,object_ids=motion['object_ids'],object_poses=poses)
    write(folder/'robot_reference_selection.json',reference_selection)
    write(folder/'source_scope.json',scope);write(folder/'stages.json',scoped_stages(context,motion['frame_ids'],scope))
    write(folder/'reference_projection.json',dict(maximum_component_origin_projection_error_m=float(np.linalg.norm(component_poses(model,q,bindings)[:,:,:3]-poses[:,:,:3],axis=-1).max()),
        canonical_pose_targets_separate=True,source_targets_unchanged=True,physical_episode_initial_state_separate=True))
    objects={oid:dict(source_mesh=str(p),source_sha256=digest) for oid,digest in admission['source_meshes_sha256'].items()
        for p in [next(p for p in (data_folder.parents[1]/'release_objects/object_repair/object_repair/align_ds'/oid).iterdir() if p.suffix in ('.obj','.ply') and sha(p)==digest)]}
    protocol=dict(source_sequence=source,objects=objects,scene_sha256=sha(folder/'scene.xml'),reference_sha256=sha(folder/'reference.npz'),
        source_motion_sha256=sha(data_folder/'motion.npz'),source_geometry_sha256=sha(data_folder/'hand_geometry.npz'),context_sha256=sha(data_folder/'release_task_context.json'),
        source_scope=scope,shared_asset_scene=str(scene),physical_model_sha256=sha(folder/'model.mjb'),initialization_sha256=sha(folder/'INITIALIZATION.npz'),
        input_admission_sha256=sha(folder/'INPUT_ADMISSION.json'),robot_reference_selection_sha256=sha(folder/'robot_reference_selection.json'),support_mode='flash-full-scene',assembly_mode='native-assets',collision_aware_reference=reference_selection['selected']=='support_aware',
        robot='Sharpa bimanual five-finger dexterous hands',legacy_scene_builder_used=False,object_targets='Exact canonical body xyz/wxyz, independent of generalized coordinates')
    if (folder/'ASSET_CAPABILITIES.json').exists():protocol['asset_capabilities']=json.loads((folder/'ASSET_CAPABILITIES.json').read_text())
    if (folder/'COLLISION_PROVIDER.json').exists():protocol['collision_provider_sha256']=sha(folder/'COLLISION_PROVIDER.json')
    write(folder/'protocol.json',protocol);return folder
