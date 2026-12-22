"""One admitted scene/model/state, with canonical targets independent of topology."""
import numpy as np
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



def _paired_hinges(model, rest, poses, bodies, parent, child, joints):
    """Recover two axial angles from the observed relative orientation in the parent's frame."""
    import mujoco
    from scipy.spatial.transform import Rotation

    # MuJoCo orders ancestor joints before descendant joints, including joints on one body.
    first, second = sorted(joints)
    if any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in joints):
        return ()
    # Only use a serial chain. A common unobserved pivot can have several competing observations.
    p = model.jnt_bodyid[first]
    if p != child:
        for other in bodies:
            if other == child:
                continue
            ancestor = model.body_parentid[other]
            while ancestor and ancestor != child:
                if ancestor == p:
                    return ()
                ancestor = model.body_parentid[ancestor]
    frame = Rotation.from_matrix(rest.xmat[parent].reshape(3, 3)).inv()
    a, b = frame.apply(rest.xaxis[[first, second]])
    normal = np.cross(a, b)
    if normal @ normal < 1e-8:
        return ()
    def rotation(body):
        return Rotation.from_quat(poses[:, bodies[body]][:, [4, 5, 6, 3]])
    neutral = frame * Rotation.from_matrix(rest.xmat[child].reshape(3, 3))
    delta = rotation(parent).inv() * rotation(child) * neutral.inv()
    # R = Ra(u) Rb(v), so R b and R^-1 a each isolate one angle.
    rb, ia = delta.apply(b), delta.inv().apply(a)
    targets = []
    for joint, vector, radial in ((first, rb, b - a * (a @ b)), (second, ia, a - b * (a @ b))):
        sine, cosine = vector @ normal, vector @ radial
        if np.any(np.hypot(sine, cosine) < 1e-10):
            return ()
        angle = np.unwrap(np.arctan2(sine, cosine)) + rest.qpos[model.jnt_qposadr[joint]]
        if model.jnt_limited[joint]:
            lo, hi = model.jnt_range[joint]
            # Prefer the 2π branch containing the seed, if legal for the entire motion.
            k0 = np.ceil((lo - angle.min() - 1e-10) / (2 * np.pi))
            k1 = np.floor((hi - angle.max() + 1e-10) / (2 * np.pi))
            if k0 <= k1:
                angle += 2 * np.pi * np.clip(0., k0, k1)
        targets.append((joint, angle))
    return targets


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
        if current in bodies and len(joints) == 2:
            for joint, values in _paired_hinges(model, rest, poses, bodies, current, child, joints):
                samples.setdefault(joint, []).append(values)
            continue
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
