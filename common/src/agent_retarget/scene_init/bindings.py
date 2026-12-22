"""Object identity binds to a body frame, independently of joint topology."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .source_frame_registration import source_pose_observations


def verify_binding_projection(source_scene, prepared, source_order):
    """Verify the two prepared tables together against the installed scene."""
    def bindings(folder, name):
        path = Path(folder)/name
        if not path.is_file() and name == 'BACKGROUND_BINDINGS.json':
            return None, []
        contents = path.read_bytes()
        return hashlib.sha256(contents).hexdigest(), json.loads(contents)

    original_sha, original = bindings(source_scene, 'BINDINGS.json')
    original_background_sha, original_background = bindings(source_scene, 'BACKGROUND_BINDINGS.json')
    tracked_sha, tracked = bindings(prepared, 'BINDINGS.json')
    background_sha, background = bindings(prepared, 'BACKGROUND_BINDINGS.json')

    original_rows = original + original_background
    installed = {row['object_id']: row for row in original_rows}
    split = {row['object_id']: row for row in tracked + background}
    if (len(installed) != len(original_rows)
            or len(split) != len(tracked) + len(background)
            or [row['object_id'] for row in tracked] != list(source_order)
            or installed != split):
        raise ValueError('Prepared source and passive bindings differ from the installed physical scene')
    return dict(
        schema='dex-scene-binding-projection-v1',
        original_scene_bindings_sha256=original_sha,
        original_background_bindings_sha256=original_background_sha,
        bindings_sha256=tracked_sha,
        background_bindings_sha256=background_sha,
        tracked_objects=len(tracked), passive_objects=len(background),
    )


def component_poses(model,qpos,bindings):
    import mujoco
    qpos=np.asarray(qpos);single=qpos.ndim==1
    values=qpos[None] if single else qpos
    if values.shape[1]!=model.nq:raise ValueError('Physical configuration/model mismatch')
    data=mujoco.MjData(model);result=np.empty((len(values),len(bindings),7))
    for t,q in enumerate(values):
        data.qpos[:]=q;mujoco.mj_kinematics(model,data)
        for i,b in enumerate(bindings):
            bid=b.get('body_id')
            if bid is None:bid=int(model.jnt_bodyid[b['joint_id']])
            result[t,i,:3]=data.xpos[bid];result[t,i,3:]=data.xquat[bid]
    result=source_pose_observations(result,bindings)
    return result[0] if single else result


def bind_components(model,object_ids):
    import mujoco
    from .mechanisms import model_mechanisms
    native={}
    for r in model_mechanisms(model):
        m=r['mechanism'];native[m['parent_component_id']]=r['prefix']+'base';native[m['child_component_id']]=r['prefix']+'part'
    rows=[]
    for i,oid in enumerate(map(str,object_ids)):
        if oid in native:rows.append(dict(object_id=oid,body_name=native[oid],body_id=model.body(native[oid]).id,kind='native_component'))
        else:
            jid=model.joint(f'object_{i}_joint').id
            if model.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError('Unregistered physical component')
            rows.append(dict(object_id=oid,joint_id=jid,body_id=int(model.jnt_bodyid[jid]),kind='free_component',
                qpos_address=int(model.jnt_qposadr[jid]),dof_address=int(model.jnt_dofadr[jid])))
    return rows


def warp_component_poses(env,bindings):
    import torch,warp as wp
    # Forward kinematics must represent the current post-integration qpos;
    # derived xpos is otherwise one microstep behind for some backends.
    import mujoco_warp as mjw
    mjw.kinematics(env.model_wp,env.data_wp)
    ids=[b['body_id'] for b in bindings]
    result=torch.cat([wp.to_torch(env.data_wp.xpos)[:,ids],wp.to_torch(env.data_wp.xquat)[:,ids]],dim=-1)
    active=[(i,b['body_from_source_m']) for i,b in enumerate(bindings) if 'body_from_source_m' in b]
    if active:
        from scipy.spatial.transform import Rotation

        indices,frames=zip(*active)
        frames=np.asarray(frames)
        native=result[:,indices]
        p=native[...,:3]
        w=native[...,3:4]
        q=native[...,4:]
        offset=torch.as_tensor(frames[:,:3,3],dtype=p.dtype,device=p.device).expand_as(q)
        basis=torch.as_tensor(Rotation.from_matrix(frames[:,:3,:3]).as_quat(),dtype=q.dtype,device=q.device)
        v=basis[:,:3].expand_as(q)
        s=basis[:,3:].expand_as(w)
        shifted=p+offset+2*torch.linalg.cross(q,torch.linalg.cross(q,offset)+w*offset)
        rotated=torch.cat([w*s-(q*v).sum(dim=-1,keepdim=True),
                           w*v+s*q+torch.linalg.cross(q,v)],dim=-1)
        result[:,indices]=torch.cat([shifted,rotated],dim=-1)
    return result


def component_velocities(model,qpos,qvel,bindings):
    """World-frame origin linear/angular velocities for arbitrary body topology."""
    import mujoco
    qpos=np.asarray(qpos);qvel=np.asarray(qvel);single=qpos.ndim==1
    qs=qpos[None] if single else qpos;vs=qvel[None] if single else qvel
    if qs.shape!=(len(qs),model.nq) or vs.shape!=(len(qs),model.nv):raise ValueError('Configuration/velocity/model mismatch')
    data=mujoco.MjData(model);jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);out=np.empty((len(qs),len(bindings),6))
    for t,(q,v) in enumerate(zip(qs,vs)):
        data.qpos[:]=q;mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        for i,b in enumerate(bindings):
            bid=b.get('body_id',int(model.jnt_bodyid[b['joint_id']]) if 'joint_id' in b else None)
            if bid is None:raise ValueError('Missing component body identity')
            mujoco.mj_jacBody(model,data,jp,jr,bid)
            linear,angular=jp@v,jr@v
            frame=b.get('body_from_source_m')
            if frame is not None:
                offset=data.xmat[bid].reshape(3,3)@np.asarray(frame)[:3,3]
                linear=linear+np.cross(angular,offset)
            out[t,i,:3]=linear;out[t,i,3:]=angular
    return out[0] if single else out


def target_poses(model,raw,bindings):
    """Canonical object targets are explicit; model projection is only an IK aid."""
    if 'object_poses' in raw:
        poses=np.asarray(raw['object_poses'])
        if poses.shape!=(len(raw['qpos']),len(bindings),7) or not np.isfinite(poses).all():raise ValueError('Invalid canonical target channel')
        return poses
    return component_poses(model,raw['qpos'],bindings)
