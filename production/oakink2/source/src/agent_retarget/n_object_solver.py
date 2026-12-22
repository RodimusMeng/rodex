"""Address-aware rigid-object rewards for the fixed SPIDER sampling optimizer.

Object identities bind to physical bodies, including native mechanism parts.
The upstream simulator/optimizer remain unchanged. Guidance and object actuators
are deliberately unsupported. Quaternion differences use SPIDER's wxyz convention.
"""
import numpy as np


def bind_model(config, model, object_ids, bindings=None):
    import mujoco
    from agent_retarget.scene_init.bindings import bind_components
    objects=bind_components(model,object_ids) if bindings is None else bindings
    if list(map(str,object_ids))!=[b['object_id'] for b in objects]:raise ValueError('Canonical component identity/order mismatch')
    assert len({b['body_id'] for b in objects})==len(objects), 'Duplicate component body binding'
    for b in objects:
        if model.body(b['body_id']).name!=b.get('body_name',model.body(b['body_id']).name):raise ValueError('Component body mismatch')
    controlled = model.actuator_trnid[:, 0]
    if bindings is None:
        passive_joints=set(range(model.njnt))-set(map(int,controlled))
        assert {int(model.jnt_bodyid[j]) for j in passive_joints}<={b['body_id'] for b in objects}, 'Unbound physical object component'
    assert len(set(controlled.tolist())) == model.nu
    assert np.array_equal(model.jnt_qposadr[controlled], np.arange(model.nu))
    assert np.array_equal(model.jnt_dofadr[controlled], np.arange(model.nu))
    assert all(model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE) for j in controlled)
    assert not config.contact_guidance and not config.perturb_force and not config.perturb_torque
    config.nq, config.nv, config.nu, config.npair = model.nq, model.nv, model.nu, model.npair
    config.nq_obj = 7 * len(objects)
    config.rigid_objects = objects
    return objects


def difference(config, simulated, reference):
    import torch
    from spider.math import quat_sub
    reference = reference.expand_as(simulated)
    result = torch.zeros((len(simulated), config.nv), device=simulated.device, dtype=simulated.dtype)
    result[:, :config.nu] = simulated[:, :config.nu] - reference[:, :config.nu]
    for obj in config.rigid_objects:
        q, v = obj['qpos_address'], obj['dof_address']
        result[:, v:v + 3] = simulated[:, q:q + 3] - reference[:, q:q + 3]
        result[:, v + 3:v + 6] = quat_sub(simulated[:, q + 3:q + 7], reference[:, q + 3:q + 7])
    return result


def weights(config, like):
    import torch
    result = torch.full((config.nv,), config.joint_rew_scale, device=like.device, dtype=like.dtype)
    half=max(1,config.nu//2 if config.embodiment_type=='bimanual' else config.nu)
    for start in range(0, config.nu, half):
        result[start:start + 3] = config.base_pos_rew_scale
        result[start + 3:start + 6] = config.base_rot_rew_scale
    for obj in config.rigid_objects:
        if 'dof_address' not in obj:continue
        v = obj['dof_address']
        priority = getattr(config, 'object_conditioning', {}).get(obj['object_id'], 1.0)
        result[v:v + 3] = config.pos_rew_scale * priority
        result[v + 3:v + 6] = config.rot_rew_scale * priority
    return result


def get_reward(config, env, ref_slice):
    import torch
    import warp as wp
    qpos = wp.to_torch(env.data_wp.qpos); qvel = wp.to_torch(env.data_wp.qvel)
    if len(ref_slice)>5:
        from .scene_init.bindings import warp_component_poses
        from spider.math import quat_sub
        actual=warp_component_poses(env,config.rigid_objects);target=ref_slice[5].expand_as(actual)
        delta=qpos[:,:config.nu]-ref_slice[0][...,:config.nu]
        robot_weights=torch.full((config.nu,),config.joint_rew_scale,device=qpos.device,dtype=qpos.dtype)
        half=max(1,config.nu//2 if config.embodiment_type=='bimanual' else config.nu)
        for start in range(0,config.nu,half):
            robot_weights[start:start+3]=config.base_pos_rew_scale
            robot_weights[start+3:start+6]=config.base_rot_rew_scale
        squared=torch.sum((delta*robot_weights)**2,dim=1)
        for i,obj in enumerate(config.rigid_objects):
            priority=config.object_conditioning.get(obj['object_id'],1.)
            xyz=(actual[:,i,:3]-target[:,i,:3])*config.pos_rew_scale*priority
            angle=quat_sub(actual[:,i,3:],target[:,i,3:])*config.rot_rew_scale*priority
            squared+=torch.sum(xyz**2+angle**2,dim=1)
        qpos_dist=torch.sqrt(squared)
    else:
        delta = difference(config, qpos, ref_slice[0])
        qpos_dist = torch.linalg.vector_norm(delta * weights(config, qpos), dim=1)
    qvel_dist = torch.linalg.vector_norm(qvel - ref_slice[1], dim=1)
    reward = -qpos_dist - config.vel_rew_scale * qvel_dist
    if hasattr(config, 'geometry_objective'):
        from .retarget.objectives import geometry_penalty
        penalty, geometry_info = geometry_penalty(config, env, ref_slice)
        reward = reward - penalty
    else:
        geometry_info = {}
    # Never make non-finite speculative worlds attractive to softmax selection.
    reward = torch.where(torch.isfinite(reward), reward, torch.full_like(reward, -1e6))
    return reward, dict(qpos_dist=qpos_dist, qvel_dist=qvel_dist, qpos_rew=-qpos_dist,
                        qvel_rew=-config.vel_rew_scale * qvel_dist, **geometry_info)


def get_terminal_reward(config, env, ref_slice):
    value, info = get_reward(config, env, ref_slice)
    return config.terminal_rew_scale * value, info


def termination(config, simulated, reference):
    import torch
    delta = difference(config, simulated, reference)
    failed = ~torch.isfinite(simulated).all(dim=1)
    for obj in config.rigid_objects:
        v = obj['dof_address']
        failed |= torch.linalg.vector_norm(delta[:, v:v + 3], dim=1) > config.object_pos_threshold
        failed |= torch.linalg.vector_norm(delta[:, v + 3:v + 6], dim=1) > config.object_rot_threshold
    return failed


def get_terminate(config, env, ref_slice):
    import warp as wp
    if len(ref_slice)>5:
        import torch
        from .scene_init.bindings import warp_component_poses
        from spider.math import quat_sub
        actual=warp_component_poses(env,config.rigid_objects);target=ref_slice[5].expand_as(actual)
        return ((torch.linalg.vector_norm(actual[:,:,:3]-target[:,:,:3],dim=-1)>config.object_pos_threshold)
            |(torch.linalg.vector_norm(quat_sub(actual[:,:,3:].reshape(-1,4),target[:,:,3:].reshape(-1,4)).reshape(len(actual),-1,3),dim=-1)>config.object_rot_threshold)).any(dim=1)
    return termination(config, wp.to_torch(env.data_wp.qpos), ref_slice[0].unsqueeze(0))
