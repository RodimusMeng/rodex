"""Reconstruct an embodiment map from observed motion and explicit pose anchors.

The source motion is never filtered. A native IK compromise is not an observed
human trajectory: sparse, inspected native poses constrain a changing local
embodiment offset, while the complete source palm motion drives the proposal.
This is a kinematic proposal, requiring clearance and image revalidation.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import shutil
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp


def interpolate_mapping(clock, frames, native, anchors, transition_s):
    t=np.asarray(clock,float);frames=np.asarray(frames,float);native=np.asarray(native,float)
    anchors=np.asarray(anchors,float);transition=np.asarray(transition_s,float)
    if (t.ndim!=1 or len(t)<4 or np.any(np.diff(t)<=0)
            or frames.shape!=(len(t),4,4) or native.shape!=frames.shape
            or len(anchors)<2 or np.any(np.diff(anchors)<=0)
            or transition.shape!=(4,) or np.any(np.diff(transition)<=0)
            or anchors[0]!=transition[0] or anchors[-1]!=transition[-1]
            or not t[0]<anchors[0]<anchors[-1]<t[-1]
            or not np.isfinite(frames).all() or not np.isfinite(native).all()):
        raise ValueError('Full clock, proper transforms, inspected interior anchors and four transition boundaries required')
    indices=np.array([np.argmin(abs(t-a)) for a in anchors])
    if np.max(abs(t[indices]-anchors))>1e-9:raise ValueError('Use existing native clock samples')
    for transforms in (frames,native):
        r=transforms[:,:3,:3]
        if not np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-6):raise ValueError('Rigid frames required')
    relative=np.linalg.inv(frames)@native
    slopes=np.gradient(relative[:,:3,3],t,axis=0,edge_order=2)
    translation=CubicSpline(anchors,relative[indices,:3,3],
        bc_type=((1,slopes[indices[0]]),(1,slopes[indices[-1]])))
    rotations=RotationSpline(anchors,Rotation.from_matrix(relative[indices,:3,:3]))
    take=np.flatnonzero((t>=anchors[0])&(t<=anchors[-1]));inside=t[take]
    mapped=np.repeat(np.eye(4)[None],len(take),axis=0)
    mapped[:,:3,3]=translation(inside);mapped[:,:3,:3]=rotations(inside).as_matrix()
    mapped=frames[take]@mapped
    u=np.minimum(np.clip((inside-transition[0])/(transition[1]-transition[0]),0,1),
                 np.clip((transition[3]-inside)/(transition[3]-transition[2]),0,1))
    weight=u**3*(10+u*(-15+6*u))
    result=native.copy()
    result[take,:3,3]=(1-weight[:,None])*native[take,:3,3]+weight[:,None]*mapped[:,:3,3]
    delta=Rotation.from_matrix(mapped[:,:3,:3]@native[take,:3,:3].transpose(0,2,1)).as_rotvec()
    result[take,:3,:3]=Rotation.from_rotvec(weight[:,None]*delta).as_matrix()@native[take,:3,:3]
    result[indices]=native[indices]
    return result,dict(anchor_times_s=anchors.tolist(),transition_s=transition.tolist(),
        local_embodiment_offset_range_m=np.ptp(relative[indices,:3,3],axis=0).tolist(),
        maximum_palm_translation_change_m=float(np.linalg.norm(result[:,:3,3]-native[:,:3,3],axis=1).max()),
        source_motion_filtered=False,anchors_preserved=True)


def propose(source,preview,anchor_times_s,transition_s,hands,output,*,evidence):
    import mujoco
    from agent_retarget.common import dump,digest
    from agent_retarget.scene_init.source import points_to_world
    from agent_retarget.retarget.robot_binding import hands as robot_hands
    from agent_retarget.retarget.kinematic import WristPoseSolver
    from .observed_carry import palm_frames
    from .native_initial_boundary import command_targets
    from agent_retarget.retarget.execution import restore_integration_state
    if not evidence or not hands or not set(hands)<=set(source.active_hands):raise ValueError('Actual source evidence and named hands required')
    root=Path(preview);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'));solver=WristPoseSolver(model);bound=robot_hands(model)
    with np.load(root/'reference.npz',allow_pickle=False) as z:r={k:z[k].copy() for k in z.files}
    q=r['qpos'].copy();old=q.copy();clock=r['time_s'];source_clock=source.motion['source_time_s'];reports={}
    for side in hands:
        observed=palm_frames(points_to_world(source.motion,source.geometry[side+'_joints']))
        frames=np.repeat(np.eye(4)[None],len(clock),axis=0)
        frames[:,:3,3]=np.stack([np.interp(clock,source_clock,observed[:,k,3]) for k in range(3)],axis=1)
        frames[:,:3,:3]=Slerp(source_clock,Rotation.from_matrix(observed[:,:3,:3]))(clock).as_matrix()
        native=np.repeat(np.eye(4)[None],len(clock),axis=0)
        for i,row in enumerate(old):native[i,:3,3],native[i,:3,:3]=solver.pose(row,side)
        target,report=interpolate_mapping(clock,frames,native,anchor_times_s,transition_s)
        columns=model.jnt_qposadr[bound[side]['wrist_joints']];maximum_error=0.
        for i in np.flatnonzero((clock>transition_s[0])&(clock<transition_s[-1])):
            solved,error=solver.solve(q[i],side,target[i,:3,3],target[i,:3,:3],max_iterations=32)
            if error>1e-4:raise ValueError('Source-grounded native wrist proposal is infeasible; retain the failure')
            q[i,columns]=solved[columns];maximum_error=max(maximum_error,error)
        reports[side]=dict(report,maximum_native_pose_error=maximum_error)
    active=model.jnt_qposadr[[j for side in hands for j in bound[side]['wrist_joints']]]
    fixed=np.setdiff1d(np.arange(model.nq),active)
    outside=(clock<=transition_s[0])|(clock>=transition_s[-1])
    assert np.array_equal(q[:,fixed],old[:,fixed]) and np.array_equal(q[outside],old[outside])
    velocity=np.zeros((len(q),model.nv))
    for i in range(1,len(q)):mujoco.mj_differentiatePos(model,velocity[i],clock[i]-clock[i-1],q[i-1],q[i])
    velocity[0]=r['qvel'][0]
    with np.load(root/'INITIALIZATION.npz',allow_pickle=False) as z:initial=restore_integration_state(model,z['episode_initial_state'])
    r.update(qpos=q,qvel=velocity,position_command_targets=command_targets(model,q,initial.ctrl))
    parent=out/'prepared';shutil.copytree(root,parent);atomic_npz(np.savez_compressed, parent/'reference.npz',**r)
    protocol=json.loads((parent/'protocol.json').read_text());protocol['reference_sha256']=digest(parent/'reference.npz');dump(parent/'protocol.json',protocol)
    receipt=dict(schema='dex-observed-native-mapping-v1',source_native_prepared=str(root),hand='both' if len(hands)==2 else hands[0],
        input_sha256={str(root/n):digest(root/n) for n in ['reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json']},
        source_motion_sha256=digest(source.motion_path),source_geometry_sha256=digest(source.geometry_path),
        hands=hands,source_evidence=evidence,diagnostics=reports,
        source_arrays_physics_initial_state_and_fingers_unchanged=True,physics_steps=0,accepted=False,
        next='Recompute full native clearance, source-tip correspondence and useful original/native image views; this proposal is not acceptance.')
    dump(out/'NATIVE_OBSERVED_MAPPING.json',receipt);return parent,receipt
