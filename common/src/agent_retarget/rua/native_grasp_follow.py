"""Observed rigid-hold target-hand adaptation, using existing native IK.

Human estimates and object motion are read-only. A fixed finger posture during
an observed hold is a robot reference, not a weld, locked physical DOF, object
force, or replacement for dynamic execution. Every resulting frame is audited.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json,shutil
import numpy as np
from scipy.spatial.transform import Rotation


def _transition_window(clock, phase_s, anchor_time_s):
    phase = np.asarray(phase_s, dtype=float)
    bounds = f'{clock[0]:.9g}–{clock[-1]:.9g} s on the native clock'
    if (phase.shape != (4,) or not np.all(np.isfinite(phase))
            or np.any(np.diff(phase) <= 0) or phase[0] < clock[0] or phase[-1] > clock[-1]):
        raise ValueError('Use four strictly increasing transition times within '
                         + bounds + '. The first and last samples may be boundaries and remain unchanged.')
    if not phase[1] <= anchor_time_s <= phase[2]:
        raise ValueError(f'Use an observed hold anchor between {phase[1]:.9g} and {phase[2]:.9g} s.')
    return phase


def propose(preview,hand,object_id,anchor_time_s,phase_s,actors,output,*,evidence):
    import mujoco
    from agent_retarget.common import dump,digest
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.retarget.kinematic import WristPoseSolver
    from agent_retarget.retarget.pose_constraints import solve
    root,output=Path(preview),Path(output)
    with np.load(root/'reference.npz',allow_pickle=False) as z:reference={k:z[k].copy() for k in z.files}
    clock=reference['time_s'];old=reference['qpos'];phase=_transition_window(clock,phase_s,anchor_time_s)
    if not evidence or not actors or not set(actors)<=set(['thumb','index','middle','ring','pinky']):
        raise ValueError('Provide current source/native anchor evidence and named finger actors for the observed hold.')
    output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'));data=mujoco.MjData(model);robot=hands(model)[hand]
    bindings=json.loads((root/'BINDINGS.json').read_text());body=next(int(b['body_id']) for b in bindings if str(b['object_id'])==object_id)
    object_geoms=[g for g in range(model.ngeom) if int(model.geom_bodyid[g])==body and not (model.geom(g).name or '').endswith('_visual')]
    anchor=int(np.argmin(abs(clock-anchor_time_s)));data.qpos[:]=old[anchor];mujoco.mj_fwdPosition(model,data)
    object_R=data.xmat[body].reshape(3,3).copy();object_p=data.xpos[body].copy()
    palm_site=robot['site'];palm_R=data.site_xmat[palm_site].reshape(3,3).copy();palm_p=data.site_xpos[palm_site].copy()
    def constraint(kind,name,world_p,world_R,pc,oc):
        return dict(frame_type=kind,frame_name=name,anchor_object_id=object_id,
            position_object_m=(object_R.T@(world_p-object_p)).tolist(),
            quaternion_object_wxyz=Rotation.from_matrix(object_R.T@world_R).as_quat()[[3,0,1,2]].tolist(),
            position_cost=pc,orientation_cost=oc)
    goals=[constraint('site',hand+'_palm',palm_p,palm_R,20.,20.)];contact_targets=[]
    for actor in actors:
        geoms=[g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('collision_hand_'+hand+'_'+actor)]
        closest=None
        for hg in geoms:
            for og in object_geoms:
                seg=np.zeros(6);d=float(mujoco.mj_geomDistance(model,data,hg,og,1.,seg))
                if closest is None or d<closest[0]:closest=(d,hg,seg.copy())
        if closest is None:raise ValueError('Requested actor has no collision geometry')
        d,g,seg=closest
        if abs(d)<1e-7:raise ValueError('Degenerate native normal; choose a different observed anchor')
        normal=(seg[:3]-seg[3:])/d
        goal=data.geom_xpos[g]-normal*(d-.0005)
        goals.append(constraint('geom',model.geom(g).name,goal,data.geom_xmat[g].reshape(3,3),100.,0.))
        contact_targets.append(dict(actor=actor,hand_geom=model.geom(g).name,
            initial_signed_distance_m=d,desired_signed_distance_m=.0005,
            desired_gap_is_IK_objective_not_acceptance_threshold=True))
    template,fit=solve(model,old[anchor],hand,bindings,goals,iterations=128)
    if not fit['numerical_solver_completed']:raise ValueError('Existing native grasp IK failed: '+str(fit))
    corrections=[]
    # The first proximal-segment objective may expose a different penetrating
    # phalanx. Resolve that measured part, rather than accepting whole-finger
    # proximity or changing the collision model's historical distance margin.
    for _ in range(3):
        data.qpos[:]=template;mujoco.mj_fwdPosition(model,data)
        worst=None
        for g in range(model.ngeom):
            if not (model.geom(g).name or '').startswith('collision_hand_'+hand+'_'):continue
            for og in object_geoms:
                seg=np.zeros(6);d=float(mujoco.mj_geomDistance(model,data,g,og,1.,seg))
                if worst is None or d<worst[0]:worst=(d,g,seg.copy())
        if worst is None or worst[0]>=-5e-5:break
        d,g,seg=worst;normal=(seg[:3]-seg[3:])/d
        name=model.geom(g).name
        goals=[goal for goal in goals if not (goal['frame_type']=='geom' and goal['frame_name']==name)]
        goals.append(constraint('geom',name,data.geom_xpos[g]-normal*(d-.001),data.geom_xmat[g].reshape(3,3),150.,0.))
        if len(goals)>8:raise ValueError('Contact repair needs a new observation/pose plan rather than unbounded extra constraints')
        template,fit=solve(model,template,hand,bindings,goals,iterations=128)
        corrections.append(dict(hand_geom=name,measured_penetration_m=-d,new_native_IK=fit))
        if not fit['numerical_solver_completed']:raise ValueError('Measured phalanx repair failed')
    data.qpos[:]=template;mujoco.mj_fwdPosition(model,data)
    relative_R=object_R.T@data.site_xmat[palm_site].reshape(3,3)
    relative_p=object_R.T@(data.site_xpos[palm_site]-object_p)
    active=robot['wrist_joints']+robot['finger_joints'];qa=model.jnt_qposadr[active];fa=model.jnt_qposadr[robot['finger_joints']]
    fixed=np.setdiff1d(np.arange(model.nq),qa);q=old.copy();solver=WristPoseSolver(model);maximum_error=0.
    for i in np.flatnonzero((clock>phase[0])&(clock<phase[-1])):
        data.qpos[:]=old[i];mujoco.mj_fwdPosition(model,data)
        R=data.xmat[body].reshape(3,3);p=data.xpos[body]
        seed=old[i].copy();seed[fa]=template[fa]
        aligned,error=solver.solve(seed,hand,p+R@relative_p,R@relative_R,max_iterations=32)
        maximum_error=max(maximum_error,error)
        if error>1e-4:raise ValueError('Native wrist transport failed its actual pose target')
        t=clock[i]
        u=min(1.,max(0.,(t-phase[0])/(phase[1]-phase[0]))) if t<phase[1] else min(1.,max(0.,(phase[3]-t)/(phase[3]-phase[2]))) if t>phase[2] else 1.
        weight=u**3*(10+u*(-15+6*u))
        q[i,qa]=(1-weight)*old[i,qa]+weight*aligned[qa]
    assert np.array_equal(q[:,fixed],old[:,fixed]) and np.array_equal(q[0],old[0])
    outside=(clock<=phase[0])|(clock>=phase[-1]);assert np.array_equal(q[outside],old[outside])
    reference['qpos']=q;v=np.zeros((len(q),model.nv))
    for i in range(1,len(q)):mujoco.mj_differentiatePos(model,v[i],clock[i]-clock[i-1],q[i-1],q[i])
    v[0]=reference['qvel'][0];reference['qvel']=v
    if 'position_command_targets' in reference:
        from .native_initial_boundary import command_targets
        from agent_retarget.retarget.execution import restore_integration_state
        with np.load(root/'INITIALIZATION.npz',allow_pickle=False) as z:native=restore_integration_state(model,z['episode_initial_state'])
        reference['position_command_targets']=command_targets(model,q,native.ctrl)
    parent=output/'prepared';shutil.copytree(root,parent)
    atomic_npz(np.savez_compressed, parent/'reference.npz',**reference)
    protocol=json.loads((parent/'protocol.json').read_text());protocol['reference_sha256']=digest(parent/'reference.npz')
    protocol['target_hand_adaptation']=dict(receipt=str(output/'NATIVE_GRASP_FOLLOW.json'),
        authority='Operator-guided observation-backed Sharpa target proposal; no physics or human GT edits')
    dump(parent/'protocol.json',protocol)
    result=dict(schema='dex-native-observed-grasp-follow-v1',source_native_prepared=str(root),
        input_sha256={str(root/n):digest(root/n) for n in ('reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json')},
        output_prepared=str(parent),output_reference_sha256=digest(parent/'reference.npz'),
        hand=hand,object_id=object_id,observed_actor_roles=actors,phase_s=phase.tolist(),
        anchor_native_time_s=float(clock[anchor]),contact_targets=contact_targets,anchor_native_IK=fit,
        measured_phalanx_corrections=corrections,
        actual_wrist_transport_maximum_error=maximum_error,source_evidence=evidence,
        human_arrays_objects_other_hand_native_initial_model_and_outside_phase_unchanged=True,
        all_physical_joints_and_actuators_retained=True,physical_dofs_locked=False,
        physics_steps=0,task_success=None,accepted=False,
        next='Full native geometry/coordination and independent raw-image review; consume the bound target proposal explicitly or do not claim downstream use')
    dump(output/'NATIVE_GRASP_FOLLOW.json',result);return parent,result
