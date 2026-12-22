"""First-frame robot IK with all passive object coordinates held fixed.

Uses the existing common Sharpa target conventions, costs, and 200/300 schedule.
No prior case posture or object generalized-coordinate naming is required.
"""
import numpy as np


def initial_robot_fit(model, initial_qpos, motion, geometry):
    import mujoco, mink
    from .source import hand_targets
    from agent_retarget.retarget.kinematic import collision_limits
    robot_joints=model.actuator_trnid[:,0]
    if np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT):raise ValueError('Joint-actuated robot required')
    if not np.array_equal(model.jnt_qposadr[robot_joints],np.arange(model.nu)):
        raise ValueError('Expected scalar robot coordinates first, as in canonical Sharpa model')
    seed=np.asarray(initial_qpos).copy()
    configuration=mink.Configuration(model,q=seed)
    posture=mink.PostureTask(model,cost=.01);posture.set_target(seed)
    wrists=[];fingers=[]
    for side,prefix in [('left','lh'),('right','rh')]:
        targets=hand_targets(motion,geometry,side,times=np.array([0.]))
        wrist=targets[side+'_palm'][0,:3];quat=targets[side+'_palm'][0,3:]
        task=mink.FrameTask(frame_name=side+'_palm',frame_type='site',position_cost=.3,orientation_cost=3.,lm_damping=1.)
        task.set_target(mink.SE3(wxyz_xyz=np.r_[quat,wrist]));wrists.append(task)
        tips=[targets[side+'_'+n+'_tip'][0] for n in ['thumb','index','middle','ring','pinky']]
        for name,tip in zip(['thumb','index','middle','ring','pinky'],tips):
            task=mink.FrameTask(frame_name=side+'_'+name+'_tip',frame_type='site',position_cost=10.,orientation_cost=0.,lm_damping=1.)
            task.set_target(mink.SE3(wxyz_xyz=np.r_[[1.,0.,0.,0.],tip]));fingers.append(task)
    limits=collision_limits(model)
    for count,tasks,active_limits in [(200,[posture,*wrists],limits[:2]),(300,[posture,*wrists,*fingers],limits)]:
        for _ in range(count):
            velocity=mink.solve_ik(configuration,tasks,.005,'daqp',damping=1e-5,limits=active_limits)
            configuration.integrate_inplace(velocity,.005)
    fitted=configuration.q.copy()
    passive_error=float(np.abs(fitted[model.nu:]-seed[model.nu:]).max(initial=0.))
    if passive_error>1e-9:raise ValueError('Robot IK moved passive object coordinates')
    fitted[model.nu:]=seed[model.nu:]
    if not np.isfinite(fitted).all():raise ValueError('Nonfinite robot IK')
    return fitted,dict(provider='Common first-frame Sharpa Mink IK; native topology support',
        schedule=[200,300],dt=.005,old_case_pose_used=False,passive_coordinates_frozen=True,
        passive_maximum_numerical_drift=passive_error,source_targets_unchanged=True,
        task_success_claim=False)
