"""Separate a valid optimizer hint from an executed physical certificate."""
import numpy as np

def inspect_reference(model,raw,quality):
    q=np.asarray(raw['qpos']);clock=np.asarray(raw['time_s'])
    finite=bool(q.ndim==2 and q.shape==(len(clock),model.nq) and np.isfinite(q).all() and np.isfinite(clock).all())
    violation=None
    if finite:
        joints=np.asarray(model.actuator_trnid[:,0],dtype=int)
        addresses=np.asarray(model.jnt_qposadr[joints],dtype=int)
        values=q[:,addresses];limited=np.asarray(model.actuator_ctrllimited,dtype=bool)
        ranges=np.asarray(model.actuator_ctrlrange)
        violation=float(np.maximum(ranges[limited,0]-values[:,limited],values[:,limited]-ranges[limited,1]).max(initial=0.))
        joint_limited=np.asarray(model.jnt_limited[joints],dtype=bool);joint_ranges=np.asarray(model.jnt_range[joints])
        violation=max(violation,float(np.maximum(joint_ranges[joint_limited,0]-values[:,joint_limited],values[:,joint_limited]-joint_ranges[joint_limited,1]).max(initial=0.)))
    admissible=bool(finite and violation<=1e-6)
    return dict(admissible_optimizer_reference=admissible,finite_and_model_dimensions_valid=finite,
        maximum_reference_robot_joint_or_actuator_range_violation=violation,
        reference_numeric_bound_tolerance=1e-6,
        numerical_scope='One microunit allowance for source/cached robot reference precision only; actual actuator clipping and executed physics/joint thresholds unchanged',
        diagnostic_hand_object_penetration_m=quality['maximum_hand_object_penetration_m'],
        diagnostic_hand_support_penetration_m=quality['maximum_hand_support_penetration_m'],
        reference_collision_policy='Diagnostic feedback to Astra and physically simulated optimizer, not a hard pre-execution task rejection',
        reachability_policy='IK residual is diagnostic; actual robot control bounds and executed joint limits remain mandatory',
        source_truth_and_initial_state_must_be_unchanged=True,actual_execution_physics_thresholds_unchanged=True,
        reference_does_not_certify_task_success=True)
