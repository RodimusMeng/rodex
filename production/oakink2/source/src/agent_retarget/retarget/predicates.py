"""Frozen task predicates from independent execution, not planner scores.

Rigid relocation is a custom operational certificate. It makes no claim about
screws, lids, fluid transfer or real hardware. Contacts are sampled every control
endpoint, so this certificate explicitly concerns that temporal resolution.
"""
import numpy as np

HAND_GROUPS=('left_distal','left_other','right_distal','right_other')

def sustained_hold(model, execution, reference, binding, observations, thresholds, *, role_intervals, pose_thresholds, reference_pose=None, contact_groups=None):
    """Official holding roles require sustained actual contact, without a release gate."""
    from agent_retarget.evaluation import rotation_error_deg
    clock=execution['time_s'];oid=binding['object_id'];certificates={}
    from agent_retarget.scene_init.bindings import component_poses
    actual=component_poses(model,execution['qpos'],[binding])[:,0]
    target=component_poses(model,reference,[binding])[:,0] if reference_pose is None else reference_pose
    if len(observations)!=len(clock) or not role_intervals:return dict(passed=False,reason='official_hold_observations_missing')
    for side,interval in role_intervals.items():
        indices=np.flatnonzero((clock>=interval[0])&(clock<interval[1]))
        if len(indices)<2:
            certificates[side]=dict(passed=False,reason='official_hold_interval_not_executed');continue
        prior=float(clock[indices[0]-1]) if indices[0]>0 else 0.
        widths=np.diff(np.r_[max(interval[0],prior),clock[indices]])
        group=(contact_groups or {}).get(side,[oid])
        if oid not in group:raise ValueError('Official hold contact group must include the bound component')
        force=np.array([sum(observations[i][member]['normal_force_n'][side+'_'+part] for member in group for part in ('distal','other')) for i in indices])
        touched=force>=thresholds['contact_force_n'];fraction=float(np.sum(widths[touched])/max(np.sum(widths),1e-12))
        longest=gap=0.
        for width,touch in zip(widths,touched):
            gap=0. if touch else gap+float(width);longest=max(longest,gap)
        position=np.linalg.norm(actual[indices,:3]-target[indices,:3],axis=1)
        angle=rotation_error_deg(actual[indices,3:],target[indices,3:])
        resolution=float(np.median(np.diff(clock)))
        complete=bool(clock[indices[0]]<=interval[0]+resolution+1e-8 and clock[-1]>=interval[1]-resolution-1e-8)
        checks=dict(complete_official_interval=complete,continuous_role_contact=fraction>=.8,
                    no_long_contact_gap=longest<=.15,held_object_tracks_source=bool(np.all(position<=pose_thresholds['position_m']) and np.all(angle<=pose_thresholds['rotation_deg'])))
        certificates[side]=dict(passed=all(checks.values()),checks=checks,official_interval_execution_s=list(interval),
            contact_exposure_fraction=fraction,maximum_contact_gap_s=longest,maximum_position_error_m=float(position.max()),maximum_rotation_error_deg=float(angle.max()),
            official_contact_group=list(group),contact_scope='Same official assembly role; every component still has its own pose obligation')
    passed=all(c['passed'] for c in certificates.values())
    return dict(passed=passed,official_hand_certificates=certificates,
        thresholds=dict(contact_force_n=thresholds['contact_force_n'],minimum_contact_exposure_fraction=.8,maximum_contact_gap_s=.15),
        reason=None if passed else 'official_hold_contact_or_pose_failed')

def rigid_relocation(model, execution, reference, binding, observations, start_s, end_s, thresholds, *, role_intervals=None, reference_pose=None, terminal_deadline_s=None, pose_thresholds=None):
    clock=execution['time_s'];oid=binding['object_id']
    from agent_retarget.scene_init.bindings import component_poses,component_velocities
    actual=component_poses(model,execution['qpos'],[binding])[:,0]
    target=component_poses(model,reference,[binding])[:,0] if reference_pose is None else reference_pose
    velocity=component_velocities(model,execution['qpos'],execution['qvel'],[binding])[:,0]
    active=np.flatnonzero((clock>=start_s)&(clock<=end_s+model.opt.timestep))
    from .relation_predicates import terminal_indices
    terminal=terminal_indices(clock,start_s,end_s,thresholds['settle_window_s'],deadline=terminal_deadline_s)
    if not len(active) or len(terminal)<2 or len(observations)!=len(clock):
        return dict(passed=False,reason='contact_or_terminal_observations_missing')
    forces=np.array([sum(row[oid]['normal_force_n'][g] for g in HAND_GROUPS) for row in observations])
    contact=forces[active]>=thresholds['contact_force_n']
    # Count the source-time exposure; never call one endpoint a sustained grasp.
    intervals=np.diff(np.r_[clock[active[0]]-np.median(np.diff(clock)),clock[active]])
    contact_duration=float(intervals[contact].sum())
    movement=np.linalg.norm(np.diff(actual[active,:3],axis=0),axis=1)
    contact_motion=float(movement[(contact[:-1]|contact[1:])].sum())
    linear=float(np.max(np.linalg.norm(velocity[terminal,:3],axis=1)))
    angular=float(np.max(np.linalg.norm(velocity[terminal,3:],axis=1)))
    released=bool(np.max(forces[terminal])<=thresholds['release_force_n'])
    body=binding.get('body_id',int(model.jnt_bodyid[binding['joint_id']]) if 'joint_id' in binding else None);gravity=np.asarray(model.opt.gravity)
    from ..rigid_load import RigidLoadScope
    scope = RigidLoadScope(model, body)
    if scope.moving_children:
        return dict(passed=None, reason='articulated_object_requires_component_load_review')
    weight = scope.mass * float(np.linalg.norm(gravity))
    up=-gravity/np.linalg.norm(gravity) if np.linalg.norm(gravity)>0 else np.array([0.,0.,1.])
    load=np.array([np.dot(np.asarray(observations[i][oid]['wrenches_world_com']['support'])[:3]+np.asarray(observations[i][oid]['wrenches_world_com']['other'])[:3],up) for i in terminal])
    supported=bool(weight>0 and np.min(load)>=thresholds['support_weight_fraction']*weight)
    required_move=float(np.linalg.norm(target[active[-1],:3]-target[active[0],:3]))
    motion_needed=min(thresholds['contact_motion_m'],required_move*.5)
    checks=dict(sustained_contact=contact_duration>=thresholds['contact_duration_s'],
        movement_during_contact=contact_motion>=motion_needed,release=released,
        stable_linear=linear<=thresholds['settle_linear_mps'],stable_angular=angular<=thresholds['settle_angular_radps'],
        passive_support=supported)
    if pose_thresholds is not None:
        from agent_retarget.evaluation import rotation_error_deg
        checks['terminal_goal_position']=bool(np.all(np.linalg.norm(actual[terminal,:3]-target[terminal,:3],axis=1)<=pose_thresholds['position_m']))
        checks['terminal_goal_rotation']=bool(np.all(rotation_error_deg(actual[terminal,3:],target[terminal,3:])<=pose_thresholds['rotation_deg']))
    role_checks={}
    for side,interval in (role_intervals or {}).items():
        if side not in ('left','right') or interval is None:raise ValueError('Explicit official hand and interval required')
        required=np.flatnonzero((clock>=interval[0])&(clock<interval[1]))
        if len(required)<2:
            role_checks[side]=dict(passed=False,reason='official_role_observations_missing')
            checks['official_'+side+'_contact_and_motion']=False;continue
        hand_force=np.array([sum(row[oid]['normal_force_n'][side+'_'+part] for part in ('distal','other')) for row in observations])
        touched=hand_force[required]>=thresholds['contact_force_n']
        widths=np.diff(np.r_[max(0.,clock[required[0]]-np.median(np.diff(clock))),clock[required]])
        exposure=float(widths[touched].sum())
        distance=np.linalg.norm(np.diff(actual[required,:3],axis=0),axis=1)
        transport=float(distance[(touched[:-1]|touched[1:])].sum())
        required_displacement=float(np.linalg.norm(target[required[-1],:3]-target[required[0],:3]))
        needed=min(thresholds['contact_motion_m'],required_displacement*.5)
        passed=bool(exposure>=thresholds['contact_duration_s'] and transport>=needed)
        role_checks[side]=dict(passed=passed,contact_duration_s=exposure,movement_during_contact_m=transport,
            required_contact_motion_m=needed,official_interval_execution_s=list(interval))
        checks['official_'+side+'_contact_and_motion']=passed
    return dict(passed=all(checks.values()),checks=checks,official_hand_certificates=role_checks,contact_duration_s=contact_duration,
        movement_during_contact_m=contact_motion,required_contact_motion_m=motion_needed,
        terminal_hand_force_max_n=float(np.max(forces[terminal])),terminal_linear_speed_max_mps=linear,
        terminal_angular_speed_max_radps=angular,terminal_support_load_min_n=float(np.min(load)),object_weight_n=weight,
        terminal_window_s=[float(clock[terminal[0]]),float(clock[terminal[-1]])],
        reason=None if all(checks.values()) else ','.join(k for k,passed in checks.items() if not passed))
