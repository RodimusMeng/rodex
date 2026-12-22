"""Object-relative warm starts from committed physics; never move actual objects.

Astra chooses whether a stage uses this skill. SPIDER still simulates and selects
all controls. This adapts the robot proposal to an object that has moved away
from the demonstration, while object goals remain the immutable source targets.
"""
import numpy as np


def propose(model, actual_qpos, source_qpos_now, future_qpos, stages, recipe, source_s, bindings=None, source_object_poses_now=None):
    from .kinematic import WristPoseSolver
    from scipy.spatial.transform import Rotation
    output=np.array(future_qpos,copy=True);events=[];known={f'stage_{i:03d}':s for i,s in enumerate(stages)}
    solver=WristPoseSolver(model)
    active={}
    for action in recipe:
        if not action.get('track_actual_object_pose',False):continue
        lo,hi=known[action['stage_id']]['role_intervals_source_s'][action['hand']]
        if lo-action['precontact_lead_s']<=source_s<hi+action['release_tail_s']:
            rank=(2 if lo<=source_s<hi else 1 if source_s<lo else 0,lo)
            if action['hand'] not in active or rank>active[action['hand']][0]:active[action['hand']]=(rank,action)
    for side,(_,action) in active.items():
        # Explicit joint identity comes from the source-order binding below.
        index=action['_object_index']
        if bindings is not None:
            from agent_retarget.scene_init.bindings import component_poses
            binding=bindings[index];actual=component_poses(model,actual_qpos,[binding])[0]
            reference=source_object_poses_now[index] if source_object_poses_now is not None else component_poses(model,source_qpos_now,[binding])[0]
        else:
            jid=model.joint(f'object_{index}_joint').id;address=int(model.jnt_qposadr[jid])
            actual=np.asarray(actual_qpos[address:address+7]);reference=np.asarray(source_qpos_now[address:address+7])
        ra=Rotation.from_quat(actual[[4,5,6,3]]);rr=Rotation.from_quat(reference[[4,5,6,3]])
        actual_pose_policy=action.get('actual_pose_policy','legacy_bounded')
        if actual_pose_policy not in ('robot_reachability','legacy_bounded'):raise ValueError('Unknown live object proposal policy')
        rotation=(ra*rr.inv()).as_rotvec();angle=np.linalg.norm(rotation)
        if actual_pose_policy=='legacy_bounded' and angle>np.pi/3:rotation*=np.pi/3/angle
        correction=Rotation.from_rotvec(rotation).as_matrix()
        translation=actual[:3]-reference[:3];length=np.linalg.norm(translation)
        if actual_pose_policy=='legacy_bounded' and length>.15:translation*=.15/length
        mix=action.get('warmstart_mix',1.)
        residuals=[]
        for frame,qpos in enumerate(future_qpos):
            base_position,base_rotation=solver.pose(qpos,side)
            # V5 rebases on the full committed observation, constrained by the
            # actual robot model rather than source-specific displacement caps.
            relative=base_position-reference[:3]
            position=base_position+translation+correction@relative-relative
            orientation=correction@base_rotation
            output[frame],residual=solver.solve(output[frame],side,position,orientation,
                max_iterations=256 if actual_pose_policy=='robot_reachability' else 16)
            residuals.append(residual)
        events.append(dict(stage_id=action['stage_id'],hand=side,anchor_object_id=action['anchor_object_id'],
            translation_correction_m=translation.tolist(),rotation_correction_rad=rotation.tolist(),warmstart_mix=mix,
            actual_pose_policy=actual_pose_policy,maximum_ik_residual=float(max(residuals,default=0.)),
            proposal_reachable=bool(max(residuals,default=0.)<=1e-4),
            actual_state_unchanged=True,source_object_goals_unchanged=True))
    # Actuator ordering is explicit; native articulated scenes need not place
    # all robot scalar coordinates before every passive object coordinate.
    return output[:,model.jnt_qposadr[model.actuator_trnid[:,0]]],events
