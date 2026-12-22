"""Bounded Astra tools on robot references; source objects and initial state stay fixed.

This is a robot posture proposal, never an object force, weld or grasp certificate.
Only the official operating hand's flexion joints can change. The same source
clock governs the proposal before common retiming of the entire scene.
"""
import math
import numpy as np


def validate_grasp_recipe(recipe, stages):
    if not isinstance(recipe, list):raise ValueError('Grasp refinement must be an array')
    known = {f'stage_{i:03d}': s for i,s in enumerate(stages)}
    seen = set()
    for item in recipe:
        required={'stage_id','hand','precontact_lead_s','release_tail_s','anchor_object_id','wrist_offset_local_m','wrist_rotation_local_deg','finger_bias_rad'}
        if not isinstance(item, dict) or not required<=set(item) or not set(item)<=required|{'track_actual_object_pose','warmstart_mix'}:
            raise ValueError('Unknown robot grasp reference action')
        key = (item['stage_id'],item['hand'])
        if key in seen or item['stage_id'] not in known or item['hand'] not in ('left','right'):
            raise ValueError('Duplicate or unknown official grasp role')
        seen.add(key)
        if 'track_actual_object_pose' in item and not isinstance(item['track_actual_object_pose'],bool):raise ValueError('Live grasp selection must be boolean')
        if 'warmstart_mix' in item:
            value=item['warmstart_mix']
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Live warm-start mix must be within [0,1]')
        stage = known[item['stage_id']];suffix = 'lh' if item['hand']=='left' else 'rh'
        if not stage['annotation'].get('obj_list_'+suffix) or not stage.get('role_intervals_source_s',{}).get(item['hand']):
            raise ValueError('Cannot refine a hand without an official object interaction')
        for name,low,bound in [('precontact_lead_s',0.,3.),('release_tail_s',0.,1.5)]:
            value=item[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=bound:
                raise ValueError('Grasp refinement exceeds implemented bounds')
        if item['anchor_object_id'] not in stage['annotation']['obj_list_'+suffix]:raise ValueError('Grasp anchor must belong to this official hand role')
        for name,bound in [('wrist_offset_local_m',.06),('wrist_rotation_local_deg',45.)]:
            vector=item[name]
            if not isinstance(vector,list) or len(vector)!=3 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>bound for v in vector):raise ValueError('Invalid object-frame wrist action')
        fingers=item['finger_bias_rad']
        if not isinstance(fingers,dict) or set(fingers)!={'thumb','index','middle','ring','pinky'} or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -.5<=v<=.8 for v in fingers.values()):raise ValueError('Invalid per-finger flexion action')
    return recipe


def refine(model, raw, stages, recipe, bindings=None):
    """Smooth source-phase flexion changes, constrained by joint AND actuator limits."""
    import mujoco
    validate_grasp_recipe(recipe,stages)
    out={key:np.array(value,copy=True) for key,value in raw.items()}
    clock=np.asarray(raw['time_s']);known={f'stage_{i:03d}':s for i,s in enumerate(stages)}
    biases=np.zeros_like(raw['qpos']);actions=[];wrist_actions=[]
    for item in recipe:
        stage=known[item['stage_id']];lo,hi=stage['role_intervals_source_s'][item['hand']]
        lead=item['precontact_lead_s'];tail=item['release_tail_s']
        # Preserve the first two frames, hence the exact initial pose/velocity.
        begin=max(float(clock[1]),lo-lead)
        ramp_end=max(begin+1e-9,lo)
        rise=np.clip((clock-begin)/(ramp_end-begin),0,1)
        fall=np.clip((hi+tail-clock)/max(tail,1e-9),0,1)
        envelope=np.minimum(rise,fall)
        envelope=np.where((clock>begin)&(clock<hi+tail),envelope,0.)
        envelope=envelope*envelope*(3.-2.*envelope)
        applied=[]
        for actuator,jid in enumerate(model.actuator_trnid[:,0]):
            joint=model.joint(int(jid));name=joint.name or ''
            if not name.startswith(item['hand']+'_') or not name.endswith(('_FE','_PIP','_DIP','_IP')):continue
            if model.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_HINGE:raise ValueError('Flexion tool needs scalar hinge joints')
            finger=name[len(item['hand'])+1:].split('_')[0]
            requested=item['finger_bias_rad'][finger]
            address=int(model.jnt_qposadr[jid]);delta=envelope*requested
            # Concurrent roles choose the strongest absolute proposal, never sum.
            replace=np.abs(delta)>np.abs(biases[:,address]);biases[replace,address]=delta[replace]
            applied.append(dict(joint=name,qpos_address=address,actuator=int(actuator)))
        if not applied:raise ValueError('Robot has no identified flexion actuators for this official hand')
        actions.append(dict(item,official_interval_source_s=[lo,hi],ramp_source_interval_s=[begin,hi+tail],joints=applied))
        if 'anchor_object_id' in item:wrist_actions.append((item,envelope))
    out['qpos']+=biases
    for actuator,jid in enumerate(model.actuator_trnid[:,0]):
        address=int(model.jnt_qposadr[jid])
        if not np.any(biases[:,address]):continue
        low,high=-np.inf,np.inf
        if model.jnt_limited[jid]:low,high=model.jnt_range[jid]
        if model.actuator_ctrllimited[actuator]:
            low=max(low,model.actuator_ctrlrange[actuator,0]);high=min(high,model.actuator_ctrlrange[actuator,1])
        changed=biases[:,address]!=0
        out['qpos'][changed,address]=np.clip(out['qpos'][changed,address],low,high)
    wrist_residuals=[]
    if wrist_actions:
        from scipy.spatial.transform import Rotation
        from .kinematic import WristPoseSolver
        ids=list(map(str,raw['object_ids']));solver=WristPoseSolver(model)
        from agent_retarget.scene_init.bindings import target_poses,bind_components
        anchors=target_poses(model,raw,bind_components(model,ids) if bindings is None else bindings)
        for frame in range(2,len(clock)):
            for item,envelope in wrist_actions:
                factor=float(envelope[frame])
                if factor<=0:continue
                pose=anchors[frame,ids.index(item['anchor_object_id'])]
                rotation=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
                base_position,base_rotation=solver.pose(raw['qpos'][frame],item['hand'])
                target_position=base_position+rotation@np.asarray(item['wrist_offset_local_m'])*factor
                target_rotation=Rotation.from_rotvec(rotation@np.radians(item['wrist_rotation_local_deg'])*factor).as_matrix()@base_rotation
                out['qpos'][frame],residual=solver.solve(out['qpos'][frame],item['hand'],target_position,target_rotation)
                wrist_residuals.append(residual)
    out['qvel']=np.array(raw['qvel'],copy=True)
    for frame in range(2,len(clock)):
        mujoco.mj_differentiatePos(model,out['qvel'][frame],clock[frame]-clock[frame-1],out['qpos'][frame-1],out['qpos'][frame])
    robot_addresses={int(model.jnt_qposadr[j]) for j in model.actuator_trnid[:,0]}
    untouched=[i for i in range(model.nq) if i not in robot_addresses]
    if not np.array_equal(out['qpos'][:,untouched],raw['qpos'][:,untouched]):raise ValueError('Grasp tool changed source object truth')
    if not np.array_equal(out['qpos'][:2],raw['qpos'][:2]) or not np.array_equal(out['qvel'][0],raw['qvel'][0]):
        raise ValueError('Grasp tool changed frozen initial conditions')
    return out,dict(version='dex-robot-grasp-reference-v1',actions=actions,
        maximum_flexion_bias_rad=float(np.max(np.abs(biases),initial=0)),
        object_reference_unchanged=True,initial_state_unchanged=True,
        maximum_wrist_ik_residual=float(max(wrist_residuals,default=0.)),
        semantics='Object-frame 6DOF wrist and per-finger flexion proposal with smooth approach/hold/release; source poses and initial state unchanged; physical contact and success must be independently executed and checked')


def penetration_quality(model, raw, bindings=None):
    """Native collision geometry plus actionable reference witnesses.

    This diagnoses a proposed reference, never executed contact or success.
    Frozen thresholds are unchanged; observations expose where a revision is
    needed instead of giving the agent only an anonymous maximum depth.
    """
    import mujoco
    data=mujoco.MjData(model);maximum=0.;support_maximum=0.;worst=None
    body_objects={int(b['body_id']):b['object_id'] for b in (bindings or [])}
    # Native meshes retain native names. Bind descendants to their nearest
    # tracked component instead of treating only obj_* geometry as an object.
    for body in range(1,model.nbody):
        parent=body
        while parent and parent not in body_objects:parent=int(model.body_parentid[parent])
        if parent in body_objects:body_objects[body]=body_objects[parent]
    witnesses={}
    for frame,qpos in enumerate(raw['qpos']):
        data.qpos[:]=qpos
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data);mujoco.mj_collision(model,data)
        for contact in data.contact:
            ga,gb=int(contact.geom1),int(contact.geom2)
            a=model.geom(ga).name or '';b=model.geom(gb).name or ''
            hand=ga if a.startswith('collision_hand_') else gb if b.startswith('collision_hand_') else None
            if hand is None:continue
            other=gb if hand==ga else ga;other_name=model.geom(other).name or ''
            depth=max(0.,-float(contact.dist))
            if int(model.geom_bodyid[other]) in body_objects or other_name.startswith('obj_'):
                maximum=max(maximum,depth);kind='object'
            elif other_name=='floor' or other_name.startswith('support_inferred_'):
                kind='support'
                if depth>support_maximum:
                    support_maximum=depth;worst=dict(frame=frame,source_s=float(raw['time_s'][frame]),hand_geom=model.geom(hand).name,support_geom=other_name,depth_m=depth)
            else:continue
            if not depth:continue
            # One deepest witness per actual geometry pair and temporal bin.
            # This retains spatially different fingers instead of 32 identical
            # frames around one maximum. It does not constrain agent actions.
            key=(kind,hand,other,int(float(raw['time_s'][frame])/.2))
            if key in witnesses and witnesses[key]['depth_m']>=depth:continue
            hand_name=model.geom(hand).name or ''
            side='left' if 'left' in hand_name else 'right' if 'right' in hand_name else None
            body=int(model.geom_bodyid[other]);r=data.xmat[body].reshape(3,3)
            normal=np.asarray(contact.frame[:3])*(1. if hand==gb else -1.)
            row=dict(frame=frame,source_s=float(raw['time_s'][frame]),kind=kind,hand=side,
                hand_geom=hand_name,other_geom=other_name,other_body=model.body(body).name,
                object_id=body_objects.get(body),depth_m=depth,
                contact_position_world_m=np.asarray(contact.pos).tolist(),
                normal_world_toward_hand=normal.tolist(),
                contact_position_other_body_frame_m=(r.T@(np.asarray(contact.pos)-data.xpos[body])).tolist(),
                normal_other_body_frame_toward_hand=(r.T@normal).tolist())
            if side is not None:
                site=model.site(side+'_palm').id;pr=data.site_xmat[site].reshape(3,3);quat=np.empty(4)
                mujoco.mju_mat2Quat(quat,pr.reshape(-1))
                row['palm_world_xyz_wxyz']=np.r_[data.site_xpos[site],quat].tolist()
                mujoco.mju_mat2Quat(quat,(r.T@pr).reshape(-1))
                row['palm_other_body_xyz_wxyz']=np.r_[r.T@(data.site_xpos[site]-data.xpos[body]),quat].tolist()
                row['articulated_finger_joint_targets_rad']={model.joint(j).name:float(qpos[model.jnt_qposadr[j]])
                    for j in range(model.njnt) if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and
                    any((model.joint(j).name or '').startswith(side+'_'+finger) for finger in ('thumb','index','middle','ring','pinky'))}
            witnesses[key]=row
    # Always preserve the worst object and support witness independently.
    ranked={kind:sorted((r for r in witnesses.values() if r['kind']==kind),key=lambda r:r['depth_m'],reverse=True)
            for kind in ('object','support')}
    return dict(maximum_hand_object_penetration_m=maximum,maximum_hand_support_penetration_m=support_maximum,
                within_reference_gate=bool(max(maximum,support_maximum)<=.02),worst_support_contact=worst,
                worst_object_contact=ranked['object'][0] if ranked['object'] else None,
                localized_collision_witnesses={kind:rows[:32] for kind,rows in ranked.items()},
                witness_scope='Native kinematic contact points/normals and proposed dexterous posture; not executed forces, physical grasp success, or task truth',
                scope='Kinematic proposal check; not a physical execution or grasp success')
