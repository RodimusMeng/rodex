"""Object wrench and shared actuator feasibility at actual compiled contact patches.

This is a quasistatic acquisition diagnostic. It is neither a controller nor a
force measurement. It uses the existing bounded Coulomb solver with additional
hand-equilibrium rows; two patches cannot each spend the full same actuator.
"""
import numpy as np

def servo_effort_bounds(gain, bias, control_range, force_range=None):
    """Image of a bounded affine servo under its force saturation, not intersection.

    A fully saturated servo can have a singleton attainable range. This does
    not imply useful effort in the opposite direction or spare control travel.
    """
    controls=np.asarray(control_range,float)
    if controls.shape!=(2,) or not np.isfinite(controls).all() or controls[0]>controls[1] or not np.isfinite([gain,bias]).all() or gain==0:
        raise ValueError('Finite affine gain and ordered control bounds required')
    bounds=np.sort(float(gain)*controls+float(bias))
    if force_range is not None:
        limits=np.asarray(force_range,float)
        if limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]>limits[1]:
            raise ValueError('Finite ordered actuator force bounds required')
        bounds=np.clip(bounds,limits[0],limits[1])
    return bounds

def _compiled_plan(model, data, object_body, hand, acceleration=None, alpha=None, allowed_hand_geoms=None):
    import mujoco
    from agent_retarget.retarget.robot_binding import hands
    from contact_cycle import required_wrench,friction_wrench_feasibility
    from robot_contact_activation import audit
    configuration=audit(model)
    if not configuration['hand_contacts_configured']:
        return dict(accepted=False,measured_force=False,status='physical_contact_configuration_invalid',contact_configuration=configuration)
    robot=hands(model)[hand];joints=robot['wrist_joints']+robot['finger_joints'];dofs=np.asarray(model.jnt_dofadr[joints])
    act=np.array([i for i,j in enumerate(model.actuator_trnid[:,0]) if j in joints],int)
    base=dict(accepted=False,measured_force=False,scope='Quasistatic hand equilibrium, native contact-dimension force/couple cones; actual approach, collision, force ramp and lift must be replayed',hand=hand)
    if any(model.actuator_dyntype[act]!=0) or any(model.actuator_gaintype[act]!=0) or any(model.actuator_biastype[act]!=1) or any(model.actuator_trntype[act]!=0):
        return dict(base,status='unsupported_transmission_or_servo',reason='Need explicit current-model transmission and actuator law; no guessed capacity')
    if any(model.jnt_actfrclimited[joints]):
        return dict(base,status='unsupported_joint_aggregate_limit',reason='Joint aggregate limits require extra shared constraints')
    from rigid_component import component
    try:rigid=component(model,data,object_body)
    except ValueError as exc:return dict(base,status='unsupported_rigid_component',reason=str(exc))
    descendants=rigid['body_ids'];mass=rigid['mass_kg'];com=rigid['com_world_m'];inertia=rigid['inertia_world_kg_m2']
    base.update(object_mass_kg=mass,object_COM_world_m=com.tolist(),object_inertia_world_kg_m2=inertia.tolist(),rigid_component_body_ids=descendants,mass_authority=rigid['authority'])
    jac=[];rotjac=[];points=[];normals=[];friction=[];dimensions=[];frames=[];patches=[]
    for c in data.contact:
        a,b=int(c.geom1),int(c.geom2);oa=int(model.geom_bodyid[a])in descendants;ob=int(model.geom_bodyid[b])in descendants
        if oa==ob:continue
        hg=b if oa else a;name=model.geom(hg).name or ''
        if not name.startswith('collision_hand_'+hand+'_'):continue
        if allowed_hand_geoms is not None and name not in allowed_hand_geoms:continue
        # MuJoCo contact normal points geom1 -> geom2, so force ON geom1 is -normal.
        normal=np.asarray(c.frame[:3])*(-1 if oa else 1)
        jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jac(model,data,jp,jr,c.pos,int(model.geom_bodyid[hg]))
        points.append(np.asarray(c.pos).copy());normals.append(normal);friction.append(np.asarray(c.friction).copy());dimensions.append(int(c.dim));frames.append(np.asarray(c.frame).reshape(3,3).copy());jac.append(jp[:,dofs]);rotjac.append(jr[:,dofs]);patches.append(dict(hand_geom=name,object_geom=model.geom(a if oa else b).name,signed_distance_m=float(c.dist),position_world_m=np.asarray(c.pos).tolist(),inward_normal_world=normal.tolist(),model_friction=float(min(c.friction[:2])),contact_dimension=int(c.dim),native_friction=np.asarray(c.friction).tolist()))
    if not patches:return dict(base,status='no_compiled_hand_contacts',patches=[],reason='Proximity or a commanded closed pose cannot carry load without acquired contact')
    moment=np.zeros((model.nu,model.nv))
    if data.actuator_moment.ndim==2:moment[:]=data.actuator_moment
    else:
        for a in range(model.nu):
            st=int(data.moment_rowadr[a]);en=st+int(data.moment_rownnz[a]);moment[a,data.moment_colind[st:en]]=data.actuator_moment[st:en]
    force_bounds=[];controller_rows=[]
    for a in act:
        gain=float(model.actuator_gainprm[a,0]);bias=float(model.actuator_biasprm[a,:3]@np.array([1.,data.actuator_length[a],data.actuator_velocity[a]]))
        if not model.actuator_ctrllimited[a] or gain==0:
            return dict(base,status='unknown_finite_actuator_capacity',reason='No finite control range or invertible position gain')
        lo,hi=servo_effort_bounds(gain,bias,model.actuator_ctrlrange[a],model.actuator_forcerange[a] if model.actuator_forcelimited[a] else None)
        force_bounds.append([float(lo),float(hi)]);controller_rows.append(dict(name=model.actuator(a).name,joint=model.joint(int(model.actuator_trnid[a,0])).name,gain=gain,bias=bias,force_bounds=[float(lo),float(hi)],current_control=float(data.ctrl[a]),current_servo_force=float(np.clip(gain*data.ctrl[a]+bias,lo,hi))))
    jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jacBodyCom(model,data,jp,jr,object_body);omega=jr@data.qvel
    demand=required_wrench(mass,model.opt.gravity,np.zeros(3)if acceleration is None else np.asarray(acceleration,float),inertia,omega,np.zeros(3)if alpha is None else np.asarray(alpha,float))
    constraints=dict(contact_jacobians=np.asarray(jac),contact_rotational_jacobians=np.asarray(rotjac),actuator_moment=moment[act][:,dofs].T,hand_bias_minus_passive=(data.qfrc_bias-data.qfrc_passive)[dofs],actuator_force_bounds=np.asarray(force_bounds))
    from native_patch_capacity import solve
    fit=solve(points,normals,frames,friction,dimensions,com,demand,cone='pyramidal'if int(model.opt.cone)==0 else'elliptic',actuator_constraints=constraints)
    if fit['discretized_model_feasible']:
        for row,force in zip(controller_rows,fit['proposed_actuator_forces']):
            row['required_control_for_static_witness']=float((force-row['bias'])/row['gain'])
            row['proposed_force']=float(force)
    return dict(base,status='calculated',patches=patches,required_object_wrench_about_COM=demand.tolist(),actuators=controller_rows,calculation=fit,environment_support_in_model=False,hand_acceleration_in_model=False,friction_authority='compiled simulation material, not measured real friction',normal_force_limits_authority='shared model actuator/control constraints; no independent arbitrary per-patch force allowance')

def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:json_value(v)for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v)for v in value]
    return value


def compiled_plan(model,data,object_body,hand,acceleration=None,alpha=None,allowed_hand_geoms=None):
    return json_value(_compiled_plan(model,data,object_body,hand,acceleration,alpha,allowed_hand_geoms))
