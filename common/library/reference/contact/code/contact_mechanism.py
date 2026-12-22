"""Interpret an existing compiled contact calculation for actionable planning.

No task names, GT targets, solver, force commands, numerical acceptance gates or
new simulation. Distinguishes geometry, feasible forces and issued servo effort.
All forces are on the object; all moments are about the supplied object COM.
"""
import numpy as np


def explain(plan, gravity_world, intended_actor_roles=None):
    g=np.asarray(gravity_world,float)
    if g.shape!=(3,) or not np.isfinite(g).all():raise ValueError('Finite world gravity required')
    up=-g/np.linalg.norm(g) if np.linalg.norm(g)>0 else None
    result=dict(status=plan.get('status'),accepted=False,physics_executed=False,
                force_authority='conditional calculated witness, never measured or issued force',
                gravity_world_m_s2=g.tolist(),intended_actor_roles=intended_actor_roles or {},
                decisions=[],patches=[],opposition_pairs=[])
    from actuator_diagnostics import inspect as actuator_diagnostic
    result['actuator_capacity_diagnostic']=actuator_diagnostic(plan)
    patches=plan.get('patches',[])
    if not patches:
        result['decisions']=[dict(finding='Object-centric action requirement',next='Start from the source object effect and support changes. Compute required six-dimensional object action, admissible environment contribution, remaining hand action and stability/sensitivity before assigning material roles and humanlike coordinated reach. The hand posture, actuator margin and distance are means to realize that object outcome, not the objective.'),dict(finding='No compiled interface exists at this configuration',
            next='Resolve current material surface coordinates and relative approach; more commanded squeezing is not evidence of acquiring the object',
            owner='grasp region / palm / coordinated articulation / acquisition path')]
        return result
    center=np.asarray(plan['object_COM_world_m'],float)
    normals=[];points=[]
    fit=plan.get('calculation',{});forces=fit.get('proposed_patch_forces_N') if fit.get('discretized_model_feasible') else None
    if forces is not None:
        forces=np.asarray(forces,float)
        if forces.shape!=(len(patches),3) or not np.isfinite(forces).all():raise ValueError('Witness must match exact patch ordering')
    for i,p in enumerate(patches):
        n=np.asarray(p['inward_normal_world'],float);norm=np.linalg.norm(n)
        point=np.asarray(p['position_world_m'],float)
        if n.shape!=(3,) or point.shape!=(3,) or norm<=0 or not np.isfinite(np.r_[n,point]).all():raise ValueError('Finite oriented material patches required')
        n=n/norm;normals.append(n);points.append(point)
        row=dict(index=i,actor=p['hand_geom'],object_geom=p.get('object_geom'),
            role=(intended_actor_roles or {}).get(p['hand_geom'],'not_assigned'),
            point_world_m=point.tolist(),on_object_normal=n.tolist(),lever_arm_about_COM_m=(point-center).tolist(),
            normal_up_component=None if up is None else float(n@up),friction=float(p['model_friction']),
            signed_distance_m=p['signed_distance_m'])
        if forces is not None:
            f=forces[i];normal=float(f@n);normal_component=normal*n;tangent=f-normal_component
            row.update(calculated_force_world_N=f.tolist(),normal_compression_N=normal,
                tangential_force_world_N=tangent.tolist(),tangent_magnitude_N=float(np.linalg.norm(tangent)),
                coulomb_capacity_N=float(p['model_friction'])*max(0.,normal),
                calculated_moment_about_COM_Nm=np.cross(point-center,f).tolist(),
                normal_up_N=None if up is None else float(normal_component@up),
                tangential_up_N=None if up is None else float(tangent@up),
                total_up_N=None if up is None else float(f@up))
        result['patches'].append(row)
    # Continuous diagnostics, not a threshold or a requirement to contact every finger.
    for i in range(len(patches)):
        for j in range(i+1,len(patches)):
            if patches[i]['hand_geom']==patches[j]['hand_geom']:continue
            delta=points[j]-points[i];span=float(np.linalg.norm(delta))
            if span<=1e-12:continue
            axis=delta/span;n1,n2=normals[i],normals[j]
            result['opposition_pairs'].append(dict(patch_indices=[i,j],actors=[patches[i]['hand_geom'],patches[j]['hand_geom']],
                span_m=span,normal_opposition=float(-n1@n2),
                first_normal_toward_second=float(n1@axis),second_normal_toward_first=float(-n2@axis),
                unbalanced_equal_unit_normal_force_world=(n1+n2).tolist(),
                equal_unit_normal_downward_component=None if up is None else float(-(n1+n2)@up),
                interpretation='Opposed normals alone do not prove closure: the object region must lie between the actual reachable material patches and stay there through initial lift.'))
    if forces is not None:
        total=forces.sum(axis=0);moment=sum((np.cross(p-center,f)for p,f in zip(points,forces)),np.zeros(3))
        demand=np.asarray(plan['required_object_wrench_about_COM'],float)
        if demand.shape!=(6,) or not np.isfinite(demand).all():raise ValueError('Finite six-dimensional wrench about supplied COM required')
        result['calculated_load_path']=dict(required_wrench_world=demand.tolist(),hand_wrench_world=np.r_[total,moment].tolist(),
            residual=(np.r_[total,moment]-demand).tolist(),
            hand_up_N=None if up is None else float(total@up),
            environment_assistance_in_calculation=plan.get('environment_support_in_model'),
            excludes_hand_acceleration=not plan.get('hand_acceleration_in_model',False))
        act=[]
        for a in plan.get('actuators',[]):
            if 'proposed_force' not in a:continue
            act.append(dict(name=a['name'],joint=a['joint'],calculated_static_force=a['proposed_force'],
                current_servo_force=a.get('current_servo_force'),
                difference=None if a.get('current_servo_force') is None else a['proposed_force']-a['current_servo_force'],
                current_control=a.get('current_control'),calculated_static_witness_control=a.get('required_control_for_static_witness')))
        result['control_realization']=dict(actuators=act,automatically_applied=False,
            interpretation='A bounded feasible actuator witness may differ from issued controls. Explain how coordinated joint/wrist targets produce the intended forces along the path, including support obstruction; do not copy a static witness blindly.')
    result['decisions']=[dict(finding='Object-centric action requirement',next='Start from the source object effect and support changes. Compute required six-dimensional object action, admissible environment contribution, remaining hand action and stability/sensitivity before assigning material roles and humanlike coordinated reach. The hand posture, actuator margin and distance are means to realize that object outcome, not the objective.'),
        dict(finding='Geometric opposition',next='If the source mechanism uses opposition, read its paired patches and enclosure path. For other mechanisms assess the intended supporting, guiding or moment-producing interfaces; an opposed pair is not mandatory.'),
        dict(finding='Normal force is not synonymous with downward pressure',next='Identify which opposed compressive components cancel and which normal/tangential components carry gravity and counter torque. Downward load plus increasing environment reaction does not establish a grasp.'),
        dict(finding='Contact order is only an incidental event',next='Plan coordinated acquisition from the source. Do not deliberately introduce unilateral loading just because the phase vocabulary includes first_contact; assess the unsupported force/moment before complementary contact.'),
        dict(finding='Capacity and realization differ',next='If feasible, inspect whether issued controls and the changing reachable patch configuration realize this load path. If infeasible, change the mechanical arrangement before tuning closure magnitude.'),
        dict(finding='Supported and free phases differ',next='Account for environment reactions in the source mechanism. Test hand-alone capacity only when the demonstrated action removes that support; supported manipulation need not lift. Do not follow unachieved object motion.')]
    return result
