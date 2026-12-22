"""Evaluate an explicitly selected manipulation mechanism with existing solvers.
No default grasp family, force direction, lift requirement or trajectory mutation.
All wrenches act ON the object, world axes, moments about the same current COM.
"""
import numpy as np
from contact_cycle import required_wrench, friction_wrench_feasibility, contact_wrench, friction_diagnostic


def analyze(mass, gravity_world, acceleration_world, inertia_world, omega_world,
            alpha_world, com_world, patches, external_wrenches, normal_force_limits,
            actuator_constraints=None):
    vectors=[np.asarray(x,float)for x in (gravity_world,acceleration_world,omega_world,alpha_world,com_world)]
    if any(x.shape!=(3,) or not np.isfinite(x).all()for x in vectors):raise ValueError('Finite world vectors required')
    I=np.asarray(inertia_world,float)
    if I.shape!=(3,3) or not np.isfinite(I).all():raise ValueError('Finite COM inertia required')
    total=required_wrench(mass,vectors[0],vectors[1],I,vectors[2],vectors[3])
    return analyze_external_demand(total, vectors[0], vectors[4], patches, external_wrenches,
                                   normal_force_limits, actuator_constraints)


def analyze_external_demand(total, gravity_world, com_world, patches, external_wrenches,
                            normal_force_limits, actuator_constraints=None):
    """Resolve a net force and moment about this exact COM against the same contact solver."""
    total = np.asarray(total, dtype=float)
    gravity_world = np.asarray(gravity_world, dtype=float)
    com_world = np.asarray(com_world, dtype=float)
    if total.shape != (6,) or not np.isfinite(total).all():
        raise ValueError('The required wrench must have six finite world components')
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (gravity_world, com_world)):
        raise ValueError('A finite world gravity vector and moment origin are required')
    external=np.zeros(6);assumptions=[]
    for row in external_wrenches:
        if row.get('authority')not in ('planned_hypothesis','recorded_scenario'):raise ValueError('External wrench requires explicit hypothesis/recorded-scenario authority')
        if not row.get('basis'):raise ValueError('Describe support/contact evidence behind external wrench')
        f=np.asarray(row['force_world_N'],float);p=np.asarray(row['point_world_m'],float);tau=np.asarray(row.get('couple_world_Nm',[0,0,0]),float)
        if any(v.shape!=(3,) or not np.isfinite(v).all()for v in (f,p,tau)):raise ValueError('Finite external load at a known material point required')
        w=contact_wrench([p],[f],com_world,[tau]);external+=w
        assumptions.append(dict(owner=row['owner'],authority=row['authority'],basis=row['basis'],wrench_about_COM=w.tolist()))
    remaining=total-external
    result=dict(required_total_wrench_world=total.tolist(),external_wrench_world=external.tolist(),
                required_hand_wrench_world=remaining.tolist(),external_assumptions=assumptions,
                automatically_applied=False,accepted=False,physics_executed=False,
                mechanism='Chosen from source intent and current material constraints; this calculation does not require opposition or lifting',
                limitations=['External support must remain reachable and compatible with intended relative motion. Remove a support hypothesis after separation.',
                             'Recorded forces describe the recorded state, not forces guaranteed after a changed action.',
                             'Rigid point-contact Coulomb model; finite-area torsion, compliance, adhesion and deformable interactions need the appropriate additional model.',
                             'Force feasibility does not establish reachable contact, controller tracking or acquisition stability.'])
    if not patches:
        return result|dict(status='no_designated_contact_patches',next='Locate source-consistent material interfaces; do not invent a force command')
    if normal_force_limits is None and actuator_constraints is None:
        return result|dict(status='actuation_capacity_missing',next='Read shared actuator/Jacobian limits or explicitly justified patch bounds; unbounded contact forces cannot justify an actionable plan')
    points=[p['point_world_m']for p in patches];normals=[p['normal_on_object_world']for p in patches];mu=[p['friction']for p in patches]
    if any(not p.get('actor') or not p.get('role') or not p.get('material_region')for p in patches):raise ValueError('Each patch needs actor/segment, material region and mechanical role')
    fit=friction_wrench_feasibility(points,normals,mu,com_world,remaining,normal_force_limits,cone_sides=12,actuator_constraints=actuator_constraints)
    result.update(status='calculated',calculation=fit,capacity_authority='shared_actuator_constraints'if actuator_constraints is not None else 'caller_declared_patch_limits',patches=[])
    up=-gravity_world/np.linalg.norm(gravity_world)if np.linalg.norm(gravity_world)else None
    for i,p in enumerate(patches):
        row=dict(actor=p['actor'],material_region=p['material_region'],role=p['role'],point_world_m=p['point_world_m'],normal_on_object_world=p['normal_on_object_world'],friction=p['friction'])
        if fit['discretized_model_feasible']:
            f=fit['proposed_patch_forces_N'][i];n=np.asarray(normals[i],float);n/=np.linalg.norm(n);fn=float(f@n)
            row.update(force_world_N=f.tolist(),normal_component_world_N=(fn*n).tolist(),tangential_component_world_N=(f-fn*n).tolist(),
                       moment_about_COM_Nm=np.cross(np.asarray(points[i])-com_world,f).tolist(),
                       upward_N=None if up is None else float(f@up),friction_analysis=friction_diagnostic(f,n,mu[i]))
        result['patches'].append(row)
    return result
