"""Task-independent numerical helpers for current-model grasp repair.
Units: metres, seconds, kilograms, newtons; world vectors unless explicitly local.
Outputs are diagnostics/proposals, never acceptance. Caller supplies lawful data.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, linprog


def _normal(value):
    n=np.asarray(value,float)
    if n.shape!=(3,) or not np.all(np.isfinite(n)) or np.linalg.norm(n)<=0:
        raise ValueError('Finite nonzero 3D normal required')
    return n/np.linalg.norm(n)


def _rotation(value):
    R=np.asarray(value,float)
    if R.shape!=(3,3) or not np.all(np.isfinite(R)) or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(R),1.,atol=1e-6):
        raise ValueError('Proper rotation matrix required; check frame convention')
    return R


def required_wrench(mass, gravity, acceleration, inertia_world, omega, alpha):
    """Contact wrench about COM (other external wrenches must be subtracted)."""
    if not np.isfinite(mass) or mass <= 0: raise ValueError('Positive mass required')
    I=np.asarray(inertia_world,float)
    if I.shape!=(3,3) or not np.allclose(I,I.T) or np.min(np.linalg.eigvalsh(I))<=0:
        raise ValueError('Positive definite symmetric world inertia required')
    w=np.asarray(omega,float)
    return np.r_[mass*(np.asarray(acceleration)-gravity), I@alpha+np.cross(w,I@w)]


def material_velocity(origin_velocity, angular_velocity, material_offset_world):
    return np.asarray(origin_velocity)+np.cross(angular_velocity,material_offset_world)


def contact_wrench(points, forces, com, contact_torques=None):
    """Forces ON the object. Never sum normal magnitudes as bearing force."""
    p,f=np.asarray(points,float),np.asarray(forces,float)
    if p.shape!=f.shape or p.ndim!=2 or p.shape[1]!=3: raise ValueError('Nx3 points/forces')
    tau=np.zeros_like(f) if contact_torques is None else np.asarray(contact_torques,float)
    if tau.shape!=f.shape: raise ValueError('Nx3 contact torques')
    return np.r_[f.sum(0),(np.cross(p-np.asarray(com),f)+tau).sum(0)]


def friction_diagnostic(force_on_object, inward_normal, mu):
    n=np.asarray(inward_normal,float);norm=np.linalg.norm(n)
    if norm<=0 or mu<0: raise ValueError('Nonzero normal and nonnegative friction required')
    n=n/norm;f=np.asarray(force_on_object,float);normal=float(f@n)
    tangent=float(np.linalg.norm(f-normal*n));capacity=mu*max(normal,0.)
    return dict(compression_N=normal,tangential_N=tangent,capacity_N=capacity,
                margin_N=capacity-tangent,model='Coulomb translational cone only; no closure proof')


def exterior_patch_residual(axis_point, surface_point, outward_normal, radius,
                            penetration_target, position_scale, exterior_scale):
    """Capsule centerline witness; side/end choice comes from observed actor role.
    Normal is OUTWARD from object. Positive signed axis distance means outside.
    """
    if radius<=0 or min(position_scale,exterior_scale)<=0 or not 0<=penetration_target<radius:
        raise ValueError('Invalid geometry or residual scales')
    n=_normal(outward_normal)
    delta=np.asarray(axis_point)-surface_point;signed=float(delta@n)
    goal=n*(radius-penetration_target)
    return np.r_[(delta-goal)/position_scale,max(0.,radius-penetration_target-signed)/exterior_scale]


def staged_grasp_mapping(object_position,object_rotation,open_offset,open_rotation,
                         closed_offset,closed_rotation,open_fingers,closed_fingers,closure):
    """Carry BOTH wrist-relative pose and articulation from open to closed.
    Caller determines phase from permitted source; no fixed task schedule.
    This returns a target to solve with the current robot's wrist/DOF mapping.
    """
    if not 0<=closure<=1: raise ValueError('closure must be in [0,1]')
    u=closure**3*(10-15*closure+6*closure*closure)
    R=_rotation(object_rotation);Ro=_rotation(open_rotation);Rc=_rotation(closed_rotation)
    op,cp,p=map(lambda x:np.asarray(x,float),(open_offset,closed_offset,object_position))
    of,cf=np.asarray(open_fingers,float),np.asarray(closed_fingers,float)
    if any(v.shape!=(3,) or not np.all(np.isfinite(v)) for v in (op,cp,p)) or of.ndim!=1 or of.shape!=cf.shape or not np.all(np.isfinite(of)) or not np.all(np.isfinite(cf)):
        raise ValueError('Finite 3D positions and equal-length articulation arrays required')
    relR=Rotation.from_rotvec(u*Rotation.from_matrix(Rc@Ro.T).as_rotvec()).as_matrix()@Ro
    relp=(1-u)*np.asarray(open_offset)+u*np.asarray(closed_offset)
    fingers=(1-u)*np.asarray(open_fingers)+u*np.asarray(closed_fingers)
    return np.asarray(object_position)+R@relp,R@relR,fingers


def solve_dofs(current,indices,lower,upper,measure_residual,*,max_evaluations):
    """Bounded callback repair; only explicit DOFs vary, inactive values exact.
    Callback must recompute current geometry, exterior patches and legal collision
    pairs. Include source-region/orientation objectives and intended vs other bands.
    """
    q=np.asarray(current,float);ix=np.asarray(indices,int)
    if len(set(ix))!=len(ix) or np.any(ix<0) or np.any(ix>=len(q)): raise ValueError('Explicit unique DOFs')
    lo,hi=np.asarray(lower,float),np.asarray(upper,float)
    if lo.shape!=ix.shape or hi.shape!=ix.shape or np.any(hi<=lo):raise ValueError('DOF bounds')
    def residual(x):
        candidate=q.copy();candidate[ix]=x;v=np.asarray(measure_residual(candidate),float)
        if v.ndim!=1 or not np.all(np.isfinite(v)):raise ValueError('Finite residual vector required')
        return v
    fit=least_squares(residual,np.clip(q[ix],lo,hi),bounds=(lo,hi),max_nfev=max_evaluations)
    result=q.copy();result[ix]=fit.x
    return dict(qpos=result,numerical_converged=bool(fit.success),evaluations=fit.nfev,
                residual_norm=float(np.linalg.norm(fit.fun)),accepted=False)


def review_cycle(records,version,event,*,groups=('context','manipulation','contact_detail')):
    """Check receipt/assessment structure, not visual truth; permit selective reshoot."""
    seen=set();valid={g:[] for g in groups};reshoot=[]
    for r in records:
        reasons=[];h=r.get('image_sha256');g=r.get('group')
        if r.get('version')!=version or r.get('event')!=event:reasons.append('stale_or_other_event')
        if not isinstance(h,str) or len(h)!=64 or r.get('received_sha256')!=h:reasons.append('not_received')
        if h in seen:reasons.append('duplicate_bytes')
        if g not in valid:reasons.append('unknown_group')
        if not r.get('visible_relation') or not r.get('new_information') or r.get('effective') is not True:
            reasons.append('needs_pixel_assessment')
        if reasons:reshoot.append(dict(slot=r.get('slot'),group=g,reasons=reasons))
        else:valid[g].append(r);seen.add(h)
    return dict(counts={g:len(v) for g,v in valid.items()},missing={g:max(0,5-len(v)) for g,v in valid.items()},
                reshoot=reshoot,semantics_verified=False,accepted=False)


def compare_replay_summaries(before,after):
    """Read archived actual-force reports. Does not require ground truth."""
    old={e['event']:e for e in before['events']};rows=[]
    for e in after['events']:
        if not e.get('sampled') or e['event'] not in old:continue
        b=old[e['event']]
        rows.append(dict(event=e['event'],relative_motion_error_before_m=b['object_in_palm_reference_difference_m']['mean'],
          relative_motion_error_after_m=e['object_in_palm_reference_difference_m']['mean'],
          actual_load_patch_count=e['force_bearing_acting_hand_patch_count'],
          actual_support=e['measured_simulation_force_against_gravity_N'],
          object_height_change_m=e['object_height_change_m'],weight_N=after['weight_N']))
    return dict(events=rows,accepted=False,interpretation='Infer earliest failure with source and pixels; averages can hide contact loss')


def exterior_region_residual(axis_point, region_origin, tangent_axes, tangent_bounds,
                             outward_normal, radius, penetration_target,
                             position_scale, exterior_scale):
    """Allow sliding within an observed planar local surface region, not wrong-side escape.
    For curved meshes caller reprojects the selected point/normal on the current
    asset and checks that it stays in the named region. This helper is not a mesh.
    """
    T=np.asarray(tangent_axes,float);bounds=np.asarray(tangent_bounds,float)
    n=_normal(outward_normal)
    if T.shape!=(2,3) or bounds.shape!=(2,2) or not np.allclose(T@T.T,np.eye(2)) or not np.allclose(T@n,0) or np.any(bounds[:,1]<bounds[:,0]):
        raise ValueError('Orthonormal tangents perpendicular to normal and ordered bounds required')
    origin=np.asarray(region_origin,float);delta=np.asarray(axis_point)-origin
    uv=np.clip(T@delta,bounds[:,0],bounds[:,1]);point=origin+uv@T
    return exterior_patch_residual(axis_point,point,n,radius,penetration_target,position_scale,exterior_scale)


def friction_directional_capacity(inward_normals, friction, load_direction,
                                 normal_force_limits):
    """Exact directional upper bound for point Coulomb cones, not force closure.
    Normals and forces are ON the object. Limits must come from current lawful
    model/actuation estimates and are assumptions, not measured contact forces.
    """
    normals=np.asarray([_normal(n) for n in inward_normals]);mu=np.asarray(friction,float)
    limits=np.asarray(normal_force_limits,float);direction=_normal(load_direction)
    if normals.ndim!=2 or normals.shape[1]!=3 or mu.shape!=(len(normals),) or limits.shape!=mu.shape or not np.all(np.isfinite(mu)) or not np.all(np.isfinite(limits)) or np.any(mu<0) or np.any(limits<0):
        raise ValueError('One finite nonnegative friction and normal-force bound per patch required')
    projection=normals@direction
    per_normal=projection+mu*np.sqrt(np.maximum(0.,1-projection*projection))
    capacity=np.maximum(0.,per_normal)*limits
    return dict(max_projection_per_normal_N=per_normal,patch_upper_bound_N=capacity,
                total_directional_upper_bound_N=float(capacity.sum()),
                patch_cannot_push_in_load_direction=(per_normal<=0),accepted=False,
                scope='Necessary directional screen; ignores simultaneous force balance and moments')


def friction_wrench_feasibility(points, inward_normals, friction, com,
                                required_wrench_world, normal_force_limits,
                                cone_sides=8, *, actuator_constraints=None):
    """Bounded discretized point-contact Coulomb wrench feasibility.
    This is an inner polygon approximation; infeasibility is not proof for the
    full smooth cones. Feasibility cannot prove actual acquisition, actuator
    reachability, torsional contact, or complete dynamic success.
    """
    p=np.asarray(points,float);n=np.asarray([_normal(x) for x in inward_normals])
    mu=np.asarray(friction,float);cap=np.full(len(p),np.inf) if normal_force_limits is None else np.asarray(normal_force_limits,float)
    center=np.asarray(com,float);demand=np.asarray(required_wrench_world,float)
    if p.shape!=n.shape or p.ndim!=2 or p.shape[1]!=3 or len(p)==0 or center.shape!=(3,) or demand.shape!=(6,) or mu.shape!=(len(p),) or cap.shape!=mu.shape or any(not np.all(np.isfinite(x)) for x in [p,center,demand,mu]) or np.any(mu<0) or np.any(np.isnan(cap)) or np.any(cap<0) or not isinstance(cone_sides,int) or cone_sides<4:
        raise ValueError('Finite point-contact arrays, nonnegative bounds and cone_sides>=4 required')
    columns=[]
    for point,normal,coefficient in zip(p,n,mu):
        basis=np.eye(3)[int(np.argmin(np.abs(normal)))];t1=np.cross(normal,basis);t1/=np.linalg.norm(t1);t2=np.cross(normal,t1)
        for theta in np.arange(cone_sides)*2*np.pi/cone_sides:
            force=normal+coefficient*(np.cos(theta)*t1+np.sin(theta)*t2)
            columns.append(np.r_[force,np.cross(point-center,force)])
    W=np.array(columns).T;A=np.zeros((len(p),len(columns)))
    for i in range(len(p)):A[i,i*cone_sides:(i+1)*cone_sides]=1
    K=len(columns); finite=np.isfinite(cap); bounds=[(0,None)]*K
    equality=W; rhs=demand; inequality=A[finite]; upper=cap[finite]
    if actuator_constraints is not None:
        c=actuator_constraints;J=np.asarray(c['contact_jacobians'],float);M=np.asarray(c['actuator_moment'],float)
        bias=np.asarray(c['hand_bias_minus_passive'],float);limits=np.asarray(c['actuator_force_bounds'],float)
        if M.ndim!=2 or J.shape!=(len(p),3,M.shape[0]) or bias.shape!=(M.shape[0],) or limits.shape!=(M.shape[1],2) or not all(np.isfinite(x).all()for x in [J,M,bias,limits]) or np.any(limits[:,0]>limits[:,1]):
            raise ValueError('Finite mutually consistent shared actuator/Jacobian constraints required')
        H=np.column_stack([J[i].T@W[:3,i*cone_sides+k] for i in range(len(p))for k in range(cone_sides)])
        # Reaction on hand = -J^T f_on_object; M*u - H*lambda = bias-passive.
        equality=np.block([[W,np.zeros((6,M.shape[1]))],[-H,M]])
        rhs=np.r_[demand,bias];inequality=np.c_[inequality,np.zeros((len(inequality),M.shape[1]))]
        bounds+=list(map(tuple,limits))
    fit=linprog(np.r_[np.ones(K),np.zeros(len(bounds)-K)],A_ub=inequality if len(inequality)else None,b_ub=upper if len(upper)else None,A_eq=equality,b_eq=rhs,bounds=bounds,method='highs')
    result=dict(discretized_model_feasible=bool(fit.success),solver_status=int(fit.status),message=fit.message,cone_sides=cone_sides,accepted=False,
                scope='Bounded point Coulomb inner approximation; proposal diagnostic, not measured force or acceptance')
    if fit.success:
        weights=fit.x[:K].reshape(len(p),cone_sides)
        patch_forces=np.array([W[:3,i*cone_sides:(i+1)*cone_sides]@weights[i] for i in range(len(p))])
        result.update(proposed_patch_forces_N=patch_forces,normal_force_N=A@fit.x[:K],wrench_residual=W@fit.x[:K]-demand,active_patch_indices=np.flatnonzero((A@fit.x[:K])>1e-8))
    if fit.success and actuator_constraints is not None:
        result.update(proposed_actuator_forces=fit.x[K:],hand_equilibrium_residual=equality[6:]@fit.x-rhs[6:],shared_actuator_constraints=True)
    return result
