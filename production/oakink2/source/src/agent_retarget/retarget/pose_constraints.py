"""Robot-only frame constraints solved by the existing Mink/DAQP backend.

Agent programs select model-bound targets; the host owns solver configuration,
collision/joint limits and cost accounting. Results are kinematic proposals.
"""
import time
import numpy as np
from .robot_binding import hands
from .kinematic import collision_limits
from .interaction_trajectory import joint_catalog


def _active_velocity(configuration, tasks, dt, limits, active_dofs):
    """Restrict Mink's actual QP to movable coordinates, not soft zero bounds.

    Frozen tangent displacements are exactly zero by construction. Retain the
    same task Hessian, collision constraints, limits, damping and DAQP backend.
    A violated constraint involving only frozen geometry remains infeasible.
    """
    import mink, qpsolvers
    configuration.check_limits(safety_break=False)
    problem=mink.build_ik(configuration,tasks,dt,damping=1e-5,limits=limits)
    active=np.asarray(active_dofs,dtype=int)
    def dense(matrix):
        return matrix.toarray() if hasattr(matrix,'toarray') else np.asarray(matrix)
    def restrict(matrix, bounds, *, equality=False):
        if matrix is None:return None,None
        matrix=dense(matrix)[:,active];bounds=np.asarray(bounds)
        constant=np.all(matrix==0,axis=1)
        invalid=(bounds!=0) if equality else (bounds<0)
        if np.any(constant&invalid):
            raise ValueError('Frozen geometry violates a constraint; moving passive objects is forbidden')
        return (matrix[~constant],bounds[~constant]) if np.any(~constant) else (None,None)
    G,h=restrict(problem.G,problem.h)
    A,b=restrict(problem.A,problem.b,equality=True)
    reduced=qpsolvers.Problem(P=dense(problem.P)[np.ix_(active,active)],q=problem.q[active],
        G=G,h=h,A=A,b=b,lb=None if problem.lb is None else problem.lb[active],
        ub=None if problem.ub is None else problem.ub[active])
    result=qpsolvers.solve_problem(reduced,solver='daqp')
    if not result.found or result.x is None:raise mink.NoSolutionFound('daqp')
    velocity=np.zeros(configuration.model.nv)
    velocity[active]=result.x/dt
    return velocity


def solve(model, seed, side, bindings, targets, *, iterations=256):
    import mujoco, mink
    from scipy.spatial.transform import Rotation
    began=time.monotonic();robot=hands(model)
    if side not in robot:raise ValueError('Requested hand is absent from model')
    if type(iterations) is not int or not 1<=iterations<=256:raise ValueError('Pose solver iteration allowance exceeded')
    if not targets or len(targets)>8:raise ValueError('One to eight explicit robot-frame targets required')
    original=np.asarray(seed).copy();configuration=mink.Configuration(model,q=original)
    active=robot[side]['wrist_joints']+robot[side]['finger_joints']
    qa=model.jnt_qposadr[active];da=model.jnt_dofadr[active]
    fixedq=np.setdiff1d(np.arange(model.nq),qa)
    objects={str(b['object_id']):int(b['body_id']) for b in bindings}
    actuators={int(j):a for a,j in enumerate(model.actuator_trnid[:,0])}
    low=np.full(len(active),-np.inf);high=-low
    for n,j in enumerate(active):
        a=actuators[j]
        if model.jnt_limited[j]:low[n],high[n]=model.jnt_range[j]
        if model.actuator_ctrllimited[a]:
            low[n]=max(low[n],model.actuator_ctrlrange[a,0]);high[n]=min(high[n],model.actuator_ctrlrange[a,1])
    if np.any(low>high):raise ValueError('Joint and actuator limits are incompatible')
    class RobotCoordinates(mink.Limit):
        def compute_qp_inequalities(self,configuration,dt):
            # Mink solves displacement, and converts its result to velocity.
            G=np.r_[np.eye(model.nv)[da],-np.eye(model.nv)[da]]
            h=np.r_[high-configuration.q[qa],configuration.q[qa]-low]
            finite=np.isfinite(h)
            return mink.Constraint(G=G[finite],h=h[finite])
    def belongs(body):
        while body and body!=robot[side]['palm_body']:body=int(model.body_parentid[body])
        return body==robot[side]['palm_body']
    tasks=[];goal_rows=[];seen=set()
    for target in targets:
        if set(target)!={'frame_type','frame_name','anchor_object_id','position_object_m','quaternion_object_wxyz','position_cost','orientation_cost'}:
            raise ValueError('Unknown robot-frame constraint field')
        kind,name=target['frame_type'],target['frame_name'];oid=target['anchor_object_id']
        if kind not in ('site','geom') or oid not in objects:raise ValueError('Unknown model frame or anchor object')
        if (kind,name) in seen:raise ValueError('Duplicate frame constraint')
        seen.add((kind,name));frame=getattr(model,kind)(name);fid=frame.id
        body=int(getattr(model,kind+'_bodyid')[fid])
        if not belongs(body):raise ValueError('Constraint addresses an object or an unrequested hand')
        p=np.asarray(target['position_object_m'],dtype=float);q=np.asarray(target['quaternion_object_wxyz'],dtype=float)
        costs=np.asarray([target['position_cost'],target['orientation_cost']],dtype=float)
        if (p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q,costs]).all()
            or abs(np.linalg.norm(q)-1)>1e-3 or np.any(costs<0) or np.any(costs>200) or not np.any(costs>0)):
            raise ValueError('Finite normalized pose and nonzero bounded costs required')
        ob=objects[oid];rotation=configuration.data.xmat[ob].reshape(3,3)
        world_p=configuration.data.xpos[ob]+rotation@p
        world_r=rotation@Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        task=mink.FrameTask(frame_name=name,frame_type=kind,position_cost=costs[0],orientation_cost=costs[1],lm_damping=1.)
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(world_r),world_p))
        tasks.append(task);goal_rows.append((target,fid,world_p,world_r))
    posture=mink.PostureTask(model,cost=.01);posture.set_target(original)
    class ActiveConfigurationLimit(mink.ConfigurationLimit):
        def compute_qp_inequalities(self,configuration,dt):
            constraint=super().compute_qp_inequalities(configuration,dt)
            # This tool cannot repair the other hand. Preserve its source state
            # and report its violations separately; full execution evaluation
            # still checks the whole model. All movable-coordinate bounds stay.
            selected=np.any(constraint.G[:,da]!=0,axis=1)
            return mink.Constraint(G=constraint.G[selected],h=constraint.h[selected])
    limits=[ActiveConfigurationLimit(model),*collision_limits(model)[1:],RobotCoordinates()]
    fixed_violations=[]
    for j in range(model.njnt):
        if j in active or not model.jnt_limited[j] or model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):continue
        value=original[model.jnt_qposadr[j]];lo,hi=model.jnt_range[j]
        violation=max(float(lo-value),float(value-hi),0.)
        if violation:fixed_violations.append(dict(joint=model.joint(j).name,violation=violation))
    solved=0;error=None;maximum_frozen_drift=0.;maximum_bound_projection=0.
    for _ in range(iterations):
        try:
            velocity=_active_velocity(configuration,[posture,*tasks],.005,limits,da)
            if not np.isfinite(velocity).all():raise ValueError('Nonfinite pose solver result')
            configuration.integrate_inplace(velocity,.005);solved+=1
            current=configuration.q.copy()
            drift=float(np.max(np.abs(current[fixedq]-original[fixedq]),initial=0));maximum_frozen_drift=max(maximum_frozen_drift,drift)
            if drift>1e-9:raise ValueError('Pose solver moved frozen scene or unrequested robot')
            bounded=np.clip(current[qa],low,high)
            maximum_bound_projection=max(maximum_bound_projection,float(np.max(np.abs(bounded-current[qa]),initial=0)))
            current[qa]=bounded
            current[fixedq]=original[fixedq];configuration.update(current)
            if np.max(np.abs(velocity[da])*.005,initial=0)<1e-7:break
        except Exception as exc:
            # Host keeps detailed failure; caller does not silently accept it.
            error=type(exc).__name__;break
    q=configuration.q.copy();q[fixedq]=original[fixedq]
    bounded=np.clip(q[qa],low,high)
    maximum_bound_projection=max(maximum_bound_projection,float(np.max(np.abs(bounded-q[qa]),initial=0)))
    q[qa]=bounded;configuration.update(q)
    residuals=[]
    for target,fid,p,r in goal_rows:
        actualp=getattr(configuration.data,target['frame_type']+'_xpos')[fid]
        actualr=getattr(configuration.data,target['frame_type']+'_xmat')[fid].reshape(3,3)
        residuals.append(dict(frame_type=target['frame_type'],frame_name=target['frame_name'],
            position_error_m=float(np.linalg.norm(actualp-p)),
            orientation_error_rad=float(Rotation.from_matrix(r@actualr.T).magnitude())))
    palms={};site=robot[side]['site'];p=configuration.data.site_xpos[site];r=configuration.data.site_xmat[site].reshape(3,3)
    for oid,body in objects.items():
        ar=configuration.data.xmat[body].reshape(3,3);ap=configuration.data.xpos[body]
        palms[oid]=dict(palm_position_object_m=(ar.T@(p-ap)).tolist(),
            palm_quaternion_object_wxyz=Rotation.from_matrix(ar.T@r).as_quat()[[3,0,1,2]].tolist())
    catalog=joint_catalog(model)[side]
    return q,dict(numerical_solver_completed=error is None,numerical_error=error,iterations=solved,
        maximum_iterations=iterations,maximum_actuated_bound_projection=maximum_bound_projection,wall_s=time.monotonic()-began,hand=side,
        object_relative=palms,finger_joint_targets_rad={name:float(q[row['qpos_address']]) for name,row in catalog.items()},
        target_residuals=residuals,maximum_frozen_coordinate_drift_before_restoration=maximum_frozen_drift,
        frozen_dofs_eliminated_from_qp=True,
        unchanged_initial_frozen_joint_violations=fixed_violations,
        frozen_coordinates_preserved=bool(np.array_equal(q[fixedq],original[fixedq])),
        maximum_joint_actuator_bound_violation=float(np.maximum(low-q[qa],q[qa]-high).max(initial=0)),
        physics_executed=False,trajectory_complete=False,reference_solution_published=False,
        semantics='Numerical robot pose proposal only; targets need evidence and full-source compilation, native initialization and complete control execution remain required.')
