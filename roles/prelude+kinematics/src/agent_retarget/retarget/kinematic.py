"""Independent reference-quality observations; never a physical success flag."""
import numpy as np

PALM_ACCELERATION_LIMIT_MPS2 = 60.0


class WristPoseSolver:
    """Robot-only wrist IK reused by reference planning and live warm starts."""
    def __init__(self,model):
        import mujoco
        self.model=model;self.data=mujoco.MjData(model);self.sides={}
        self.jp=np.zeros((3,model.nv));self.jr=np.zeros((3,model.nv))
        from .robot_binding import hands
        for side,binding in hands(model).items():
            joints=np.array(binding['wrist_joints'])
            low=np.where(model.jnt_limited[joints],model.jnt_range[joints,0],-np.inf)
            high=np.where(model.jnt_limited[joints],model.jnt_range[joints,1],np.inf)
            for i,jid in enumerate(joints):
                actuators=np.flatnonzero(model.actuator_trnid[:,0]==jid)
                for actuator in actuators:
                    if model.actuator_ctrllimited[actuator]:
                        low[i]=max(low[i],model.actuator_ctrlrange[actuator,0]);high[i]=min(high[i],model.actuator_ctrlrange[actuator,1])
            step=np.where(model.jnt_type[joints]==mujoco.mjtJoint.mjJNT_SLIDE,.01,.15)
            self.sides[side]=dict(site=binding['site'],qpos=model.jnt_qposadr[joints],dof=model.jnt_dofadr[joints],low=low,high=high,step=step)

    def pose(self,qpos,side):
        import mujoco
        self.data.qpos[:]=qpos;mujoco.mj_kinematics(self.model,self.data);mujoco.mj_comPos(self.model,self.data)
        site=self.sides[side]['site']
        return self.data.site_xpos[site].copy(),self.data.site_xmat[site].reshape(3,3).copy()

    def solve(self,qpos,side,position,rotation,max_iterations=16):
        import mujoco
        from scipy.spatial.transform import Rotation
        row=self.sides[side];data=self.data;model=self.model
        data.qpos[:]=qpos
        for _ in range(max_iterations):
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            error=np.r_[position-data.site_xpos[row['site']],Rotation.from_matrix(rotation@data.site_xmat[row['site']].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(error)<1e-5:break
            mujoco.mj_jacSite(model,data,self.jp,self.jr,row['site']);jac=np.r_[self.jp[:,row['dof']],self.jr[:,row['dof']]]
            delta=np.linalg.solve(jac.T@jac+np.eye(6)*1e-5,jac.T@error)
            data.qpos[row['qpos']]+=np.clip(delta,-row['step'],row['step'])
            data.qpos[row['qpos']]=np.clip(data.qpos[row['qpos']],row['low'],row['high'])
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        error=np.r_[position-data.site_xpos[row['site']],Rotation.from_matrix(rotation@data.site_xmat[row['site']].reshape(3,3).T).as_rotvec()]
        unchanged=np.ones(model.nq,dtype=bool);unchanged[row['qpos']]=False
        if not np.array_equal(data.qpos[unchanged],np.asarray(qpos)[unchanged]):raise ValueError('Wrist IK changed non-wrist state')
        return data.qpos.copy(),float(np.linalg.norm(error))


def conservative_collision_pairs(model,data,pairs,detection_distance):
    """Discard only pairs whose enclosing spheres cannot reach detection range.

    Infinite planes, unknown shape bounds and nonfinite inputs remain queries.
    This does not change any physical collision or active distance constraint.
    """
    import mujoco
    pairs=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    if not len(pairs):return pairs
    bounded=np.array([int(x) for x in (mujoco.mjtGeom.mjGEOM_SPHERE,mujoco.mjtGeom.mjGEOM_CAPSULE,mujoco.mjtGeom.mjGEOM_ELLIPSOID,
             mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_MESH)],dtype=np.int32)
    radii=model.geom_rbound;centres=data.geom_xpos
    safe_geom=np.isin(model.geom_type,bounded)&np.isfinite(radii)&np.isfinite(centres).all(axis=1)
    first=pairs[:,0];second=pairs[:,1];trusted=safe_geom[first]&safe_geom[second]
    delta=centres[first]-centres[second];bound=radii[first]+radii[second]+detection_distance+1e-9
    keep=~trusted|(np.einsum('ij,ij->i',delta,delta)<=bound*bound)
    return pairs[keep]


def collision_limits(model,object_joint_names=None,*,restore_penetration=False):
    """Mink limits for robot-only reference updates in a fixed object scene.

    Initial robot fitting may explicitly restore already-penetrating geometry.
    The default remains Mink avoidance: do not deepen an existing collision.
    Restoration retains the same pair permissions, minimum distance and gain;
    it changes a robot initialization constraint, never the physical model.
    """
    import mujoco,mink
    indices=[]
    if object_joint_names is None:
        # Native objects may have free, hinge, slide, or coupled scalar joints.
        # Freeze every non-actuated DOF; never let robot IK fit object motion.
        if np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT):raise ValueError('Joint-actuated robot required')
        robot_joints=set(map(int,model.actuator_trnid[:,0]))
        for joint in range(model.njnt):
            if joint in robot_joints:continue
            start=int(model.jnt_dofadr[joint]);end=int(model.jnt_dofadr[joint+1]) if joint+1<model.njnt else model.nv
            indices.extend(range(start,end))
    else:
        for name in object_joint_names:
            joint=model.joint(name).id
            if model.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError('Explicit free object joint required')
            indices.extend(range(int(model.jnt_dofadr[joint]),int(model.jnt_dofadr[joint])+6))
    projection=np.eye(model.nv)[indices]

    class FrozenObjectJoints(mink.Limit):
        def compute_qp_inequalities(self,configuration,dt):
            return mink.Constraint(G=np.r_[projection,-projection],h=np.full(2*len(indices),1e-12))

    from .robot_binding import physical_hand_geometries
    eligible = contact_capable_geometries(model)
    hands = sorted(physical_hand_geometries(model, eligible))
    obstacles = sorted(eligible.difference(hands))
    class DisplacementCollisionLimit(mink.CollisionAvoidanceLimit):
        def compute_qp_inequalities(self,configuration,dt):
            # Mink 1.1 produces a velocity bound here, while build_ik solves
            # delta-q. Convert explicitly rather than modifying the library.
            original_pairs=self.geom_id_pairs;original_count=self.max_num_contacts
            pairs=conservative_collision_pairs(model,configuration.data,self.complete_pairs,self.collision_detection_distance)
            self.geom_id_pairs=pairs.tolist();self.max_num_contacts=len(pairs)
            try:
                constraint=super().compute_qp_inequalities(configuration,dt)
                if restore_penetration:
                    bounds=constraint.h.copy()
                    for i,(a,b) in enumerate(pairs):
                        distance=mujoco.mj_geomDistance(model,configuration.data,int(a),int(b),
                            self.collision_detection_distance,None)
                        if distance<self.minimum_distance_from_collisions:
                            # Retain Mink's signed-distance derivative and
                            # normal convention for a penetrated pair. Its
                            # default h=0 only prevents further penetration.
                            # Require the existing gain's fraction of the gap;
                            # this is a velocity bound, converted below to dq.
                            bounds[i]=(self.gain*(distance-self.minimum_distance_from_collisions)/dt
                                       +self.bound_relaxation)
                    constraint=mink.Constraint(G=constraint.G,h=bounds)
            finally:self.geom_id_pairs=original_pairs;self.max_num_contacts=original_count
            return mink.Constraint(G=constraint.G,h=constraint.h*dt)

    collision=DisplacementCollisionLimit(model,geom_pairs=[(hands,obstacles)],
        minimum_distance_from_collisions=-.001,collision_detection_distance=.05)
    # Released scenes use explicit MuJoCo contact pairs and zero collision masks.
    # Mink's mask/parent-child heuristic would silently remove those contacts,
    # including a hand mounted directly below world versus a fixed support.
    collision.geom_id_pairs=collision_enabled_pairs(model,hands,obstacles)
    collision.max_num_contacts=len(collision.geom_id_pairs)
    collision.complete_pairs=np.asarray(collision.geom_id_pairs,dtype=np.int64)
    return [mink.ConfigurationLimit(model),FrozenObjectJoints(),collision]


def contact_capable_geometries(model):
    """Return compiled mask-enabled and explicitly paired geometries."""
    eligible = np.flatnonzero((model.geom_contype!=0)|(model.geom_conaffinity!=0))
    return set(map(int,eligible))|set(map(int,model.pair_geom1))|set(map(int,model.pair_geom2))


def collision_enabled_pairs(model, first, second):
    """Retain mask-enabled or explicit pairs for the existing IK obstacle set.

    An asset name such as ``floor`` does not establish collision permission.
    Explicit MuJoCo pairs remain active even when their geom masks are zero.
    This is a permission filter, not a replacement for geometric distance
    queries or a claim that every retained pair is currently in contact.
    """
    explicit={tuple(sorted((int(a),int(b))))
              for a,b in zip(model.pair_geom1,model.pair_geom2)}
    result=set()
    for a in first:
        for b in second:
            a,b=int(a),int(b)
            if model.geom_bodyid[a]==model.geom_bodyid[b]:continue
            pair=tuple(sorted((a,b)))
            enabled=((int(model.geom_contype[a]) & int(model.geom_conaffinity[b]))
                     or (int(model.geom_contype[b]) & int(model.geom_conaffinity[a])))
            if pair in explicit or enabled:result.add(pair)
    return sorted(result)


def reference_quality(model,qpos,time_s,targets,*,command_targets=None):
    import mujoco
    from .execution import CONTROL_RANGE_ATOL
    clock=np.asarray(time_s);dt=np.diff(clock)
    if len(qpos)!=len(clock) or np.any(dt<=0):raise ValueError('Reference and original clock mismatch')
    names=[f'{side}_{finger}_tip' for side in ('left','right') for finger in ('thumb','index','middle','ring','pinky') if f'{side}_{finger}_tip' in targets]
    sites=[model.site(name).id for name in names]
    palm_sides=[side for side in ('left','right') if side+'_palm' in targets]
    palms=[model.site(side+'_palm').id for side in palm_sides]
    expected=np.stack([targets[name] for name in names],axis=1)
    from .robot_binding import physical_hand_geometries
    hand_geoms = physical_hand_geometries(model, contact_capable_geometries(model))
    data=mujoco.MjData(model);tip_errors=[];palm_positions=[];object_pen=[];support_pen=[]
    deepest_object_contact=None
    named_object_peaks={};named_other_peaks={}
    for frame,q in enumerate(qpos):
        data.qpos[:]=q
        # Kinematics alone leaves data.contact empty or stale. Refresh the
        # complete position/collision pipeline at this actual reference state;
        # this performs no integration and changes no physics parameters.
        mujoco.mj_fwdPosition(model,data)
        tip_errors.append(np.linalg.norm(data.site_xpos[sites]-expected[frame],axis=-1))
        palm_positions.append(data.site_xpos[palms].copy())
        op=sp=0.
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if (a in hand_geoms) == (b in hand_geoms):
                continue
            first, second = model.geom(a).name or '', model.geom(b).name or ''
            hand_id,other_id=(a,b) if a in hand_geoms else (b,a)
            other = model.geom(other_id).name or ''
            body = model.body(int(model.geom_bodyid[other_id])).name or ''
            depth=max(0.,-float(contact.dist))
            # Mechanism collision pieces are real tracked object material too.
            # Never silently drop a non-hand collider because its prefix is unfamiliar.
            is_support=other=='floor' or other.startswith(('support_inferred_','support_'))
            is_object=(other.startswith(('obj_','mechanism_')) or body.startswith(('object_','mechanism_'))) and not is_support
            if depth:
                pair=(hand_id,other_id)
                bucket=named_object_peaks if is_object else named_other_peaks
                if depth>bucket.get(pair,{}).get('penetration_m',0):
                    bucket[pair]=dict(native_frame=frame,time_s=float(clock[frame]),geometry_pair=[first,second],
                                      object_or_environment_body=body,penetration_m=depth,support=is_support)
            if is_object:
                op=max(op,depth)
                if depth and (deepest_object_contact is None or depth>deepest_object_contact['penetration_m']):
                    deepest_object_contact=dict(native_frame=frame,time_s=float(clock[frame]),
                        geometry_pair=[first,second],penetration_m=depth)
            elif is_support:sp=max(sp,depth)
        object_pen.append(op);support_pen.append(sp)
    errors=np.asarray(tip_errors);palm=np.asarray(palm_positions)
    velocity=np.diff(palm,axis=0)/dt[:,None,None]
    acceleration=np.diff(velocity,axis=0)/((dt[:-1]+dt[1:])/2)[:,None,None]
    magnitude = np.linalg.norm(acceleration,axis=-1)
    maximum_acc = float(np.max(magnitude,initial=0))
    acceleration_peak = None
    if magnitude.size:
        step, actor = np.unravel_index(np.argmax(magnitude),magnitude.shape)
        acceleration_peak = dict(hand=palm_sides[actor],native_frame=int(step)+1,
            source_time_s=float(clock[step+1]),acceleration_mps2=maximum_acc,
            acceleration_world_mps2=acceleration[step,actor].tolist())
    saturation=raw_range_excess=maximum_range_excess=0.
    limited=model.actuator_ctrllimited.astype(bool)
    state_targets=qpos[:,model.jnt_qposadr[model.actuator_trnid[:,0]]]
    supplied_commands=command_targets is not None
    # The derived path clips range-boundary roundoff at dispatch. An explicit
    # command array has its own stricter input contract.
    range_atol=1e-8 if supplied_commands else CONTROL_RANGE_ATOL
    command_targets=state_targets if command_targets is None else np.asarray(command_targets,float)
    if command_targets.shape!=state_targets.shape or not np.isfinite(command_targets).all():
        raise ValueError('Explicit complete finite actual actuator command targets required')
    if limited.any():
        commands=command_targets[:,limited];bounds=model.actuator_ctrlrange[limited]
        excess=np.maximum(np.maximum(bounds[:,0]-commands,commands-bounds[:,1]),0)
        raw_range_excess=float(np.mean(excess>0))
        maximum_range_excess=float(excess.max(initial=0))
        saturation=float(np.mean((commands<bounds[:,0]-range_atol)|(commands>bounds[:,1]+range_atol)))
    flags=[]
    if (errors>.03).mean()>.35:flags.append('fingertip_tracking_over_3cm_for_more_than_35_percent')
    if max(object_pen,default=0)>.02:flags.append('reference_hand_object_penetration_over_2cm')
    if max(support_pen,default=0)>.02:flags.append('reference_hand_support_penetration_over_2cm')
    if maximum_acc>PALM_ACCELERATION_LIMIT_MPS2:flags.append('reference_palm_acceleration_over_60_mps2')
    if saturation:flags.append('reference_robot_commands_outside_actuator_range')
    report=dict(scope='Kinematic full-source diagnostic, not physical task success; no source discarded',
        source_duration_s=float(clock[-1]),frames=len(clock),site_names=names,
        tip_error_median_m=float(np.median(errors)),tip_error_p95_m=float(np.quantile(errors,.95)),
        tip_far_fraction=float(np.mean(errors>.03)),maximum_hand_object_penetration_m=max(object_pen,default=0),
        deepest_hand_object_contact=deepest_object_contact,
        named_hand_object_contact_peaks=sorted(named_object_peaks.values(),key=lambda v:-v['penetration_m'])[:24],
        named_hand_other_contact_peaks=sorted(named_other_peaks.values(),key=lambda v:-v['penetration_m'])[:24],
        named_contact_scope='Compiled active collision witnesses. Includes articulated mechanism pieces. Owner interprets expected contact versus interference at each source node; no new acceptance threshold.',
        maximum_hand_support_penetration_m=max(support_pen,default=0),maximum_palm_acceleration_mps2=maximum_acc,
        maximum_palm_acceleration_witness=acceleration_peak,
        command_saturation_fraction=saturation,flags=flags,
        command_range_check=dict(absolute_tolerance=range_atol,raw_outside_fraction=raw_range_excess,
            maximum_raw_excess=maximum_range_excess),
        command_binding='Explicit position command targets on actual actuator joint channels' if supplied_commands else 'Position reference on actual actuator joint channels; no separate control array supplied',
        maximum_position_state_to_setpoint_difference=float(np.max(np.abs(state_targets-command_targets),initial=0)),
        diagnostic_thresholds=dict(tip_m=.03,tip_far_fraction=.35,penetration_m=.02,
                                   palm_acceleration_mps2=PALM_ACCELERATION_LIMIT_MPS2),
        independent_functional_evaluation_required=True)
    arrays=dict(time_s=clock,tip_error_m=errors,hand_object_penetration_m=np.asarray(object_pen),
        hand_support_penetration_m=np.asarray(support_pen),palm_acceleration_mps2=acceleration)
    return report,arrays
