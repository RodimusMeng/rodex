"""Read-only native collision distances for a proposed robot configuration.

No distance is interpreted as grasp quality, force, dynamic support or success.
The same collision permissions and component bindings as the solver are used.
"""
import numpy as np
from .robot_binding import hands
from .kinematic import collision_enabled_pairs, contact_capable_geometries


def full_clearance(model,qpos,time_s,active_hands,bindings,*,gross_penetration_m=.02,
                   include_object_support=False):
    """Measure every native robot frame without depending on enabled contacts.

    Sphere broad phase only rejects geometrically impossible deep collisions;
    retained pairs use mj_geomDistance on the actual collision shapes. Neither
    masks nor state/forces are modified, and no physics step is taken.
    """
    return _full_clearance(model,qpos,time_s,active_hands,bindings,
                           gross_penetration_m=gross_penetration_m,include_object_support=include_object_support)


def _full_clearance(model,qpos,time_s,active_hands,bindings,*,gross_penetration_m=.02,
                    include_object_support=False,zero_check=None):
    import mujoco
    robot=hands(model);qpos=np.asarray(qpos,float);clock=np.asarray(time_s,float)
    if qpos.ndim!=2 or qpos.shape!=(len(clock),model.nq) or not len(clock) or not np.isfinite(qpos).all():
        raise ValueError('Complete finite native robot reference required')
    def under(body,root):
        while body and body!=root:body=int(model.body_parentid[body])
        return body==root
    if not active_hands or not set(active_hands)<=set(robot):
        raise ValueError('Geometry inspection requires model-bound active hands')
    hand_bodies={s:{b for b in range(model.nbody) if under(b,robot[s]['palm_body'])} for s in robot}
    object_bodies={b for binding in bindings for b in range(model.nbody) if under(b,int(binding['body_id']))}
    all_hands=set().union(*hand_bodies.values());groups={}
    native_hands={}
    for s,bodies in hand_bodies.items():
        native=[g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies and (model.geom(g).name or '').startswith('collision_hand_')]
        if s in active_hands and not native:raise ValueError('Native collision hand geometry absent for '+s)
        native_hands[s]=native
        if s in active_hands:groups[s]=native
    targets=[]
    object_roots={int(binding['body_id']):str(binding['object_id']) for binding in bindings} if include_object_support else {}
    object_geometry={}
    fixed_geometry=set()
    physical=contact_capable_geometries(model)
    for g in sorted(physical):
        body=int(model.geom_bodyid[g])
        if body in all_hands:continue
        fixed=True;parent=body
        while parent:
            if model.body_jntnum[parent] or model.body_mocapid[parent]>=0:fixed=False;break
            parent=int(model.body_parentid[parent])
        if body in object_bodies or fixed:targets.append(g)
        if include_object_support:
            owner=body
            while owner and owner not in object_roots:owner=int(model.body_parentid[owner])
            if owner in object_roots:
                object_geometry[g]=object_roots[owner]
            elif fixed:
                fixed_geometry.add(g)
    if not targets:raise ValueError('No native object/workspace geometry available for full-reference clearance')
    # The other hand's physical shapes remain geometrically relevant even if
    # contact is deferred until dynamics. Never compare a hand to itself.
    hand_side={g:s for s,geoms in native_hands.items() for g in geoms}
    targets.extend(g for g in hand_side if g not in targets)
    hg=np.array([g for geoms in groups.values() for g in geoms],int);tg=np.array(targets,int)
    side_for={g:s for s,geoms in groups.items() for g in geoms};data=mujoco.MjData(model)
    radii=model.geom_rbound[hg,None]+model.geom_rbound[tg][None,:]
    plane=(model.geom_type[tg]==mujoco.mjtGeom.mjGEOM_PLANE)
    allowed=np.array([[g not in hand_side or (side_for[h]!=hand_side[g] and (hand_side[g] not in groups or h<g))
                      for g in tg] for h in hg],dtype=bool)
    worst=None;failures=[];queried=0;named_interference={}
    support_witnesses={}
    for index,pose in enumerate(qpos):
        data.qpos[:]=pose
        if include_object_support:
            mujoco.mj_fwdPosition(model,data)
            for contact in data.contact:
                if contact.dist >= -gross_penetration_m:
                    continue
                g,s=int(contact.geom1),int(contact.geom2)
                if g in fixed_geometry:
                    g,s=s,g
                if g not in object_geometry or s not in fixed_geometry:
                    continue
                key=(object_geometry[g],s)
                row=dict(frame=index,source_time_s=float(clock[index]),object_id=key[0],
                         object_geom=model.geom(g).name,support_geom=model.geom(s).name,
                         signed_distance_m=float(contact.dist),contact_point_world_m=contact.pos.tolist())
                witnesses=support_witnesses.setdefault(key,dict(first=row,worst=row))
                if row['signed_distance_m'] < witnesses['worst']['signed_distance_m']:
                    witnesses['worst']=row
        else:
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        lower=np.linalg.norm(data.geom_xpos[hg,None]-data.geom_xpos[tg][None,:],axis=-1)-radii
        for column in np.flatnonzero(plane):
            target=tg[column];normal=data.geom_xmat[target].reshape(3,3)[:,2]
            lower[:,column]=(data.geom_xpos[hg]-data.geom_xpos[target])@normal-model.geom_rbound[hg]
        # Only a negative minimum needs an exact witness. Positive clearances
        # remain a conservative bound, never reported as measured contact.
        pairs=np.argwhere((lower<0.)&allowed)
        frame_worst=None
        for a,b in pairs:
            h,g=int(hg[a]),int(tg[b]);segment=np.full(6,np.nan)
            cap=float(np.linalg.norm(data.geom_xpos[h]-data.geom_xpos[g])+model.geom_rbound[h]+model.geom_rbound[g]+1.)
            distance=float(mujoco.mj_geomDistance(model,data,h,g,cap,segment));queried+=1
            if distance==0. and zero_check is not None:
                distance=zero_check(model,data,h,g,cap,segment)
                if distance is None:continue  # deferred positive bound, checked by the diagnostic caller
            if distance>=cap or not np.isfinite(np.r_[distance,segment]).all():
                raise ValueError('Full-clock native clearance returned no finite geometry witness')
            row=dict(frame=index,source_time_s=float(clock[index]),hand=side_for[h],
                hand_geom=model.geom(h).name,target_geom=model.geom(g).name,
                target_kind='other_hand' if g in hand_side else 'physical_object_or_workspace',
                signed_distance_m=distance,nearest_points_world_m=segment.reshape(2,3).tolist())
            if distance<0:
                key=(h,g)
                rec=named_interference.setdefault(key,dict(first=row,worst=row,frames=0))
                rec['frames']+=1
                if distance<rec['worst']['signed_distance_m']:rec['worst']=row
            if frame_worst is None or distance<frame_worst['signed_distance_m']:frame_worst=row
        if frame_worst is not None:
            if worst is None or frame_worst['signed_distance_m']<worst['signed_distance_m']:worst=frame_worst
            if frame_worst['signed_distance_m'] < -gross_penetration_m:failures.append(frame_worst)
    report=dict(schema='dex-full-native-reference-clearance-v1',complete=True,passed=not failures,
        reference_frames=len(clock),full_source_interval_s=[float(clock[0]),float(clock[-1])],
        gross_penetration_bound_m=gross_penetration_m,worst=worst,invalid_frame_count=len(failures),
        failed_frame_witnesses=failures,native_distance_queries=queried,
        named_interference_count=len(named_interference),
        deepest_named_interferences=sorted(named_interference.values(),key=lambda x:x['worst']['signed_distance_m'])[:12],
        verdict_scope='passed only means no sample exceeded the coarse gross bound; intended material contact, task geometry and reachability remain the owner decision. Smaller named non-intended interference can still invalidate a grasp.',
        scope='Active physical hand shapes versus compiled collision-capable object/workspace shapes and the other physical hand; explicit pairs retained, visual-only geometry excluded. Hand masks are not changed. No force/closure or hidden support proof.',
        physics_steps=0,physical_masks_changed=False)
    if include_object_support:
        report['object_support_diagnostics']=dict(
            scope='Compiled enabled object/fixed geometry pairs at each native sample. Diagnose object pose or support registration against the original phase.',
            gross_penetration_bound_m=gross_penetration_m,
            pairs=sorted(support_witnesses.values(),key=lambda value:value['first']['source_time_s']))
    return report


def snapshot(model, qpos, active_hands, bindings, *, geometry_only=False):
    import mujoco
    from agent_retarget.rua.native_distance_witness import query as distance_witness
    robot=hands(model)
    if not active_hands or not set(active_hands)<=set(robot):
        raise ValueError('Geometry inspection requires model-bound active hands')
    data=mujoco.MjData(model);data.qpos[:]=qpos
    mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
    def descendants(root):
        result=set()
        for body in range(model.nbody):
            current=body
            while current and current!=root:current=int(model.body_parentid[current])
            if current==root:result.add(body)
        return result
    hand_bodies={s:descendants(b['palm_body']) for s,b in robot.items()}
    objects={str(b['object_id']):dict(body=int(b['body_id']),bodies=descendants(int(b['body_id']))) for b in bindings}
    # Nested articulated components belong to the nearest declared component.
    owner={}
    roots={o['body']:oid for oid,o in objects.items()}
    for body in range(model.nbody):
        current=body
        while current and current not in roots:current=int(model.body_parentid[current])
        if current in roots:owner[body]=roots[current]
    physical=contact_capable_geometries(model)
    groups={oid:[g for g in sorted(physical) if owner.get(int(model.geom_bodyid[g]))==oid] for oid in objects}
    if geometry_only:
        # Upstream robot templates may defer contact activation until physical execution.
        # Query their actual collision meshes without changing those masks or
        # substituting the visual convex hull for a hollow collision surface.
        # Groups already use physical masks and explicit compiled pairs,
        # independently of whether the current hand can contact them.
        pass
    occupied=set(owner)|set().union(*hand_bodies.values())
    supports=[]
    for g in sorted(physical):
        body=int(model.geom_bodyid[g]);current=body;fixed=True
        while current:
            if model.body_jntnum[current] or model.body_mocapid[current]>=0:fixed=False;break
            current=int(model.body_parentid[current])
        if fixed and body not in occupied:supports.append(g)
    object_support_permissions={oid:{tuple(sorted(p)) for p in collision_enabled_pairs(model,gs,supports)}
                                for oid,gs in groups.items()}
    result={}
    for side in active_hands:
        hgeoms=[g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in hand_bodies[side]]
        if geometry_only:
            native=[g for g in hgeoms if (model.geom(g).name or '').startswith('collision_hand_')]
            if native:hgeoms=native
        targets=[g for gs in groups.values() for g in gs]+supports
        permitted={tuple(sorted(p)) for p in collision_enabled_pairs(model,hgeoms,targets)}
        geometry=[]
        for hg in hgeoms:
            nearest=[]
            for oid,geoms in groups.items():
                eligible=geoms if geometry_only else [g for g in geoms if tuple(sorted((hg,g))) in permitted]
                best=None
                unresolved=[]
                # Enclosing-sphere bounds avoid querying every tiny mesh patch;
                # never drop a pair capable of improving the actual minimum.
                lower=lambda g: (float('-inf') if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE else
                    float(np.linalg.norm(data.geom_xpos[hg]-data.geom_xpos[g])-model.geom_rbound[hg]-model.geom_rbound[g]))
                for g in sorted(eligible,key=lower):
                    if best is not None and lower(g)>best['signed_distance_m']:continue
                    cap=float(np.linalg.norm(data.geom_xpos[hg]-data.geom_xpos[g])+model.geom_rbound[hg]+model.geom_rbound[g]+1.)
                    witness=distance_witness(model,data,hg,g,cap)
                    if witness['distance_m'] is None:
                        unresolved.append((g,witness))
                        continue
                    distance=float(witness['distance_m'])
                    segment=np.array(witness.get('witness',[]))
                    if best is None or distance<best['signed_distance_m']:
                        ob=objects[oid]['body'];rot=data.xmat[ob].reshape(3,3);origin=data.xpos[ob]
                        best=dict(object_id=oid,object_geom=model.geom(g).name or str(g),
                            enabled_for_current_model=tuple(sorted((hg,g))) in permitted,
                            signed_distance_m=distance,
                            distance_semantics=witness['kind'],
                            native_witness_consistent=witness['native_witness_consistent'],
                            closest_hand_point_object_m=(rot.T@(segment[:3]-origin)).tolist() if len(segment)==6 else [],
                            closest_object_point_object_m=(rot.T@(segment[3:]-origin)).tolist() if len(segment)==6 else [])
                if best is not None:nearest.append(best)
                for g,witness in unresolved:
                    if best is None or lower(g)<=best['signed_distance_m']:
                        nearest.append(dict(object_id=oid,object_geom=model.geom(g).name or str(g),
                            enabled_for_current_model=tuple(sorted((hg,g))) in permitted,
                            signed_distance_m=None,distance_semantics='unavailable',
                            native_witness_consistent=False,measurement_issue=witness['reason']))
            if nearest:geometry.append(dict(hand_geom=model.geom(hg).name or str(hg),
                hand_body=model.body(int(model.geom_bodyid[hg])).name,
                native_type=int(model.geom_type[hg]),native_size=model.geom_size[hg].tolist(),
                object_relative={oid:dict(position_m=(data.xmat[o['body']].reshape(3,3).T@(data.geom_xpos[hg]-data.xpos[o['body']])).tolist(),
                    rotation=(data.xmat[o['body']].reshape(3,3).T@data.geom_xmat[hg].reshape(3,3)).tolist()) for oid,o in objects.items()},
                nearest_object_surfaces=nearest))
        sites={}
        for site in range(model.nsite):
            if int(model.site_bodyid[site]) not in hand_bodies[side]:continue
            sites[model.site(site).name or str(site)]={oid:(data.xmat[o['body']].reshape(3,3).T@
                (data.site_xpos[site]-data.xpos[o['body']])).tolist() for oid,o in objects.items()}
        result[side]=dict(site_positions_object_m=sites,collision_geometry=geometry,
            static_scene_geometry=[dict(geom=model.geom(g).name or str(g),
                native_type=int(model.geom_type[g]),native_size=model.geom_size[g].tolist(),
                position_world_m=data.geom_xpos[g].tolist(),rotation_world=data.geom_xmat[g].reshape(3,3).tolist(),
                enabled_hand_geometry=[model.geom(h).name or str(h) for h in hgeoms if tuple(sorted((h,g))) in permitted],
                enabled_objects=[oid for oid,gs in groups.items() if any(tuple(sorted((og,g))) in object_support_permissions[oid] for og in gs)]) for g in supports])
    return dict(hands=result,object_frame='Actual bound component body at the proposed configuration',
        distance_scope='native_collision_shape_geometry_including_inactive_pairs' if geometry_only else 'current_model_enabled_pairs',
        semantics='Native signed collision-shape separation (negative means geometric penetration); enabled_for_current_model reports actual pair permission independently. Inactive upstream pairs can be inspected geometrically without enabling contact. No measured forces, grasp certification, GT or dynamic execution.',
        physics_executed=False,model_modified=False)
