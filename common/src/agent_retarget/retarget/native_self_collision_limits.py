"""Operator-only native rigid collision scope; no physical model mutation.

Filter semantics: MuJoCo 3.7.0 engine_collision_driver.c, filterBodyPair,
mj_collision predefined-pair merge/exclusions, and mj_collideGeoms.
https://github.com/google-deepmind/mujoco/blob/3.7.0/src/engine/engine_collision_driver.c
Sleep is deliberately not a permanent pair exclusion: a candidate moves bodies.
Custom contact callbacks require a separate audit and are rejected here.
"""
import numpy as np


def native_rigid_pairs(model, candidates):
    """Keep native-permitted potential pairs, including explicit overrides.

    This is geometry permission, not a contact/force measurement. Explicit
    pairs bypass body exclusion, weld/parent and bitmask filters in MuJoCo.
    The world-parent exception and disable/filterparent flag are preserved.
    """
    import mujoco
    if mujoco.get_mjcb_contactfilter() is not None:
        raise ValueError('Custom native contact filter needs an explicit audit')
    disabled=int(model.opt.disableflags)
    if disabled & (int(mujoco.mjtDisableBit.mjDSBL_CONTACT)|int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)):
        return []
    explicit={tuple(sorted((int(a),int(b)))) for a,b in zip(model.pair_geom1,model.pair_geom2)}
    excluded=set(map(int,model.exclude_signature))
    filterparent=not bool(disabled & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    result=set()
    for raw_a,raw_b in candidates:
        a,b=sorted((int(raw_a),int(raw_b)))
        if not 0<=a<model.ngeom or not 0<=b<model.ngeom:raise ValueError('Unknown geom id')
        if a==b:continue
        # Native collision function table has no plane/heightfield-only pair.
        if int(model.geom_type[a])<2 and int(model.geom_type[b])<2:continue
        if (a,b) in explicit:
            result.add((a,b));continue
        ba,bb=int(model.geom_bodyid[a]),int(model.geom_bodyid[b])
        lo,hi=sorted((ba,bb))
        if (lo<<16)+hi in excluded:continue
        wa,wb=int(model.body_weldid[ba]),int(model.body_weldid[bb])
        if wa==wb:continue
        pa=int(model.body_weldid[int(model.body_parentid[wa])])
        pb=int(model.body_weldid[int(model.body_parentid[wb])])
        if filterparent and wa!=0 and wb!=0 and (wa==pb or wb==pa):continue
        if not ((int(model.geom_contype[a])&int(model.geom_conaffinity[b])) or
                (int(model.geom_contype[b])&int(model.geom_conaffinity[a]))):continue
        result.add((a,b))
    return sorted(result)


def movable_geoms(model, active_joints):
    """Exact ancestry scope; fixed left-hand pairs cannot make right IK fail."""
    joints=[model.joint(j).id if isinstance(j,str) else int(j) for j in active_joints]
    if not joints or len(set(joints))!=len(joints):raise ValueError('Distinct active joints required')
    actuated=set(map(int,model.actuator_trnid[:,0]))
    if not set(joints)<=actuated:raise ValueError('Only original actuated joints may move')
    bodies=set(int(model.jnt_bodyid[j]) for j in joints);result=set()
    for g in range(model.ngeom):
        body=int(model.geom_bodyid[g])
        while body:
            if body in bodies:result.add(g);break
            body=int(model.body_parentid[body])
    return result


def collision_limits(model, object_joint_names=None, *, active_joints=None,
                     restore_penetration=False, base_factory=None):
    """Extend the unchanged host limits with actual permitted hand-hand pairs.

    `restore_penetration=True` asks the existing host's signed-distance
    restoration constraint to drive out penetration; False only avoids making
    it deeper. Keep original gain, clearance, dt conversion and object freeze.
    Scope to pairs with at least one geom affected by the explicit joint mask.
    """
    if active_joints is None:raise ValueError('Explicit active_joints required')
    if base_factory is None:
        from agent_retarget.retarget.kinematic import collision_limits as base_factory
    limits=base_factory(model,object_joint_names,restore_penetration=restore_penetration)
    candidates=[limit for limit in limits if hasattr(limit,'complete_pairs')]
    if len(candidates)!=1:raise ValueError('Expected one audited displacement collision limit')
    limit=candidates[0]
    hands=[g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('collision_hand_')]
    self_pairs=[(a,b) for n,a in enumerate(hands) for b in hands[n+1:]]
    allowed=native_rigid_pairs(model,list(limit.complete_pairs)+self_pairs)
    moving=movable_geoms(model,active_joints)
    scoped=[(a,b) for a,b in allowed if a in moving or b in moving]
    limit.complete_pairs=np.asarray(scoped,dtype=np.int64).reshape(-1,2)
    limit.geom_id_pairs=list(scoped);limit.max_num_contacts=len(scoped)
    limit.operator_collision_scope=dict(
        permitted_pairs=len(allowed),active_pairs=len(scoped),
        active_self_pairs=sum(a in hands and b in hands for a,b in scoped),
        frozen_only_pairs_excluded=len(allowed)-len(scoped),
        active_joint_names=[model.joint(j).name if not isinstance(j,str) else j for j in active_joints],
        restore_penetration=bool(restore_penetration),physical_model_changed=False,
        minimum_distance_m=float(limit.minimum_distance_from_collisions),
        meaning='IK scope and restoration only; original dynamics and acceptance unchanged')
    return limits
