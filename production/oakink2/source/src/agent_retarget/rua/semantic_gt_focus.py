"""Source-authored object roles and same-clock relative-pose measurements, never acceptance policy."""
import numpy as np
from scipy.spatial.transform import Rotation


def role_focus(goal, primary_hint=None):
    # The source author owns role semantics. These hints are deliberately not
    # a numeric weight, fixed cardinality, or a decision about task success.
    entities={r['entity_id']:dict(name=r.get('name'),roles=r.get('roles',[]))
              for r in goal.get('targets',()) if r.get('entity_id')}
    actor=[k for k,v in entities.items() if set(v['roles'])&{'manipulated','tool'}]
    counterpart=[k for k,v in entities.items() if set(v['roles'])&{'target','receiver'}]
    supports=[k for k,v in entities.items() if set(v['roles'])&{'support','fixture'}]
    # A named source support/fixture can be the critical relation even when
    # it is also labelled passive (e.g. lift from a plate). This is a pose
    # question, not an assumption that support was actually maintained.
    inferred=[primary_hint] if primary_hint and not actor else []
    pairs=[]
    pair_basis=[]
    def add(a,b,basis):
        if a and a!=b and (a in entities or a in inferred) and b in entities and [a,b] not in pairs:
            pairs.append([a,b]);pair_basis.append(dict(primary_object_id=a,reference_object_id=b,basis=basis))
    for a in actor or inferred:
        for b in counterpart:add(a,b,'source_named_functional_counterpart' if actor else 'query_object_and_source_named_counterpart')
        for b in supports:add(a,b,'source_named_support_or_fixture' if actor else 'query_object_and_source_named_support')
    for rel in goal.get('reference_relations',()):
        a=rel.get('object_id');reference=str(rel.get('reference','')).casefold()
        for b,v in entities.items():
            name=(v.get('name') or '').casefold()
            if b.casefold() in reference or (name and name in reference):add(a,b,'source_explicit_relative_relation')
    return dict(authored_roles=entities,manipulated_or_tool_candidates=actor,
        functional_target_or_receiver_candidates=counterpart,named_support_or_fixture_candidates=supports,
        query_primary_candidates=inferred,relative_pairs=pairs,relative_pair_basis=pair_basis,
        interpretation='Read overview and the current key node to choose all primary manipulated objects and functional counterparts for this interval; roles may change and objects may have several roles. No fixed count or weights. Optimize the task-critical trajectories, pair relations, functional effects and terminal states; never average static props into evidence of completion. Named supports/fixtures are also relative pose candidates; this does not assert a physically valid transfer. Other objects remain constraints and stability references.')


def relative_pose_summary(times, actual, target, ids, pairs):
    """Same frames, same samples. Relative poses are expressed in counterpart-local axes."""
    t=np.asarray(times,float);a=np.asarray(actual,float);g=np.asarray(target,float);out=[]
    if not len(t):return out
    where={k:i for i,k in enumerate(ids)}
    seen=set()
    for primary,other in pairs:
        if (primary,other) in seen or primary==other:continue
        seen.add((primary,other))
        if primary not in where or other not in where:
            out.append(dict(primary_object_id=primary,reference_object_id=other,status='no_same_clock_pair_gt'))
            continue
        i,j=where[primary],where[other]
        good=np.isfinite(a[:,[i,j]]).all(axis=(1,2)) & np.isfinite(g[:,[i,j]]).all(axis=(1,2))
        good &= (np.linalg.norm(a[:,[i,j],3:],axis=2)>1e-10).all(axis=1) & (np.linalg.norm(g[:,[i,j],3:],axis=2)>1e-10).all(axis=1)
        if not good.any():
            out.append(dict(primary_object_id=primary,reference_object_id=other,status='no_finite_pair_samples'));continue
        ta=t[good];a1,a2=a[good,i],a[good,j];g1,g2=g[good,i],g[good,j]
        q=lambda x:Rotation.from_quat(x[:,[4,5,6,3]])
        ai,gi=q(a2).inv(),q(g2).inv()
        ap=ai.apply(a1[:,:3]-a2[:,:3]);gp=gi.apply(g1[:,:3]-g2[:,:3])
        ar=ai*q(a1);gr=gi*q(g1);rot=(gr*ar.inv()).as_rotvec(degrees=True)
        dp=gp-ap;dist=np.linalg.norm(dp,axis=1);angle=np.linalg.norm(rot,axis=1)
        take=np.unique([0,len(ta)//2,len(ta)-1])
        def rise(x):
            return float(ta[1+np.argmax(np.diff(x))]) if len(x)>1 and np.max(np.diff(x))>0 else None
        out.append(dict(primary_object_id=primary,reference_object_id=other,status='measured',
            samples=len(ta),source_times_s=ta[take].tolist(),position_error_m=dist[take].tolist(),angle_error_deg=angle[take].tolist(),
            target_minus_actual_reference_local_m=dp[take].tolist(),
            rotation_correction_reference_local_deg=rot[take].tolist(),
            terminal_position_error_m=float(dist[-1]),terminal_rotation_error_deg=float(angle[-1]),
            terminal_actual_reference_local_m=ap[-1].tolist(),terminal_target_reference_local_m=gp[-1].tolist(),
            peak_position_error_m=float(dist.max()),peak_position_time_s=float(ta[dist.argmax()]),
            peak_rotation_error_deg=float(angle.max()),peak_rotation_time_s=float(ta[angle.argmax()]),
            largest_position_error_rise_s=rise(dist),largest_angle_error_rise_s=rise(angle),
            last_source_time_s=float(ta[-1])))
    return out
