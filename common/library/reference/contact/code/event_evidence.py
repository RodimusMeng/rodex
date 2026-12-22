"""Current-model event evidence and native prefix invariants; no task constants.
Host owns version/hash claims and file verification. These functions do not run
physics, generate images, interpolate native rotations, or accept references.
"""
import copy
import numpy as np


def _array(value, shape=None):
    a=np.asarray(value,dtype=float)
    if not np.all(np.isfinite(a)) or (shape is not None and a.shape != shape):
        raise ValueError('Invalid finite array or shape')
    return a


def _clock(value):
    t=_array(value)
    if t.ndim != 1 or len(t)<2 or np.any(np.diff(t)<=0):
        raise ValueError('Expected strictly increasing full source clock')
    return t


def _stats(values):
    return dict(minimum=float(np.min(values)),maximum=float(np.max(values)),mean=float(np.mean(values)))


def build_event_evidence(reference_version,input_sha256,physics,clock_s,events,
                         object_com_world,palm_position_world,palm_rotation_world,
                         forces_on_object_by_owner,target_com_in_palm=None,
                         target_origin_world=None,actual_origin_world=None,
                         actual_orientation_xyzw=None,contact_actors=None):
    """Summarize existing replay with its source clock, never a new simulation.
    `events` maps IDs to requested sample times; their min/max define intervals.
    Forces map distinct owners (acting_hand/other_hand/environment/...) to Nx3.
    Quaternions are exposed as measurements, never differentiated as scalars.
    Missing optional measurements remain None. No universal success threshold.
    """
    t=_clock(clock_s);N=len(t)
    if not reference_version or not input_sha256:raise ValueError('Missing current binding')
    g=_array(physics['gravity_m_s2'],(3,));gn=np.linalg.norm(g)
    if gn<=0:raise ValueError('Gravity direction required for load projection')
    up=-g/gn;com=_array(object_com_world,(N,3));p=_array(palm_position_world,(N,3));R=_array(palm_rotation_world,(N,3,3))
    if not np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(R),1,atol=1e-7):raise ValueError('Invalid palm frame')
    rel=np.einsum('nji,nj->ni',R,com-p)
    forces={k:_array(v,(N,3))@up for k,v in forces_on_object_by_owner.items()}
    target=None if target_com_in_palm is None else _array(target_com_in_palm,(N,3))
    origin=None if actual_origin_world is None else _array(actual_origin_world,(N,3))
    torigin=None if target_origin_world is None else _array(target_origin_world,(N,3))
    quat=None if actual_orientation_xyzw is None else _array(actual_orientation_xyzw,(N,4))
    if quat is not None and not np.allclose(np.linalg.norm(quat,axis=1),1,atol=1e-6):raise ValueError('Orientation must be normalized xyzw')
    if contact_actors is not None and len(contact_actors)!=N:raise ValueError('Actor clock mismatch')
    rows={}
    for event,requested in events.items():
        ts=_array(requested)
        if ts.ndim!=1 or not len(ts) or ts.min()<t[0] or ts.max()>t[-1]:raise ValueError('Event outside replay clock')
        ix=np.flatnonzero((t>=ts.min())&(t<=ts.max()))
        if not len(ix):raise ValueError('No actual samples in event')
        samples=[]
        for at in ts:
            i=int(np.argmin(abs(t-at)))
            samples.append(dict(requested_time_s=float(at),actual_source_time_s=float(t[i]),clock_delta_s=float(t[i]-at),object_com_world_m=com[i].tolist(),com_in_palm_m=rel[i].tolist(),object_rise_from_initial_m=float((com[i]-com[0])@up),force_up_by_owner_N={k:float(v[i]) for k,v in forces.items()},current_target_relative_error_m=None if target is None else float(np.linalg.norm(rel[i]-target[i])),actual_origin_world_m=None if origin is None else origin[i].tolist(),target_origin_world_m=None if torigin is None else torigin[i].tolist(),actual_orientation_xyzw=None if quat is None else quat[i].tolist(),contact_actors=None if contact_actors is None else copy.deepcopy(contact_actors[i])))
        rows[event]=dict(interval_s=[float(t[ix[0]]),float(t[ix[-1]])],sample_count=int(len(ix)),object_rise_m=float((com[ix[-1]]-com[ix[0]])@up),force_up_by_owner_N={k:_stats(v[ix]) for k,v in forces.items()},maximum_current_relative_error_m=None if target is None else float(np.linalg.norm(rel[ix]-target[ix],axis=1).max()),instants=samples)
    return dict(schema='current-event-evidence-v1',reference_version=str(reference_version),input_sha256=dict(input_sha256),physics=copy.deepcopy(physics),events=rows,accepted=False,scope='Existing replay measurements; sampled instants and intervals do not establish force closure')


def select_event_evidence(cache,event_id,current_version,verified_input_sha256):
    """`verified_input_sha256` MUST be freshly computed by host, not the student.
    Exact key/value equality rejects missing or stale model/reference/replay.
    """
    if cache.get('schema')!='current-event-evidence-v1':raise ValueError('Unknown event cache schema')
    if cache.get('reference_version')!=current_version:raise ValueError('Stale reference version')
    if not cache.get('input_sha256') or cache['input_sha256']!=verified_input_sha256:raise ValueError('Stale or incomplete input receipt')
    if event_id not in cache.get('events',{}):raise ValueError('Event absent: compute current evidence, do not page unrelated history')
    return dict(reference_version=current_version,event_id=event_id,input_sha256=dict(verified_input_sha256),physics=copy.deepcopy(cache['physics']),event=copy.deepcopy(cache['events'][event_id]),accepted=False)


def audit_prefix_transition(clock_s,before_qpos,before_qvel,after_qpos,after_qvel,
                            prefix_end_s,fixed_qpos_indices,fixed_qvel_indices,
                            scalar_qpos_indices):
    """Audit full native arrays. Native quaternions are NOT scalar coordinates.
    Use existing native boundary proposal and mj_differentiatePos upstream.
    Fixed lists include passive bodies and preserved fingers as required by plan.
    Exact endpoint/suffix equality is an invariant, not a physical quality score.
    """
    t=_clock(clock_s);a=_array(before_qpos);av=_array(before_qvel);b=_array(after_qpos,a.shape);bv=_array(after_qvel,av.shape)
    if a.ndim!=2 or av.ndim!=2 or len(a)!=len(t) or len(av)!=len(t):raise ValueError('Native clock mismatch')
    if not t[0]<prefix_end_s<t[-1]:raise ValueError('Prefix must leave an unchanged suffix')
    fixedq=np.asarray(fixed_qpos_indices,dtype=int);fixedv=np.asarray(fixed_qvel_indices,dtype=int);scalar=np.asarray(scalar_qpos_indices,dtype=int)
    for x,width in [(fixedq,a.shape[1]),(fixedv,av.shape[1]),(scalar,a.shape[1])]:
        if x.ndim!=1 or len(set(x.tolist()))!=len(x) or np.any(x<0) or np.any(x>=width):raise ValueError('Invalid channel mask')
    suffix=t>=prefix_end_s
    checks=dict(initial_qpos_exact=np.array_equal(a[0],b[0]),initial_qvel_exact=np.array_equal(av[0],bv[0]),suffix_qpos_exact=np.array_equal(a[suffix],b[suffix]),suffix_qvel_exact=np.array_equal(av[suffix],bv[suffix]),fixed_qpos_exact=np.array_equal(a[:,fixedq],b[:,fixedq]),fixed_qvel_exact=np.array_equal(av[:,fixedv],bv[:,fixedv]))
    def peak(values,indices):
        if not len(indices):return None
        rate=np.abs(np.diff(values[:,indices],axis=0)/np.diff(t)[:,None]);i,j=np.unravel_index(int(rate.argmax()),rate.shape)
        return dict(channel=int(indices[j]),interval_s=[float(t[i]),float(t[i+1])],maximum_absolute_rate=float(rate[i,j]))
    changed=np.flatnonzero(np.any(a!=b,axis=1)|np.any(av!=bv,axis=1))
    return dict(invariants=checks,preserved=all(checks.values()),changed_time_range_s=None if not len(changed) else [float(t[changed[0]]),float(t[changed[-1]])],scalar_qpos_rate_before=peak(a,scalar),scalar_qpos_rate_after=peak(b,scalar),qvel_rate_before=peak(av,np.arange(av.shape[1])),qvel_rate_after=peak(bv,np.arange(av.shape[1])),accepted=False,scope='Array invariants and localized derivative evidence; full clearance, native quaternion motion, commands, replay and normal acceptance still required')
