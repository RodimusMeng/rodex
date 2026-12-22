"""Actual source/compiled-model paired functional-geometry observations.

Do not infer a mating interface from an asset's label. A declared native
mechanism identifies its physical pair. Original GT pose queries, existing
measured actual state and engineering-fixture measurements have different
authority and must never be merged into a claimed manipulation replay.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from agent_retarget.common import digest,dump

SCHEMA='dex-pair-mating-evidence-v1'


def _bind(path):
    path=Path(path).resolve(strict=True);return dict(path=str(path),sha256=digest(path))


def _record_pairs(model,bindings):
    from agent_retarget.scene_init.mechanisms import model_mechanisms
    by_id={str(row['object_id']):row for row in bindings}
    pairs=[]
    for row in model_mechanisms(model):
        mechanism=row.get('mechanism',{})
        par=mechanism.get('parent_component_id');child=mechanism.get('child_component_id')
        if not par or not child:continue
        if par==child or par not in by_id or child not in by_id:
            raise ValueError('Installed passive mechanism has invalid paired source component identities')
        p,c=by_id[par],by_id[child]
        ids=[int(model.body(x['body_name']).id) for x in (p,c)]
        if ids!=[int(p['body_id']),int(c['body_id'])]:raise ValueError('Mating body binding differs from compiled model')
        prefix=row['prefix'];free=mechanism.get('free_joints',{})
        resolved={}
        for oid in (par,child):
            if oid in free:
                joint=model.joint(prefix+free[oid]).id
                if int(model.jnt_bodyid[joint])!=int(by_id[oid]['body_id']):
                    raise ValueError('Mating free joint belongs to another body')
                resolved[oid]=int(model.jnt_qposadr[joint])
        pair_id=hashlib.sha256(json.dumps([par,child,ids,prefix],separators=(',',':')).encode()).hexdigest()[:24]
        pairs.append(dict(pair_id=pair_id,parent_component_id=par,child_component_id=child,
            parent_body=p['body_name'],child_body=c['body_name'],body_ids=ids,prefix=prefix,
            mechanism=mechanism,free_qpos_addresses=resolved,
            source_body_frames=[p.get('body_from_source_m'),c.get('body_from_source_m')]))
    return pairs


def operation_pairs(operation,source,model,bindings):
    """Map directly interacting tracked components to their native body and source interval."""
    import mujoco
    if operation is None:
        return []
    by_id = {str(row['object_id']):row for row in bindings}
    phases = {p['id']:p for p in operation.overview()['phases']}
    setup = operation.card.get('scene_setup') or {}
    groups = {}
    for row in [*setup.get('relations',[]), *setup.get('attachment_sites',[])]:
        a,b = row['reference'],row['subject']
        if a == b or not {a,b} <= set(source.meshes) or not {a,b} <= by_id.keys():
            continue
        item = groups.setdefault((a,b),dict(relations=[],frames={0}))
        item['relations'].append(row)
        witness = row.get('requirement', {})
        if witness.get('authority') in ('observed', 'inferred'):
            item['frames'].update(f for f in witness.get('frames', ())
                                  if type(f) is int and 0 <= f < len(operation.clock))
        for phase in row.get('phase_ids',[]):
            lo,hi = phases[phase]['frame_range']
            item['frames'].update((lo,(lo+hi)//2,hi))
    pairs = []
    for (a,b), item in groups.items():
        bodies = [int(model.body(by_id[k]['body_name']).id) for k in (a,b)]
        free = {}
        for uid,body in zip((a,b),bodies):
            if model.body_jntnum[body] == 1:
                joint=int(model.body_jntadr[body])
                if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                    free[uid] = int(model.jnt_qposadr[joint])
        pairs.append(dict(pair_id='source-'+hashlib.sha256(json.dumps([a,b]).encode()).hexdigest()[:24],
            parent_component_id=a,child_component_id=b,parent_body=by_id[a]['body_name'],
            child_body=by_id[b]['body_name'],body_ids=bodies,prefix='',free_qpos_addresses=free,
            mechanism={'kind':'source_relation'},relations=item['relations'],
            source_body_frames=[by_id[k].get('body_from_source_m') for k in (a,b)],
            node_samples=[(i,float(operation.clock[i])) for i in sorted(item['frames'])]))
    return pairs


def _strict_initial_mating_pair(pair):
    """Use precision at reset for installed mechanisms and explicit source reset relations."""
    if pair['mechanism']['kind'] != 'source_relation':
        return True
    return any(
        witness.get('authority') in ('observed', 'inferred') and 0 in witness.get('frames', ())
        for relation in pair['relations'] for witness in (relation.get('requirement', {}),)
    )


def _pair_relative_frame(relative,pair,*,to_native):
    mapping=pair.get('source_body_frames',(None,None))
    if all(frame is None for frame in mapping):
        return relative
    parent,child=[np.eye(4) if frame is None else np.asarray(frame) for frame in mapping]
    if to_native:
        return parent@relative@np.linalg.inv(child)
    return np.linalg.inv(parent)@relative@child


def _stats(model,data,pair,*,actual_state):
    import mujoco as mj
    a,b=pair['body_ids'];axis=np.asarray(pair['mechanism'].get('axis_parent',[0,0,1]),float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<=0.:
        raise ValueError('Installed mating axis is invalid')
    axis/=np.linalg.norm(axis)
    R=data.xmat[a].reshape(3,3);world_axis=R@axis
    rel=np.eye(4);rel[:3,:3]=R.T@data.xmat[b].reshape(3,3);rel[:3,3]=R.T@(data.xpos[b]-data.xpos[a])
    gaps=[];witness=None;actual_count=0;force_world=np.zeros(3);f=np.zeros(6)
    gravity=np.asarray(model.opt.gravity,float);up=-gravity/max(1e-12,np.linalg.norm(gravity))
    for i,c in enumerate(data.contact):
        g1,g2=map(int,c.geom)
        if {int(model.geom_bodyid[g1]),int(model.geom_bodyid[g2])}!={a,b}:continue
        gap = float(c.dist)
        if witness is None or gap < witness['signed_gap_m']:
            witness = dict(signed_gap_m=gap, point_world_m=c.pos.tolist(),
                           normal_geom1_to_geom2_world=c.frame[:3].tolist(),
                           geom_ids=[g1,g2], geom_names=[model.geom(g).name for g in (g1,g2)])
        gaps.append(gap)
        if actual_state and c.efc_address>=0:
            mj.mj_contactForce(model,data,i,f);sign=1. if int(model.geom_bodyid[g2])==b else -1.
            force_world += sign*(c.frame.reshape(3,3).T@f[:3]);actual_count+=1
    source_rel=_pair_relative_frame(rel,pair,to_native=False)
    row=dict(relative_transform=source_rel.tolist(),pair_contact_count=len(gaps),minimum_pair_gap_m=min(gaps,default=None),
        pair_body_collider_counts=[int(np.count_nonzero((model.geom_bodyid==body)&((model.geom_contype!=0)|(model.geom_conaffinity!=0)))) for body in (a,b)])
    if source_rel is not rel:
        row['native_body_relative_transform']=rel.tolist()
        row['relative_transform_basis']='released source component frames'
    row['closest_reported_contact'] = witness
    if actual_state:
        if 'axis_parent' in pair['mechanism']:
            row['actual_child_pair_axial_force_N'] = float(force_world@world_axis)
        row.update(actual_solver_contact_count=actual_count,actual_child_pair_force_world_N=force_world.tolist(),
            actual_child_pair_upward_force_N=float(force_world@up),child_weight_N=float(model.body_subtreemass[b]*np.linalg.norm(gravity)),
            equality_active={name:bool(data.eq_active[model.equality(pair['prefix']+name).id])
                for name in pair['mechanism'].get('release_equalities',[])})
    else:
        row['force_authority']='No force measurement for hypothetical GT/declared poses; collision distance only'
    return row


def _source_motion(source,pair):
    from agent_retarget.scene_init.pipeline import transform_source
    clock,world=transform_source(source.motion)
    ids=list(map(str,source.motion['object_ids']))
    if pair['parent_component_id'] not in ids or pair['child_component_id'] not in ids:
        raise ValueError('Functional pair lacks two bound original GT component tracks')
    pi=ids.index(pair['parent_component_id']);ci=ids.index(pair['child_component_id'])
    return np.asarray(clock),np.linalg.inv(world[:,pi])@world[:,ci]


def _motion_summary(clock,rel,mechanism,*,compiled_rel=None):
    if mechanism.get('kind') == 'source_relation':
        displacement = rel[:,:3,3] - rel[0,:3,3]
        angles = Rotation.from_matrix(rel[:,:3,:3] @ rel[0,:3,:3].T).magnitude()
        selected = sorted(set(np.linspace(0,len(clock)-1,5).round().astype(int)))
        samples = [dict(source_motion_index=int(i),source_time_s=float(clock[i]),relative_transform=rel[i].tolist(),
                        displacement_in_parent_m=displacement[i].tolist(),rotation_from_start_rad=float(angles[i]))
                   for i in selected]
        return dict(source_duration_s=float(clock[-1]-clock[0]),samples=samples,
                    scope='Source motion relative to the reference body'),samples
    axis=np.asarray(mechanism.get('axis_parent',[0,0,1]),float);axis/=np.linalg.norm(axis)
    # Integrate observed rotation increments about declared axis. Never
    # calculate a source turning angle from the assumed pitch or future lift.
    axis_basis=rel if compiled_rel is None else compiled_rel
    increments=Rotation.from_matrix(axis_basis[1:,:3,:3]@axis_basis[:-1,:3,:3].transpose(0,2,1)).as_rotvec()
    turn=np.r_[0.,np.cumsum(increments@axis)]
    displacement=axis_basis[:,:3,3]-axis_basis[0,:3,3]
    lift=displacement@axis
    gap=np.linalg.norm(displacement-lift[:,None]*axis,axis=1)
    release=abs(float(mechanism.get('release_travel_m') or 0.))
    crossing=np.flatnonzero(lift>=release) if release>0 else np.empty(0,dtype=int)
    first=int(crossing[0]) if len(crossing) else len(clock)-1
    # Bounded actual motion samples: exact first/last, three time landmarks,
    # peak relative turn before the declared separation distance, and its
    # nearest source sample. No all-pairs long-flow costs.
    sel={0,len(clock)-1,*[int(round((len(clock)-1)*x)) for x in (.25,.50,.75)],
         first,int(np.argmax(abs(turn[:first+1])))}
    if first>0:sel.add(first-1)
    samples=[dict(source_motion_index=i,source_time_s=float(clock[i]),observed_turn_from_source_start_rad=float(turn[i]),
        observed_axis_displacement_m=float(lift[i]),observed_transverse_displacement_m=float(gap[i]),relative_transform=rel[i].tolist()) for i in sorted(sel)]
    return dict(source_duration_s=float(clock[-1]-clock[0]),max_observed_turn_before_declared_axis_distance_rad=float(np.max(abs(turn[:first+1]))),
        declared_distance_first_observed_crossing_time_s=float(clock[first]) if len(crossing) else None,
        samples=samples,scope='Observed source relative geometry; declared mechanism is a hypothesis, not GT thread pitch'),samples


def _set_relative_pose(data,pair,relative):
    par,child=pair['parent_component_id'],pair['child_component_id']
    free=pair['free_qpos_addresses']
    target = np.asarray(relative,float)
    a_id,b_id = pair['body_ids']
    if child in free:
        b = free[child]
        R = data.xmat[a_id].reshape(3,3)
        pos = data.xpos[a_id].copy()
    elif par in free:
        b = free[par]
        target = np.linalg.inv(target)
        R = data.xmat[b_id].reshape(3,3)
        pos = data.xpos[b_id].copy()
    else:
        raise ValueError('No independently free component in the installed pair')
    data.qpos[b:b+3]=pos+R@target[:3,3]
    data.qpos[b+3:b+7]=Rotation.from_matrix(R@target[:3,:3]).as_quat()[[3,0,1,2]]


def _geometry_query(model,initial_state,pair,relative,*,source_frame=False):
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state
    data=restore_integration_state(model,initial_state)
    if source_frame:
        relative=_pair_relative_frame(relative,pair,to_native=True)
    _set_relative_pose(data,pair,relative);data.qvel[:]=0.
    # Position pipeline computes actual mesh contacts with no integration or
    # production state change; the current equality is not a geometry shortcut.
    mj.mj_fwdPosition(model,data)
    return _stats(model,data,pair,actual_state=False)


def _mating_operation(pair, clock, relative, initial):
    """Identify approach and removal from source poses at the semantic nodes.

    The installed zero is a datum, not a claim that a contact is load-bearing.
    The release travel supplies a length scale and a hysteresis band. Pose
    and engagement in the band are left undecided.
    """
    mechanism = pair['mechanism']
    if mechanism.get('kind') != 'detachable_connection':
        return None
    travel = float(mechanism['release_travel_m'])
    if not np.isfinite(travel) or travel <= 0:
        raise ValueError('Invalid mating travel in the compiled mechanism')
    zero = np.asarray(mechanism['zero_relative_transform'])[:3,3]
    distance = np.linalg.norm(relative[:,:3,3] - zero, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError('Non-finite source trajectory for a mating pair')
    engaged = any(initial['equality_active'].values())
    previous = 'near' if engaged else None
    transitions = []
    # Use the native source clock, including excursions between annotated nodes.
    for i, value in enumerate(distance):
        state = 'near' if value <= travel else 'far' if value >= 2*travel else None
        if state is None:
            continue
        if previous and state != previous:
            transitions.append(dict(action='seat' if state == 'near' else 'remove',
                                    source_motion_index=i, source_time_s=float(clock[i])))
        previous = state
    # GT and compiled initialization can disagree. Preserve the contradiction
    # for the reviewer instead of inventing a removal on the very first frame.
    initial_conflict = bool(engaged and distance[0] >= 2*travel)
    if initial_conflict and transitions and transitions[0]['source_motion_index'] == 0:
        transitions.pop(0)
    persistent = ('seated' if np.all(distance <= travel) else
                  'separate' if not engaged and np.all(distance >= 2*travel) else None)
    return dict(transitions=transitions, maintained_datum_relation=persistent, source_starts_engaged=engaged,
                initial_datum_conflict=initial_conflict,
                distance_to_seated_datum_start_m=float(distance[0]),
                distance_to_seated_datum_end_m=float(distance[-1]), release_travel_m=travel,
                source_relations=[dict(id=r.get('id'), kind=r.get('kind'), phase_ids=r.get('phase_ids',[]),
                                       requirement=r.get('requirement')) for r in pair.get('relations',[])])


def _declared_sweep(model,state,pair,initial_stats):
    m=pair['mechanism']
    if m.get('kind')!='detachable_connection' or not all(x in pair['free_qpos_addresses'] for x in (pair['parent_component_id'],pair['child_component_id'])):
        return dict(status='unknown',reason='No explicit two-free-component passive mating path provider')
    zero=np.asarray(m['zero_relative_transform']);axis=np.asarray(m['axis_parent'],float);pivot=np.asarray(m['pivot_parent_m'],float)
    axis/=np.linalg.norm(axis);travel=float(m['release_travel_m']);pitch=m.get('pitch_m')
    if not np.isfinite(travel) or travel<=0:raise ValueError('Invalid declared passive release travel')
    if m.get('connection')=='screw' and (not pitch or not np.isfinite(pitch)):
        return dict(status='unknown',reason='No signed declared screw pitch')
    if m.get('connection') not in ('screw','press_fit','guide'):
        return dict(status='unknown',reason='Unknown passive connection path')
    closed = zero
    start = 0.
    basis = 'declared_zero'
    if m['connection'] == 'press_fit' and any(initial_stats['equality_active'].values()):
        closed_native = np.asarray(initial_stats.get('native_body_relative_transform',initial_stats['relative_transform']))
        lift = float((closed_native[:3,3]-zero[:3,3])@axis)
        if np.isfinite(lift) and lift < travel:
            closed, start, basis = closed_native, lift, 'installed_engaged_source_initialization'
    rows=[]
    for fraction in (0.,.25,.5,.75,1.,1.10):
        lift=start+(travel-start)*fraction
        angle=lift/(float(pitch)/(2*np.pi)) if m['connection']=='screw' else 0.
        rotate=Rotation.from_rotvec(axis*angle).as_matrix();T=closed.copy()
        T[:3,:3]=rotate@closed[:3,:3]
        T[:3,3]=pivot+rotate@(closed[:3,3]-pivot)+axis*(lift-start)
        rows.append(dict(declared_angle_rad=angle,declared_axis_travel_m=lift,geometry=_geometry_query(model,state,pair,T)))
    return dict(status='measured',samples=rows,start_basis=basis,start_lift_m=start,
                scope='Actual colliders on the passive path; geometry query without force or dynamic release')



def _settled_press_fit_clearance(model, episode, pair, states, raw, bound):
    """Verify geometric extraction from the delivered gravity-settled press fit."""
    installed = states['episode_initial_state']
    samples = raw.get('samples', ())
    if (bound is None or pair['mechanism'].get('connection') != 'press_fit' or not samples
            or not any(installed['equality_active'].values())
            or not all(installed['pair_body_collider_counts'])):
        return raw, None
    def interferes(row):
        gap=row['geometry']['minimum_pair_gap_m']
        return gap is not None and gap < -bound
    # The initial raw contact is diagnostic precedent only when every moving
    # sample is clear and the actual settled starting configuration also works.
    if not interferes(samples[0]) or any(interferes(row) for row in samples[1:]):
        return raw, None
    actual=_declared_sweep(model,episode,pair,installed)
    actual_samples=actual.get('samples', ())
    if not actual_samples or any(interferes(row) for row in actual_samples):
        return raw, None
    actual['start_basis']='gravity_settled_episode_initial_state'
    return actual, raw

def audit(source,prepared,profile,output,operation=None):
    """Read-only actual pair audit, independent of individual mesh fidelity."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state
    prepared=Path(prepared).resolve();output=Path(output)
    inputs={name:_bind(prepared/name) for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json')}
    source_motion=_bind(source.motion_path);model=mj.MjModel.from_binary_path(str(prepared/'model.mjb'))
    bindings=json.loads((prepared/'BINDINGS.json').read_bytes());pairs=_record_pairs(model,bindings)
    declared = {frozenset((p['parent_component_id'],p['child_component_id'])):p for p in pairs}
    for p in operation_pairs(operation,source,model,bindings):
        installed = declared.get(frozenset((p['parent_component_id'],p['child_component_id'])))
        if installed is not None:
            installed['node_samples'] = sorted(set(installed.get('node_samples',[])) | set(p['node_samples']))
            installed.setdefault('relations',[]).extend(p['relations'])
        else:
            pairs.append(p)
    profile_bound=(profile or {}).get('maximum_surface_error_m')
    if profile_bound is not None and (not np.isfinite(profile_bound) or profile_bound<=0.):raise ValueError('Actual source geometry profile requires a positive finite bound')
    # The bound belongs to source surface fidelity, not ordinary dynamic
    # penetration. Only a pre-settling geometric counterexample can block.
    threshold=2*float(profile_bound) if profile_bound is not None else None
    authority = ('estimated source trajectory' if getattr(source,'record',{}).get('estimated_only') else 'provided source trajectory')
    report=dict(schema=SCHEMA,source_id=source.original_source_id,source_motion=source_motion,source_motion_authority=authority,inputs=inputs,
        source_semantic_clock_unchanged=True,profile_surface_bound_m=profile_bound,
        source_start_pair_counterexample_bound_m=threshold,physics_steps=0,pairs=[],geometry_counterexamples=[],
        scope='Actual installed pair geometry + original GT pose query + actual frozen initialization. Distinct from independent full manipulation replay.')
    with np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as z:
        initial=z['source_initial_state'].copy()
        episode=z['episode_initial_state'].copy()
        for pair in pairs:
            states={name:_stats(model,restore_integration_state(model,z[name]),pair,actual_state=True)
                      for name in ('source_initial_state','settled_state','episode_initial_state')}
            clock,rel=_source_motion(source,pair)
            summary,samples=_motion_summary(clock,rel,pair['mechanism'],
                compiled_rel=_pair_relative_frame(rel,pair,to_native=True))
            registration = None
            correction = None
            reg = prepared/'MATING_INITIALIZATION.json'
            if reg.is_file():
                record=json.loads(reg.read_bytes())
                selected=record.get('selection',{})
                if (selected.get('parent_component_id'),selected.get('child_component_id')) == (pair['parent_component_id'],pair['child_component_id']):
                    if (record['compiled_model_sha256'] != inputs['model.mjb']['sha256'] or
                            record['source_motion_sha256'] != source_motion['sha256'] or record['original_gt_unchanged'] is not True):
                        raise ValueError('Installed mating hypothesis references another model or source')
                    registration = _bind(reg)
                    correction = np.linalg.inv(rel[0]) @ np.asarray(states['source_initial_state']['relative_transform'])
            registered_rel=rel if correction is None else rel@correction
            operation_path=_mating_operation(pair,clock,_pair_relative_frame(registered_rel,pair,to_native=True),
                states['source_initial_state'])
            if operation_path is not None:
                operation_path['pose_basis'] = 'constant child-local registration' if registration else 'source poses'
            actions = {step['action'] for step in operation_path['transitions']} if operation_path else set()
            for step in operation_path['transitions'] if operation_path else []:
                i = step['source_motion_index']
                for j in (max(i-1,0),i,min(i+1,len(clock)-1)):
                    if not any(row['source_motion_index'] == j for row in samples):
                        samples.append(dict(source_motion_index=j,source_time_s=float(clock[j]),relative_transform=rel[j].tolist()))
            for frame,t in pair.get('node_samples',[]):
                hi = min(int(np.searchsorted(clock,t)),len(clock)-1)
                i = min((max(hi-1,0),hi),key=lambda j:abs(float(clock[j])-t))
                row = next((r for r in samples if r['source_motion_index']==i),None)
                if row is None:
                    row = dict(source_motion_index=i,source_time_s=float(clock[i]),relative_transform=rel[i].tolist())
                    samples.append(row)
                row.setdefault('source_frames',[]).append(frame)
            samples.sort(key=lambda r:r['source_motion_index'])
            if profile_bound is not None:
                from .source_pair_material import solids, measure
                originals = solids(source,pair)
                for sample in samples:
                    sample['released_meshes_at_source_pose'] = measure(originals,np.asarray(sample['relative_transform']),profile_bound)
            if pair['free_qpos_addresses']:
                for sample in samples:
                    sample['actual_compiled_collision_at_source_GT_pose']=_geometry_query(
                        model,initial,pair,np.asarray(sample['relative_transform']),source_frame=True)
            else:
                summary['static_geometry_query_status']='unknown; component transform is not independently free'
            declared = (_declared_sweep(model,initial,pair,states['source_initial_state']) if 'remove' in actions else
                        dict(status='not_applicable',reason='No removal in the observed source operation'))
            declared, raw_declared = _settled_press_fit_clearance(model, episode, pair, states, declared, threshold)
            mesh_inputs={oid:_bind(source.meshes[oid]) for oid in (pair['parent_component_id'],pair['child_component_id'])}
            row=dict(**pair,source_component_meshes=mesh_inputs,actual_initialization=states,
                     original_GT_relative_motion=summary,operation_path=operation_path,declared_mating_clearance=declared)
            if raw_declared is not None:
                row['unsettled_declared_mating_clearance']=raw_declared
            # Source GT poses and corrected physical assembly must be separate.
            if registration:
                row['verified_current_assembly_registration'] = registration
            actual_start=states['source_initial_state']['minimum_pair_gap_m']
            if threshold is not None and actual_start is not None and actual_start < -threshold:
                if not _strict_initial_mating_pair(pair):
                    # The ordinary reset intersection and stability checks still apply.
                    # Keep the raw gap for diagnosis and inspect the signed functional nodes.
                    row['initial_non_mating_overlap'] = dict(
                        depth_m=-actual_start, reference_m=threshold,
                        source_relation_frames=sorted({f for relation in pair['relations']
                            for f in relation.get('requirement', {}).get('frames', ())}))
                else:
                    report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],parent_component_id=pair['parent_component_id'],
                        child_component_id=pair['child_component_id'],model_bodies=[pair['parent_body'],pair['child_body']],
                        source_frame_index=0,actual_source_initial_minimum_pair_gap_m=actual_start,
                        closest_reported_contact=states['source_initial_state']['closest_reported_contact'],
                        material_resolution_bound_m=threshold,
                        explanation='Actual compiled paired collision at physical source initialization exceeds the sum of the two source-surface bounds. Individual mesh fidelity is not proof the assembled pair fits.',
                        required_change='Diagnose the actual paired functional interface, source registration, units and initial support; retain original GT as evaluation. Verify real installed geometry before any manipulation.'))
            if operation_path and ((not actions and not operation_path['maintained_datum_relation']) or
                                   operation_path['initial_datum_conflict'] or
                                   not min(states['source_initial_state']['pair_body_collider_counts'])):
                report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],
                    parent_component_id=pair['parent_component_id'],child_component_id=pair['child_component_id'],
                    model_bodies=[pair['parent_body'],pair['child_body']],assessment='uncertain',
                    explanation='The mating direction or active geometry could not be verified from the installed pair and the source motion.',
                    required_change='Check the source nodes, installed datum, enabled colliders, and initial engagement of this pair.'))
            if 'remove' in actions:
                samples_on_path = declared.get('samples', [])
                obstructed = [s for s in samples_on_path if threshold is not None and
                              s['geometry']['minimum_pair_gap_m'] is not None and
                              s['geometry']['minimum_pair_gap_m'] < -threshold]
                if obstructed or not samples_on_path or min(states['source_initial_state']['pair_body_collider_counts']) == 0:
                    worst = min(obstructed, key=lambda s:s['geometry']['minimum_pair_gap_m']) if obstructed else None
                    report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],
                        parent_component_id=pair['parent_component_id'],child_component_id=pair['child_component_id'],
                        model_bodies=[pair['parent_body'],pair['child_body']],
                        assessment='incorrect' if worst else 'uncertain',
                        declared_path_witness=worst, material_resolution_bound_m=threshold,
                        explanation=('The installed colliders intersect along the declared removal path.' if worst
                                     else 'Missing enabled paired colliders or a measurable removal path for this connection.'),
                        required_change='Check axis, datum, pitch and installed contact faces against source evidence and repeat the clearance query.'))
            source_conflicts=[]
            for item in samples:
                q=item.get('actual_compiled_collision_at_source_GT_pose')
                if threshold is not None and q and q['minimum_pair_gap_m'] is not None and q['minimum_pair_gap_m'] < -threshold:
                    source_conflicts.append(dict(source_time_s=item['source_time_s'],source_motion_index=item['source_motion_index'],
                        gap_m=q['minimum_pair_gap_m']))
            if pair.get('relations'):
                missing = min(states['source_initial_state']['pair_body_collider_counts']) == 0
                if missing and any(r.get('collision_required') or r.get('kind') in ('support','insertion','containment','attachment') for r in pair['relations']):
                    report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],
                        parent_component_id=pair['parent_component_id'],child_component_id=pair['child_component_id'],
                        model_bodies=[pair['parent_body'],pair['child_body']],assessment='uncertain',
                        explanation='A source operation needs physical interaction but an installed body has no enabled collider.',
                        required_change='Identify the installed functional surface and measure this pair at the bound source nodes.'))
            row['original_GT_pose_conflicts']=source_conflicts
            if operation_path and threshold is not None:
                timeline = []
                for sample in samples:
                    target = np.asarray(sample['relative_transform'])
                    query = (_geometry_query(model,initial,pair,target@correction,source_frame=True) if correction is not None
                             else sample.get('actual_compiled_collision_at_source_GT_pose'))
                    if query is not None:
                        timeline.append(dict(source_time_s=sample['source_time_s'],source_frames=sample.get('source_frames',[]),
                                             contact=query['closest_reported_contact']))
                row['registered_source_sweep'] = dict(basis='constant child-local registration' if correction is not None else 'original GT',
                    child_local_delta=(correction.tolist() if correction is not None else None),samples=timeline)
                if 'seat' in actions:
                    seat = next(t for t in reversed(operation_path['transitions']) if t['action'] == 'seat')
                    after = [t for t in timeline if t['source_time_s'] >= seat['source_time_s']]
                    if not any(t['contact'] for t in after):
                        report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],
                            parent_component_id=pair['parent_component_id'],child_component_id=pair['child_component_id'],
                            model_bodies=[pair['parent_body'],pair['child_body']],assessment='uncertain',
                            explanation='The source approaches the mating datum, but the paired colliders show no seating contact in the measured window.',
                            required_change='Verify the intended seated constraint or actual support after approach at the referenced nodes.'))
                obstructed = [t for t in timeline if t['contact'] and t['contact']['signed_gap_m'] < -threshold]
                if obstructed:
                    obstruction = obstructed[0]
                    report['geometry_counterexamples'].append(dict(pair_id=pair['pair_id'],parent_component_id=pair['parent_component_id'],
                        child_component_id=pair['child_component_id'],model_bodies=[pair['parent_body'],pair['child_body']],
                        assessment='incorrect',source_path_witness=obstruction,observed_pair_actions=sorted(actions),
                        deepest_sampled_witness=min(obstructed,key=lambda t:t['contact']['signed_gap_m']),
                        explanation=f'The installed pair intersects on the {authority} under this assembly registration.',
                        required_change='Verify the registration throughout the indicated source interval or revise the mating surfaces. Preserve the original GT for evaluation.'))

            row['GT_conflict_policy']='Do not force physical shapes into an infeasible target GT pose. Consider observed registration uncertainty and measure actual supported/clear assembly; original GT remains the evaluation reference.'
            report['pairs'].append(row)
    if digest(prepared/'model.mjb')!=inputs['model.mjb']['sha256'] or digest(source.motion_path)!=source_motion['sha256']:
        raise ValueError('Original model or GT changed during read-only pair audit')
    report['status']='pair_geometry_counterexample' if report['geometry_counterexamples'] else 'measured_pair_geometry' if pairs else 'no_declared_pair'
    output.mkdir(parents=True,exist_ok=False);path=output/'PAIR_MATING_AUDIT.json';dump(path,report)
    return path,report


def compact(report):
    rows=[]
    for p in report['pairs']:
        s=p['actual_initialization'];clearance=p['declared_mating_clearance']
        rows.append(dict(pair_id=p['pair_id'],parent=p['parent_component_id'],child=p['child_component_id'],
            connection=p['mechanism'].get('connection'),operation_path=p.get('operation_path'),actual_source_initial=s['source_initial_state'],
            actual_episode_initial=s['episode_initial_state'],original_GT_pose_conflicts=p['original_GT_pose_conflicts'],
            declared_mating_clearance=[dict(angle_rad=x['declared_angle_rad'],axis_travel_m=x['declared_axis_travel_m'],
                                           minimum_pair_gap_m=x['geometry']['minimum_pair_gap_m']) for x in clearance.get('samples',[])],
            source_material_witnesses=[dict(source_time_s=s['source_time_s'],**s['released_meshes_at_source_pose'])
                for s in p['original_GT_relative_motion']['samples'] if s.get('released_meshes_at_source_pose',{}).get('witness')],
            actual_mating_registration=p.get('verified_current_assembly_registration')))
    return dict(status=report['status'],source_id=report['source_id'],source_motion_authority=report.get('source_motion_authority'),model_sha256=report['inputs']['model.mjb']['sha256'],
        pairs=rows,geometry_counterexamples=report['geometry_counterexamples'],
        instruction='Pair fit is separate from individual meshes. Original GT collision queries are not an executed trajectory. Actual initial/source support and declared passive clearance are evidence. Review current assembly and any uncertain functional interface before release to retarget.')


def review_gaps(report, *, approximate_members=()):
    """Route installed functional counterexamples to the scene author."""
    counterexamples = list(report['geometry_counterexamples'])
    approximate_members = set(approximate_members)
    bound = report.get('source_start_pair_counterexample_bound_m')
    if approximate_members and bound is not None:
        for pair in report['pairs']:
            a, b = pair['parent_component_id'], pair['child_component_id']
            if not ({a, b} & approximate_members
                    and any(r.get('kind') in ('clearance', 'alignment') for r in pair.get('relations', ()))):
                continue
            for sample in pair['original_GT_relative_motion']['samples']:
                source = sample.get('released_meshes_at_source_pose') or {}
                current = sample.get('actual_compiled_collision_at_source_GT_pose') or {}
                gap = current.get('minimum_pair_gap_m')
                if source.get('status') == 'source_bounds_disjoint' and gap is not None and gap < -bound:
                    witness = dict(source_time_s=sample['source_time_s'],
                                   source_frames=sample.get('source_frames', []),
                                   contact=current.get('closest_reported_contact'),
                                   actual_minimum_gap_m=gap, allowed_overlap_m=bound)
                    counterexamples.append(dict(
                        parent_component_id=a, child_component_id=b,
                        model_bodies=[pair['parent_body'], pair['child_body']],
                        assessment='incorrect', source_path_witness=witness,
                        explanation='Installed approximate collider creates material interference along a clearance or alignment relation where the released meshes are disjoint.',
                        required_change='Retain the source pose and rebuild the responsible collider at the cited node, preserving the working clearance.'))
                    break
    out=[]
    for x in counterexamples:
        out.append(dict(entity='Functional pair '+x['parent_component_id']+' / '+x['child_component_id'],
            role='Native mating interface',task_relevant=True,assessment_domain='scene_geometry',
            status=x.get('assessment','incorrect'),model_bodies=x['model_bodies'],geometry_function='Physical fit, continuous passive opening/closure',
            evidence_frames=([0] if 'source_frame_index' in x else
                             x.get('source_path_witness', {}).get('source_frames', [])),
            explanation=x['explanation'],
            required_change=x['required_change'],host_pair_mating_counterexample=x))
    return out


def installed_audit(source, prepared, output, profile=None,operation=None,retained=None):
    """Inspect declared assemblies once under their exact scene, source and audit version."""
    import fcntl
    import tempfile
    import mujoco
    from agent_retarget.common import verified_digest
    from agent_retarget.retarget.physics_scene import ScenePhysics
    from agent_retarget.scene_init.mechanisms import model_mechanisms

    prepared = Path(prepared).resolve(strict=True)
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if (not any(r['mechanism'].get('parent_component_id') and r['mechanism'].get('child_component_id')
                for r in model_mechanisms(model))
            and not operation_pairs(operation,source,model,json.loads((prepared/'BINDINGS.json').read_bytes()))):
        return None, None
    profile = {'maximum_surface_error_m': (profile or {}).get('maximum_surface_error_m',ScenePhysics().maximum_surface_error_m)}
    names = ['model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json']
    if (prepared/'MATING_INITIALIZATION.json').is_file():
        names.append('MATING_INITIALIZATION.json')
    inputs = {k:verified_digest(prepared/k) for k in names}
    key = dict(inputs=inputs, source=source.original_source_id, source_motion=verified_digest(source.motion_path),
               meshes={uid:verified_digest(mesh) for uid,mesh in source.meshes.items()},
               source_card=operation.binding if operation is not None else None,
               code=verified_digest(__file__), source_measurement=verified_digest(Path(__file__).with_name('source_pair_material.py')),
               engine=mujoco.__version__, profile=profile)
    identity = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
    if retained:
        prior = Path(retained['path'])
        if verified_digest(prior) != retained['sha256']:
            raise ValueError('Published scene geometry measurement changed')
        identity_path = prior.with_name('IDENTITY.json')
        if identity_path.is_file() and json.loads(identity_path.read_bytes()) == dict(key=key,sha256=retained['sha256']):
            return retained,json.loads(prior.read_bytes())
    root = Path(output)/'pair_geometry'
    root.mkdir(parents=True, exist_ok=True)
    path = root/identity/'PAIR_MATING_AUDIT.json'
    with (root/(identity+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.is_file():
            saved = json.loads(path.with_name('IDENTITY.json').read_bytes())
            if saved != {'key':key,'sha256':verified_digest(path)}:
                raise ValueError('The stored pair audit changed since publication')
            return _bind(path),json.loads(path.read_bytes())
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp)/'result'
            artifact, report = audit(source,prepared,profile,out,operation=operation)
            if any(v != report['inputs'][k]['sha256'] for k,v in inputs.items() if k != 'MATING_INITIALIZATION.json'):
                raise ValueError('Compiled assembly changed during review')
            dump(out/'IDENTITY.json',dict(key=key,sha256=verified_digest(artifact)))
            out.rename(path.parent)
    return _bind(path),report
