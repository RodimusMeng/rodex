"""Read object motion, named load paths and GT fidelity from one retained replay."""
import json
from pathlib import Path

import numpy as np

from ..common import verified_digest


def _bound_json(path, checksum):
    data = path.read_bytes()
    from hashlib import sha256
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f'Retained replay evidence changed: {path.name}')
    return json.loads(data)


def read_episode(trial, phases, gt_trace=None):
    root = Path(trial['path'])/'execution'
    link = trial['execution_receipt']
    if Path(link['path']).resolve() != (root/'EXECUTION.json').resolve():
        raise ValueError('Choose an actual replay receipt for this scene.')
    physical = _bound_json(root/'EXECUTION.json', link['sha256'])
    if not physical.get('independently_replayed') or not physical.get('full_source_coverage'):
        return {'status': 'independent_replay_unavailable', 'phases': {}}
    contacts = _bound_json(root/'OPERATION_CONTACTS.json', physical['input_sha256']['OPERATION_CONTACTS.json'])
    ref = physical.get('object_surface_metrics')
    scores = _bound_json(root/ref['file'], ref['sha256']) if ref else {}
    time = np.asarray(scores.get('source_time_s', ()))
    by_phase = {phase['id']: dict(actual_object_motion={}, named_contact_loads={}, surface_tracking={})
                for phase in phases}
    for row in contacts.get('object_motion', ()):
        phase = by_phase.get(row['phase_id'])
        if phase is not None:
            phase['actual_object_motion'][row['object_id']] = {
                name: row[name] for name in ('peak_translation_m', 'peak_translation_time_s',
                                             'peak_rotation_rad', 'peak_rotation_time_s')
                if name in row}
    for row in contacts.get('concurrent_loads', ()):
        phase = by_phase.get(row['phase_id'])
        if phase is None:
            continue
        partners = {}
        for group in row['sets']:
            for partner in group.get('partners', ()):
                key = (partner['kind'], partner['id'])
                saved = partners.setdefault(key, dict(kind=key[0], id=key[1],
                    first_s=group['first_source_time_s'], last_s=group['last_source_time_s'],
                    signed_antigravity_impulse_Ns=0.))
                saved['first_s'] = min(saved['first_s'], group['first_source_time_s'])
                saved['last_s'] = max(saved['last_s'], group['last_source_time_s'])
                saved['signed_antigravity_impulse_Ns'] += partner['signed_antigravity_impulse_Ns']
        phase['named_contact_loads'][row['object_id']] = sorted(
            partners.values(), key=lambda part: -abs(part['signed_antigravity_impulse_Ns']))[:6]
    # Paper surface scores remain in the retained execution archive for offline evaluation.
    # Owner reads measured pose and contact evidence below instead.
    position = read_pose_alignment(trial, physical, phases, gt_trace=gt_trace)
    for phase_id, values in position.get('phases', {}).items():
        by_phase[phase_id]['same_clock_object_gt'] = values
        if gt_trace is not None:
            by_phase[phase_id]['relative_pose_gt'] = position.get('relative_phases', {}).get(phase_id, [])
    return dict(status='same_independent_replay', execution=link, phases=by_phase,
                gt_pose_reference=position.get('kind'),
                whole_episode_object_gt=position.get('episode', {}),
                terminal_window_object_gt=position.get('terminal_window', {}),
                terminal_window_relative_pose_gt=position.get('terminal_relative_pose_gt', []),
                actual_final_state=position.get('actual_final_state', {}),
                task_object_attention=position.get('task_object_attention', {}),
                relative_phases=position.get('relative_phases', {}),
                **({'terminal_gt_backtrace': position.get('terminal_gt_backtrace', {})} if gt_trace is not None else {}),
                source_reference_kind=scores.get('reference_kind', physical.get('reference_kind')),
                unavailable_source_tracks=scores.get('unavailable', ()),
                whole_episode_pose_error_m=physical.get('provided_object_position_error_m'),
                new_simulation_steps=0)



def read_pose_alignment(trial, report, phases, gt_trace=None):
    if report.get('reference_kind') != 'provided_human_reference':
        return dict(kind='original RGB and source relations without a provided GT track')
    import mujoco
    from ..retarget.reference import resample_targets
    from ..retarget.reference_execution import replay_binding_scope
    from ..scene_init.bindings import component_poses

    root=Path(trial['path'])
    prepared=root/'prepared'
    execution=root/'execution'
    ref=prepared/'reference.npz'
    hashes=report['input_sha256']
    for path, expected in ((ref, trial['reference_version']),
                           (execution/'model.mjb', hashes['model.mjb']),
                           (execution/'execution.npz', hashes['execution.npz'])):
        if verified_digest(path)!=expected:
            raise ValueError(f'Current replay input differs from {path.name}')
    with np.load(ref,allow_pickle=False) as archive:
        source=dict(archive)
    tracked,_=replay_binding_scope(prepared,source)
    model=mujoco.MjModel.from_binary_path(str(execution/'model.mjb'))
    with np.load(execution/'execution.npz',allow_pickle=False) as archive:
        clock=archive['reference_source_time_s']
        inside=(clock>=source['time_s'][0])&(clock<=source['time_s'][-1])
        qpos=archive['qpos']
        trace_keep=clock>=source['time_s'][0]
        trace_time=clock[trace_keep]
        trace_actual=component_poses(model,qpos[trace_keep],tracked)
        trace_sim_time=archive['time_s'][trace_keep] if 'time_s' in archive else trace_time
        actual=trace_actual[trace_time<=source['time_s'][-1]]
        # True final simulation state is retained, including any post-reference hold.
        final_actual=trace_actual[-1:] if len(trace_actual) else component_poses(model,qpos[-1:],tracked)
        final_sim_time=float(clock[-1])
    time=clock[inside]
    trace_target=resample_targets(model,source,tracked,np.minimum(trace_time,source['time_s'][-1]),0)
    target=trace_target[trace_time<=source['time_s'][-1]]
    if not len(time):
        return dict(kind='No replay endpoints overlap the provided GT clock')
    delta=actual[...,:3]-target[...,:3]
    position_error=np.linalg.norm(delta,axis=2)
    rotation_error=np.degrees(2*np.arccos(np.clip(abs(np.sum(actual[...,3:]*target[...,3:],axis=2)),0,1)))
    def summarize(selected):
        if not len(selected):return {}
        result={}
        for index, binding in enumerate(tracked):
            dist=position_error[selected,index]
            peak=int(selected[np.argmax(dist)])
            early, late=selected[0],selected[-1]
            expected=target[selected,index,:3]-target[early,index,:3]
            observed=actual[selected,index,:3]-actual[early,index,:3]
            result[binding['object_id']]=dict(
                source_times_s=[float(time[early]),float(time[late])],
                peak_error_time_s=float(time[peak]),start_position_error_m=float(dist[0]),
                mean_position_error_m=float(dist.mean()),max_position_error_m=float(dist.max()),
                terminal_position_error_m=float(dist[-1]), terminal_error_world_m=delta[late,index].tolist(),
                peak_source_displacement_m=float(np.linalg.norm(expected,axis=1).max()),
                peak_actual_displacement_m=float(np.linalg.norm(observed,axis=1).max()),
                terminal_source_displacement_m=float(np.linalg.norm(expected[-1])),
                terminal_actual_displacement_m=float(np.linalg.norm(observed[-1])),
                gt_relative_net_drift_world_m=(observed[-1]-expected[-1]).tolist(),
                gt_relative_net_drift_m=float(np.linalg.norm(observed[-1]-expected[-1])),
                start_rotation_error_deg=float(rotation_error[early,index]),
                terminal_rotation_error_deg=float(rotation_error[late,index]),
                mean_rotation_error_deg=float(rotation_error[selected,index].mean()))
        return result
    windows={phase['id']:summarize(np.flatnonzero(
        (time>=phase['time_s'][0]-1e-8)&(time<=phase['time_s'][1]+1e-8))) for phase in phases}
    tail=np.flatnonzero(time>=time[-1]-1.-1e-8)
    from .semantic_gt_focus import role_focus,relative_pose_summary
    focus={phase['id']:role_focus(phase.get('object_goal',{})) for phase in phases}
    ids=[x['object_id'] for x in tracked]
    relative={}
    pairs=[]
    for phase in phases:
        pid=phase['id'];lo,hi=phase['time_s'];selected=np.flatnonzero((time>=lo-1e-8)&(time<=hi+1e-8))
        pp=focus[pid]['relative_pairs'];pairs.extend(pp)
        relative[pid]=relative_pose_summary(time[selected],actual[selected],target[selected],ids,pp)
    final_source_time=float(source['time_s'][-1])
    final_target=resample_targets(model,source,tracked,np.array([final_source_time]),0)
    terminal_objects={}
    for j,oid in enumerate(ids):
        a,g=final_actual[0,j],final_target[0,j]
        if not np.isfinite(a).all() or not np.isfinite(g).all():continue
        terminal_objects[oid]=dict(position_error_m=float(np.linalg.norm(a[:3]-g[:3])),
            angle_error_deg=float(np.degrees(2*np.arccos(np.clip(abs(np.dot(a[3:],g[3:])),0,1)))),
            actual_xyz_wxyz=a.tolist(),target_xyz_wxyz=g.tolist())
    from .terminal_gt_backtrace import analyze, attach_repair_calls
    try:
        terminal_trace=analyze(trace_time,trace_actual,trace_target,ids,phases,final_source_time,
            simulation_time=trace_sim_time,full_source_coverage=report.get('full_source_coverage',False),**{k:v for k,v in (gt_trace or {}).items() if k!='only'})
        attach_repair_calls(terminal_trace,phases,trial['preflight_id'],independent=True)
    except (ValueError,KeyError,IndexError,TypeError) as exc:
        terminal_trace=dict(status='terminal_gt_readback_unavailable',reason=str(exc),new_simulation_steps=0)
    return dict(kind='provided_human_reference', phases=windows, episode=summarize(np.arange(len(time))),
                terminal_gt_backtrace=terminal_trace,
                terminal_window=summarize(tail),relative_phases=relative,
                terminal_relative_pose_gt=relative_pose_summary(time[tail],actual[tail],target[tail],ids,pairs),
                task_object_attention=focus,actual_final_state=dict(actual_source_clock_s=final_sim_time,
                    terminal_gt_source_clock_s=final_source_time,objects=terminal_objects,
                    relative_pose_gt=relative_pose_summary([final_sim_time],final_actual,final_target,ids,pairs),
                    interpretation='True final simulation state versus terminal supplied GT, distinct from the overlapping source-clock window. Check each task-critical object and relative functional pair.'))


def read_draft_terminal_trace(preflight, folder, report, phases, gt_trace=None):
    if report.get('independently_replayed'):
        raise ValueError('Choose a diagnostic draft, not an independent replay.')
    if report.get('reference_kind') != 'provided_human_reference':
        return dict(status='no_provided_object_gt',new_simulation_steps=0)
    import mujoco
    from ..retarget.reference import resample_targets
    from ..retarget.reference_execution import replay_binding_scope
    from ..scene_init.source_frame_registration import source_pose_observations
    from .terminal_gt_backtrace import analyze,attach_repair_calls
    folder=Path(folder);prepared=Path(preflight['candidate']['prepared']);ref=prepared/'reference.npz'
    hashes=report['input_sha256']
    for p,h in ((ref,preflight['candidate']['reference_version']),
                (folder/'model.mjb',hashes['model.mjb']),
                (folder/'DRAFT_RESPONSE.npz',hashes['DRAFT_RESPONSE.npz'])):
        if verified_digest(p)!=h:raise ValueError('Retained draft terminal evidence changed: '+p.name)
    with np.load(ref,allow_pickle=False) as z:source=dict(z)
    tracked,_=replay_binding_scope(prepared,source)
    with np.load(folder/'DRAFT_RESPONSE.npz',allow_pickle=False) as z:
        clock=z['source_time_s'];ids0=z['object_ids'].astype(str).tolist()
        if len(set(ids0)) != len(ids0) or np.any(np.diff(clock)<0):
            raise ValueError('Draft pose identities and source clock must be unique and ordered.')
        tracked=[b for b in tracked if b['object_id'] in ids0]
        ids=[b['object_id'] for b in tracked]
        time=clock[clock>=source['time_s'][0]]
        body=z['pose_world_xyz_wxyz'][clock>=source['time_s'][0]][:,[ids0.index(o) for o in ids]]
    if not ids or not len(time):return dict(status='no_measured_draft_gt_samples',new_simulation_steps=0)
    actual=source_pose_observations(body,tracked)
    model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
    target=resample_targets(model,source,tracked,np.minimum(time,source['time_s'][-1]),0)
    out=analyze(time,actual,target,ids,phases,float(source['time_s'][-1]),full_source_coverage=report.get('full_source_coverage',False),**{k:v for k,v in (gt_trace or {}).items() if k!='only'})
    attach_repair_calls(out,phases,preflight['id'],independent=False)
    out['evidence_kind']='retained_diagnostic_draft'
    out['independent_full_replay']=False
    return out


class SupportTransferRequestError(ValueError):
    """An inapplicable optional query, independent of replay integrity."""
    def __init__(self, message, **feedback):
        super().__init__(message)
        self.feedback = feedback


def read_support_transfer(trial, object_id, window_s, hand_sides, supporting_objects=()):
    """Connect hand force, vertical object speed and each receiver on one trace."""
    import mujoco
    from ..retarget.contact_evidence import ReplayContacts
    from ..retarget.operation_contacts import geometry_roles
    from ..retarget.reference import resample_targets
    from ..retarget.reference_execution import replay_binding_scope
    from ..scene_init.bindings import component_poses

    root = Path(trial['path'])
    folder = root/'execution'
    receipt = _bound_json(folder/'EXECUTION.json', trial['execution_receipt']['sha256'])
    if not receipt.get('independently_replayed') or not receipt.get('full_source_coverage'):
        return dict(status='independent_replay_unavailable')
    hashes = receipt['input_sha256']
    for name in ('model.mjb','execution.npz'):
        if verified_digest(folder/name) != hashes[name]:
            raise ValueError(f'Current archive does not match {name}')
    reference_path = root/'prepared/reference.npz'
    if verified_digest(reference_path) != trial['reference_version']:
        raise ValueError('The replay GT binding changed')
    with np.load(reference_path, allow_pickle=False) as z:
        source = dict(z)
    tracked, physical = replay_binding_scope(root/'prepared', source)
    lookup = {row['object_id']: row for row in physical}
    missing = sorted(({object_id} | set(supporting_objects)) - lookup.keys())
    if missing:
        raise SupportTransferRequestError(
            'Choose the transferred object and named receivers from the compiled model. '
            'Unattributed environmental load is already reported separately.',
            unknown_object_ids=missing, compiled_object_ids=sorted(lookup))
    model = mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
    up = -model.opt.gravity/np.linalg.norm(model.opt.gravity)
    with np.load(folder/'execution.npz', allow_pickle=False) as z:
        clock = z['reference_source_time_s']
        steps = np.flatnonzero((clock >= window_s[0]-1e-8) & (clock <= window_s[1]+1e-8))
        if len(steps)<2:
            raise SupportTransferRequestError(
                'Choose an original-clock interval with at least two endpoints.',
                requested_window_s=list(window_s), available_window_s=[float(clock[0]), float(clock[-1])])
        actual = component_poses(model,z['qpos'][steps],[lookup[object_id]])[:, :1, :3].reshape(len(steps),3)
    ts = clock[steps]
    height = actual@up
    velocity = np.gradient(height,ts)
    gt = None
    target = [row['object_id'] for row in tracked]
    if object_id in target and receipt.get('reference_kind')=='provided_human_reference':
        desired = resample_targets(model,source,tracked,ts,0.)[:,target.index(object_id),:3]
        gt = desired@up
    contacts = ReplayContacts(folder/'CONTACTS.json', hashes['CONTACTS.json'])
    contacts.validate_clock(clock)
    geometry = geometry_roles(model, physical)
    samples = []
    for i,endpoint in enumerate(contacts.rows(int(steps[0]),int(steps[-1]))):
        observed = endpoint.get(object_id)
        if not observed or 'contacts' not in observed:
            samples.append(dict(time_s=float(ts[i]),height_m=float(height[i]),velocity_m_s=float(velocity[i]),
                                contact_evidence='unavailable'))
            continue
        forces = {side:0. for side in hand_sides}
        partners = {uid:0. for uid in supporting_objects}
        world = 0.
        for patch in observed['contacts']:
            ident = geometry[patch['other_geom_id']]
            f = float(np.asarray(patch['wrench_world_com'][:3])@up)
            side = ident.get('hand') or patch['group'].partition('_')[0]
            if side in forces:
                forces[side] += f
            elif partner := ident.get('object_id'):
                partners[partner] = partners.get(partner,0.)+f
            elif patch['group']=='support':
                world += f
        sample = dict(time_s=float(ts[i]), height_m=float(height[i]),velocity_m_s=float(velocity[i]),
                      hand_up_N=forces,named_object_up_N=partners,anonymous_environment_up_N=world)
        if gt is not None:
            sample['source_gt_height_m']=float(gt[i])
        samples.append(sample)
    falling=min(range(len(samples)),key=lambda i:samples[i]['velocity_m_s'])
    candidates=[i for i,x in enumerate(samples) if 'named_object_up_N' in x]
    selected=set((0,falling,len(samples)-1))
    for key in supporting_objects:
        if candidates:
            selected.add(max(candidates,key=lambda i:samples[i]['named_object_up_N'].get(key,0.)))
    for side in hand_sides:
        if candidates:
            selected.add(max(candidates,key=lambda i:samples[i]['hand_up_N'][side]))
    # Keep transition time independent of the task-card phase boundaries.
    # Runs are descriptive load/contact measurements at saved source endpoints.
    active = {side:[] for side in hand_sides}
    active.update({name:[] for name in supporting_objects})
    observed_partners = {key for sample in samples for key in sample.get('named_object_up_N', {})}
    active.update({name:[] for name in sorted(observed_partners - active.keys())})
    active['anonymous_environment'] = []
    active['no_measured_upward_load'] = []
    active['missing_contact_sample'] = []
    for i, sample in enumerate(samples):
        if 'hand_up_N' not in sample:
            active['missing_contact_sample'].append(i)
            continue
        loads = {**sample['hand_up_N'], **sample['named_object_up_N'],
                 'anonymous_environment': sample['anonymous_environment_up_N']}
        bearing = False
        for key, force in loads.items():
            if force > 1e-6:
                active[key].append(i)
                bearing = True
        if not bearing:
            active['no_measured_upward_load'].append(i)

    def runs(indices):
        blocks = np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(indices) else ()
        return [dict(first_s=float(ts[b[0]]),last_s=float(ts[b[-1]]),samples=len(b))
                for b in blocks]

    load_intervals = {key:runs(indices) for key,indices in active.items()}
    source_velocity = np.gradient(gt,ts) if gt is not None else None
    if source_velocity is not None:
        samples[falling]['source_gt_velocity_m_s'] = float(source_velocity[falling])
    for side in hand_sides:
        if active[side]:
            selected.add(active[side][-1])
    for key in supporting_objects:
        if active[key]:
            selected.add(np.flatnonzero(ts>=load_intervals[key][-1]['first_s'])[0])
    return dict(status='same_independent_replay',object_id=object_id,window_s=[float(ts[0]),float(ts[-1])],
                upward_load_intervals=load_intervals, upward_load_presence_floor_N=1e-6,
                time_basis='saved source-clock endpoints; brief impulses may occur between endpoints',
                object_drop_m=float(height.max()-height.min()),source_drop_m=float(gt.max()-gt.min()) if gt is not None else None,
                sample_count=len(samples), witnesses=[samples[i] for i in sorted(selected)],
                series=samples,new_simulation_steps=0)


def source_view_delivery(views, anchors):
    """Describe an optional, attachment-sized request for saved comparison pixels."""
    from .image_delivery import MAX_ATTACHMENTS

    pending = [view for view in views if not view['comparison_received']]
    by_priority = sorted(pending, key=lambda view: (view['original_frame'] not in anchors,
                                                   view['original_frame']))
    distinct = {}
    for view in by_priority:
        distinct.setdefault(view['image_sha256'], view)
    selected = sorted(list(distinct.values())[:MAX_ATTACHMENTS], key=lambda view: view['original_frame'])
    return dict(
        received_frames=[view['original_frame'] for view in views if view['comparison_received']],
        pending_frames=[view['original_frame'] for view in pending],
        pending_anchor_frames=[view['original_frame'] for view in pending if view['original_frame'] in anchors],
        next_request=(dict(tool='request_stage_images',
                           arguments=dict(handles=[view['image_handle'] for view in selected]))
                      if selected else None))
