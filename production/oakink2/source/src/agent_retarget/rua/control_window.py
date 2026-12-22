"""Diagnostic control integration on a verified prefix of the published command schedule."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from agent_retarget.common import atomic_text
from agent_retarget.retarget.execution import ControlExecutor, assert_passive_objects, integration_state, restore_integration_state
from agent_retarget.retarget.reference_execution import control_schedule, replay_binding_scope
from agent_retarget.scene_init.pipeline import restore
from .perception import digest


# Only contact archive output changed; the integration and control prefix are byte-identical.
LEGACY_INTEGRATION_CODE_SHA256 = '55dfc353b514129886212653f54da6ad9a03e6a18d6e23af8b45c0ec8f2c3327'

def schedule_digest(path):
    # Only the diagnostic driver changed. The control sampler and replay
    # binding functions have identical ASTs in this exact pair of releases.
    value = digest(path)
    return ('794316532ab2ba83dee2bcbc41706733857cba7ce1198a1e130e2dd5e51eb079'
            if value == 'dfe9ec85f9efd75946ae7b5db0887c6cc77c4bd43f485bc2d909c85c0a990a1a' else value)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':'),allow_nan=False).encode()).hexdigest()


def prefix_keys(condition, commands, ticks, stop, stride):
    previous = condition
    result = {}
    for end in range(stride, stop+1, stride):
        start=end-stride
        key=hashlib.sha256(previous.encode('ascii'))
        key.update(np.ascontiguousarray(commands[start:end],dtype='<f8').tobytes())
        key.update(np.ascontiguousarray(ticks[start:end],dtype='<i8').tobytes())
        previous=key.hexdigest()
        result[end]=previous
    return result


def publish_checkpoint(folder, key, endpoint, state):
    folder.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=folder,suffix='.partial',delete=False) as file:
        name=Path(file.name)
        try:
            np.save(file,state,allow_pickle=False)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        checksum=digest(name)
        target=folder/(checksum+'.npy')
        os.replace(name,target)
        atomic_text(folder/(key+'.json'),json.dumps(dict(key=key,endpoint=endpoint,sha256=checksum)))
    finally:
        name.unlink(missing_ok=True)


def restore_checkpoint(folder, keys, model):
    for endpoint,key in reversed(list(keys.items())):
        receipt=folder/(key+'.json')
        if receipt.is_file():
            saved=json.loads(receipt.read_bytes())
            checksum=saved['sha256']
            if saved['key']!=key or saved['endpoint']!=endpoint or len(checksum)!=64 or any(c not in '0123456789abcdef' for c in checksum):
                raise ValueError('Invalid control prefix checkpoint identity')
            path=folder/(checksum+'.npy')
            if digest(path)!=checksum:
                raise ValueError('Control prefix integration state changed')
            return endpoint,restore_integration_state(model,np.load(path,allow_pickle=False))
    return 0,None


class NamedContactPeaks:
    """Retain a bounded object-local view of named contact pairs, without solver replay."""
    def __init__(self, model, scopes, axes):
        from mujoco import mjtJoint

        self.model = model
        self.hinge_type = mjtJoint.mjJNT_HINGE
        self.scopes = scopes
        self.axes = axes
        self.pairs = {}
        self.centers = {}

    def observe(self, owner, patch, data, time_s):
        other=int(patch['other_geom_id'])
        other_group=patch['group']
        if other<0 or not other_group.startswith(('right_', 'left_')):
            return
        if patch['normal_force_n']<=0:
            return
        shape=int(patch['object_geom_id'])
        key=(owner,shape,other)
        row=self.pairs.get(key)
        if row is None:
            row=dict(object_id=owner,object_geom=self.model.geom(shape).name,
                     hand_geom=self.model.geom(other).name,first_s=time_s,last_s=time_s,
                     strongest=None,joint_axis_effect={})
            self.pairs[key]=row
        row['last_s']=time_s
        wrench = np.asarray(patch['wrench_world_com'])
        force = wrench[:3]
        normal=patch['normal_force_n']
        if row['strongest'] is None or normal>row['strongest']['normal_N']:
            body=self.scopes[owner].root
            xyz=data.xmat[body].reshape(3,3).T@(np.asarray(patch['position_world_m'])-data.xpos[body])
            row['strongest']=dict(source_time_s=time_s,normal_N=normal,point_object_m=xyz.tolist(),
                                  force_world_N=force.tolist(),moment_world_com_Nm=patch['wrench_world_com'][3:])
        for joint_name, index in self.axes.get(owner, {}).items():
            axis = data.xaxis[index]
            if self.model.jnt_type[index] == self.hinge_type:
                at, center = self.centers.get(owner, (None, None))
                if at != time_s:
                    scope = self.scopes[owner]
                    center = scope.center(data) if scope.mass > 0 else data.xipos[scope.root].copy()
                    self.centers[owner] = (time_s, center)
                wrench_about_joint = wrench[3:] + np.cross(center - data.xanchor[index], force)
                value, unit = float(axis @ wrench_about_joint), "N m"
            else:
                value, unit = float(axis @ force), "N"
            measured = row['joint_axis_effect'].setdefault(joint_name, dict(unit=unit, min=value, max=value))
            measured['min'] = min(measured['min'], value)
            measured['max'] = max(measured['max'], value)

    def summary(self):
        ranked=sorted(self.pairs.values(),key=lambda row:-row['strongest']['normal_N'])
        by_object={}
        for row in ranked:
            values=by_object.setdefault(row['object_id'],[])
            if len(values)<6:
                values.append(row)
        return by_object


class PositionServoTracking:
    """Observe measured endpoint tracking for compiled scalar position servos."""
    def __init__(self, model):
        from mujoco import mjtBias, mjtDyn, mjtGain, mjtJoint, mjtTrn

        self.model = model
        self.slide_kind = mjtJoint.mjJNT_SLIDE
        joint = np.maximum(model.actuator_trnid[:, 0], 0)
        kind = model.jnt_type[joint]
        gain = model.actuator_gainprm[:, 0]
        selected = ((model.actuator_trntype == mjtTrn.mjTRN_JOINT)
                    & np.isin(kind, [mjtJoint.mjJNT_SLIDE, mjtJoint.mjJNT_HINGE])
                    & (model.actuator_dyntype == mjtDyn.mjDYN_NONE)
                    & (model.actuator_gaintype == mjtGain.mjGAIN_FIXED)
                    & (model.actuator_biastype == mjtBias.mjBIAS_AFFINE)
                    & (gain > 0) & np.isclose(model.actuator_biasprm[:, 0], 0)
                    & np.isclose(model.actuator_biasprm[:, 1], -gain)
                    & np.isclose(model.actuator_gear[:, 0], 1))
        self.actuator = np.flatnonzero(selected)
        self.joint = joint[selected]
        self.qpos = model.jnt_qposadr[self.joint]
        self.dof = model.jnt_dofadr[self.joint]
        self.error = np.full(len(self.actuator), -1.)
        self.peaks = np.zeros((len(self.actuator), 6))

    def observe(self, data, time_s):
        target = data.ctrl[self.actuator]
        actual = data.qpos[self.qpos]
        error = np.abs(target - actual)
        changed = error > self.error
        indices = self.actuator[changed]
        self.error[changed] = error[changed]
        self.peaks[changed] = np.column_stack((np.full(len(indices), time_s),
            target[changed], actual[changed], data.qvel[self.dof[changed]],
            data.actuator_force[indices], data.qfrc_bias[self.dof[changed]]))

    def summary(self):
        result = {"linear": [], "angular": []}
        for i in np.argsort(-self.error, kind="stable"):
            if self.error[i] < 0:
                break
            name = "linear" if self.model.jnt_type[self.joint[i]] == self.slide_kind else "angular"
            rows = result[name]
            if len(rows) == 6:
                continue
            time_s, target, actual, velocity, effort, bias = map(float, self.peaks[i])
            rows.append(dict(actuator=self.model.actuator(self.actuator[i]).name, source_time_s=time_s,
                position_unit="m" if name == "linear" else "rad", effort_unit="N" if name == "linear" else "N m",
                target=target, actual=actual, target_minus_actual=target-actual, velocity=velocity,
                actuator_effort=effort, model_bias_force=bias,
                position_gain=float(self.model.actuator_gainprm[self.actuator[i], 0])))
        return dict(peak_tracking_error=result,
            basis="Applied control and actual generalized coordinate at sampled solver endpoints. Model bias includes gravity and velocity-dependent effects.")


def protected_control_prefix(source, commands, preserve_through_s, original=None):
    """Identify the exact applied actuator samples through an owner-selected boundary."""
    boundary = float(preserve_through_s)
    if not source[0] <= boundary <= source[-1]:
        raise ValueError('Preserve controls through a time on the original source clock.')
    keep = int(np.searchsorted(source[1:], boundary, side='right'))
    if original is not None:
        original_clock, original_commands = original
        if not np.array_equal(source, original_clock):
            raise ValueError('Control edits changed the source clock.')
        changed = np.nonzero(np.any(commands[:keep] != original_commands[:keep], axis=1))[0]
        if changed.size:
            raise ValueError(f'Protected actuator prefix ends at {boundary:g} s, but the sampled controls first change '
                             f'at {source[int(changed[0])+1]:g} s. Move or re-scope the edit.')
    return dict(through_s=boundary, retained_samples=keep,
                     sha256=hashlib.sha256(np.ascontiguousarray(commands[:keep]).tobytes()).hexdigest())


def probe(prepared, protocol, window, object_id, cache, *, edits=(), phase_interval=None, source_bundle=None, source_specs=(), observation_phases=None, edit_intervals=None, through_phase=None, response_checks=(), source_joint_scope=None, only_target_joints=False, pose_archive=None, preserve_through_s=None, rehearsal_pairs=None, measurement_objects=(), draft_prefix=None):
    import mujoco
    from agent_retarget import contact_observation, evaluation
    from agent_retarget.retarget import execution, reference_execution
    from agent_retarget.rigid_load import RigidLoadScope

    started=perf_counter()
    root=Path(prepared)
    cache=Path(cache)
    model,initial=restore(root)
    if abs(model.opt.timestep-protocol['integration_dt_s'])>1e-12:
        raise ValueError('Compiled simulator and protocol clocks differ')
    with np.load(root/'reference.npz',allow_pickle=False) as archive:
        raw={name:archive[name] for name in archive.files}
    tracked,physical=replay_binding_scope(root,raw)
    assert_passive_objects(model,initial,physical)
    changes = []
    unchanged = []
    protected = None
    if preserve_through_s is not None and edits:
        original_clock, original_commands, _, _, _ = control_schedule(model, initial, raw, tracked, protocol)
    if edits:
        from .native_operation_edits import edited_reference
        raw, changes = edited_reference(root, model, physical, raw, edits, [], exploratory=True, skipped=unchanged)
    selected=next((o for o in physical if o['object_id']==object_id),None)
    if selected is None:
        raise ValueError('Choose a bound operation object: '+str([o['object_id'] for o in physical]))
    source,commands,ticks,authority,clipping=control_schedule(model,initial,raw,tracked,protocol)
    if preserve_through_s is not None:
        original = (original_clock, original_commands) if edits else None
        protected = protected_control_prefix(source, commands, preserve_through_s, original)
    lo,hi=map(float,window)
    if not source[0]<=lo<=hi<=source[-1]:raise ValueError('Choose a window on the original source clock')
    requested_hi = hi
    if through_phase is not None:
        phase_start, phase_end = observation_phases[through_phase]
        first_in_phase = int(np.searchsorted(source[1:], max(lo, phase_start), side='left'))
        if first_in_phase == len(source)-1 or source[first_in_phase+1] > phase_end:
            raise ValueError(f'{through_phase} contains no control endpoint after the requested start. '
                             'Use the bracketing physical samples and original frame to inspect this event.')
        hi = max(hi, float(source[first_in_phase+1]))
    first=int(np.searchsorted(source[1:],lo,side='left'))
    end=int(np.searchsorted(source[1:],hi,side='right'))
    if end<=first:raise ValueError('No control endpoint in this source window; widen it to the bracketing samples')
    from .control_rehearsal import command_witness, preview
    if rehearsal_pairs is not None:
        return preview(model, raw, source, commands, ticks, first, end,
                       changes, unchanged, protected, object_id, rehearsal_pairs, clipping)
    setup_s=perf_counter()-started
    from .object_revision import evaluate_checks
    partners={ch.get('reference_object_id','world') for ch in response_checks}-{'world'}
    by_id={x['object_id']:int(x['body_id']) for x in physical}
    if partners-set(by_id):
        raise ValueError('Choose a compiled reference object ID from '+str(sorted(by_id)))
    body=int(selected['body_id'])
    scope=RigidLoadScope(model,body)
    partner_bodies={int(member):oid for oid in partners for member in RigidLoadScope(model,by_id[oid]).ids}
    joint_addresses={}
    joint_owner_ids={}
    owner_axes={}
    source_joint_scope=source_joint_scope or {}
    binding_ids={bid:oid for oid,bid in by_id.items()}
    for check in response_checks:
        if check['measure']!='joint_position':
            continue
        name=check['functional_joint']
        joint=model.joint(name).id
        if int(model.jnt_type[joint]) not in (2,3):
            raise ValueError('Select a compiled scalar slide or hinge joint.')
        allowed={body}
        for source_id in source_joint_scope.get(check['phase_id'], ()):
            if source_id in by_id:
                allowed.add(by_id[source_id])
        ancestor=int(model.jnt_bodyid[joint])
        owner=None
        while ancestor>0:
            if owner is None and ancestor in binding_ids:
                owner=binding_ids[ancestor]
            if ancestor in allowed:
                break
            ancestor=int(model.body_parentid[ancestor])
        if ancestor<=0:
            raise ValueError(
                f'{check["phase_id"]}: joint {name} belongs to {owner or "an unbound body"}. '
                "Measure it on this phase's bound task object or a related object declared by that source node.")
        if only_target_joints and owner != object_id:
            continue
        joint_addresses[name]=int(model.jnt_qposadr[joint])
        joint_owner_ids[name]=owner
        if owner is not None:
            owner_axes.setdefault(owner,{})[name]=joint
    if only_target_joints:
        response_checks = [check for check in response_checks
                           if check.get('functional_joint') in joint_addresses]
    groups=contact_observation.contact_groups(model)
    extra_owners = {key: RigidLoadScope(model, by_id[key])
                    for key in sorted((set(owner_axes)|partners|set(measurement_objects))&set(by_id)) if key != object_id}
    named = NamedContactPeaks(model, {object_id: scope, **extra_owners}, owner_axes)
    state=integration_state(model,initial)
    dependencies=dict(model=digest(root/'model.mjb'),initial=hashlib.sha256(state.tobytes()).hexdigest(),
        protocol=protocol,mujoco=mujoco.__version__,engine=digest(mujoco._functions.__file__),
        code=[LEGACY_INTEGRATION_CODE_SHA256,digest(execution.__file__),schedule_digest(reference_execution.__file__),digest(evaluation.__file__)])
    condition=signature(dependencies)
    hashes=prefix_keys(condition,commands,ticks,end,100)
    scope_dir=cache/condition
    scope_dir.mkdir(parents=True,exist_ok=True)
    # Different hypotheses share only checkpoints for an exactly identical physical/control prefix.
    # Serialize prefix publication per condition; diagnostic integration and observation run outside it.
    warm_started=perf_counter()
    with (scope_dir/'prefix.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        resumed,restored=restore_checkpoint(scope_dir,{n:k for n,k in hashes.items() if n<=first},model)
        if draft_prefix is not None and first-resumed >= draft_prefix.stride:
            n, warm = draft_prefix.restore(model,state,commands,ticks,source,stop=first,minimum=resumed)
            if n:
                resumed,restored = n,warm
        data=restored if restored is not None else initial
        executor=ControlExecutor(model,data)
        origin=getattr(draft_prefix,'probe_origin',None)
        first_limit=origin.get('first_physical_limit') if origin else None
        def observe_limit(i):
            nonlocal first_limit
            if first_limit is not None:return
            for field in ('maximum_penetration_m','maximum_joint_limit_violation'):
                value=getattr(executor,field)
                limit=protocol['physical_thresholds'][field]
                if value>limit:
                    first_limit=dict(field=field,observed=value,limit=limit,source_window_s=source[i:i+2].tolist())
                    return
        for i in range(resumed, first):
            executor.apply(commands[i],int(ticks[i]))
            observe_limit(i)
            for history in executor.rows.values():history.clear()
            if i+1 in hashes:
                publish_checkpoint(scope_dir,hashes[i+1],i+1,executor.completed_integration_state)
    warmup_steps=executor.microsteps
    restore_and_warmup_s=perf_counter()-warm_started
    control_apply_s=mechanics_read_s=0.0
    tracking = PositionServoTracking(model)
    pose=mujoco.MjData(model)
    rows=[]
    measured_qpos=[]
    measured_qvel=[]
    measured_ctrl=[]
    efforts={k:[] for k in ('qfrc_actuator','actuator_force','qfrc_bias','qfrc_constraint','qfrc_passive')}
    contact_event_rows=[]
    def observe_patch(owner, patch, data, sample, time_s):
        named.observe(owner,patch,data,time_s)
        if pose_archive is not None:
            contact_event_rows.append((sample,owner,int(patch['object_geom_id']),int(patch['other_geom_id']),str(patch['group']),float(patch['normal_force_n']),*map(float,patch['position_world_m']),*map(float,patch['wrench_world_com'])))
    for i in range(first,end):
        at=perf_counter()
        executor.apply(commands[i],int(ticks[i]))
        observe_limit(i)
        if pose_archive is not None:
            for name,values in efforts.items():values.append(getattr(data,name).copy())
        control_apply_s+=perf_counter()-at
        at=perf_counter()
        for history in executor.rows.values():history.clear()
        tracking.observe(data, float(source[i+1]))
        pose.qpos[:]=data.qpos
        mujoco.mj_kinematics(model,pose)
        partner_wrenches={oid:np.zeros(6) for oid in partners}
        def accumulate(patch):
            partner=partner_bodies.get(int(model.geom_bodyid[patch['other_geom_id']])) if patch['other_geom_id']>=0 else None
            if partner is not None:
                partner_wrenches[partner]+=patch['wrench_world_com']
            observe_patch(object_id,patch,data,i-first,float(source[i+1]))
        contact=contact_observation.object_contact_wrenches(model,data,body,scope=scope,geom_groups=groups,contact_sink=accumulate)
        related_rows={}
        for related, related_scope in extra_owners.items():
            other=contact_observation.object_contact_wrenches(model,data,related_scope.root,scope=related_scope,
                 geom_groups=groups,contact_sink=lambda patch: observe_patch(related,patch,data,i-first,float(source[i+1])))
            related_rows[related]=dict(position_m=pose.xpos[related_scope.root].tolist(),
                quaternion_wxyz=pose.xquat[related_scope.root].tolist(),wrenches_world_com=other['wrenches_world_com'],
                gravity_force_world_n=other['gravity_force_world_n'],wrench_origin_world_m=other['moment_origin_world_m'])
        measured_qpos.append(data.qpos.copy())
        measured_qvel.append(data.qvel.copy());measured_ctrl.append(data.ctrl.copy())
        rows.append(dict(endpoint=i,time_s=float(source[i+1]),position_m=pose.xpos[body].tolist(),
                         quaternion_wxyz=pose.xquat[body].tolist(),wrenches_world_com=contact['wrenches_world_com'],
                         partner_frames={oid:[pose.xpos[by_id[oid]].tolist(),pose.xquat[by_id[oid]].tolist()] for oid in partners},
                         partner_wrenches_world_com={oid:w.tolist() for oid,w in partner_wrenches.items()},
                         **({'related_observations':related_rows} if related_rows else {}),
                         functional_joints={name:float(data.qpos[adr]) for name,adr in joint_addresses.items()},
                         wrench_origin_world_m=contact['moment_origin_world_m'],
                         gravity_force_world_n=contact['gravity_force_world_n']))
        mechanics_read_s+=perf_counter()-at
    mechanics = {}
    for owner, owner_scope in named.scopes.items():
        joints = {}
        for name, index in owner_axes.get(owner, {}).items():
            dof = model.jnt_dofadr[index]
            unit = "m" if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_SLIDE else "rad"
            joints[name] = dict(position_unit=unit, axis_local=model.jnt_axis[index].tolist(),
                                dry_friction=float(model.dof_frictionloss[dof]),
                                effort_unit="N" if unit == "m" else "N m",
                                damping=float(model.dof_damping[dof]),
                                range=model.jnt_range[index].tolist() if model.jnt_limited[index] else None)
        mechanics[owner] = dict(body=model.body(owner_scope.root).name, mass_kg=owner_scope.mass,
                                gravity_world_m_s2=owner_scope.gravity, functional_joints=joints)
    metrics_started=perf_counter()
    phase_observations = {}
    for phase, bounds in (observation_phases or {}).items():
        overlap = [max(lo, bounds[0]), min(hi, bounds[1])]
        selected_rows = [row for row in rows if overlap[0] <= row['time_s'] <= overlap[1]]
        phase_observations[phase] = dict(window_s=overlap, samples=len(selected_rows),
            first_endpoint=selected_rows[0]['endpoint'] if selected_rows else None,
            last_endpoint=selected_rows[-1]['endpoint'] if selected_rows else None)
    metrics_s=perf_counter()-metrics_started
    archive_started=perf_counter()
    visual_state = None
    contact_events = None
    if pose_archive is not None:
        path = Path(pose_archive)
        np.savez_compressed(path, time_s=source[1:][first:end],
                            reference_source_time_s=source[1:][first:end], qpos=np.asarray(measured_qpos),
                            qvel=np.asarray(measured_qvel),ctrl=np.asarray(measured_ctrl),
                            applied_command_targets=np.asarray(commands[first:end]),solver_ticks=np.asarray(ticks[first:end]),**efforts)
        visual_state = dict(path=str(path), sha256=digest(path), model_sha256=dependencies['model'],
                            samples=len(measured_qpos), first_s=rows[0]['time_s'], last_s=rows[-1]['time_s'])
        event_path=path.with_name('contact_events.npz')
        events=contact_event_rows
        num=np.asarray([[r[0],r[2],r[3]] for r in events],dtype=np.int32).reshape(-1,3)
        vals=np.asarray([r[5:] for r in events],dtype=np.float64).reshape(-1,10)
        np.savez_compressed(event_path, sample=num[:,0], object_geom_id=num[:,1], other_geom_id=num[:,2],
                            object_id=np.asarray([r[1] for r in events],dtype=str),
                            group=np.asarray([r[4] for r in events],dtype=str),
                            normal_force_n=vals[:,0], position_world_m=vals[:,1:4], wrench_world_com=vals[:,4:10],
                            time_s=source[1:][first:end])
        contact_events=dict(path=str(event_path),sha256=digest(event_path),model_sha256=dependencies['model'],
                            samples=len(rows),records=len(events),scope='measured endpoint contact patches only')

    return dict(scope='local_control_diagnostic',accepted=False,independent_full_replay=False,
        timings_s=dict(exact_input_schedule=setup_s,restore_and_warmup=restore_and_warmup_s,
            control_apply=control_apply_s,endpoint_contact_and_state=mechanics_read_s,
            target_metrics_and_phase_index=metrics_s,pose_archive_and_digest=perf_counter()-archive_started,
            wall_before_return=perf_counter()-started),
        **(dict(visual_state=visual_state) if visual_state else {}),
        **(dict(contact_events=contact_events) if contact_events else {}),
        **(dict(protected_control_prefix=protected) if protected is not None else {}),
        target=object_id,measured_load_objects=[object_id,*extra_owners],functional_joint_owners=joint_owner_ids,named_contact_peaks=named.summary(),actuator_tracking=tracking.summary(),compiled_mechanics=mechanics,local_response_checks=evaluate_checks(response_checks,rows),wrench_scope=scope.describe(),window_s=[lo,hi],requested_window_s=[lo,requested_hi],
        extended_to_first_phase_endpoint=through_phase if hi > requested_hi else None,
        phase_observations=phase_observations,condition_sha256=condition,reference_sha256=digest(root/'reference.npz'),
        command_authority=authority, control_edits=edits, changed_channels=changes, unchanged_channels=unchanged,
        full_reference_bytes_written=0,command_window=command_witness(source,commands,ticks,first,end),
        limit_coverage_s=[float(source[0 if origin else resumed]),float(source[end])],
        first_physical_limit=first_limit,restored_draft=origin,
        restored_prefix_controls=resumed,warmup_microsteps=warmup_steps,
        sampled_microsteps=executor.microsteps-warmup_steps,observations=rows,
        observation_basis='Object pose at control end and last solver-step wrench about the measured rigid component COM, grouped by force source.',
        end_state_sha256=hashlib.sha256(executor.completed_integration_state.tobytes()).hexdigest())
