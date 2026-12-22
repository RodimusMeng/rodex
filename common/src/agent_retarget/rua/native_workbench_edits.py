"""Bind workbench-produced native edits to the reviewed task, model and parent trajectory."""
from pathlib import Path
import json
import numpy as np

from agent_retarget.common import digest
from .case_workbench import CaseWorkbench, relative_path

SCHEMA = 'rua.native_control_edits.v2'
LEGACY_SCHEMA = 'rua.native_control_edits.v1'


def workbench_finding(session, finding, prepared, task_card_sha256, phases, *, parent_execution=None):
    """Bind a decision to an immutable command result for the same source and native input."""
    bench = CaseWorkbench(Path(session), dict, dict, dict)
    if not isinstance(finding, dict):
        raise ValueError('workbench_evidence[] must be a finding object from a completed job.')
    if finding.get('basis') not in ('reference', 'parent_replay'):
        raise ValueError("workbench_evidence[].basis must be 'reference' for the compiled reference "
                         "or 'parent_replay' for a retained actual replay. Put the measured statement "
                         "in finding and the control decision in informs. Reuse the sealed job, path and digest.")
    for field in ('finding', 'informs'):
        if not isinstance(finding.get(field), str) or not finding[field].strip():
            raise ValueError(f'workbench_evidence[].{field} must be a nonempty string.')
    folder = bench.job(finding['job'])
    request_path, result_path = folder/'REQUEST.json', folder/'RESULT.json'
    if not result_path.is_file():
        raise ValueError('Poll this workbench job before citing a result.')
    request, result = [json.loads(path.read_text()) for path in (request_path, result_path)]
    job = finding['job']
    source_phase = request.get('phase_id')
    if result.get('status') != 'completed':
        raise ValueError(f'Workbench job {job} has status {result.get("status")!r} '
                         f'for phase {source_phase!r}. Inspect its result before citing a completed finding.')
    if finding['basis'] == 'reference' and source_phase not in phases:
        raise ValueError(f'Workbench job {job} completed for phase {source_phase!r}. '
                         f'This plan entry requires evidence for {sorted(phases)}. '
                         'Keep the receipt on its measured phase. For this entry cite an existing '
                         'result measured here, or run the measurement here if the decision depends on it.')
    artifact = relative_path(folder/'artifacts', finding['path'])
    recorded = result.get('artifact_sha256', {}).get(Path(finding['path']).as_posix())
    if not recorded or recorded != finding['sha256'] or not artifact.is_file() or digest(artifact) != recorded:
        raise ValueError('Cite the sealed result digest. Set declared_outputs on the original command and read its receipt.')
    prepared = Path(prepared)
    inputs = request['inputs']
    expected = {'compiled_model.mjb': digest(prepared/'model.mjb'),
                'compiled_reference.npz': digest(prepared/'reference.npz'),
                'task_card.json': task_card_sha256}
    seals = [request_path, result_path, artifact]
    if finding['basis'] == 'parent_replay':
        if parent_execution is None:
            raise ValueError('Select a bound actual replay to cite these measurements.')
        execution = Path(parent_execution)
        archive, receipt = execution/'execution.npz', execution/'EXECUTION.json'
        report = json.loads(receipt.read_bytes())
        archive_sha = digest(archive)
        protocol = execution/'protocol.json'
        refs = report['input_sha256']
        # An independently verified replay can reuse byte-identical draft
        # integration. The workbench mount label and scheduling tag do not
        # change the samples or prevent the owner comparing multiple nodes.
        if (not report.get('independently_replayed') or not report.get('full_source_coverage')
                or report.get('failure') or refs.get(archive.name) != archive_sha
                or refs.get('model.mjb') != expected['compiled_model.mjb']
                or refs.get('protocol.json') != digest(protocol)
                or json.loads(protocol.read_bytes()).get('reference_sha256') != expected['compiled_reference.npz']):
            raise ValueError('Use the sealed actual replay for this model and source reference.')
        if not any(row.get('sha256') == archive_sha for row in inputs.values()):
            raise ValueError(f'Workbench job {job} did not read the selected execution {archive_sha}. '
                             'Use the current or retained execution handle carrying that exact digest.')
        for name in ('compiled_model.mjb','task_card.json'):
            if name in inputs and inputs[name].get('sha256') != expected[name]:
                raise ValueError(f'Workbench job {job} references a different {name}.')
        seals.append(receipt)
    else:
        for name, wanted in expected.items():
            matched = inputs.get(name, {}).get('sha256') == wanted
            if name == 'compiled_reference.npz':
                matched |= inputs.get('parent_compiled_reference.npz', {}).get('sha256') == wanted
            if not matched:
                raise ValueError(f'Workbench job {job} requires the selected {name} ({wanted}) to support this reference finding.')
    return dict(phase_id=source_phase, basis=finding['basis'], job=job,
                finding=finding['finding'], informs=finding['informs'],
                seals=[dict(path=str(path), sha256=digest(path)) for path in seals])


def waypoint_rows(packet):
    """A declared raw delta proposal; never mistake sampled targets for deltas."""
    rows = packet if isinstance(packet,list) else packet.get('edits') if isinstance(packet,dict) and set(packet)=={'edits'} else None
    if isinstance(rows,list) and rows and all(isinstance(row,dict) and isinstance(row.get('name'),str)
        and row.get('channel') in ('position','command') and isinstance(row.get('delta_waypoints'),list)
        and row['delta_waypoints'] and 'sampled_command_targets' not in row for row in rows):
        return rows
    return None


def artifact_preflight(cycle, artifact, requested=None):
    """Resolve the recorded control parent, not the evidence that motivated it."""
    if artifact is None or requested is not None:
        return requested, False
    bench=CaseWorkbench(cycle.root/'session',dict,dict,dict)
    request,_,_=bench.reviewed_command(artifact['job'])
    parent=request.get('control_parent')
    if not parent:
        return requested,False
    def matches(files):
        return (files['reference.npz']['sha256']==parent['reference_sha256']
                and files['model.mjb']['sha256']==parent['model_sha256']
                and (not parent.get('reset_sha256') or files['INITIALIZATION.npz']['sha256']==parent['reset_sha256']))
    pid=parent.get('preflight_id')
    if pid in cycle.plans and matches(cycle.plans[pid]['trial_inputs']):
        return pid,False
    if cycle.pending and matches(cycle.pending['trial_inputs']):
        return cycle.pending['id'],False
    from .native_exploration import inputs
    if matches(inputs(cycle.parent)):
        return None,True
    candidates=[key for key,r in cycle.plans.items() if matches(r['trial_inputs'])]
    if candidates:
        # Physical bytes match exactly; prefer a stable identity without asking
        # the owner to repeat a preflight identifier for identical controls.
        return sorted(candidates)[0],False
    raise ValueError('The completed job has no retained exact control parent. Choose an existing parent before producing new edits.')


def artifact_phases(session, artifact):
    """Use a sealed packet's explicit source-node association when supplied."""
    if artifact is None:
        return None
    bench=CaseWorkbench(Path(session),dict,dict,dict)
    bench.reviewed_command(artifact['job'])
    target=relative_path(bench.job(artifact['job'])/'artifacts',artifact['path'])
    if digest(target)!=artifact['sha256']:
        raise ValueError('The selected control-edit result changed.')
    packet=json.loads(target.read_bytes())
    if isinstance(packet,dict) and packet.get('schema') in (SCHEMA,LEGACY_SCHEMA):
        return packet['phase_ids']
    return None


def load_control_edits(session, artifact, parent, task_card_sha256, phase_ids, *, probe_start_span=None, probe_spans=None):
    bench = CaseWorkbench(Path(session), lambda: {}, lambda: {}, lambda: {})
    job = artifact['job']
    request, _, receipt = bench.reviewed_command(job)
    folder = bench.job(job)
    target = relative_path(folder/'artifacts', artifact['path'])
    if not target.is_file() or digest(target) != artifact['sha256']:
        raise ValueError('The selected control-edit result changed. Inspect the completed job and bind its exact digest.')
    if not request['code']:
        recorded = json.loads((folder/'RESULT.json').read_bytes()).get('artifact_sha256', {})
        if recorded.get(Path(artifact['path']).as_posix()) != artifact['sha256']:
            raise ValueError('Bind the declared control-edit output of the completed inline Python job.')
    expected = {
        'compiled_model.mjb': digest(parent / 'model.mjb'),
        'compiled_reference.npz': digest(parent / 'reference.npz'),
        'task_card.json': task_card_sha256,
    }
    if selected:=request.get('control_parent'):
        if (selected['model_sha256']!=expected['compiled_model.mjb'] or
                selected['reference_sha256']!=expected['compiled_reference.npz'] or
                (selected.get('reset_sha256') and selected['reset_sha256']!=digest(parent/'INITIALIZATION.npz'))):
            raise ValueError('This job was constructed for a different exact control parent. Use its returned control_parent or explicitly bind the intended parent before computing.')
    packet = json.loads(target.read_text())
    # A waypoint-only file is an editable proposal. Its completed workbench
    # receipt and this call establish the same parent and affected source nodes.
    waypoint_edits = waypoint_rows(packet)
    if waypoint_edits is not None:
        recorded = json.loads((folder/'RESULT.json').read_bytes()).get('artifact_sha256', {})
        if (Path(artifact['path']).as_posix() not in request.get('declared_outputs',())
                or recorded.get(Path(artifact['path']).as_posix()) != artifact['sha256']):
            raise ValueError('Use the declared and sealed waypoint output of this completed job.')
        # An older sealed waypoint list can be consumed from this same
        # session if the exact mounted model/reference/task snapshots below
        # prove the selected parent. No raw unstaged or unsealed array passes.
        packet = dict(schema=LEGACY_SCHEMA, bindings=expected, phase_ids=list(phase_ids), edits=waypoint_edits)
    if not isinstance(packet, dict) or not isinstance(packet.get('bindings'), dict):
        raise ValueError(
            'Export a native control-edit JSON object with schema, bindings, phase_ids and edits. '
            'Put a bare list of waypoint deltas in edits, and bind the exact mounted model, '
            'reference, task card and required initialization from this workbench job. '
            'For proposed waypoint deltas use agent_retarget.rua.native_workbench_edits.write_waypoint_control_edits '
            'in the workbench (import from agent_retarget.rua.native_workbench_edits). For sampled commands use write_control_edits.'
        )
    if 'compiled_INITIALIZATION.npz' in packet.get('bindings', {}):
        expected['compiled_INITIALIZATION.npz'] = digest(parent / 'INITIALIZATION.npz')
    for name, sha in expected.items():
        candidates = [name]
        if name == 'compiled_model.mjb' and waypoint_edits is not None:
            candidates.append('actual_model.mjb')
        if name == 'compiled_reference.npz':
            candidates.append('parent_compiled_reference.npz')
        import re
        role=name.removeprefix('compiled_')
        candidates.extend(h for h in request['inputs'] if re.fullmatch(r'(?:probe_[0-9a-f]{20}_[0-9a-f]{64}|preflight_[0-9a-f]{64}|draft_[0-9a-f]{64})_'+re.escape(role),h))
        if not any(request['inputs'].get(handle, {}).get('sha256') == sha
                and (folder/'inputs'/handle).is_file() and digest(folder/'inputs'/handle)==sha for handle in candidates):
            raise ValueError(f'The exact selected parent {name} is not among the mounted inputs. Use run_case_command(control_output=...) to bind the current reference automatically, or mount the selected probe model and reference explicitly; never substitute a different parent.')
    if packet.get('schema') not in (SCHEMA, LEGACY_SCHEMA) or packet.get('bindings') != expected:
        raise ValueError('Write a native control-edit packet using the exact mounted model, reference, task card and any required initialization digests.')
    edits = packet.get('edits')
    declared=packet.get('phase_ids', [])
    observation_only=False
    if sorted(declared) != sorted(phase_ids):
        # A later measurement endpoint does not extend the sealed control. Only
        # sampled edits returning to the parent inside the first node qualify.
        legacy_scope=(probe_start_span is not None and len(phase_ids)==2 and declared==phase_ids[:1])
        subsets=(probe_spans is not None and bool(declared) and len(declared)==len(set(declared))
                 and all(p in probe_spans for p in declared))
        if (not (legacy_scope or subsets) or packet['schema']!=SCHEMA):
            raise ValueError(
                f'Control packet changes {declared}, but this trial covers {phase_ids}. '
                'For a local probe export the correction for the measured phases, blending back '
                'to the parent inside its declared control scope. Use a draft to test the complete packet.')
        observation_only=True
    if not isinstance(edits, list) or not edits or any(not isinstance(row, dict) for row in edits):
        raise ValueError('Supply a nonempty list of mapped native control edits in the case command result.')
    if packet['schema'] == SCHEMA:
        missing = [f'edits[{index}] ({row.get("channel")} {row.get("name")})'
                   for index, row in enumerate(edits) if 'sampled_command_targets' not in row]
        if missing:
            raise ValueError('Sampled v2 control packet is missing actual sampled_command_targets on '
                             + ', '.join(missing)
                             + '. Export the tested native samples or, when the artifact genuinely specifies '
                             'only the existing waypoint deltas, write it as rua.native_control_edits.v1. '
                             'Do not label waypoint deltas as executed setpoints.')
    if observation_only:
        spans=[list(probe_start_span)] if probe_spans is None else sorted(
            [list(probe_spans[p]) for p in declared])
        merged=[]
        for lo,hi in spans:
            if merged and lo<=merged[-1][1]+1e-9:merged[-1][1]=max(hi,merged[-1][1])
            else:merged.append([lo,hi])
        trailing=declared[-1]!=phase_ids[-1]
        for row in edits:
            waypoints=row.get('delta_waypoints')
            if (not isinstance(waypoints,list) or len(waypoints)<2 or
                any(not isinstance(v,list) or len(v)!=2 for v in waypoints)
                or not any(lo-1e-9<=waypoints[0][0]<waypoints[-1][0]<=hi+1e-9 for lo,hi in merged)
                or (trailing and (waypoints[0][1]!=0 or waypoints[-1][1]!=0))):
                raise ValueError('The sampled correction must stay inside its declared control phases; a later observation alone does not change the parent.')
    return edits, dict(**artifact, request_sha256=receipt['request_sha256'], result_sha256=receipt['result_sha256'],
                       **(dict(control_phases=declared,observe_only_through=phase_ids[-1]) if observation_only else {}))


def write_waypoint_control_edits(inputs, output, phase_ids, edits, *, reference_handle='compiled_reference.npz'):
    # Bind the proposal to the selected parent without claiming execution.
    if reference_handle not in ('compiled_reference.npz', 'parent_compiled_reference.npz'):
        # A probe/preflight selection may expose this exact parent with a
        # long handle. The source GT and a different parent's bytes never
        # authorize an edit. The consumer independently checks the parent.
        import re
        if (not isinstance(reference_handle,str)
                or not re.fullmatch(r'preflight_[0-9a-f]{64}_reference[.]npz',reference_handle)):
            raise ValueError('Select a compiled current or parent reference from the workbench.')
        root=Path(inputs)
        selected=root/reference_handle
        if not selected.is_file() or selected.is_symlink():
            raise ValueError('Select the mounted preflight reference for this job.')
        proof=digest(selected)
        names=('compiled_reference.npz','parent_compiled_reference.npz')
        reference_handle=next((n for n in names if (root/n).is_file() and digest(root/n)==proof),None)
        if reference_handle is None:
            raise ValueError('The selected preflight does not match the mounted control parent.')
    if not isinstance(edits, list) or not edits or any(
            not isinstance(row, dict) or 'delta_waypoints' not in row
            or 'sampled_command_targets' in row for row in edits):
        raise ValueError('Pass waypoint edits. Use write_control_edits for sampled commands.')
    phases = list(phase_ids)
    if not phases or any(not isinstance(phase, str) or not phase for phase in phases):
        raise ValueError('Supply the affected source phase IDs.')
    inputs, output = Path(inputs), Path(output)
    bindings = {name: digest(inputs/name) for name in ('compiled_model.mjb', 'task_card.json')}
    bindings['compiled_reference.npz'] = digest(inputs/reference_handle)
    output.write_text(json.dumps(dict(schema=LEGACY_SCHEMA, bindings=bindings, phase_ids=phases, edits=edits),
                                 separators=(',', ':'), allow_nan=False))
    return dict(path=output.name, sha256=digest(output), reference_version=bindings['compiled_reference.npz'])


def canonical_control_targets(model, proposed_controls):
    """Use the same compiled actuator ranges as native control_schedule before a diagnostic."""
    values = np.asarray(proposed_controls, dtype=float)
    if values.ndim == 0 or values.shape[-1] != model.nu or not np.isfinite(values).all():
        raise ValueError('Supply finite native actuator targets in the compiled actuator order.')
    result = values.copy()
    limited = model.actuator_ctrllimited.astype(bool)
    lower, upper = model.actuator_ctrlrange[limited, 0], model.actuator_ctrlrange[limited, 1]
    result[..., limited] = np.clip(result[..., limited], lower, upper)
    difference = np.abs(result-values)
    return result, dict(changed_values=int(np.count_nonzero(difference)),
                        maximum_target_excess=float(difference.max(initial=0.0)))


def _parent_commands(model, inputs, reference, bindings):
    from .native_initial_boundary import reference_commands
    name = 'compiled_INITIALIZATION.npz'
    commands = reference_commands(model, reference, inputs/name)
    if 'position_command_targets' not in reference:
        bindings[name] = digest(inputs/name)
    return commands


def _channel_samples(clock, start_values, target_values, channel, name, *, compact=False):
    offsets = target_values - start_values
    active = np.flatnonzero(offsets != 0.)
    if not len(active):
        return []
    if active[0] == 0:
        raise ValueError('The initial state cannot be changed by this operation edit.')
    runs = [active] if compact else np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    windows = []
    for run in runs:
        first, last = int(run[0])-1, min(len(clock)-1, int(run[-1])+1)
        if windows and first <= windows[-1][1]:
            windows[-1][1] = last
        else:
            windows.append([first, last])
    rows = []
    for first, last in windows:
        window = slice(first, last+1)
        rows.append(dict(channel=channel, name=name,
                         delta_waypoints=np.column_stack((clock[window], offsets[window])).tolist(),
                         sampled_command_targets=target_values[window].tolist()))
    return rows


def write_control_edits(inputs, output, phase_ids, proposed_controls, source_time_s, *, target_channel='position', compact=False):
    """Write source-clock offsets and the exact tested setpoints for changed robot drives.

    proposed_controls contains a command at each post-initial control timestamp; the
    initial state is supplied by the parent. Set compact=True when all intervening
    phases are reviewed, to bind one exact sample range per changed drive. Use 'command' for drive-only changes,
    or 'position' for coordinated scalar motion and unit position-drive targets.
    """
    import mujoco as mj

    inputs, output = Path(inputs), Path(output)
    names = ('compiled_model.mjb', 'compiled_reference.npz', 'task_card.json')
    bindings = {name: digest(inputs / name) for name in names}
    model = mj.MjModel.from_binary_path(str(inputs / names[0]))
    with np.load(inputs / names[1], allow_pickle=False) as reference:
        clock = reference['time_s']
        commands = _parent_commands(model, inputs, reference, bindings)
    times = np.asarray(source_time_s)
    target = np.asarray(proposed_controls)
    if (times.shape != clock[1:].shape or not np.allclose(times, clock[1:], atol=1e-9, rtol=0)
            or target.shape != commands[1:].shape or not np.isfinite(target).all()):
        raise ValueError('Supply finite native commands for each post-initial sample on the exact parent source clock.')
    if target_channel not in ('position', 'command'):
        raise ValueError('Choose position or command for the known scalar robot drives.')
    offsets = np.vstack([np.zeros(model.nu), target - commands[1:]])
    edits = []
    exact_targets = np.vstack([commands[0], target])
    for actuator in np.flatnonzero(np.any(target != commands[1:], axis=0)):
        if model.actuator_trntype[actuator] != mj.mjtTrn.mjTRN_JOINT:
            raise ValueError('Use mapped scalar robot joint drives.')
        joint = int(model.actuator_trnid[actuator, 0])
        if model.jnt_type[joint] not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
            raise ValueError('Select independently mapped scalar wrist and finger drives.')
        name = model.joint(joint).name if target_channel == 'position' else model.actuator(actuator).name
        edits.extend(_channel_samples(clock, commands[:, actuator], exact_targets[:, actuator], target_channel, name, compact=compact))
    if not edits:
        raise ValueError('The proposed control repeats the selected parent at every sample.')
    result = dict(schema=SCHEMA, bindings=bindings, phase_ids=list(phase_ids), edits=edits)
    _, range_observation = canonical_control_targets(model, target)
    output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    return dict(path=output.name, sha256=digest(output),
                formal_range_observation=range_observation, drives=len({edit['name'] for edit in edits}), changed_source_samples=int(np.any(offsets != 0., axis=1).sum()))


def _kept_probe_commands(root, model, reference, commands, result, times):
    """Recover a caller-selected drive-only trial using the original edit math, without physics."""
    import re
    from .native_operation_edits import edited_reference
    from .control_rehearsal import command_witness

    path=Path(result)
    if path.parent==Path('.'):
        path=root/path
    if (path.parent!=root or not re.fullmatch(r'probe_[0-9a-f]{20}_[0-9a-f]{64}_result[.]json',path.name)
            or path.is_symlink()):
        raise ValueError('keep_probe requires the mounted result.json of your chosen control probe.')
    prefix=path.name.removesuffix('result.json')
    trace=json.loads(path.read_bytes())
    view=trace.get('visual_state') or {}
    poses=root/(prefix+'poses.npz')
    binding=root/(prefix+'BINDINGS.json')
    if (trace.get('scope')!='local_control_diagnostic'
            or digest(root/'compiled_reference.npz')!=trace.get('reference_sha256')
            or digest(root/'compiled_model.mjb')!=view.get('model_sha256')
            or digest(poses)!=view.get('sha256')
            or digest(binding)!=digest(root/'compiled_BINDINGS.json')):
        raise ValueError('The selected probe, poses, model, binding table and control parent must match.')
    edits=trace.get('control_edits')
    if not isinstance(edits,list) or not edits or any(e.get('channel')!='command' for e in edits):
        raise ValueError('Use keep_probe for a drive-only probe. For pose edits use stage_operation_control_probe first.')
    bodies=json.loads(binding.read_bytes())
    if isinstance(bodies,dict):bodies=bodies['objects']
    if not isinstance(bodies,list) or not bodies or not all(
            int(row['body_id'])==model.body(row['body_name']).id for row in bodies):
        raise ValueError('Use the binding table belonging to the selected model.')
    with np.load(poses,allow_pickle=False) as archive:
        measured=archive['ctrl']
        clock=archive['reference_source_time_s']
        ticks=archive['solver_ticks']
        if (not np.array_equal(measured,archive['applied_command_targets'])
                or not np.array_equal(clock,archive['time_s'])):
            raise ValueError('Probe endpoint controls and applied targets must agree.')
    complete=reference['time_s']
    start=int(np.searchsorted(complete,clock[0]))
    stop=start+len(clock)
    if (start<1 or ticks.shape!=clock.shape or not np.array_equal(complete[start:stop],clock)
            or times[0]<clock[0] or times[-1]>clock[-1]
            or command_witness(complete[start-1:stop],measured,ticks,0,len(clock))!=trace.get('command_window')):
        raise ValueError('Use the exact probe clock, measured commands and solver ticks.')
    original=dict(time_s=complete,qpos=reference['qpos'],qvel=reference['qvel'],position_command_targets=commands)
    trial,_=edited_reference(root,model,bodies,original,edits,[],exploratory=True,skipped=[])
    kept=trial['position_command_targets']
    if (not np.array_equal(kept[:start],commands[:start]) or not np.array_equal(kept[stop:],commands[stop:])):
        raise ValueError('Edits outside the measured window require stage_operation_control_probe first.')
    if not np.array_equal(canonical_control_targets(model,kept[start:stop])[0],measured):
        raise ValueError('Reconstructed drive targets disagree with the measured probe.')
    return kept


def write_applied_edits(inputs, output, phase_ids, proposed, times=None, *, parent_applied=None, compact=False, keep_probe=None):
    """Export a tested slice of applied command targets. Never add its offsets to a raw saturated drive.

    Arrays are (len(times),nu), on the selected parent's contiguous post-initial source clock.
    parent_applied matches executed drives exactly. The exact raw parent also works only
    if every range-limited sample is untouched. Unchanged applied samples preserve
    their original raw targets. Raw proposals and any range excess remain visible to the executor.
    With keep_probe=result, explicitly retain the command-only edits of that measured probe
    on its exact reference before applying the new slice. The new artifact remains untested.
    """
    import mujoco as mj
    # guide_grip / guide_relative_grip already return an exact slice. Accept
    # that result directly, also when the caller supplies the enclosing probe.
    if isinstance(proposed,dict):
        bundle=proposed
        if set(bundle)!={'proposed','times','parent_applied'}:
            raise ValueError('Use guide_grip result or an explicit applied control array.')
        if times is not None or parent_applied is not None:
            if times is None or parent_applied is None:
                raise ValueError('Supply both enclosing measured times and controls, or the guide result alone.')
            clock=np.asarray(times,float);base=np.asarray(parent_applied,float);t=np.asarray(bundle['times'],float)
            if clock.ndim!=1 or t.ndim!=1 or not len(t) or base.ndim!=2 or len(base)!=len(clock):
                raise ValueError('Choose aligned enclosing control samples.')
            i=int(np.searchsorted(clock,t[0]-1e-9));sl=slice(i,i+len(t))
            if not np.array_equal(clock[sl],t) or not np.array_equal(base[sl],bundle['parent_applied']):
                raise ValueError('The enclosing control archive does not contain the exact guide result.')
        proposed,times,parent_applied=(bundle[k] for k in ('proposed','times','parent_applied'))
    root=Path(inputs)
    model=mj.MjModel.from_binary_path(str(root/'compiled_model.mjb'))
    s=np.asarray(times,float)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or np.any(np.diff(s)<=0):
        raise ValueError('Use a nonempty contiguous post-initial source clock.')
    with np.load(root/'compiled_reference.npz',allow_pickle=False) as ref:
        commands=_parent_commands(model,root,ref,{})
        if keep_probe is not None:
            commands=_kept_probe_commands(root,model,ref,commands,keep_probe,s)
        raw=commands[1:].copy()
        clock=ref['time_s'][1:]
    i=int(np.searchsorted(clock,s[0]-1e-9))
    span=slice(i,i+len(s))
    if clock[span].shape!=s.shape or not np.allclose(clock[span],s,atol=1e-9,rtol=0):
        raise ValueError('Use the selected parent clock without resampling or padding.')
    base=canonical_control_targets(model,raw[span])[0]
    u=np.asarray(proposed,float)
    if u.shape!=base.shape:raise ValueError('Expected one target per actuator at every selected time.')
    unchanged_excess=0
    if not np.array_equal(base,parent_applied):
        # A full unmodified reference_commands array is a stronger identity
        # witness than its range-limited projection. No edited sample may
        # differ between the two baselines. Never mix the two representations.
        limited=raw[span]!=base
        if (keep_probe is not None or not np.array_equal(raw[span],parent_applied)
                or not np.array_equal(u[limited],raw[span][limited])):
            raise ValueError('Use exact applied targets, e.g. p["ctrl"] on p["time_s"]. For raw reference_commands use write_control_edits(...,target_channel="command"). To retain a drive-only probe on its exact parent pass keep_probe=result. For pose or wider edits use stage_operation_control_probe.')
        unchanged_excess=int(np.count_nonzero(limited))
    applied,limits=canonical_control_targets(model,u)
    active=applied!=base
    if not active.any():raise ValueError('No applied control change after range limits.')
    raw[span][active]=u[active]
    result=write_control_edits(root,output,phase_ids,raw,clock,target_channel='command',compact=compact)
    if unchanged_excess:limits=dict(limits,unchanged_parent_excess=unchanged_excess)
    return dict(result,proposed_range_observation=limits)


def write_replayed_control_edits(inputs, output, phase_ids, archive, *, execution_sha256,
                                 model_sha256, join_s=.06):
    """Export a verified measured action. Repair infeasible FK windows while retaining the tested servo stream.

    The SHA-256 values must come from the selected execution and native-model receipt.
    Only independently driven scalar robot joints can be touched. Forces and free poses are never written.
    For command-only experiments use write_control_edits with target_channel='command'.
    """
    import mujoco as mj

    inputs, output, archive = map(Path, (inputs, output, archive))
    model_path = inputs/'compiled_model.mjb'
    if digest(archive) != execution_sha256 or digest(model_path) != model_sha256:
        raise ValueError('Select the measured execution archive and model named in the same verified replay receipt.')
    if not np.isfinite(join_s) or join_s <= 0.:
        raise ValueError('The FK transition window must have a finite positive duration.')
    model = mj.MjModel.from_binary_path(str(model_path))
    bindings = {n:digest(inputs/n) for n in ('compiled_model.mjb', 'compiled_reference.npz', 'task_card.json')}
    with np.load(inputs/'compiled_reference.npz', allow_pickle=False) as ref, np.load(archive, allow_pickle=False) as real:
        clock, base, poses = ref['time_s'], _parent_commands(model, inputs, ref, bindings), ref['qpos']
        times, tested, achieved = real['reference_source_time_s'], real['ctrl'], real['qpos']
    if (clock.ndim != 1 or len(clock) < 2 or not np.all(np.diff(clock) > 0.)
            or times.shape != clock[1:].shape or not np.allclose(times, clock[1:], atol=1e-9, rtol=0)
            or base.shape != (len(clock), model.nu) or tested.shape != base[1:].shape
            or poses.shape != (len(clock), model.nq) or achieved.shape != poses[1:].shape
            or not all(np.isfinite(a).all() for a in (clock, base, tested, poses, achieved))):
        raise ValueError('Replay states, commands and the selected parent must share a finite native source clock and coordinate layout.')
    commands = np.vstack((base[0], tested))
    changed = np.flatnonzero(np.any(commands != base, axis=0))
    if not len(changed):
        raise ValueError('The replay repeats the parent setpoints at every source sample.')
    edits, repairs = [], []
    for drive in changed:
        joint = int(model.actuator_trnid[drive, 0])
        if (model.actuator_trntype[drive] != mj.mjtTrn.mjTRN_JOINT
                or model.jnt_type[joint] not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
                or np.count_nonzero((model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                                    & (model.actuator_trnid[:, 0] == joint)) != 1
                or model.actuator_biastype[drive] != mj.mjtBias.mjBIAS_AFFINE
                or not np.isclose(model.actuator_gear[drive, 0], 1.)
                or not np.isclose(model.actuator_biasprm[drive, 1], -model.actuator_gainprm[drive, 0])):
            raise ValueError('Resolve each scalar joint to one native unit position actuator before rebinding measured FK.')
        name, column = model.joint(joint).name, int(model.jnt_qposadr[joint])
        before, original, final = poses[:, column], base[:, drive], commands[:, drive]
        proposed = before + (final-original)
        lo, hi = model.jnt_range[joint]
        bad = np.flatnonzero((proposed < lo) | (proposed > hi)) if model.jnt_limited[joint] else []
        if not len(bad):
            edits.extend(_channel_samples(clock, original, final, 'position', name))
            continue
        if bad[0] == 0:
            raise ValueError(f'{name} starts outside its native joint range. Inspect the selected initial state.')
        # Locate the two nearest violating samples in the sorted clock without constructing a frame-by-frame matrix.
        nearest = np.searchsorted(clock[bad], clock)
        t0 = clock[bad[np.clip(nearest-1, 0, len(bad)-1)]]
        t1 = clock[bad[np.clip(nearest, 0, len(bad)-1)]]
        local = np.clip(1.-np.minimum(abs(clock-t0), abs(clock-t1))/join_s, 0., 1.)
        local *= local*(3.-2.*local)
        local[0] = 0.
        measured = np.r_[before[0], achieved[:, column]]
        goal = proposed + local*(np.clip(measured, lo, hi)-proposed)
        api_position = original + (goal-before)
        edits.extend(_channel_samples(clock, original, api_position, 'position', name))
        edits.extend(_channel_samples(clock, api_position, final, 'command', model.actuator(drive).name))
        repairs.append(dict(joint=name, actuator=model.actuator(drive).name,
                            first_outside_source_s=float(clock[bad[0]]), last_outside_source_s=float(clock[bad[-1]]),
                            joint_range=[float(lo), float(hi)], original_range=[float(proposed.min()), float(proposed.max())],
                            achieved_range=[float(measured.min()), float(measured.max())], joined_range=[float(goal.min()), float(goal.max())]))
    packet = dict(schema=SCHEMA, bindings=bindings, phase_ids=list(phase_ids), edits=edits)
    output.write_text(json.dumps(packet, separators=(',', ':'), allow_nan=False))
    return dict(path=output.name, sha256=digest(output), model_sha256=model_sha256,
                execution_sha256=execution_sha256, repaired_fk=repairs, drives=len(changed),
                changed_source_samples=int(np.any(commands != base, axis=1).sum()))

