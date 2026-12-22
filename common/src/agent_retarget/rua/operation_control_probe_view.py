"""Expose already-sealed short-window physics through the native operation tool surface."""
import json
from pathlib import Path
import re

from agent_retarget.common import verified_digest


def sealed_probe(preflight, phase_id, probe_id):
    if not isinstance(probe_id, str) or re.fullmatch(r'[a-f0-9]{64}', probe_id) is None:
        raise ValueError('Use the complete probe_id from the active candidate.')
    folder = Path(preflight['intent']['path']).parent / 'control_windows' / probe_id
    result = folder / 'result.json'
    completion = folder / 'completed.json'
    if not completion.is_file():
        raise ValueError('That real-control probe is not sealed for this candidate.')
    seal = json.loads(completion.read_text())
    if seal['path'] != str(result) or verified_digest(result) != seal['sha256']:
        raise ValueError('Retained control-window result changed.')
    data = json.loads(result.read_text())
    phase = (data.get('phase_observations', {}).get(phase_id) if phase_id is not None else
             next((p for p in data.get('phase_observations', {}).values() if p.get('samples')), None))
    if (data.get('scope') != 'local_control_diagnostic' or
            data.get('reference_sha256') != preflight['candidate']['reference_version'] or
            not data.get('observations') or (phase_id is not None and (not phase or not phase.get('samples')))):
        raise ValueError('The probe does not cover this phase and staged reference.')
    return data, seal


def contact_visual_state(preflight, phase_id, probe_id):
    data, seal = sealed_probe(preflight, phase_id, probe_id)
    artifact = data.get('visual_state')
    if artifact is None:
        raise ValueError('This older probe did not record poses. Replay its bounded window once for actual imagery.')
    path = Path(seal['path']).with_name('poses.npz')
    if (artifact['path'] != str(path) or artifact['model_sha256'] != preflight['trial_inputs']['model.mjb']['sha256']
            or verified_digest(path) != artifact['sha256']):
        raise ValueError('Stored probe poses differ from the sealed model or execution.')
    return dict(artifact, matches_staged_controls=not data.get('control_edits'))


def probe_input_bindings(preflight, probe_id, data, seal):
    """Existing case-local artifact identities; no copying or replay."""
    prefix = f"probe_{preflight['id'][:20]}_{probe_id}_"
    from .object_first_policy import public_receipt
    physical=Path(seal['path'])
    if 'target_surface_metrics' in data or any('target_surface_metrics' in v for v in data.get('phase_observations',{}).values()):
        physical=public_receipt(physical,physical.parent/'physical_view')
    out = {'result.json': dict(path=str(physical), sha256=seal['sha256'] if str(physical)==seal['path'] else verified_digest(physical))}
    for field, name in (('visual_state','poses.npz'), ('contact_events','contact_events.npz')):
        item = data.get(field)
        if item:
            path = Path(seal['path']).with_name(name)
            if (item['path'] != str(path) or item['model_sha256'] != preflight['trial_inputs']['model.mjb']['sha256']):
                raise ValueError('Probe attachment identity changed.')
            out[name] = dict(path=str(path), sha256=item['sha256'])
    for name in ('model.mjb','reference.npz','INITIALIZATION.npz','BINDINGS.json'):
        if name in preflight['trial_inputs']:
            out[name] = preflight['trial_inputs'][name]
    return {prefix+name: value for name,value in out.items()}


def probe_workbench_cards(preflight, probe_id, data, seal):
    return {name.rsplit('_',1)[-1] if not name.endswith('contact_events.npz') else 'contact_events.npz':
            dict(handle=name, mount_path='/inputs/'+name, sha256=v['sha256'])
            for name,v in probe_input_bindings(preflight,probe_id,data,seal).items()}


def resolve_probe_input(plans, handle, check):
    match = re.fullmatch(r'probe_([0-9a-f]{20})_([0-9a-f]{64})_(result[.]json|poses[.]npz|contact_events[.]npz|model[.]mjb|reference[.]npz|INITIALIZATION[.]npz|BINDINGS[.]json)', handle)
    if not match:
        return None
    candidates=[p for k,p in plans.items() if k.startswith(match[1])]
    if len(candidates)!=1:
        raise ValueError('Use one unique retained preflight and probe handle.')
    preflight=candidates[0]
    check(preflight)
    data,seal=sealed_probe(preflight,None,match[2])
    resolved=probe_input_bindings(preflight,match[2],data,seal).get(handle)
    if resolved and verified_digest(Path(resolved['path'])) != resolved['sha256']:
        raise ValueError('The sealed probe attachment changed.')
    return dict(resolved,preflight_id=preflight['id'],reference_version=data['reference_sha256']) if resolved else None


def read(preflight, phase_id, object_id, probe_id=None, analysis=None):
    if analysis is not None:
        return analyze(preflight, phase_id, object_id, probe_id, analysis)
    root=Path(preflight['intent']['path']).parent/'control_windows'
    if probe_id is not None:
        if not isinstance(probe_id,str) or re.fullmatch(r'[a-f0-9]{64}',probe_id) is None:
            raise ValueError('Use the complete probe_id returned for this prepared candidate.')
        completion=root/probe_id/'completed.json'
        paths=[completion] if completion.is_file() else []
    else:
        paths=sorted(root.glob('*/completed.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    results=[]
    for completion in paths:
        seal=json.loads(completion.read_bytes())
        result=completion.parent/'result.json'
        if seal['path']!=str(result) or verified_digest(result)!=seal['sha256']:
            raise ValueError('Stored short-window result changed after its physics execution.')
        data=json.loads(result.read_bytes())
        phase=data['phase_observations'].get(phase_id)
        if (not phase or data['target']!=object_id or data['scope']!='local_control_diagnostic'
                or data['reference_sha256']!=preflight['candidate']['reference_version']):
            continue
        a,b=phase['first_endpoint'],phase['last_endpoint']
        points=[row for row in data['observations'] if a<=row['endpoint']<=b]
        if not points:
            continue
        fields=('time_s','position_m','quaternion_wxyz','wrenches_world_com','functional_joints',
                'gravity_force_world_n','wrench_origin_world_m')
        samples=[points[i] for i in sorted({0,len(points)//2,len(points)-1})]
        from .operation_workspace import short_experiment
        results.append(dict(experiment=short_experiment(preflight,phase_id,None,completion.parent.name,data,seal['sha256']),
            probe_id=completion.parent.name,artifact_sha256=seal['sha256'],
            workbench_inputs=probe_workbench_cards(preflight,completion.parent.name,data,seal),
            preflight_id=preflight['id'],reference_version=data['reference_sha256'],phase_id=phase_id,
            object_id=object_id,window_s=phase['window_s'],samples=len(points),
            tested_edits=(data['control_edits'] if len(json.dumps(data['control_edits']))<=1600 else None),
            control_archive=probe_workbench_cards(preflight,completion.parent.name,data,seal)['result.json'],local_checks=data['local_response_checks'],
            probe_actions=probe_actions(dict(preflight_id=preflight['id'],phase_id=phase_id,
                object_id=object_id,probe_id=completion.parent.name,window_s=phase['window_s'],
                has_poses=bool(data.get('visual_state'))),bool(data['changed_channels'])),
            named_contact_peaks=data.get('named_contact_peaks',{}),
            actuator_tracking=data.get('actuator_tracking', {}),
            representative_rows=[{k:r[k] for k in fields if k in r} for r in samples],
            observation_basis=data['observation_basis']))
        if len(results)==(1 if probe_id is not None else 3):
            break
    return dict(status='measured' if results else 'no_matching_probe',
                independent_full_replay=False,task_accepted=False,probes=results,
                next='Use this phase-bound diagnosis to choose the next control hypothesis.'
                     if results else 'Probe the same named preflight, source window and object with real control.')



def phase_terminal_samples(result):
    """Select the actual last endpoint already witnessed within each phase."""
    ends = {phase['last_endpoint']: phase_id for phase_id, phase in
            result['phase_observations'].items() if phase.get('samples')}
    # A shared endpoint may belong to both sides of a phase boundary.
    points = {sample['endpoint']: sample for sample in result['observations']
              if sample['endpoint'] in ends}
    fields = ('endpoint','time_s','position_m','quaternion_wxyz','wrenches_world_com',
              'gravity_force_world_n','functional_joints')
    return {phase_id: {field: points[phase['last_endpoint']][field] for field in fields
                       if field in points[phase['last_endpoint']]}
            for phase_id,phase in result['phase_observations'].items()
            if phase['last_endpoint'] in points}


def _source_contact(operation, phases, object_id, at_s):
    candidates = []
    for phase_id in phases:
        phase = operation.phases[phase_id]
        for frame in phase.get("key_hand_states", ()):
            contacts = [edge for edge in phase.get("contacts", ()) if edge["entity_id"] == object_id
                        and frame["frame"] in edge["relation"].get("frames", ())]
            actions = [row for row in frame.get("actions", ()) if row["entity_id"] == object_id]
            if not contacts and not actions:
                continue
            rank = (not bool(contacts), abs(operation.clock[frame["frame"]] - at_s))
            candidates.append((rank, phase_id, frame["frame"], contacts, actions))
    if not candidates:
        return dict(status="no_reviewed_hand_frame_for_this_object")
    _, phase_id, frame, contacts, actions = min(candidates, key=lambda row: row[0])
    source = operation.hand_state(phase_id, frame)
    sides = {edge["hand"] for edge in contacts}
    sides.update(actor for action in actions for actor in action.get("actors", ()))
    hands = []
    for hand in source["hands"]:
        if hand["hand"] not in sides:
            continue
        fingers = []
        for finger in hand["fingers"]:
            digit = finger["digit"]
            surfaces = [dict(segment=unit["segment"], hand_surface=edge["hand_surface"],
                             object_side=edge["object_side"], observation=edge["observation"])
                        for unit in finger["units"] for edge in unit["contacts"] if edge["entity_id"] == object_id]
            if surfaces or digit in ("thumb", "index"):
                fingers.append(dict(digit=digit, role=finger["role"], observed_material_surfaces=surfaces))
        hands.append(dict(hand=hand["hand"], whole_hand=hand["whole_hand"], wrist=hand["wrist_orientation"],
                          palm=hand["palm_orientation"], fingers=fingers))
    return dict(phase_id=phase_id, source_frame=frame, source_time_s=source["source_time_s"],
                relations=contacts, hands=hands)


def object_decision_context(operation, phase_id, data):
    """Bind the failed object check, compiled component, observed control and source contact."""
    checked = [row for row in data.get("local_response_checks", ()) if not row["supported"]]
    if not checked:
        return None
    failure = min(checked, key=lambda row: row["check"]["window_s"][-1])
    check = failure["check"]
    joint = check.get("functional_joint")
    owner = data["functional_joint_owners"].get(joint) or data["target"]
    local = data.get("named_contact_peaks", {}).get(owner, ())
    at_s = min((item["first_s"] for item in local), default=check["window_s"][0])
    phases = tuple(dict.fromkeys((phase_id, check["phase_id"])))
    source = _source_contact(operation, phases, owner, at_s)
    physical = data.get("compiled_mechanics", {}).get(owner, {})
    pair = sorted(local, key=lambda item: (-item["strongest"]["normal_N"], item["hand_geom"]))[:2]
    tracking = data.get("actuator_tracking", {}).get("peak_tracking_error", {})
    return dict(check_id=check.get("source_check_id"), response_phase=check["phase_id"],
                goal={key: check[key] for key in ("measure", "min", "max", "window_s", "basis") if key in check},
                measured_value=failure.get("value"), compiled_object_id=owner, compiled_mechanics=physical,
                revision_method="object-action",
                source_hand=source, actual_contact_pairs=pair,
                largest_measured_linear_servo_errors=tracking.get("linear", ())[:2],
                next="Use this object check and the actual contact or tracking evidence to select a distinct control change. "
                     "After the real short window satisfies the source target and protects its dependency, carry the exact control into the staged replay.")


def same_window_response(previous, current):
    """Diff adjacent *actual* endpoints, never select an edit or infer the grip from the channels."""
    import math
    if not previous or not current.get('probe_id') or not previous.get('probe_id') or previous['probe_id']==current['probe_id']:return None
    for k in ('preflight_id','reference_version','phase_id','object_id','window_s'):
        if not current.get(k) or current[k]!=previous.get(k):return None
    a,b=previous.get('last') or {},current.get('last') or {}
    if a.get('time_s') is None or a['time_s']!=b.get('time_s'):return None
    def vector(v):
        return isinstance(v,list) and len(v)==3 and all(type(c) in (int,float) and math.isfinite(c) for c in v)
    if not all(vector(x.get('position_m')) for x in (a,b)):return None
    delta=[round(1000*(v-u),5) for u,v in zip(a['position_m'],b['position_m'])]
    record=dict(previous_probe=previous['probe_id'],at_s=b['time_s'],target_shift_mm=delta)
    left,right=(x.get('source_effects') or {} for x in (previous,current))
    if left.get('source_card_sha256') and left['source_card_sha256']==right.get('source_card_sha256'):
        def measured(x):
            node=(x.get('nodes') or {}).get(current['phase_id']) or {}
            if node.get('window_s')!=current['window_s']:return {}
            return (node.get('objects') or {}).get(current['object_id']) or {}
        x,y=measured(left),measured(right)
        for key,scale,out in [('position_m',1000,'gt_position_error_change_mm'),('rotation_deg',1,'gt_rotation_error_change_deg')]:
            u,v=((z.get(key) or {}).get('last') for z in (x,y))
            if all(type(n) in (int,float) and math.isfinite(n) for n in (u,v)):
                record[out]=round(scale*(v-u),5)
    return record


def refinement_signal(previous, summary):
    """Compare only identical source checks on the same target and control parent."""
    if previous and previous['probe_id'] == summary['probe_id'] and (previous.get('source_effects') or not summary.get('source_effects')):
        return previous.get('refinement', {})
    rows = summary['local_checks']
    if not rows:
        effect=summary.get('source_effects')
        if effect:
            return dict(status='source_effect_measured' if effect.get('objects') else 'source_goal_bound_no_gt',
                        next='Use source-role GT, actual motion and contact to choose or retain control. No automatic pass/fail.')
        return dict(status='missing_source_checks',next='Read the original source node and available actual evidence.')
    checks = [row['check'] for row in rows]
    misses = [max(check.get('min', float('-inf')) - row['value'],
                  row['value'] - check.get('max', float('inf')), 0.)
              if row['value'] is not None else None for check, row in zip(checks, rows)]
    comparable = previous and previous.get('refinement', {}).get('checks') == checks
    old = previous['refinement'] if comparable else {}
    best = [min(value, prior) if value is not None and prior is not None else
            value if value is not None else prior
            for value, prior in zip(misses, old.get('best_misses', [None] * len(misses)))]
    improved = any(value is not None and (prior is None or value < prior - 1e-9)
                   for value, prior in zip(misses, old.get('best_misses', [None] * len(misses))))
    unchanged = 0 if improved else old.get('without_improvement', 0) + 1
    status = 'local_checks_supported' if all(row['supported'] for row in rows) else 'local_checks_failed'
    result = dict(status=status, checks=checks, best_misses=best, without_improvement=unchanged)
    if status == 'local_checks_failed' and unchanged >= 5:
        result.update(status='change_hypothesis',
                      next='The same measured source effect has not improved. Try a different contact face, force path or load handoff using the compiled mechanics and source evidence.')
    return result


def remember(root, preflight, phase_id, data, evidence, *, decision=None, source_effects=None, relative_to=None):
    """Keep a bounded current-candidate summary when a real short probe commits."""
    from agent_retarget.common import dump
    import hashlib
    phase=data['phase_observations'].get(phase_id)
    if not phase:
        return
    points=data['observations']
    start=phase['first_endpoint']-points[0]['endpoint']
    end=phase['last_endpoint']-points[0]['endpoint']
    if (start<0 or end>=len(points) or start>end
            or points[start]['endpoint']!=phase['first_endpoint']
            or points[end]['endpoint']!=phase['last_endpoint']):
        selected=[p for p in points if phase['first_endpoint']<=p['endpoint']<=phase['last_endpoint']]
        first,last=selected[0],selected[-1]
    else:
        first,last=points[start],points[end]
    fields=('time_s','position_m','wrenches_world_com','functional_joints')
    summary=dict(preflight_id=preflight['id'],reference_version=data['reference_sha256'],
        phase_id=phase_id,object_id=data['target'],window_s=phase['window_s'],
        probe_id=Path(evidence['path']).parent.name,artifact_sha256=evidence['sha256'],
        changed_channels=data['changed_channels'],applied_edits=data['control_edits'] if len(json.dumps(data['control_edits']))<=1600 else None,
        control_archive=probe_workbench_cards(preflight,Path(evidence['path']).parent.name,data,evidence)['result.json'],
        has_poses=bool(data.get('visual_state')),
        measured_load_objects=data.get('measured_load_objects',[data['target']]),
        workbench_inputs=probe_workbench_cards(preflight,Path(evidence['path']).parent.name,data,evidence),
        first={k:first[k] for k in fields if k in first},
        last={k:last[k] for k in fields if k in last},
        local_checks=data['local_response_checks'],named_contact_peaks=data.get('named_contact_peaks',{}),
        actuator_tracking=data.get('actuator_tracking', {}),independent_full_replay=False,
        basis='Actuated short window with recorded pose and endpoint forces and moments about the target COM.')
    if relative_to is not None:
        summary['relative_to'] = relative_to
    if decision is not None:
        summary['object_revision_context'] = decision
    if source_effects is not None:
        summary['source_effects'] = source_effects
    key=hashlib.sha256(f"{phase_id}:{data['target']}".encode()).hexdigest()
    path = Path(root)/'recent_control_probes'/preflight['id']/(key+'.json')
    previous = json.loads(path.read_bytes()) if path.is_file() else None
    summary['refinement'] = refinement_signal(previous, summary)
    if movement:=same_window_response(previous,summary):
        summary['refinement']['versus_previous']=movement
    if previous != summary:
        dump(path, summary)
    return {k: v for k, v in summary['refinement'].items() if k not in ('checks', 'best_misses')}


def bound_python(witness):
    """Names come only from one actual receipt. Keep controls explicitly selected."""
    cards=witness.get('workbench_inputs') or {}
    keys=('result.json','model.mjb','poses.npz','BINDINGS.json')
    if not all((cards.get(k) or {}).get('handle') for k in keys):return None
    prefix=cards['result.json']['handle'].removesuffix('result.json')
    if not re.fullmatch(r'probe_[a-f0-9]{20}_[a-f0-9]{64}_',prefix):return None
    if any(cards[k]['handle']!=prefix+k for k in keys):return None
    if not all(re.fullmatch(r'[a-f0-9]{64}',str(witness.get(k,''))) for k in ('preflight_id','probe_id')):return None
    if prefix!='probe_'+witness['preflight_id'][:20]+'_'+witness['probe_id']+'_':return None
    pair = witness.get('relative_to')
    arguments = ['/inputs/'+cards['result.json']['handle']]
    reader = 'p=pt.recorded_probe(sys.argv[1]); '
    if pair:
        arguments.append(pair)
        reader = 'p=pt.recorded_probe(sys.argv[1], relative_to=sys.argv[2]); '
    code=('from agent_retarget.rua import probe_trace as pt; import sys; ' + reader +
          'from agent_retarget.rua import joint_control as jc, native_workbench_edits as edits; '
          'm=p["model"]; e=p["errors"]; k=-1; s=pt.sim_frame(m,p["poses"],k,bodies=[p["body"]],trace=p["trace"]); '
          'print(p["object_id"],s["time_s"],s["measured"]["gravity_force_world_n"],'
          'float(e["position_error_m"][k]),float(e["rotation_error_deg"][k]))')
    return dict(argv=['python','-c',code,*arguments],input_handles=[],code_files=[],
                wait_s=20,reason='Edit in place. Add hands=["right"] for palm/fingers, pt.support_series(p["trace"]), jc.hand_actuator_names(m,side) for wrist. For a free body, operation_recipe.source_wrench estimates the GT force and moment still required after measured support. For a mechanism use inspect_operation_load on the selected compiled object and source time, then compare measured reaction/moment about the actual axis. Construct with jc.gt_material_correction or jc.guide_grip. For a drive-only probe on its own preflight use p["time_s"], p["ctrl"], edits.write_applied_edits(inputs,output,phase_ids,keep_probe=sys.argv[1],**r). See p["trace"]["protected_control_prefix"] when retaining earlier commands.')


def probe_actions(witness, has_edits):
    # Address retained measured controls without paging their archive arguments.
    fields = {k:witness[k] for k in ('preflight_id','phase_id','probe_id')}
    result = dict(read_tested_edits=dict(tool='read_operation_control_probe',
                    arguments=dict(fields,object_id=witness['object_id'])))
    exact = dict(fields, object_id=witness['object_id'])
    result['workbench_inputs'] = witness.get('workbench_inputs', {})
    # Optional one-call numerical read of any number of chosen windows from
    # the same recorded archive. No integration and no owner judgment here.
    # Keep the existing scalar/palm tools for a genuinely small question.
    from .workbench_learning import project_skill_roots
    roots=project_skill_roots()
    skill=next((name for name in ('measure-recorded-probe-support-windows-a73a1421e97f3e05',
                                    'measure-recorded-probe-support-windows-6dae62b27ba503e7')
                if any((root/name/'PROVENANCE.json').is_file() for root in roots)),None)
    if skill:
        probe={k:fields[k] for k in ('preflight_id','probe_id')}
        result['batch_support']=dict(tool='run_case_skill',arguments=dict(name='workbench:'+skill,
            reason='Read selected measured support/load windows',probe=probe,
            role_values={'queries_json':[dict(object_id=witness['object_id'],window_s=witness['window_s'])]},wait_s=30),
            output='Compact support numbers and sealed support.json for new queries. Same-probe results in recent_tool_feedback already cover matching objects and windows.',
            compose='Import measure_support_windows, contact_series, first_load_loss, material_station_series from agent_retarget.rua.probe_trace, or mount this method using code_files and import its measure().')
    result['compare_support'] = dict(tool='read_operation_control_probe',
                                     arguments=dict(exact, analysis=dict(kind='support')))
    if witness.get('has_poses', True):
        result['measure_palm_motion'] = dict(tool='read_operation_control_probe',
            arguments=dict(exact, analysis=dict(kind='palm_relative')))
    if has_edits:
        result['keep_exact_controls'] = dict(tool='stage_operation_control_probe',arguments=fields)
    return result


def recent(root, preflight, phase_id=None, *, limit=3):
    if preflight is None:
        return []
    directory=Path(root)/'recent_control_probes'/preflight['id']
    rows=[]
    for path in sorted(directory.glob('*.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        value=json.loads(path.read_bytes())
        if (phase_id is None or phase_id == value['phase_id']
                or phase_id == (value.get('object_revision_context') or {}).get('response_phase')):
            rows.append(value)
            if len(rows)==limit:
                break
    return rows

def witness_handle(probe_id):
    return 'control_witness_'+probe_id[:20]+'.json'


def recent_workbench_inputs(root, preflight):
    """Expose the same compact measured summaries already written by the probe."""
    if preflight is None:
        return {}
    folder=Path(root)/'recent_control_probes'/preflight['id']
    paths=sorted(folder.glob('*.json'),key=lambda path:path.stat().st_mtime_ns,reverse=True)[:6]
    results={}
    for path in paths:
        data=json.loads(path.read_bytes())
        if (data['preflight_id']!=preflight['id'] or
                data['reference_version']!=preflight['candidate']['reference_version']):
            continue
        results[witness_handle(data['probe_id'])]=dict(path=path,sha256=verified_digest(path))
    return results


def analyze_many(preflight, phase_id, object_id, probe_id, requests):
    """Read selected analyses on one sealed probe and return the exact mounts once."""
    if not requests:
        raise ValueError('Choose at least one analysis.')
    phase = phase_id if any(row.get('window_s') is None for row in requests) else None
    data, seal = sealed_probe(preflight, phase, probe_id)
    inputs = probe_workbench_cards(preflight, probe_id, data, seal)
    common = dict(probe_id=probe_id, preflight_id=preflight['id'],
                  reference_version=data['reference_sha256'], result_sha256=seal['sha256'],
                  workbench_inputs=inputs, simulated_microsteps_this_call=0)
    loaded = dict(sealed=(data, seal), inputs=inputs)
    analyses = []
    for request in requests:
        result = analyze(preflight, phase_id, request.get('object_id', object_id), probe_id,
                         request, loaded=loaded)
        analyses.append({key: value for key, value in result.items() if key not in common})
    return dict(common, analyses=analyses)


def _analysis_bindings(preflight):
    bound = preflight['trial_inputs']['BINDINGS.json']
    path = Path(bound['path'])
    if verified_digest(path) != bound['sha256']:
        raise ValueError('Stored object binding has changed.')
    table = json.loads(path.read_bytes())
    return table if isinstance(table, list) else table['objects']


def _palm_state(preflight, seal, artifact):
    import mujoco as mj
    import numpy as np
    path = Path(seal['path']).with_name('poses.npz')
    model_binding = preflight['trial_inputs']['model.mjb']
    if (artifact['path'] != str(path) or verified_digest(path) != artifact['sha256']
            or artifact['model_sha256'] != model_binding['sha256']):
        raise ValueError('Stored probe poses do not match its measured model.')
    model_path = Path(model_binding['path'])
    if verified_digest(model_path) != model_binding['sha256']:
        raise ValueError('Sealed model.mjb changed.')
    with np.load(path, allow_pickle=False) as poses:
        clock, qpos = poses['time_s'], poses['qpos']
    return mj.MjModel.from_binary_path(str(model_path)), clock, qpos


def analyze(preflight, phase_id, object_id, probe_id, request, *, loaded=None):
    """Read the exact measured parent/window; never start a control integration."""
    import numpy as np
    explicit_window=request.get('window_s')
    if loaded is None:
        data, seal = sealed_probe(preflight, None if explicit_window is not None else phase_id, probe_id)
        loaded = dict(inputs=probe_workbench_cards(preflight, probe_id, data, seal))
    else:
        data, seal = loaded['sealed']
    phase=data['phase_observations'].get(phase_id)
    recorded=data['window_s']
    default_window=phase['window_s'] if phase and phase.get('samples') else recorded
    lo, hi = map(float, explicit_window if explicit_window is not None else default_window)
    if not (recorded[0]-1e-8 <= lo <= hi <= recorded[-1]+1e-8):
        raise ValueError(f'Choose a window within the actual recorded integration {recorded}.')
    target_rows=[r for r in data['observations'] if lo-1e-8 <= r['time_s'] <= hi+1e-8]
    if data['target']==object_id:
        rows=target_rows
    else:
        if 'object_bindings' not in loaded:
            loaded['object_bindings'] = _analysis_bindings(preflight)
        ids = [row['object_id'] for row in loaded['object_bindings']]
        if object_id not in ids:
            raise ValueError(f'Choose a compiled object ID: {ids}')
        rows=[dict(time_s=r['time_s'],**r['related_observations'][object_id]) for r in target_rows
              if object_id in r.get('related_observations',{})]
        # Old traces can contain real endpoint poses for counterparts but
        # not their load components. Do not invent the missing forces.
        if request['kind']=='support' and len(rows)!=len(target_rows):
            return dict(status='not_recorded_for_object',object_id=object_id,probe_id=probe_id,
                        source_phase=phase_id,window_s=[lo,hi],
                        measured_load_objects=list(data.get('measured_load_objects',[data['target']])),
                        workbench_inputs=loaded['inputs'],
                        note='This historical trace did not record complete endpoint loads for that object. Existing pose/contact archives remain available; missing loads are not zero.')
        if request['kind']=='palm_relative':
            rows=target_rows
    if not rows:
        raise ValueError('No measured endpoint in that window; use the receipt window or widen within it.')
    out = dict(kind=request['kind'], evidence='recorded_real_control_window', probe_id=probe_id,
               preflight_id=preflight['id'], reference_version=data['reference_sha256'],
               source_phase=phase_id, object_id=object_id, window_s=[lo,hi], result_sha256=seal['sha256'],
               covered_source_phases=[key for key,p in data['phase_observations'].items()
                   if p.get('samples') and max(lo,p['window_s'][0])<=min(hi,p['window_s'][-1])],
               observed_samples=len(rows), simulated_microsteps_this_call=0,
               workbench_inputs=loaded['inputs'])
    if request['kind'] == 'support':
        def loads(row):
            g=np.asarray(row['gravity_force_world_n'])
            up=-g/np.linalg.norm(g) if np.linalg.norm(g) else np.array([0.,0.,1.])
            def project(group):return {k:float(np.dot(v[:3],up)) for k,v in group.items()}
            return dict(time_s=row['time_s'],position_m=row['position_m'],
                group_upward_N=project(row['wrenches_world_com']),
                named_partner_upward_N=project(row.get('partner_wrenches_world_com',{})),
                weight_N=float(np.linalg.norm(g)))
        readings=[loads(r) for r in rows]
        groups=set().union(*(set(r['group_upward_N']) for r in readings))
        extrema={}
        for k in sorted(groups):
            a=min(readings,key=lambda r:r['group_upward_N'].get(k,0.))
            b=max(readings,key=lambda r:r['group_upward_N'].get(k,0.))
            extrema[k]={'min_N':a['group_upward_N'].get(k,0.),'min_time_s':a['time_s'],
                       'max_N':b['group_upward_N'].get(k,0.),'max_time_s':b['time_s']}
        return dict(out,first=readings[0],last=readings[-1],group_extrema=extrema,
            hand_contact_peaks=data.get('named_contact_peaks',{}).get(object_id,[])[:8],
            note='Signed endpoint loads against gravity; named partners are reported separately, not double counted.')
    if request['kind'] != 'palm_relative':
        raise ValueError('Choose support or palm_relative.')
    artifact=data.get('visual_state')
    if artifact is None:
        return dict(out,status='no_recorded_poses', alternative=dict(tool='read_operation_control_probe',
            arguments=dict(preflight_id=preflight['id'],phase_id=phase_id,object_id=object_id,
                           probe_id=probe_id,analysis=dict(kind='support',window_s=[lo,hi]))))
    from agent_retarget.retarget.hand_model import inventory
    from .palm_relative_motion import grip_path_in_object
    if 'object_bindings' not in loaded:
        loaded['object_bindings'] = _analysis_bindings(preflight)
    if 'palm_state' not in loaded:
        loaded['palm_state'] = _palm_state(preflight, seal, artifact)
    model, clock, qpos = loaded['palm_state']
    candidates = [row for row in loaded['object_bindings'] if row['object_id'] == object_id]
    if len(candidates) != 1:
        raise ValueError('The measured object is not in this candidate binding table.')
    binding = dict(candidates[0])
    body_name = binding.get('body_name') or binding.get('sim_body')
    if not body_name:
        body_name = model.body(int(binding['body_id'])).name
    binding['body_name'] = body_name
    binding.setdefault('body_id', model.body(body_name).id)
    ix = np.flatnonzero((clock >= lo-1e-8) & (clock <= hi+1e-8))
    clock, qpos = clock[ix], qpos[ix]
    if len(clock)<2:
        raise ValueError('Palm motion needs two distinct measured poses in the selected window.')
    requested=request.get('side')
    sides=[requested] if requested else []
    if not sides:
        for side in ('left','right'):
            try:inventory(model,side)
            except ValueError:continue
            sides.append(side)
    anchors=[dict(source_time_s=float(clock[i]),evidence_ref='recorded short-window endpoint')
             for i in np.linspace(0,len(clock)-1,min(len(clock),9),dtype=int)]
    readings={}
    for side in sides:
        record=grip_path_in_object(model,qpos,clock,binding,dict(side=side,anchors=anchors),draft_scope=True)
        samples=record['samples']
        peak=max(samples,key=lambda r:r['change_from_first']['displacement_m'])
        readings[side]=dict(first=samples[0],last=samples[-1],peak_displacement=peak,
                            maximum_sampled_rotation_deg=max(x['change_from_first']['total_rotation_deg'] for x in samples),
                            pose_samples=len(samples))
    return dict(out,pose_sha256=artifact['sha256'],hands=readings,
                note='Relative geometry only; use support/contact evidence to distinguish slip from intentional motion.')
